// The scene's triangles packed and sent to the device once (device_triangles.hpp).
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "../device_memory.hpp"
#include "../empty/table_arrays.hpp"
#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"
#include "kept_pieces.hpp"

namespace bolt {

    namespace {

        using device_walk::check;
        using device_walk::V3;

        using device_own::TriangleMarks;

        // Triangles packed and marked by one thread, sent up as soon as they are: RUN at most.
        constexpr std::size_t RUN = std::size_t(1) << 15;
        struct Run {
            std::vector<int> parents;
            int meshes = 0;
            std::atomic<bool> ready{false};
        };

        // The triangles packed (corners, sides) and marked by the threads here in runs, in one pass over them; each
        // run is sent up in its turn as soon as it is ready, by one thread that packs while none is. Waited for: the
        // users read them on streams of their own. Returns the largest |coordinate|.
        Real send_up(const Scene& scene, char* corners, char* two_sided, device_own::SceneMarks& marks) {
            const std::vector<Triangle>& from = scene.triangles;
            const std::size_t count = from.size(), run_count = (count + RUN - 1) / RUN;
            // Memory not zeroed first: the threads that fill it are the first to touch it.
            device_walk::HostBlock corner_room, side_room, mark_room;
            corner_room.allocate(3 * count * sizeof(V3));
            side_room.allocate(count * sizeof(int));
            mark_room.allocate(count * sizeof(TriangleMarks));
            V3* const corner_at = reinterpret_cast<V3*>(corner_room.data);
            int* const side_at = reinterpret_cast<int*>(side_room.data);
            TriangleMarks* const mark_at = reinterpret_cast<TriangleMarks*>(mark_room.data);
            const device_walk::Stream s;
            cudaError_t status = cudaSuccess;
            std::atomic<std::size_t> next{0};
            std::vector<Run> runs(run_count);
            Real size = 0.0;
#pragma omp parallel reduction(max : size) if (run_count > 1)
            {
                // One more run packed; false where none is left.
                const auto pack_one = [&]() {
                    const std::size_t r = next.fetch_add(1), first = r * RUN;
                    if (r >= run_count) {
                        return false;
                    }
                    const std::size_t last = std::min(count, first + RUN);
                    for (std::size_t i = first; i < last; ++i) {
                        const Triangle& t = from[i];
                        for (std::size_t k = 0; k < 3; ++k) {
                            const Vec3 p = t.p[k];
                            corner_at[3 * i + k] = {p.x, p.y, p.z};
                            size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
                        }
                        side_at[i] = t.two_sided ? 1 : 0;
                    }
                    runs[r].meshes = marks.mark(scene, first, last, mark_at + first, runs[r].parents);
                    runs[r].ready.store(true, std::memory_order_release);
                    return true;
                };
                // Run r up, the Parents of its marks numbered after those of the runs before it.
                const auto send = [&](std::size_t r) {
                    const std::size_t first = r * RUN, n = std::min(count - first, RUN);
                    const int before = static_cast<int>(marks.parents.size());
                    for (std::size_t i = first; before > 0 && !runs[r].parents.empty() && i < first + n; ++i) {
                        mark_at[i].parent += mark_at[i].parent >= 0 ? before : 0;
                    }
                    marks.parents.insert(marks.parents.end(), runs[r].parents.begin(), runs[r].parents.end());
                    marks.meshes = std::max(marks.meshes, runs[r].meshes);
                    const auto copy = [&](void* to, const void* what, std::size_t bytes) {
                        const cudaError_t sent = cudaMemcpyAsync(to, what, bytes, cudaMemcpyHostToDevice, s.stream);
                        status = status == cudaSuccess ? sent : status;
                    };
                    copy(corners + 3 * first * sizeof(V3), corner_at + 3 * first, 3 * n * sizeof(V3));
                    copy(two_sided + first * sizeof(int), side_at + first, n * sizeof(int));
                    copy(marks.room() + first, mark_at + first, n * sizeof(TriangleMarks));
                };
                if (omp_get_thread_num() == 0) {
                    for (std::size_t r = 0; r < run_count; ++r) {
                        while (!runs[r].ready.load(std::memory_order_acquire)) {
                            if (!pack_one()) {
                                std::this_thread::yield();
                            }
                        }
                        send(r);
                    }
                } else {
                    while (pack_one()) {
                    }
                }
            }
            check(status, "the triangles up");
            check(cudaStreamSynchronize(s.stream), "the triangles up");
            return size;
        }

    }  // namespace

    struct DeviceTriangles::Held {
        std::mutex guard;
        const Scene* scene = nullptr;
        device_walk::DeviceBlock corners, two_sided, planes;
        int plane_count = -1;
        std::shared_ptr<device_own::SceneMarks> marks;
        View view{};
    };

    DeviceTriangles::DeviceTriangles() : held_(std::make_unique<Held>()) {
    }
    DeviceTriangles::~DeviceTriangles() = default;

    DeviceTriangles::View DeviceTriangles::of(const Scene& scene) {
        const std::lock_guard<std::mutex> lock(held_->guard);
        if (held_->scene) {
            if (held_->scene != &scene) {
                throw std::logic_error("DeviceTriangles: one object holds one scene's triangles");
            }
            return held_->view;
        }
        const std::size_t count = scene.triangles.size();
        held_->corners.allocate(3 * count * sizeof(V3));
        held_->two_sided.allocate(count * sizeof(int));
        held_->marks = std::make_shared<device_own::SceneMarks>(scene);
        const Real size = send_up(scene, held_->corners.data, held_->two_sided.data, *held_->marks);
        held_->view = {held_->corners.data, held_->two_sided.data, static_cast<int>(count), size};
        held_->scene = &scene;
        return held_->view;
    }

    void* DeviceTriangles::plane_room() {
        held_->planes.allocate(static_cast<std::size_t>(held_->view.count) * sizeof(int));
        return held_->planes.data;
    }
    void DeviceTriangles::planes_made(int planes) {
        held_->plane_count = planes;
    }
    const void* DeviceTriangles::planes() const {
        return held_->plane_count < 0 ? nullptr : held_->planes.data;
    }
    int DeviceTriangles::plane_count() const {
        return held_->plane_count;
    }
    std::shared_ptr<device_own::SceneMarks> DeviceTriangles::marks() const {
        return held_->marks;
    }
    std::shared_ptr<const device_own::SceneMarks> DeviceTriangles::take_marks() {
        return std::exchange(held_->marks, nullptr);
    }

}  // namespace bolt
