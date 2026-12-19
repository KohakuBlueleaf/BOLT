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

namespace bolt {

    namespace {

        using device_walk::check;
        using device_walk::V3;

        // The triangles packed for the device.
        struct Packed {
            device_walk::HostBlock corners, two_sided;
            // Triangles first .. last packed; their largest |coordinate|.
            Real pack(const std::vector<Triangle>& from, std::size_t first, std::size_t last) {
                V3* to = reinterpret_cast<V3*>(corners.data);
                int* sides = reinterpret_cast<int*>(two_sided.data);
                Real size = 0.0;
                for (std::size_t i = first; i < last; ++i) {
                    const Triangle& t = from[i];
                    for (std::size_t k = 0; k < 3; ++k) {
                        const Vec3 p = t.p[k];
                        to[3 * i + k] = {p.x, p.y, p.z};
                        size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
                    }
                    sides[i] = t.two_sided ? 1 : 0;
                }
                return size;
            }
        };

        // The triangles packed by the threads here in runs, each run sent up as soon as it is packed, by one thread
        // that packs while none is ready. Waited for: the users read them on streams of their own. Returns the
        // largest |coordinate|.
        Real send_up(const std::vector<Triangle>& from, char* corners, char* two_sided) {
            constexpr std::size_t RUN = std::size_t(1) << 15;
            const std::size_t count = from.size(), runs = (count + RUN - 1) / RUN;
            // Memory not zeroed first: the threads that fill it are the first to touch it.
            Packed packed;
            packed.corners.allocate(3 * count * sizeof(V3));
            packed.two_sided.allocate(count * sizeof(int));
            const device_walk::Stream s;
            cudaError_t status = cudaSuccess;
            std::atomic<std::size_t> next{0};
            std::vector<std::atomic<bool>> ready(runs);
            Real size = 0.0;
#pragma omp parallel reduction(max : size) if (runs > 1)
            {
                // One more run packed; false where none is left.
                const auto pack_one = [&]() {
                    const std::size_t r = next.fetch_add(1);
                    if (r >= runs) {
                        return false;
                    }
                    size = std::max(size, packed.pack(from, r * RUN, std::min(count, (r + 1) * RUN)));
                    ready[r].store(true, std::memory_order_release);
                    return true;
                };
                if (omp_get_thread_num() == 0) {
                    const auto send = [&](char* to, const device_walk::HostBlock& block, std::size_t r,
                                          std::size_t bytes) {
                        const std::size_t at = r * RUN * bytes, end = std::min(count, (r + 1) * RUN) * bytes;
                        const cudaError_t sent =
                            cudaMemcpyAsync(to + at, block.data + at, end - at, cudaMemcpyHostToDevice, s.stream);
                        status = status == cudaSuccess ? sent : status;
                    };
                    for (std::size_t r = 0; r < runs; ++r) {
                        while (!ready[r].load(std::memory_order_acquire)) {
                            if (!pack_one()) {
                                std::this_thread::yield();
                            }
                        }
                        send(corners, packed.corners, r, 3 * sizeof(V3));
                        send(two_sided, packed.two_sided, r, sizeof(int));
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
        std::shared_ptr<const device_own::SceneMarks> marks;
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
        const Real size = send_up(scene.triangles, held_->corners.data, held_->two_sided.data);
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
    void DeviceTriangles::hold_marks(std::shared_ptr<const device_own::SceneMarks> marks) {
        held_->marks = std::move(marks);
    }
    std::shared_ptr<const device_own::SceneMarks> DeviceTriangles::take_marks() {
        return std::exchange(held_->marks, nullptr);
    }

}  // namespace bolt
