// The scene's triangles packed and sent to the device once (device_triangles.hpp).
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "../device_memory.hpp"
#include "../empty/table_arrays.hpp"
#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"

namespace bolt {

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
        using device_walk::check;
        using device_walk::V3;
        const std::lock_guard<std::mutex> lock(held_->guard);
        if (held_->scene) {
            if (held_->scene != &scene) {
                throw std::logic_error("DeviceTriangles: one object holds one scene's triangles");
            }
            return held_->view;
        }
        const int n = static_cast<int>(scene.triangles.size());
        const std::size_t count = static_cast<std::size_t>(n);
        // Memory not zeroed first: the threads that fill it are the first to touch it.
        device_walk::HostBlock corner_room, side_room;
        corner_room.allocate(3 * count * sizeof(V3));
        side_room.allocate(count * sizeof(int));
        V3* corners = reinterpret_cast<V3*>(corner_room.data);
        int* two_sided = reinterpret_cast<int*>(side_room.data);
        Real size = 0.0;
#pragma omp parallel for schedule(static) reduction(max : size) if (n > 1024)
        for (int i = 0; i < n; ++i) {
            const Triangle& t = scene.triangles[static_cast<std::size_t>(i)];
            for (int k = 0; k < 3; ++k) {
                const Vec3 p = t.p[k];
                corners[3 * static_cast<std::size_t>(i) + static_cast<std::size_t>(k)] = {p.x, p.y, p.z};
                size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
            }
            two_sided[i] = t.two_sided ? 1 : 0;
        }
        held_->corners.allocate(3 * count * sizeof(V3));
        held_->two_sided.allocate(count * sizeof(int));
        // Waited for here: the users read them on streams of their own.
        cudaStream_t s = nullptr;
        check(cudaStreamCreate(&s), "cudaStreamCreate");
        check(cudaMemcpyAsync(held_->corners.data, corners, 3 * count * sizeof(V3), cudaMemcpyHostToDevice, s),
              "the triangles up");
        check(cudaMemcpyAsync(held_->two_sided.data, two_sided, count * sizeof(int), cudaMemcpyHostToDevice, s),
              "the triangles' sides up");
        check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
        check(cudaStreamDestroy(s), "cudaStreamDestroy");
        held_->view = {held_->corners.data, held_->two_sided.data, n, size};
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
