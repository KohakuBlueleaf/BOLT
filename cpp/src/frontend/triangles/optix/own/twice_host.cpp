// The host's side of the search for a surface given twice on the device (device_twice.hpp): the triangles as flat
// arrays, the kernels one after another, the one answer brought back.
#include <algorithm>
#include <cmath>

#include "../device_memory.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/own/device_twice.hpp"
#include "twice_arrays.hpp"

namespace bolt {

    namespace {

        using namespace device_twice;
        using device_walk::check;
        using device_walk::PoolBlock;

        struct Stream {
            cudaStream_t stream = nullptr;
            Stream() { check(cudaStreamCreate(&stream), "cudaStreamCreate"); }
            Stream(const Stream&) = delete;
            Stream& operator=(const Stream&) = delete;
            ~Stream() { cudaStreamDestroy(stream); }
            void wait() const { check(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }
        };

        template <class T> T* room(PoolBlock& block, std::size_t count) {
            block.allocate(count * sizeof(T));
            return reinterpret_cast<T*>(block.data);
        }
        template <class T> T* upload(PoolBlock& block, const T* from, std::size_t count) {
            T* to = room<T>(block, count);
            check(cudaMemcpyAsync(to, from, count * sizeof(T), cudaMemcpyHostToDevice, block.stream),
                  "the triangles up");
            return to;
        }

    }  // namespace

    bool device_none_twice(const Scene& scene, const std::vector<int>& plane, long long* pairs_seen) {
        static_assert(sizeof(Real) == sizeof(0.0F), "the device's search is made in single precision");
        const int n = static_cast<int>(scene.triangles.size());
        if (pairs_seen) {
            *pairs_seen = 0;
        }
        if (n == 0) {
            return true;
        }
        std::vector<Triangle3> flat(static_cast<std::size_t>(n));
        Real size = 0.0;
        int planes = 0;
#pragma omp parallel for reduction(max : size, planes) if (n > 1024)
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k) {
                const Vec3 p = scene.triangles[static_cast<std::size_t>(i)].p[k];
                flat[static_cast<std::size_t>(i)].p[k] = {p.x, p.y, p.z};
                size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
            }
            planes = std::max(planes, plane[static_cast<std::size_t>(i)] + 1);
        }
        const Numerics& num = numerics();
        device_walk::kept_pool();
        const Stream stream;
        const cudaStream_t s = stream.stream;
        const std::size_t count = static_cast<std::size_t>(n), corners = 3 * static_cast<std::size_t>(planes);
        PoolBlock triangle_block(s), plane_block(s), lo_block(s), hi_block(s), plane_lo_block(s), plane_hi_block(s),
            key_block(s), sorted_key_block(s), id_block(s), sorted_id_block(s), count_block(s), first_block(s),
            found_block(s);
        const TwiceArrays a{upload(triangle_block, flat.data(), count),
                            upload(plane_block, plane.data(), count),
                            n,
                            planes,
                            2 * num.plane_group_distance * size,
                            num.surface_twice_overlap,
                            num.polygon_vertex_merge,
                            room<V3>(lo_block, count),
                            room<V3>(hi_block, count),
                            room<unsigned>(plane_lo_block, corners),
                            room<unsigned>(plane_hi_block, corners)};
        unsigned long long* keys = room<unsigned long long>(key_block, count);
        unsigned long long* sorted_keys = room<unsigned long long>(sorted_key_block, count);
        int* ids = room<int>(id_block, count);
        int* sorted_ids = room<int>(sorted_id_block, count);
        long long* counts = room<long long>(count_block, count + 1);
        long long* first = room<long long>(first_block, count + 1);
        int* found = room<int>(found_block, 1);
        boxes(a, s);
        sort_triangles(a, keys, sorted_keys, ids, sorted_ids, s);
        windows(a, sorted_keys, sorted_ids, counts, s);
        check(cudaMemsetAsync(counts + n, 0, sizeof(long long), s), "the last window emptied");
        running_long_sums(counts, first, n + 1, s);
        long long total = 0;
        check(cudaMemcpyAsync(&total, first + n, sizeof total, cudaMemcpyDeviceToHost, s), "the pairs' number down");
        stream.wait();
        int told = 0;
        if (total > 0) {
            check(cudaMemsetAsync(found, 0, sizeof(int), s), "the answer emptied");
            pairs(a, sorted_ids, first, total, found, s);
            check(cudaMemcpyAsync(&told, found, sizeof told, cudaMemcpyDeviceToHost, s), "the answer down");
            stream.wait();
        }
        if (pairs_seen) {
            *pairs_seen = total;
        }
        return told == 0;
    }

}  // namespace bolt
