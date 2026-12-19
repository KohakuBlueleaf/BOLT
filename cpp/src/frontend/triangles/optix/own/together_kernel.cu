// The cells' pieces put together (ownership, own_scene) on the device: the cut's pieces sorted by region, stably, then
// one thread a piece writes it as the host holds it.
#include "../device_memory.hpp"
#include "../empty/table_geometry.cuh"
#include "together_arrays.hpp"
#include <cub/cub.cuh>

namespace bolt::device_own {

    namespace {

        using namespace device_table;

        __global__ void region_keys_kernel(const FlatPiece* pieces, int total, unsigned* keys, int* ids) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k < total) {
                keys[k] = static_cast<unsigned>(pieces[k].region);
                ids[k] = k;
            }
        }

        __global__ void region_starts_kernel(const unsigned* sorted_keys, int total, int regions, int* start) {
            const int r = blockIdx.x * THREADS + threadIdx.x;
            if (r > regions) {
                return;
            }
            int lo = 0, hi = total;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (sorted_keys[mid] < static_cast<unsigned>(r)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            start[r] = lo;
        }

        __device__ __forceinline__ V3 unit(V3 a) {
            return (1 / length(a)) * a;
        }

        __global__ void put_pieces_kernel(TogetherArrays in, const int* order, int total, FlatCellPiece* out) {
            const int j = blockIdx.x * THREADS + threadIdx.x;
            if (j >= total) {
                return;
            }
            const FlatPiece c = in.pieces[order[j]];
            const int i = c.triangle;
            const V3* t = in.corners + 3 * i;
            const V3 a = t[0], b = c.flipped != 0 ? t[2] : t[1], d = c.flipped != 0 ? t[1] : t[2];
            const TriangleMarks mark = in.marks[i];
            FlatCellPiece pc{};
            pc.triangle = i;
            for (int k = 0; k < 3; ++k) {
                pc.p[k] = c.p[k];
            }
            // triangle_frame.
            pc.m = unit(cross(b - a, d - a));
            pc.t1 = unit(b - a);
            pc.t2 = cross(pc.m, pc.t1);
            pc.material = mark.material;
            pc.two_sided = in.two_sided[i] != 0 && c.face < 0;
            pc.mesh = mark.mesh;
            pc.plane = mark.plane;
            pc.face = c.face;
            pc.area = c.area;
            if (c.face >= 0) {
                const FaceAxes& f = in.faces[in.regions[c.region].face + c.face];
                for (int k = 0; k < 3; ++k) {
                    const V3 q = c.p[k] - f.base;
                    if (f.box != 0) {
                        pc.st[k] = {(dot(q, f.u) + f.hu) / (2 * f.hu), (dot(q, f.v) + f.hv) / (2 * f.hv)};
                    } else {
                        pc.st[k] = {dot(q, f.u) / dot(f.u, f.u), dot(q, f.v) / dot(f.v, f.v)};
                    }
                }
            }
            out[j] = pc;
        }

        __global__ void piece_regions_kernel(const FlatPiece* pieces, const int* order, int total, int* regions) {
            const int j = blockIdx.x * THREADS + threadIdx.x;
            if (j < total) {
                regions[j] = pieces[order[j]].region;
            }
        }

        int blocks(int n) {
            return (n + THREADS - 1) / THREADS;
        }

    }  // namespace

    void order_by_region(const FlatPiece* pieces, int total, int regions, unsigned* keys, unsigned* sorted_keys,
                         int* ids, int* order, int* start, cudaStream_t s) {
        region_keys_kernel<<<blocks(total), THREADS, 0, s>>>(pieces, total, keys, ids);
        int bits = 1;
        while (bits < 32 && (1u << bits) <= static_cast<unsigned>(regions)) {
            ++bits;
        }
        std::size_t bytes = 0;
        device_walk::check(
            cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted_keys, ids, order, total, 0, bits, s),
            "the pieces' sort's room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(
            cub::DeviceRadixSort::SortPairs(scratch.data, bytes, keys, sorted_keys, ids, order, total, 0, bits, s),
            "the pieces' sort");
        region_starts_kernel<<<blocks(regions + 1), THREADS, 0, s>>>(sorted_keys, total, regions, start);
    }

    void piece_regions(const FlatPiece* pieces, const int* order, int total, int* regions, cudaStream_t s) {
        piece_regions_kernel<<<blocks(total), THREADS, 0, s>>>(pieces, order, total, regions);
    }

    void put_pieces(const TogetherArrays& in, const int* order, int total, FlatCellPiece* out, cudaStream_t s) {
        put_pieces_kernel<<<blocks(total), THREADS, 0, s>>>(in, order, total, out);
    }

}  // namespace bolt::device_own
