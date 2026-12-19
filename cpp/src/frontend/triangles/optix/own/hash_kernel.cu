// Each piece's content hash (piece_content_hash, triangle_region.hpp) on the device: one thread a piece.
#include "../device_memory.hpp"
#include "../empty/table_geometry.cuh"
#include "together_arrays.hpp"

namespace bolt::device_own {

    namespace {

        using namespace device_table;

        __device__ __forceinline__ unsigned long long mix(unsigned long long z) {
            z += 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }

        struct Hash {
            unsigned long long h;
            __device__ void add(unsigned long long w) { h = mix(h ^ w); }
            __device__ void real(Real v) { add(__float_as_uint(v)); }
            __device__ void vec(V3 v) {
                real(v.x);
                real(v.y);
                real(v.z);
            }
        };

        __global__ void piece_hash_kernel(const FlatCellPiece* pieces, const HashArrays in, int total,
                                          unsigned long long* out) {
            const int j = blockIdx.x * THREADS + threadIdx.x;
            if (j >= total) {
                return;
            }
            const FlatCellPiece& pc = pieces[j];
            const V3 origin = in.origins[in.regions[j]];
            const HashMaterial& m = in.materials[pc.material];
            Hash h{mix(in.seed)};
            for (int k = 0; k < 3; ++k) {
                h.vec(pc.p[k] - origin);
            }
            h.add(static_cast<unsigned long long>(pc.face + 1));
            h.add((pc.two_sided || m.met != 0 ? 1 : 0) | (pc.back_across ? 2 : 0));
            if (pc.face >= 0) {
                for (int k = 0; k < 3; ++k) {
                    h.real(pc.st[k].x);
                    h.real(pc.st[k].y);
                }
            }
            h.vec(m.rho);
            h.vec(m.emitted);
            h.add(m.kinds);
            h.real(m.metallic);
            h.real(m.roughness);
            h.add(static_cast<unsigned long long>(m.base_texture + 1));
            h.add(0x6d6174ULL + static_cast<unsigned long long>(pc.material));
            h.add(static_cast<unsigned long long>(pc.mesh + 1));
            h.add(in.parents[pc.triangle]);
            h.vec(in.corners[3 * pc.triangle] - origin);
            out[j] = h.h;
        }

    }  // namespace

    void hash_pieces(const FlatCellPiece* pieces, const HashArrays& in, int total, unsigned long long* out,
                     cudaStream_t s) {
        piece_hash_kernel<<<(total + THREADS - 1) / THREADS, THREADS, 0, s>>>(pieces, in, total, out);
    }

}  // namespace bolt::device_own
