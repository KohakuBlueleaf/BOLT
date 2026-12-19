// The neighbours' kernels: a thread a piece. Every operation on a real is the host's (neighbours.cpp), in its order.
#include <cuda_runtime.h>

#include "neighbour_arrays.hpp"

namespace bolt::device_near {

    namespace {

        __device__ __forceinline__ Real least(Real a, Real b) {
            return b < a ? b : a;
        }
        __device__ __forceinline__ Real most(Real a, Real b) {
            return a < b ? b : a;
        }
        __device__ __forceinline__ Real magnitude(Real a) {
            return a < 0 ? -a : a;
        }

        struct V2 {
            Real x, y;
        };

        __device__ V2 vertex(const Arrays& in, int k) {
            return {in.vertices[2 * k], in.vertices[2 * k + 1]};
        }

        __device__ void point(const Face& f, V2 st, Real* out) {
            for (int c = 0; c < 3; ++c) {
                out[c] = f.origin[c] + st.x * f.eu[c] + st.y * f.ev[c];
            }
        }

        // The length vertex `v`'s edge of piece a (to the next vertex of its polygon) shares with b's edges.
        __device__ Real shared_edge(const Arrays& in, int v, const Piece& b, const Face& face, Real tol) {
            const int pa = in.vertex_polygon[v], a0v = in.polygon_start[pa], an = in.polygon_start[pa + 1] - a0v;
            const V2 p1 = vertex(in, v), p2 = vertex(in, a0v + (v - a0v + 1) % an);
            const V2 e = {p2.x - p1.x, p2.y - p1.y};
            const Real len = sqrt(e.x * e.x + e.y * e.y);
            // An edge farther than 2 tol from b's box shares nothing with any edge of b.
            if (len <= tol || least(p1.x, p2.x) > b.hi[0] + Real(2) * tol ||
                most(p1.x, p2.x) < b.lo[0] - Real(2) * tol || least(p1.y, p2.y) > b.hi[1] + Real(2) * tol ||
                most(p1.y, p2.y) < b.lo[1] - Real(2) * tol) {
                return Real(0);
            }
            const Real inv = Real(1) / len;
            const V2 u = {inv * e.x, inv * e.y};
            Real total = Real(0);
            for (int pb = b.first_polygon; pb < b.first_polygon + b.polygon_count; ++pb) {
                const int b0v = in.polygon_start[pb], bn = in.polygon_start[pb + 1] - b0v;
                for (int j = 0; j < bn; ++j) {
                    const V2 q1 = vertex(in, b0v + j), q2 = vertex(in, b0v + (j + 1) % bn);
                    const V2 r1 = {q1.x - p1.x, q1.y - p1.y}, r2 = {q2.x - p1.x, q2.y - p1.y};
                    if (magnitude(u.x * r1.y - u.y * r1.x) > tol || magnitude(u.x * r2.y - u.y * r2.x) > tol) {
                        continue;
                    }
                    const Real a0 = u.x * r1.x + u.y * r1.y, a1 = u.x * r2.x + u.y * r2.y;
                    const Real lo = most(Real(0), least(a0, a1));
                    const Real hi = least(len, most(a0, a1));
                    if (hi - lo > tol) {
                        Real x1[3], x0[3];
                        point(face, {p1.x + hi * u.x, p1.y + hi * u.y}, x1);
                        point(face, {p1.x + lo * u.x, p1.y + lo * u.y}, x0);
                        const Real dx = x1[0] - x0[0], dy = x1[1] - x0[1], dz = x1[2] - x0[2];
                        total += sqrt(dx * dx + dy * dy + dz * dz);
                    }
                }
            }
            return total;
        }

        __device__ Real tolerance(const Arrays& in, const Piece& a, const Piece& b) {
            return in.edge *
                   most(most(a.hi[0] - a.lo[0], a.hi[1] - a.lo[1]), most(b.hi[0] - b.lo[0], b.hi[1] - b.lo[1]));
        }

        // Calls f(b, tol) for every piece b of the nine bins around piece a whose box meets a's.
        template <class F> __device__ void around(const Arrays& in, int a, F f) {
            const Piece& pa = in.pieces[a];
            for (int dv = -1; dv <= 1; ++dv) {
                for (int du = -1; du <= 1; ++du) {
                    const int iu = pa.iu + du, iv = pa.iv + dv;
                    if (iu < 0 || iu >= pa.nu || iv < 0 || iv >= pa.nv) {
                        continue;
                    }
                    const int bin = pa.face_bins + iu + pa.nu * iv;
                    for (int k = in.bin_start[bin]; k < in.bin_start[bin + 1]; ++k) {
                        const int b = in.order[k];
                        if (b == a) {
                            continue;
                        }
                        const Piece& pb = in.pieces[b];
                        const Real tol = tolerance(in, pa, pb);
                        if (pa.lo[0] > pb.hi[0] + tol || pb.lo[0] > pa.hi[0] + tol || pa.lo[1] > pb.hi[1] + tol ||
                            pb.lo[1] > pa.hi[1] + tol) {
                            continue;
                        }
                        f(b, tol);
                    }
                }
            }
        }

        __global__ void count_kernel(Arrays in, int* count) {
            const int a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= in.piece_count) {
                return;
            }
            int n = 0;
            around(in, a, [&](int, Real) { ++n; });
            count[a] = n;
        }

        __global__ void list_kernel(Arrays in, const int* start, Found* found) {
            const int a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= in.piece_count) {
                return;
            }
            const Piece& pa = in.pieces[a];
            int at = start[a];
            around(in, a, [&](int b, Real) { found[at++] = {b, Real(0), pa.part == in.pieces[b].part}; });
        }

        __global__ void edge_kernel(Arrays in, const int* start, const Found* found, const int* item_start, int items,
                                    Real* partial) {
            const int item = blockIdx.x * blockDim.x + threadIdx.x;
            if (item >= items) {
                return;
            }
            // The piece of the item: the last whose items start at or before it.
            int lo = 0, hi = in.piece_count;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (item_start[mid] <= item ? lo : hi) = mid;
            }
            const Piece& pa = in.pieces[lo];
            const int first = in.polygon_start[pa.first_polygon];
            const int edges = in.polygon_start[pa.first_polygon + pa.polygon_count] - first;
            const int t = item - item_start[lo];
            const Piece& pb = in.pieces[found[start[lo] + t / edges].piece];
            partial[item] = shared_edge(in, first + t % edges, pb, in.faces[pa.face], tolerance(in, pa, pb));
        }

        __global__ void sum_kernel(Arrays in, const int* start, const int* item_start, const Real* partial,
                                   Found* found) {
            const int a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= in.piece_count || start[a] == start[a + 1]) {
                return;
            }
            const int edges = (item_start[a + 1] - item_start[a]) / (start[a + 1] - start[a]);
            const Real* at = partial + item_start[a];
            for (int k = start[a]; k < start[a + 1]; ++k) {
                Real total = Real(0);
                for (int e = 0; e < edges; ++e) {
                    total += *at++;
                }
                found[k].length = total;
            }
        }

        constexpr int WIDTH = 64;

    }  // namespace

    void count_candidates(const Arrays& in, int* count) {
        count_kernel<<<(in.piece_count + WIDTH - 1) / WIDTH, WIDTH>>>(in, count);
    }

    void list_candidates(const Arrays& in, const int* start, Found* found) {
        list_kernel<<<(in.piece_count + WIDTH - 1) / WIDTH, WIDTH>>>(in, start, found);
    }

    void share_edges(const Arrays& in, const int* start, const Found* found, const int* item_start, int items,
                     Real* partial) {
        constexpr int BLOCK = 256;
        edge_kernel<<<(items + BLOCK - 1) / BLOCK, BLOCK>>>(in, start, found, item_start, items, partial);
    }

    void sum_edges(const Arrays& in, const int* start, const int* item_start, const Real* partial, Found* found) {
        sum_kernel<<<(in.piece_count + WIDTH - 1) / WIDTH, WIDTH>>>(in, start, item_start, partial, found);
    }

}  // namespace bolt::device_near
