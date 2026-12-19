// The faces each out-entry can meet (backend/empty/reach.cpp, BundleReach::OfPiece::square) on the device: one thread
// an out-entry, the faces it keeps marked in a row of bits, those hidden behind a face every line enters taken out, the
// bits counted and listed in order.
#include <cub/device/device_scan.cuh>

#include "../device_memory.hpp"
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        __device__ __forceinline__ V3 local(const Face& f, V3 x) {
            return {dot(x, f.t1), dot(x, f.t2), dot(x, f.m)};
        }

        __device__ bool cone_meets_box(const Box3& b, const Box3& h) {
            Real lower = 0, upper = INFINITY;
            const Real lo[3] = {b.lo.x, b.lo.y, b.lo.z}, hi[3] = {b.hi.x, b.hi.y, b.hi.z};
            const Real h0[3] = {h.lo.x, h.lo.y, h.lo.z}, h1[3] = {h.hi.x, h.hi.y, h.hi.z};
            for (int a = 0; a < 3; ++a) {
                if (lo[a] > 0) {
                    upper = least(upper, h1[a] / lo[a]);
                } else if (lo[a] < 0) {
                    lower = most(lower, h1[a] / lo[a]);
                } else if (h1[a] < 0) {
                    return false;
                }
                if (hi[a] > 0) {
                    lower = most(lower, h0[a] / hi[a]);
                } else if (hi[a] < 0) {
                    upper = least(upper, h0[a] / hi[a]);
                } else if (h0[a] > 0) {
                    return false;
                }
            }
            return upper > 0 && lower <= upper;
        }
        __device__ bool kept(const Box3& b, const Box3& h, V3 n, Real pad) {
            const Real against = (n.x > 0 ? b.lo.x : b.hi.x) * n.x + (n.y > 0 ? b.lo.y : b.hi.y) * n.y +
                                 (n.z > 0 ? b.lo.z : b.hi.z) * n.z;
            return against < pad && cone_meets_box(b, h);
        }

        // Whether every line of the bundle (the piece's vertices, the box's corners) enters the face G.
        __device__ bool total(const TableScene& sc, const Sender& from, const Face& own, const Piece& piece,
                              const V3* gens, const Face& g) {
            const Real pad = sc.channel_pad;
            const V3 at = g.vertex[0];
            for (int i = 0; i < 8; ++i) {
                if (!(dot(gens[i], g.normal) < -pad)) {
                    return false;
                }
            }
            Real sign = 0, extent = 0;
            for (int i = 0; i + 2 < g.vertices && sign == 0; ++i) {
                const Real w = dot(cross(g.vertex[i + 1] - g.vertex[i], g.vertex[i + 2] - g.vertex[i + 1]), g.normal);
                sign = w > 0 ? Real(1) : w < 0 ? Real(-1) : Real(0);
            }
            if (sign == 0) {
                return false;
            }
            for (int i = 0; i < g.vertices; ++i) {
                extent = most(extent, length(g.vertex[i] - at));
            }
            const int p0 = sc.polygons[piece.polygon].vertex;
            const Loop& last = sc.polygons[piece.polygon + piece.polygons - 1];
            const int p1 = last.vertex + last.vertices;
            for (int j = p0; j < p1; ++j) {
                if (!(dot(point(own, sc.vertices[j]) - at, g.normal) > pad * from.extent)) {
                    return false;
                }
            }
            for (int j = p0; j < p1; ++j) {
                const V3 x0 = point(own, sc.vertices[j]);
                for (int i = 0; i < 8; ++i) {
                    const Real t = dot(at - x0, g.normal) / dot(gens[i], g.normal);
                    const V3 x = x0 + t * gens[i];
                    for (int e = 0; e < g.vertices; ++e) {
                        const V3 edge = g.vertex[e + 1 == g.vertices ? 0 : e + 1] - g.vertex[e];
                        const Real len = length(edge);
                        if (len > 0 && !(sign * dot(cross(edge, x - g.vertex[e]), g.normal) / len > pad * extent)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        __global__ void mark_kernel(TableScene sc, unsigned int* masks, int* face_counts, int* region_counts) {
            const int col = blockIdx.x * THREADS + threadIdx.x;
            if (col >= sc.column_count) {
                return;
            }
            const Sender& from = sc.senders[sc.columns[col].sender];
            const int k = sc.columns[col].square;
            const Piece& piece = sc.pieces[from.piece];
            const Face& own = sc.faces[piece.face];
            const int K = sc.regions[own.region].K;
            const Real pad = sc.channel_pad;
            const Box3 coarse = sc.boxes[sc.coarse_first[K] + k];
            const Box3* fine = sc.boxes + sc.fine_first[K];
            const int iu = k % K, iv = k / K;
            unsigned int* keep = masks + static_cast<std::size_t>(col) * 2 * sc.words;
            unsigned int* hidden = keep + sc.words;
            bool any = false;
            unsigned int word = 0;
            for (int f = 0; f < sc.face_count; ++f) {
                const Face& g = sc.faces[f];
                bool in = false;
                if (g.region != own.region) {
                    const V3 n = local(own, g.normal);
                    const Real against = (n.x > 0 ? coarse.lo.x : coarse.hi.x) * n.x +
                                         (n.y > 0 ? coarse.lo.y : coarse.hi.y) * n.y +
                                         (n.z > 0 ? coarse.lo.z : coarse.hi.z) * n.z;
                    if (against < pad) {
                        Box3 h;
                        h.lo = h.hi = local(own, g.vertex[0]);
                        for (int i = 1; i < g.vertices; ++i) {
                            const V3 x = local(own, g.vertex[i]);
                            h.lo = {least(h.lo.x, x.x), least(h.lo.y, x.y), least(h.lo.z, x.z)};
                            h.hi = {most(h.hi.x, x.x), most(h.hi.y, x.y), most(h.hi.z, x.z)};
                        }
                        h = {h.lo - from.box.hi, h.hi - from.box.lo};
                        const Real w = pad * most(most(h.hi.x - h.lo.x, h.hi.y - h.lo.y), h.hi.z - h.lo.z);
                        if (!(h.hi.z < -w)) {
                            h.lo = h.lo - V3{w, w, w};
                            h.hi = h.hi + V3{w, w, w};
                            if (cone_meets_box(coarse, h)) {
                                for (int q = 0; q < PARTS * PARTS && !in; ++q) {
                                    in = kept(fine[(PARTS * iu + q % PARTS) + PARTS * K * (PARTS * iv + q / PARTS)], h,
                                              n, pad);
                                }
                            }
                        }
                    }
                }
                word |= in ? 1U << (f & 31) : 0U;
                if ((f & 31) == 31 || f + 1 == sc.face_count) {
                    keep[f >> 5] = word;
                    hidden[f >> 5] = 0;
                    any = any || word != 0;
                    word = 0;
                }
            }
            if (any) {
                V3 gens[8];
                for (int g = 0; g < 8; ++g) {
                    gens[g] = ((g & 1) ? coarse.hi.x : coarse.lo.x) * own.t1 +
                              ((g & 2) ? coarse.hi.y : coarse.lo.y) * own.t2 +
                              ((g & 4) ? coarse.hi.z : coarse.lo.z) * own.m;
                }
                for (int wa = 0; wa < sc.words; ++wa) {
                    for (unsigned int bits = keep[wa]; bits != 0; bits &= bits - 1) {
                        const int a = wa * 32 + __ffs(static_cast<int>(bits)) - 1;
                        const Face& g = sc.faces[a];
                        if (!total(sc, from, own, piece, gens, g)) {
                            continue;
                        }
                        const V3 at = g.vertex[0];
                        for (int wb = 0; wb < sc.words; ++wb) {
                            for (unsigned int rest = keep[wb]; rest != 0; rest &= rest - 1) {
                                const int b = wb * 32 + __ffs(static_cast<int>(rest)) - 1;
                                if (b == a) {
                                    continue;
                                }
                                const Face& o = sc.faces[b];
                                Real reach = 0;
                                for (int i = 0; i < o.vertices; ++i) {
                                    reach = most(reach, length(o.vertex[i] - at));
                                }
                                bool behind = true;
                                for (int i = 0; i < o.vertices; ++i) {
                                    behind = behind && dot(o.vertex[i] - at, g.normal) <= -pad * reach;
                                }
                                if (behind) {
                                    hidden[wb] |= 1U << (b & 31);
                                }
                            }
                        }
                    }
                }
            }
            int faces = 0, regions = 0, before = -1;
            for (int w = 0; w < sc.words; ++w) {
                keep[w] &= ~hidden[w];
                faces += __popc(keep[w]);
                for (unsigned int bits = keep[w]; bits != 0; bits &= bits - 1) {
                    const int r = sc.faces[w * 32 + __ffs(static_cast<int>(bits)) - 1].region;
                    regions += r != before ? 1 : 0;
                    before = r;
                }
            }
            face_counts[col] = faces;
            region_counts[col] = regions;
        }

        __global__ void list_kernel(TableScene sc, const unsigned int* masks) {
            const int col = blockIdx.x * THREADS + threadIdx.x;
            if (col >= sc.column_count) {
                return;
            }
            const unsigned int* keep = masks + static_cast<std::size_t>(col) * 2 * sc.words;
            int f = sc.meet_first[col], r = sc.region_first[col], before = -1;
            for (int w = 0; w < sc.words; ++w) {
                for (unsigned int bits = keep[w]; bits != 0; bits &= bits - 1) {
                    const int face = w * 32 + __ffs(static_cast<int>(bits)) - 1;
                    sc.meet_face[f++] = face;
                    if (sc.faces[face].region != before) {
                        before = sc.faces[face].region;
                        sc.region_meet[r] = f - 1;
                        sc.region_of[r++] = before;
                    }
                }
            }
        }

    }  // namespace

    void mark_faces(const TableScene& scene, unsigned int* masks, int* face_counts, int* region_counts,
                    cudaStream_t s) {
        mark_kernel<<<(scene.column_count + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, masks, face_counts,
                                                                                     region_counts);
    }
    void list_faces(const TableScene& scene, const unsigned int* masks, cudaStream_t s) {
        list_kernel<<<(scene.column_count + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, masks);
    }
    void running_sums(int* counts, int* first, int n, cudaStream_t s) {
        std::size_t bytes = 0;
        device_walk::check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, first, n, s), "the sums' room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceScan::ExclusiveSum(scratch.data, bytes, counts, first, n, s), "the sums");
    }

}  // namespace bolt::device_table
