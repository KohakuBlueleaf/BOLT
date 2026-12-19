// The fragments of one item, one contact class and one side of the lines (a group) joined where two share a whole
// edge and their union is convex, then divided into connected components: a warp a group of several, its threads a
// pair of fragments each.
#include "../device_memory.hpp"
#include "piece_geometry.cuh"

namespace bolt::device_pieces {

    namespace {

        __global__ void list_groups_kernel(PieceArrays a, const unsigned long long* keys, const int* order, int count,
                                           int* groups) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= count || keys[i] == ~0ULL) {
                return;
            }
            const unsigned long long group = keys[i] >> SEQ_BITS;
            if (i > 0 && keys[i - 1] >> SEQ_BITS == group) {
                return;
            }
            if (i + 1 < count && keys[i + 1] >> SEQ_BITS == group) {
                groups[atomicAdd(&a.count->groups, 1)] = i;
                return;
            }
            Fragment& f = a.fragments[order[i]];
            f.area = magnitude(signed_area(a.corners + f.at, f.n));
            f.root = order[i];
        }

        __device__ __forceinline__ bool within(V2 p, V2 lo, V2 hi, Real near) {
            return p.x >= lo.x - near && p.x <= hi.x + near && p.y >= lo.y - near && p.y <= hi.y + near;
        }
        // merge_convex's join of two polygons that share a whole edge: its corners in `out`, 0 where they have none or
        // their union is not convex or has another area.
        __device__ int joined(const PieceArrays& a, const Fragment& f, const Fragment& g, V2* out) {
            const V2 alo = f.lo, ahi = f.hi, blo = g.lo, bhi = g.hi;
            const int np = f.n, nq = g.n;
            const V2 *p = a.corners + f.at, *q = a.corners + g.at;
            if (!overlap(alo, ahi, blo, bhi) || np + nq - 2 > JOIN_ROOM) {
                return 0;
            }
            const Real near =
                a.canonical_vertex_merge * most(most(ahi.x - alo.x, ahi.y - alo.y), most(bhi.x - blo.x, bhi.y - blo.y));
            const Real tol = a.canonical_collinear *
                             most(most(ahi.x, bhi.x) - least(alo.x, blo.x), most(ahi.y, bhi.y) - least(alo.y, blo.y));
            const Real ap = magnitude(signed_area(p, np)), aq = magnitude(signed_area(q, nq));
            for (int e = 0; e < np * nq; ++e) {
                const int i = e / nq, j = e - i * nq;
                const V2 u = p[i], v = p[i + 1 == np ? 0 : i + 1];
                // An edge with an end outside the other's box is none of its edges.
                if (j == 0 && !(within(u, blo, bhi, near) && within(v, blo, bhi, near))) {
                    e += nq - 1;
                    continue;
                }
                const V2 d1 = q[j + 1 == nq ? 0 : j + 1] - u, d2 = q[j] - v;
                if (dot(d1, d1) > near * near || dot(d2, d2) > near * near) {
                    continue;
                }
                int n = 0;
                for (int k = 1; k <= np; ++k) {
                    out[n++] = p[(i + k) % np];
                }
                for (int k = 2; k < nq; ++k) {
                    out[n++] = q[(j + k) % nq];
                }
                // The corners on a line with their neighbours left out.
                for (int k = 0; k < n && n >= 3;) {
                    const V2 u = out[(k + n - 1) % n], d = out[(k + 1) % n] - u;
                    const Real len = sqrt(dot(d, d));
                    const Real side = len > 0 ? cross(d, out[k] - u) / len : tol + 1;
                    if (side > tol) {
                        n = 0;
                    } else if (side >= -tol) {
                        for (int l = k + 1; l < n; ++l) {
                            out[l - 1] = out[l];
                        }
                        --n;
                        k = 0;
                    } else {
                        ++k;
                    }
                }
                if (n >= 3 && magnitude(magnitude(signed_area(out, n)) - (ap + aq)) <= a.piece_sliver * least(ap, aq)) {
                    return n;
                }
            }
            return 0;
        }

        // components' rule: an edge of each on one line, overlapping along it by a positive length.
        __device__ bool touching(const PieceArrays& a, const Fragment& f, const Fragment& g, Real tol) {
            const V2 apart{tol, tol};
            if (!overlap(f.lo - apart, f.hi + apart, g.lo, g.hi)) {
                return false;
            }
            const V2 *p = a.corners + f.at, *q = a.corners + g.at;
            for (int i = 0; i < f.n; ++i) {
                const V2 p1 = p[i], p2 = p[i + 1 == f.n ? 0 : i + 1], d = p2 - p1;
                const Real len = sqrt(dot(d, d));
                if (len <= tol || !overlap(V2{least(p1.x, p2.x), least(p1.y, p2.y)} - apart,
                                           V2{most(p1.x, p2.x), most(p1.y, p2.y)} + apart, g.lo, g.hi)) {
                    continue;
                }
                const V2 u = (1 / len) * d;
                for (int j = 0; j < g.n; ++j) {
                    const V2 q1 = q[j] - p1, q2 = q[j + 1 == g.n ? 0 : j + 1] - p1;
                    if (magnitude(cross(u, q1)) > tol || magnitude(cross(u, q2)) > tol) {
                        continue;
                    }
                    const Real a0 = dot(u, q1), a1 = dot(u, q2);
                    if (least(len, most(a0, a1)) - most(0, least(a0, a1)) > tol) {
                        return true;
                    }
                }
            }
            return false;
        }

        // Pair t of n things: (a, b), a < b.
        __device__ void pair_of(int t, int* a, int* b) {
            int hi = static_cast<int>((Real(1) + sqrt(Real(1) + Real(8) * static_cast<Real>(t))) / Real(2));
            while (hi * (hi - 1) / 2 > t) {
                --hi;
            }
            while ((hi + 1) * hi / 2 <= t) {
                ++hi;
            }
            *b = hi;
            *a = t - hi * (hi - 1) / 2;
        }

        __global__ void join_groups_kernel(PieceArrays a, const unsigned long long* keys, int* order, int count,
                                           const int* groups, int group_count, bool components) {
            const int g = blockIdx.x * (THREADS / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
            if (g >= group_count) {
                return;
            }
            const int first = groups[g];
            const unsigned long long group = keys[first] >> SEQ_BITS;
            int lo = first + 1, hi = count;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (keys[mid] >> SEQ_BITS > group) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            int n = lo - first;
            int* ids = order + first;
            V2 out[ROOM];
            // 32 pairs at a time, from the last join on, until every pair was looked at since it.
            int at = 0, looked = 0;
            while (n > 1 && looked < n * (n - 1) / 2) {
                const int pairs = n * (n - 1) / 2;
                int p = 0, q = 0, made = 0;
                if (lane < pairs) {
                    pair_of((at + lane) % pairs, &p, &q);
                    made = joined(a, a.fragments[ids[p]], a.fragments[ids[q]], out);
                }
                const unsigned found = __ballot_sync(0xFFFFFFFFu, made > 0);
                if (found == 0) {
                    looked += 32;
                    at = (at + 32) % pairs;
                    continue;
                }
                // Of the pairs found, in the threads' order, each that shares no fragment with one before it.
                for (unsigned left = found; left != 0; left &= left - 1) {
                    const int one = __ffs(left) - 1;
                    const int x = __shfl_sync(0xFFFFFFFFu, p, one), y = __shfl_sync(0xFFFFFFFFu, q, one);
                    const bool taken = __shfl_sync(0xFFFFFFFFu, made, one) > 0;
                    if (taken && lane != one && made > 0 && (p == x || p == y || q == x || q == y)) {
                        made = 0;
                    }
                }
                int full = 0;
                if (made > 0) {
                    const int to = atomicAdd(&a.count->corners, made);
                    full = to + made > a.corner_room ? 1 : 0;
                    if (full) {
                        refuse(a, FULL_CORNERS);
                    } else {
                        for (int k = 0; k < made; ++k) {
                            a.corners[to + k] = out[k];
                        }
                        Fragment& f = a.fragments[ids[p]];
                        f.at = to;
                        f.n = made;
                        bounds(out, made, f.lo, f.hi);
                        a.fragments[ids[q]].n = 0;
                    }
                }
                if (__ballot_sync(0xFFFFFFFFu, full) != 0) {
                    return;
                }
                __syncwarp();
                // Those joined into another put last.
                if (lane == 0) {
                    int kept = 0;
                    for (int k = 0; k < n; ++k) {
                        const int id = ids[k];
                        if (a.fragments[id].n > 0) {
                            ids[k] = ids[kept];
                            ids[kept++] = id;
                        }
                    }
                    n = kept;
                }
                n = __shfl_sync(0xFFFFFFFFu, n, 0);
                looked = 0;
                at = n > 1 ? at % (n * (n - 1) / 2) : 0;
            }
            if (!components) {
                return;
            }
            // The components: every fragment its own root, then the roots of each pair that touches made one.
            V2 glo{0, 0}, ghi{0, 0};
            for (int k = 0; k < n; ++k) {
                const Fragment f = a.fragments[ids[k]];
                const V2 flo = f.lo, fhi = f.hi;
                glo = k == 0 ? flo : V2{least(glo.x, flo.x), least(glo.y, flo.y)};
                ghi = k == 0 ? fhi : V2{most(ghi.x, fhi.x), most(ghi.y, fhi.y)};
            }
            const Real tol = a.component_edge * most(ghi.x - glo.x, ghi.y - glo.y);
            for (int k = lane; k < n; k += 32) {
                a.fragments[ids[k]].root = k;
            }
            __syncwarp();
            const auto root = [&](int k) {
                while (a.fragments[ids[k]].root != k) {
                    k = a.fragments[ids[k]].root;
                }
                return k;
            };
            const int pairs = n * (n - 1) / 2;
            for (int t = 0; t < pairs; t += 32) {
                int p = 0, q = 0;
                bool touch = false;
                if (t + lane < pairs) {
                    pair_of(t + lane, &p, &q);
                    touch = root(p) != root(q) && touching(a, a.fragments[ids[p]], a.fragments[ids[q]], tol);
                }
                for (unsigned left = __ballot_sync(0xFFFFFFFFu, touch); left != 0; left &= left - 1) {
                    if (lane == __ffs(left) - 1) {
                        const int x = root(p), y = root(q);
                        a.fragments[ids[x < y ? y : x]].root = x < y ? x : y;
                    }
                    __syncwarp();
                }
            }
            // The roots as fragments' numbers (the last first: a root is never above its own), and the components'
            // areas, each root's its own first.
            if (lane == 0) {
                for (int k = 0; k < n; ++k) {
                    Fragment& f = a.fragments[ids[k]];
                    const int r = root(k);
                    const Real area = magnitude(signed_area(a.corners + f.at, f.n));
                    f.area = r == k ? area : f.area;
                    a.fragments[ids[r]].area += r == k ? Real(0) : area;
                }
                for (int k = n - 1; k >= 0; --k) {
                    a.fragments[ids[k]].root = ids[root(k)];
                }
            }
        }

    }  // namespace

    void list_groups(const PieceArrays& a, const unsigned long long* keys, const int* order, int count, int* groups,
                     cudaStream_t s) {
        list_groups_kernel<<<blocks(count), THREADS, 0, s>>>(a, keys, order, count, groups);
    }
    void join_groups(const PieceArrays& a, const unsigned long long* keys, int* order, int count, const int* groups,
                     int group_count, bool components, cudaStream_t s) {
        join_groups_kernel<<<blocks(32LL * group_count), THREADS, 0, s>>>(a, keys, order, count, groups, group_count,
                                                                          components);
    }

}  // namespace bolt::device_pieces
