// The entry pieces' geometry on the device: ray_share.cpp's piece_medians, quarter_area, SubCells (the medians and
// the quarters' shares), quantile and SubCells::grid (the cuts at the quantiles i / side and the cells' measures), on
// geometry/polygon.cpp's clip, tidy and area, for the start grids before the post and the pooled grids at the grids'
// sync. One thread a piece, a cut or a key, each in the host's operations in the host's order (the literals keep their
// type), on the pieces' polygons the walk holds (walk_arrays.hpp, Cell: entry_pieces, polygon_start, vertices).
#include <cuda_runtime.h>

#include <cub/device/device_scan.cuh>

#include <cmath>

#include "post_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        constexpr int THREADS = 256;

        __device__ __forceinline__ Real real_min(Real a, Real b) {
            return b < a ? b : a;
        }
        __device__ __forceinline__ Real real_max(Real a, Real b) {
            return a < b ? b : a;
        }

        // A polygon of at most MAX_POLYGON_VERTICES vertices.
        struct Poly {
            V2 v[MAX_POLYGON_VERTICES];
            int n;
        };

        // The half-plane n . (p - q) >= 0 (geometry/polygon.hpp's HalfPlane).
        struct Half {
            V2 n, q;
            __device__ Real value(V2 p) const { return n.x * (p.x - q.x) + n.y * (p.y - q.y); }
        };

        // The half-plane sign * (p[axis] - at) >= 0, sign 1 or -1 (built by assignment: cicc 13.0 crashes on a
        // conditional of braced vectors inside a braced half-plane).
        __device__ Half axis_half(int axis, Real sign, Real at) {
            Half h;
            h.n.x = axis == 0 ? sign : Real(0.0);
            h.n.y = axis == 0 ? Real(0.0) : sign;
            h.q.x = axis == 0 ? at : Real(0.0);
            h.q.y = axis == 0 ? Real(0.0) : at;
            return h;
        }

        __device__ void bounds(const Poly& p, V2& lo, V2& hi) {
            lo.x = hi.x = p.n == 0 ? Real(0.0) : p.v[0].x;
            lo.y = hi.y = p.n == 0 ? Real(0.0) : p.v[0].y;
            for (int i = 0; i < p.n; ++i) {
                const V2 v = p.v[i];
                lo = {real_min(lo.x, v.x), real_min(lo.y, v.y)};
                hi = {real_max(hi.x, v.x), real_max(hi.y, v.y)};
            }
        }

        __device__ Real area(const Poly& p) {
            if (p.n < 3) {
                return 0.0;
            }
            Real s = 0.0;
            const V2 o = p.v[0];
            for (int i = 1; i + 1 < p.n; ++i) {
                const V2 a{p.v[i].x - o.x, p.v[i].y - o.y}, b{p.v[i + 1].x - o.x, p.v[i + 1].y - o.y};
                s += a.x * b.y - a.y * b.x;
            }
            return fabsf(0.5 * s);
        }

        __device__ __forceinline__ bool close(V2 a, V2 b, Real tol) {
            return fabsf(a.x - b.x) <= tol && fabsf(a.y - b.y) <= tol;
        }

        // tidy: runs of vertices closer than `merge` of the polygon's extent merged into their first; empty if under
        // 3 remain (in place).
        __device__ void tidy(Poly& p, Real merge) {
            if (p.n < 3) {
                p.n = 0;
                return;
            }
            V2 lo, hi;
            bounds(p, lo, hi);
            const Real tol = merge * real_max(hi.x - lo.x, hi.y - lo.y);
            int out = 0;
            for (int i = 0; i < p.n; ++i) {
                const V2 v = p.v[i];
                if (out == 0 || !close(p.v[out - 1], v, tol)) {
                    p.v[out++] = v;
                }
            }
            while (out > 1 && close(p.v[out - 1], p.v[0], tol)) {
                --out;
            }
            p.n = out < 3 ? 0 : out;
        }

        // clip: the polygon clipped to the half-plane (Sutherland-Hodgman), tidied, into `out`; a vertex past the
        // room raises `overflow`.
        __device__ void clip(const Poly& p, const Half& h, Real merge, Poly& out, int* overflow) {
            out.n = 0;
            const int n = p.n;
            for (int i = 0; i < n; ++i) {
                const V2 a = p.v[i], b = p.v[(i + 1) % n];
                const Real fa = h.value(a), fb = h.value(b);
                if (fa >= 0.0) {
                    if (out.n == MAX_POLYGON_VERTICES) {
                        *overflow = 1;
                        out.n = 0;
                        return;
                    }
                    out.v[out.n++] = a;
                }
                if ((fa >= 0.0) != (fb >= 0.0)) {
                    if (out.n == MAX_POLYGON_VERTICES) {
                        *overflow = 1;
                        out.n = 0;
                        return;
                    }
                    const Real t = fa / (fa - fb);
                    const V2 d{b.x - a.x, b.y - a.y};
                    const V2 s{t * d.x, t * d.y};
                    out.v[out.n++] = {a.x + s.x, a.y + s.y};
                }
            }
            tidy(out, merge);
        }

        // A piece's polygons: in its cell's arrays from `first`, `count` of them.
        struct Shape {
            const Cell* cell;
            int first, count;
            __device__ void get(int k, Poly& p) const {
                const int v0 = cell->polygon_start[first + k], v1 = cell->polygon_start[first + k + 1];
                p.n = v1 - v0;
                for (int i = 0; i < p.n; ++i) {
                    p.v[i] = cell->vertices[v0 + i];
                }
            }
        };

        __device__ Shape shape_of(const Post& p, int piece) {
            const PostPiece& d = p.pieces[piece];
            const Cell* cell = p.cells + d.cell;
            const EntryPiece& e = cell->entry_pieces[piece - p.post_cells[d.cell].piece_first];
            return {cell, e.polygon_first, e.polygon_count};
        }

        // area_below: the area of the polygons where the coordinate `axis` is at most x.
        __device__ Real area_below(const Shape& s, int axis, Real x, Real merge, int* overflow) {
            const Half h = axis_half(axis, Real(-1.0), x);
            Real a = 0.0;
            Poly p, c;
            for (int k = 0; k < s.count; ++k) {
                s.get(k, p);
                clip(p, h, merge, c, overflow);
                a += area(c);
            }
            return a;
        }

        // quantile: bisection until the interval no longer shrinks.
        __device__ Real quantile(const Shape& s, int axis, Real fraction, Real merge, int* overflow) {
            V2 lo{0.0, 0.0}, hi{0.0, 0.0};
            bool first = true;
            Real total = 0.0;
            Poly p;
            for (int k = 0; k < s.count; ++k) {
                s.get(k, p);
                V2 a, b;
                bounds(p, a, b);
                lo.x = first ? a.x : real_min(lo.x, a.x);
                lo.y = first ? a.y : real_min(lo.y, a.y);
                hi.x = first ? b.x : real_max(hi.x, b.x);
                hi.y = first ? b.y : real_max(hi.y, b.y);
                first = false;
            }
            for (int k = 0; k < s.count; ++k) {
                s.get(k, p);
                total += area(p);
            }
            Real l = axis == 0 ? lo.x : lo.y, h = axis == 0 ? hi.x : hi.y;
            const Real half = fraction * total;
            Real mid = 0.5 * (l + h);
            while (mid > l && mid < h) {
                if (area_below(s, axis, mid, merge, overflow) < half) {
                    l = mid;
                } else {
                    h = mid;
                }
                mid = 0.5 * (l + h);
            }
            return mid;
        }

        // quarter_area: the area of the polygon in the position quarter `quarter` of the medians m.
        __device__ Real quarter_area(const Poly& polygon, V2 median, int quarter, Real merge, int* overflow) {
            const bool upper_s = (quarter & 1) != 0, upper_t = (quarter & 2) != 0;
            V2 lo, hi;
            bounds(polygon, lo, hi);
            if ((upper_s ? hi.x <= median.x : lo.x >= median.x) || (upper_t ? hi.y <= median.y : lo.y >= median.y)) {
                return 0.0;
            }
            if ((upper_s ? lo.x >= median.x : hi.x <= median.x) && (upper_t ? lo.y >= median.y : hi.y <= median.y)) {
                return area(polygon);
            }
            Poly p = polygon, c;
            if (!(upper_s ? lo.x >= median.x : hi.x <= median.x)) {
                clip(p, axis_half(0, upper_s ? Real(1.0) : Real(-1.0), median.x), merge, c, overflow);
                p = c;
            }
            if (p.n == 0) {
                return 0.0;
            }
            if (!(upper_t ? lo.y >= median.y : hi.y <= median.y)) {
                clip(p, axis_half(1, upper_t ? Real(1.0) : Real(-1.0), median.y), merge, c, overflow);
                p = c;
            }
            return p.n == 0 ? 0.0 : area(p);
        }

        // SubCells: a piece's medians and its four quarters' shares.
        __global__ void piece_shapes(Post p, PostPiece* pieces) {
            const int q = blockIdx.x * blockDim.x + threadIdx.x;
            if (q >= p.piece_count) {
                return;
            }
            const Shape s = shape_of(p, q);
            const V2 m{quantile(s, 0, 0.5, p.vertex_merge, p.overflow),
                       quantile(s, 1, 0.5, p.vertex_merge, p.overflow)};
            Real share[4] = {0.0, 0.0, 0.0, 0.0};
            Real total = 0.0;
            Poly poly;
            for (int k = 0; k < 4; ++k) {
                for (int j = 0; j < s.count; ++j) {
                    s.get(j, poly);
                    share[k] += quarter_area(poly, m, k, p.vertex_merge, p.overflow);
                }
                total += share[k];
            }
            PostPiece& d = pieces[q];
            d.median = m;
            for (int k = 0; k < 4; ++k) {
                d.quarter[k] = total > 0.0 ? share[k] / total : 0.25;
            }
        }

        // The cut `i` (1 to side - 1) of `axis` of a piece's grid of `side` cells a side.
        __device__ Real grid_cut(const Post& p, int piece, int side, int index) {
            const int axis = index / (side - 1), i = index % (side - 1) + 1;
            return quantile(shape_of(p, piece), axis, static_cast<Real>(i) / static_cast<Real>(side), p.vertex_merge,
                            p.overflow);
        }

        // The piece whose start grid's cuts hold the run-wide cut k.
        __device__ int last_piece_at_most(const Post& p, int k) {
            int lo = 0, hi = p.piece_count;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (p.pieces[mid].start_cut <= k ? lo : hi) = mid;
            }
            return lo;
        }

        // A cut of a start grid.
        __global__ void start_cuts(Post p, Real* cuts) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= p.start_cut_count) {
                return;
            }
            const int q = last_piece_at_most(p, k);
            const PostPiece& d = p.pieces[q];
            cuts[k] = grid_cut(p, q, d.start_side, k - d.start_cut);
        }

        // The run-wide piece of a pooled key.
        __device__ int piece_of_key(const Post& p, long long key) {
            int lo = 0, hi = p.cell_count;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (static_cast<long long>(p.post_cells[mid].pooled_first) <= key ? lo : hi) = mid;
            }
            const PostCell& pc = p.post_cells[lo];
            return pc.piece_first + static_cast<int>((key - pc.pooled_first) / pc.slots);
        }

        // A pooled grid's numbers of cuts and cells (none without a side).
        __global__ void pooled_sizes(Post p, long long* cuts, long long* cells) {
            const int key = blockIdx.x * blockDim.x + threadIdx.x;
            if (key > p.pooled_count) {
                return;
            }
            const int side = key < p.pooled_count ? p.side[key] : 0;
            cuts[key] = side > 0 ? 2 * (side - 1) : 0;
            cells[key] = side > 0 ? static_cast<long long>(side) * side : 0;
        }

        // A cut of a pooled grid.
        __global__ void pooled_cuts(Post p) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k >= p.pooled_cut_count) {
                return;
            }
            int lo = 0, hi = p.pooled_count;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (p.cut_first[mid] <= k ? lo : hi) = mid;
            }
            p.cuts[k] = grid_cut(p, piece_of_key(p, lo), p.side[lo], static_cast<int>(k - p.cut_first[lo]));
        }

        // The polygon between the lines `axis` = lo (if has_lo) and `axis` = hi (if has_hi) (SubCells::grid).
        __device__ void between(const Poly& in, int axis, bool has_lo, Real lo, bool has_hi, Real hi, Real merge,
                                Poly& out, int* overflow) {
            Poly t;
            out = in;
            if (has_lo && out.n != 0) {
                clip(out, axis_half(axis, Real(1.0), lo), merge, t, overflow);
                out = t;
            }
            if (has_hi && out.n != 0) {
                clip(out, axis_half(axis, Real(-1.0), hi), merge, t, overflow);
                out = t;
            }
        }

        // SubCells::grid's measure: each polygon cut into the strips of s and then into the cells of t, the cells'
        // shares of the piece.
        __global__ void pooled_measures(Post p) {
            const int key = blockIdx.x * blockDim.x + threadIdx.x;
            if (key >= p.pooled_count) {
                return;
            }
            const int side = p.side[key];
            if (side < 1) {
                return;
            }
            const Shape s = shape_of(p, piece_of_key(p, key));
            const Real* cut = p.cuts + p.cut_first[key];
            Real* measure = p.measure + p.bin_first[key];
            for (int c = 0; c < side * side; ++c) {
                measure[c] = 0.0;
            }
            Real total = 0.0;
            const Real merge = p.vertex_merge;
            Poly poly, strip, cell;
            for (int k = 0; k < s.count; ++k) {
                s.get(k, poly);
                for (int si = 0; si < side; ++si) {
                    between(poly, 0, si > 0, si > 0 ? cut[si - 1] : 0.0, si + 1 < side, si + 1 < side ? cut[si] : 0.0,
                            merge, strip, p.overflow);
                    if (strip.n == 0) {
                        continue;
                    }
                    for (int ti = 0; ti < side; ++ti) {
                        between(strip, 1, ti > 0, ti > 0 ? cut[side - 1 + ti - 1] : 0.0, ti + 1 < side,
                                ti + 1 < side ? cut[side - 1 + ti] : 0.0, merge, cell, p.overflow);
                        const Real a = cell.n == 0 ? 0.0 : area(cell);
                        measure[si + side * ti] += a;
                        total += a;
                    }
                }
            }
            for (int c = 0; c < side * side; ++c) {
                measure[c] = total > 0.0 ? measure[c] / total : 1.0 / static_cast<Real>(side * side);
            }
        }

        unsigned int blocks_of(long long n) {
            return static_cast<unsigned int>((n + THREADS - 1) / THREADS);
        }

    }  // namespace

    void post_pieces(const Post& post, PostPiece* pieces, Real* cuts, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (post.piece_count > 0) {
            piece_shapes<<<blocks_of(post.piece_count), THREADS, 0, s>>>(post, pieces);
        }
        if (post.start_cut_count > 0) {
            start_cuts<<<blocks_of(post.start_cut_count), THREADS, 0, s>>>(post, cuts);
        }
    }

    std::size_t pooled_scan_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<long long*>(nullptr),
                                      static_cast<long long*>(nullptr), count + 1);
        return (bytes + 255) / 256 * 256 + (2 * (static_cast<std::size_t>(count) + 1) + 1) * sizeof(long long);
    }

    void post_grid_places(const Post& post, void* scratch, std::size_t scratch_bytes, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const std::size_t n = static_cast<std::size_t>(post.pooled_count) + 1;
        // The counts past the scans' room, on a long long's boundary.
        const std::size_t room = (scratch_bytes - 2 * n * sizeof(long long)) / sizeof(long long) * sizeof(long long);
        long long* cuts = reinterpret_cast<long long*>(static_cast<char*>(scratch) + room);
        long long* cells = cuts + n;
        pooled_sizes<<<blocks_of(static_cast<long long>(n)), THREADS, 0, s>>>(post, cuts, cells);
        std::size_t temp = room;
        cub::DeviceScan::ExclusiveSum(scratch, temp, cuts, post.cut_first, static_cast<int>(n), s);
        temp = room;
        cub::DeviceScan::ExclusiveSum(scratch, temp, cells, post.bin_first, static_cast<int>(n), s);
    }

    void post_grids(const Post& post, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (post.pooled_cut_count > 0) {
            pooled_cuts<<<blocks_of(post.pooled_cut_count), THREADS, 0, s>>>(post);
        }
        if (post.pooled_count > 0) {
            pooled_measures<<<blocks_of(post.pooled_count), THREADS, 0, s>>>(post);
        }
    }

}  // namespace bolt::device_walk
