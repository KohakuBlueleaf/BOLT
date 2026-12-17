// The comparison of the two nearest-hit searches (nearest_compare.hpp). The CUDA answer is walk_kernel.cu's nearest,
// ray_triangle, box_entry and ray_exit written here again in the same operations (they are private to the walks'
// kernel); the queries are made on the device from the run's start lines.
#include "bolt/frontend/triangles/optix/nearest_compare.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "device_memory.hpp"
#include "nearest_batch.hpp"
#include "optix_nearest.hpp"
#include "walked_run.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using dw::check;
        using dw::DeviceBlock;
        using dw::V3;

        constexpr Real REAL_INFINITY = std::numeric_limits<Real>::infinity();
        // The kinds of query: a start line's first segment, the line going on through its first hit, mirrored there,
        // and again past it.
        constexpr int START = 0, THROUGH = 1, MIRRORED = 2, PAST = 3, KINDS = 4;
        const char* const KIND_NAME[KINDS] = {"start", "through", "mirrored", "past"};

        // --- walk_kernel.cu's, the same operations ---
        __device__ __forceinline__ V3 add(V3 a, V3 b) {
            return {a.x + b.x, a.y + b.y, a.z + b.z};
        }
        __device__ __forceinline__ V3 sub(V3 a, V3 b) {
            return {a.x - b.x, a.y - b.y, a.z - b.z};
        }
        __device__ __forceinline__ V3 mul(Real s, V3 a) {
            return {s * a.x, s * a.y, s * a.z};
        }
        __device__ __forceinline__ Real dot(V3 a, V3 b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }
        __device__ __forceinline__ V3 cross(V3 a, V3 b) {
            return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        }
        __device__ __forceinline__ Real component(V3 a, int i) {
            return i == 0 ? a.x : i == 1 ? a.y : a.z;
        }
        __device__ __forceinline__ Real real_max(Real a, Real b) {
            return a < b ? b : a;
        }
        __device__ __forceinline__ Real real_min(Real a, Real b) {
            return b < a ? b : a;
        }

        __device__ bool ray_exit_distance(const dw::Cell& S, V3 o, V3 d, Real& distance) {
            bool found = false;
            Real best = REAL_INFINITY;
            for (int f = 0; f < S.face_count; ++f) {
                const dw::Face& face = S.faces[f];
                const V3 m = face.normal;
                const Real dn = dot(d, m);
                if (!(dn > 0.0)) {
                    continue;
                }
                const Real t = dot(sub(face.origin, o), m) / dn;
                if (t < best) {
                    best = t;
                    distance = t;
                    found = true;
                }
            }
            return found;
        }

        __device__ bool ray_triangle(V3 o, V3 d, const dw::Piece& p, Real& t) {
            const V3 e1 = sub(p.p1, p.p0), e2 = sub(p.p2, p.p0);
            const V3 h = cross(d, e2);
            const Real det = dot(e1, h);
            if (det == 0.0) {
                return false;
            }
            const Real inv = 1.0 / det;
            const V3 s = sub(o, p.p0);
            const Real u = dot(s, h) * inv;
            if (u < 0.0 || u > 1.0) {
                return false;
            }
            const V3 q = cross(s, e1);
            const Real v = dot(d, q) * inv;
            if (v < 0.0 || u + v > 1.0) {
                return false;
            }
            t = dot(e2, q) * inv;
            return t > 0.0;
        }

        __device__ Real box_entry(V3 o, V3 inv, V3 lo, V3 hi) {
            Real t0 = -REAL_INFINITY;
            Real t1 = REAL_INFINITY;
            for (int a = 0; a < 3; ++a) {
                Real ta = (component(lo, a) - component(o, a)) * component(inv, a),
                     tb = (component(hi, a) - component(o, a)) * component(inv, a);
                if (isnan(ta) || isnan(tb)) {
                    continue;
                }
                if (ta > tb) {
                    const Real swap = ta;
                    ta = tb;
                    tb = swap;
                }
                t0 = real_max(t0, ta);
                t1 = real_min(t1, tb);
            }
            return (t0 <= t1 && t1 >= 0.0) ? t0 : REAL_INFINITY;
        }

        __device__ int nearest(const dw::Cell& S, V3 o, V3 d, int skip_a, int skip_b, Real* t, Real t_lo) {
            if (S.node_count == 0) {
                return -1;
            }
            const V3 inv{Real(1.0 / d.x), Real(1.0 / d.y), Real(1.0 / d.z)};
            const Real bound = *t;
            int hit = -1;
            int stack[dw::TREE_STACK];
            int top = 0;
            stack[top++] = 0;
            while (top > 0) {
                const dw::Node n = S.nodes[stack[--top]];
                if (box_entry(o, inv, n.lo, n.hi) > real_min(*t, bound)) {
                    continue;
                }
                if (n.count == 0) {
                    stack[top++] = n.first;
                    stack[top++] = n.second;
                    continue;
                }
                for (int k = n.first; k < n.first + n.count; ++k) {
                    const int i = S.members[k];
                    const dw::Piece& pc = S.pieces[i];
                    if (pc.plane == skip_a || pc.plane == skip_b) {
                        continue;
                    }
                    Real ti = bound;
                    if (!ray_triangle(o, d, pc, ti)) {
                        continue;
                    }
                    if (ti > t_lo && (ti < *t || (ti == *t && i < hit))) {
                        *t = ti;
                        hit = i;
                    }
                }
            }
            return hit;
        }
        // --- end of walk_kernel.cu's ---

        __global__ void reference_nearest(const dw::Cell* cells, const dw::NearestQuery* queries, dw::NearestHit* hits,
                                          const int* count) {
            const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (k >= *count) {
                return;
            }
            const dw::NearestQuery q = queries[k];
            Real t = q.t_hi;
            const int piece = nearest(cells[q.cell], q.origin, q.direction, q.skip_a, q.skip_b, &t, q.t_lo);
            hits[k] = {t, piece};
        }

        // The first segment of every start line (march: t_lo 0, t_hi the exit's distance, at least 0).
        __global__ void start_queries(const dw::Cell* cells, const dw::StartLine* lines, const int* cell_of_line,
                                      int n_lines, dw::NearestQuery* queries, int* kinds, int* sources) {
            const int l = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (l >= n_lines) {
                return;
            }
            const dw::StartLine L = lines[l];
            const int c = cell_of_line[l];
            Real exit = 0.0;
            if (!ray_exit_distance(cells[c], L.origin, L.direction, exit)) {
                exit = 0.0;
            }
            queries[l] = {L.origin, L.direction, Real(0.0), real_max(Real(0.0), exit), c, -1, -1};
            kinds[l] = START;
            sources[l] = l;
        }

        // From a start query's hit: the line on through the piece and mirrored by it (both skipping its plane, from
        // the point met), and the same line past the hit; appended at *count.
        __global__ void surface_queries(const dw::Cell* cells, const dw::NearestHit* hits, int n_start,
                                        dw::NearestQuery* queries, int* kinds, int* sources, int* count) {
            const int l = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (l >= n_start || hits[l].piece < 0) {
                return;
            }
            const dw::NearestQuery q = queries[l];
            const dw::Cell& S = cells[q.cell];
            const dw::Piece& pc = S.pieces[hits[l].piece];
            const V3 x = add(q.origin, mul(hits[l].t, q.direction));
            const V3 m = pc.m;
            const V3 r = sub(q.direction, mul(Real(2.0) * dot(q.direction, m) / dot(m, m), m));
            const int at = atomicAdd(count, 3);
            Real exit = 0.0;
            if (!ray_exit_distance(S, x, q.direction, exit)) {
                exit = 0.0;
            }
            queries[at] = {x, q.direction, Real(0.0), real_max(Real(0.0), exit), q.cell, pc.plane, -1};
            kinds[at] = THROUGH;
            if (!ray_exit_distance(S, x, r, exit)) {
                exit = 0.0;
            }
            queries[at + 1] = {x, r, Real(0.0), real_max(Real(0.0), exit), q.cell, pc.plane, -1};
            kinds[at + 1] = MIRRORED;
            queries[at + 2] = {q.origin, q.direction, hits[l].t, q.t_hi, q.cell, -1, -1};
            kinds[at + 2] = PAST;
            sources[at] = sources[at + 1] = sources[at + 2] = l;
        }

        // The queries as the OptiX search's walk would make them: a query past a hit starts past OptiX's own t of it.
        __global__ void own_past(const dw::NearestQuery* queries, const int* kinds, const int* sources,
                                 const dw::NearestHit* hits, int n, dw::NearestQuery* out) {
            const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (k >= n) {
                return;
            }
            dw::NearestQuery q = queries[k];
            if (kinds[k] == PAST && hits[sources[k]].piece >= 0) {
                q.t_lo = hits[sources[k]].t;
            }
            out[k] = q;
        }

        // The line's barycentric distance from the piece's edges: min(u, v, 1 - u - v) of ray_triangle's u and v
        // (negative outside), NaN for a parallel line or no piece.
        __device__ Real edge_margin(const dw::Cell& S, const dw::NearestQuery& q, int piece) {
            if (piece < 0) {
                return NAN;
            }
            const dw::Piece& p = S.pieces[piece];
            const V3 e1 = sub(p.p1, p.p0), e2 = sub(p.p2, p.p0);
            const V3 h = cross(q.direction, e2);
            const Real det = dot(e1, h);
            if (det == 0.0) {
                return NAN;
            }
            const V3 s = sub(q.origin, p.p0);
            const Real u = dot(s, h) / det;
            const Real v = dot(q.direction, cross(s, e1)) / det;
            return real_min(real_min(u, v), Real(1.0) - u - v);
        }
        __global__ void margins(const dw::Cell* cells, const dw::NearestQuery* queries, const dw::NearestHit* a,
                                const dw::NearestHit* b, int n, Real* out) {
            const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (k >= n) {
                return;
            }
            if (a[k].piece == b[k].piece) {
                out[3 * k] = out[3 * k + 1] = out[3 * k + 2] = 0.0;
                return;
            }
            const dw::Cell& S = cells[queries[k].cell];
            out[3 * k] = edge_margin(S, queries[k], a[k].piece);
            out[3 * k + 1] = edge_margin(S, queries[k], b[k].piece);
            // Whether the CUDA search met a piece lying in a face (which OptiX's structures leave out).
            out[3 * k + 2] = a[k].piece >= 0 && S.pieces[a[k].piece].face >= 0 ? 1.0 : 0.0;
        }

        template <class T> T* at(DeviceBlock& b) {
            return reinterpret_cast<T*>(b.data);
        }

        // The tally of one kind of query.
        struct Tally {
            long count = 0, identical = 0, same_piece = 0, both_miss = 0, other_piece = 0, ties = 0, cuda_only = 0,
                 optix_only = 0, in_face = 0, near_ties = 0;
            Real most_relative = 0.0;
            // By the barycentric distance from the edges of the piece one search met and the other passed: below
            // 1e-6, 1e-4, 1e-2, the rest; a negative distance (outside the triangle by the other's test) in its own.
            long edge_bins[5] = {};
        };

        int margin_bin(Real m) {
            if (std::isnan(m)) {
                return 4;
            }
            const Real a = std::fabs(m);
            return a < Real(1e-6) ? 0 : a < Real(1e-4) ? 1 : a < Real(1e-2) ? 2 : 3;
        }

    }  // namespace

    void print_nearest_comparison(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts, int repeat) {
        dw::walk_cells(jobs, counts, nullptr, [&](dw::WalkedRun& w) {
            const cudaStream_t stream = w.stream;
            const int n_cells = static_cast<int>(jobs.size());
            const int n_lines = static_cast<int>(w.lines);
            std::vector<int> piece_counts(static_cast<std::size_t>(n_cells)), cell_of_line(w.lines);
            long negative_planes = 0;
            for (int c = 0; c < n_cells; ++c) {
                const RegionArrays& region = *jobs[static_cast<std::size_t>(c)].region;
                piece_counts[static_cast<std::size_t>(c)] = static_cast<int>(region.pieces.size());
                for (const Piece& pc : region.pieces) {
                    negative_planes += pc.plane < 0 ? 1 : 0;
                }
            }
            for (int e = 0; e < w.entries; ++e) {
                for (int l = w.line_start[static_cast<std::size_t>(e)];
                     l < w.line_start[static_cast<std::size_t>(e) + 1]; ++l) {
                    cell_of_line[static_cast<std::size_t>(l)] = w.cell_of_entry[static_cast<std::size_t>(e)];
                }
            }
            const dw::OptixNearest optix(w.run.cells, piece_counts, stream);
            std::printf("cells %d, start lines %d, pieces with no plane %ld; OptiX structures %.1f MB, built in %.1f "
                        "ms\n",
                        n_cells, n_lines, negative_planes, static_cast<Real>(optix.bytes()) / Real(1e6),
                        optix.build_ms());

            // The queries.
            const std::size_t capacity = 4 * static_cast<std::size_t>(n_lines) + 1;
            DeviceBlock queries, opt_queries, sources, kinds, ref_hits, opt_hits, graph_hits, count, lines_cell, margin;
            queries.allocate(capacity * sizeof(dw::NearestQuery));
            kinds.allocate(capacity * sizeof(int));
            sources.allocate(capacity * sizeof(int));
            opt_queries.allocate(capacity * sizeof(dw::NearestQuery));
            ref_hits.allocate(capacity * sizeof(dw::NearestHit));
            opt_hits.allocate(capacity * sizeof(dw::NearestHit));
            graph_hits.allocate(capacity * sizeof(dw::NearestHit));
            count.allocate(sizeof(int));
            lines_cell.allocate(cell_of_line.size() * sizeof(int));
            check(cudaMemcpyAsync(lines_cell.data, cell_of_line.data(), cell_of_line.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream),
                  "copy to the device");
            const int blocks = (n_lines + 127) / 128;
            start_queries<<<blocks, 128, 0, stream>>>(w.run.cells, w.run.lines, at<int>(lines_cell), n_lines,
                                                      at<dw::NearestQuery>(queries), at<int>(kinds), at<int>(sources));
            check(cudaMemcpyAsync(count.data, &n_lines, sizeof(int), cudaMemcpyHostToDevice, stream),
                  "copy to the device");
            reference_nearest<<<blocks, 128, 0, stream>>>(w.run.cells, at<dw::NearestQuery>(queries),
                                                          at<dw::NearestHit>(ref_hits), at<int>(count));
            surface_queries<<<blocks, 128, 0, stream>>>(w.run.cells, at<dw::NearestHit>(ref_hits), n_lines,
                                                        at<dw::NearestQuery>(queries), at<int>(kinds), at<int>(sources),
                                                        at<int>(count));
            check(cudaGetLastError(), "the queries");
            int n = 0;
            check(cudaMemcpyAsync(&n, count.data, sizeof(int), cudaMemcpyDeviceToHost, stream), "copy from the device");
            check(cudaStreamSynchronize(stream), "the queries");
            const int cap = static_cast<int>(capacity);
            const int all_blocks = (cap + 127) / 128;
            optix.launch(at<dw::NearestQuery>(queries), at<dw::NearestHit>(opt_hits), at<int>(count), cap, stream);
            own_past<<<all_blocks, 128, 0, stream>>>(at<dw::NearestQuery>(queries), at<int>(kinds), at<int>(sources),
                                                     at<dw::NearestHit>(opt_hits), n,
                                                     at<dw::NearestQuery>(opt_queries));
            check(cudaGetLastError(), "own_past");

            // Both answers, `repeat` times each, timed by the device's events.
            dw::Timer timer;
            for (int r = 0; r < repeat; ++r) {
                check(cudaEventRecord(timer.begin, stream), "cudaEventRecord");
                reference_nearest<<<all_blocks, 128, 0, stream>>>(w.run.cells, at<dw::NearestQuery>(queries),
                                                                  at<dw::NearestHit>(ref_hits), at<int>(count));
                check(cudaEventRecord(timer.end, stream), "cudaEventRecord");
                check(cudaStreamSynchronize(stream), "the CUDA search");
                const Real cuda_ms = timer.elapsed();
                check(cudaEventRecord(timer.begin, stream), "cudaEventRecord");
                optix.launch(at<dw::NearestQuery>(opt_queries), at<dw::NearestHit>(opt_hits), at<int>(count), cap,
                             stream);
                check(cudaEventRecord(timer.end, stream), "cudaEventRecord");
                check(cudaStreamSynchronize(stream), "the OptiX search");
                const Real optix_ms = timer.elapsed();
                std::printf("run %d: %d queries; CUDA %.3f ms (%.0f a ms), OptiX %.3f ms (%.0f a ms), %.2fx\n", r + 1,
                            n, cuda_ms, static_cast<Real>(n) / cuda_ms, optix_ms, static_cast<Real>(n) / optix_ms,
                            cuda_ms / optix_ms);
            }

            // The comparison.
            margin.allocate(3 * capacity * sizeof(Real));
            margins<<<all_blocks, 128, 0, stream>>>(w.run.cells, at<dw::NearestQuery>(queries),
                                                    at<dw::NearestHit>(ref_hits), at<dw::NearestHit>(opt_hits), n,
                                                    at<Real>(margin));
            check(cudaGetLastError(), "margins");
            std::vector<dw::NearestQuery> q(static_cast<std::size_t>(n));
            std::vector<dw::NearestHit> a(q.size()), b(q.size());
            std::vector<int> kind(q.size());
            std::vector<Real> mg(3 * q.size());
            check(cudaMemcpy(q.data(), queries.data, q.size() * sizeof(dw::NearestQuery), cudaMemcpyDeviceToHost),
                  "copy from the device");
            check(cudaMemcpy(a.data(), ref_hits.data, a.size() * sizeof(dw::NearestHit), cudaMemcpyDeviceToHost),
                  "copy from the device");
            check(cudaMemcpy(b.data(), opt_hits.data, b.size() * sizeof(dw::NearestHit), cudaMemcpyDeviceToHost),
                  "copy from the device");
            check(cudaMemcpy(kind.data(), kinds.data, kind.size() * sizeof(int), cudaMemcpyDeviceToHost),
                  "copy from the device");
            check(cudaMemcpy(mg.data(), margin.data, mg.size() * sizeof(Real), cudaMemcpyDeviceToHost),
                  "copy from the device");
            Tally tally[KINDS + 1];
            int listed = 0;
            for (int k = 0; k < n; ++k) {
                const std::size_t i = static_cast<std::size_t>(k);
                for (Tally* t : {&tally[kind[i]], &tally[KINDS]}) {
                    Tally& T = *t;
                    T.count += 1;
                    if (a[i].piece == b[i].piece) {
                        if (a[i].piece < 0) {
                            T.both_miss += 1;
                        } else if (a[i].t == b[i].t) {
                            T.identical += 1;
                        } else {
                            T.same_piece += 1;
                            T.most_relative = std::max(T.most_relative, std::fabs(a[i].t - b[i].t) / std::fabs(a[i].t));
                        }
                        continue;
                    }
                    // The margin of the piece the other search passed: the nearer one's, or the one hit.
                    Real passed = 0.0;
                    if (mg[3 * i + 2] != 0.0) {
                        T.in_face += 1;
                        continue;
                    }
                    if (a[i].piece < 0) {
                        T.optix_only += 1;
                        passed = mg[3 * i + 1];
                    } else if (b[i].piece < 0) {
                        T.cuda_only += 1;
                        passed = mg[3 * i];
                    } else if (a[i].t == b[i].t) {
                        T.ties += 1;
                        continue;
                    } else if (std::fabs(a[i].t - b[i].t) < Real(1e-5) * a[i].t) {
                        T.near_ties += 1;
                        continue;
                    } else {
                        T.other_piece += 1;
                        passed = a[i].t < b[i].t ? mg[3 * i] : mg[3 * i + 1];
                    }
                    T.edge_bins[std::isnan(passed) ? 4 : passed < 0.0 ? 4 : margin_bin(passed)] += 1;
                }
                const bool odd =
                    a[i].piece != b[i].piece && mg[3 * i + 2] == 0.0 &&
                    !(a[i].piece >= 0 && b[i].piece >= 0 && std::fabs(a[i].t - b[i].t) < Real(1e-5) * a[i].t);
                if (odd) {
                    const Real passed = a[i].piece < 0    ? mg[3 * i + 1]
                                        : b[i].piece < 0  ? mg[3 * i]
                                        : a[i].t < b[i].t ? mg[3 * i]
                                                          : mg[3 * i + 1];
                    if (!(std::fabs(passed) < Real(1e-4)) && listed < 8) {
                        listed += 1;
                        std::printf("  far from an edge: query %d (%s) cell %d skip %d t (%.9g, %.9g): CUDA piece %d "
                                    "t %.9g margin %.3g, OptiX piece %d t %.9g margin %.3g\n",
                                    k, KIND_NAME[kind[i]], q[i].cell, q[i].skip_a, q[i].t_lo, q[i].t_hi, a[i].piece,
                                    a[i].t, mg[3 * i], b[i].piece, b[i].t, mg[3 * i + 1]);
                    }
                }
            }
            std::printf("%-9s %10s %10s %9s %10s %9s %6s %8s %8s %8s %9s %8s  edge distance of the passed piece: <1e-6 "
                        "<1e-4 <1e-2 rest outside\n",
                        "kind", "queries", "identical", "same pc", "max rel", "both miss", "ties", "t~ ties",
                        "other pc", "CUDA only", "OptiX only", "CUDA in-face");
            for (int t = 0; t <= KINDS; ++t) {
                const Tally& T = tally[t];
                std::printf("%-9s %10ld %10ld %9ld %10.3g %9ld %6ld %8ld %8ld %8ld %9ld %8ld  %ld %ld %ld %ld %ld\n",
                            t < KINDS ? KIND_NAME[t] : "all", T.count, T.identical, T.same_piece, T.most_relative,
                            T.both_miss, T.ties, T.near_ties, T.other_piece, T.cuda_only, T.optix_only, T.in_face,
                            T.edge_bins[0], T.edge_bins[1], T.edge_bins[2], T.edge_bins[3], T.edge_bins[4]);
            }
            // The OptiX launch captured into a CUDA graph: the graph's nodes by type, and its replay's hits against
            // the direct launch's when the trace's kernel is a node of it.
            {
                cudaStream_t capture = nullptr;
                check(cudaStreamCreateWithFlags(&capture, cudaStreamNonBlocking), "cudaStreamCreate");
                check(cudaMemsetAsync(graph_hits.data, 0xff, capacity * sizeof(dw::NearestHit), stream), "cudaMemset");
                check(cudaStreamSynchronize(stream), "cudaMemset");
                cudaGraph_t graph = nullptr;
                check(cudaStreamBeginCapture(capture, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
                optix.launch(at<dw::NearestQuery>(opt_queries), at<dw::NearestHit>(graph_hits), at<int>(count), cap,
                             capture);
                check(cudaStreamEndCapture(capture, &graph), "cudaStreamEndCapture");
                std::size_t nodes = 0;
                cudaGraphGetNodes(graph, nullptr, &nodes);
                std::vector<cudaGraphNode_t> list(nodes);
                cudaGraphGetNodes(graph, list.data(), &nodes);
                int kernels = 0, copies = 0;
                for (cudaGraphNode_t node : list) {
                    cudaGraphNodeType type;
                    cudaGraphNodeGetType(node, &type);
                    kernels += type == cudaGraphNodeTypeKernel ? 1 : 0;
                    copies += type == cudaGraphNodeTypeMemcpy ? 1 : 0;
                }
                std::printf("stream capture of a launch: %zu nodes (%d kernels, %d copies; a whole launch is the "
                            "parameters' kernel, OptiX's copy of them and its trace's kernel)",
                            nodes, kernels, copies);
                if (kernels >= 2) {
                    cudaGraphExec_t exec = nullptr;
                    check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
                    check(cudaGraphLaunch(exec, capture), "cudaGraphLaunch");
                    check(cudaStreamSynchronize(capture), "the graph");
                    std::vector<dw::NearestHit> g(static_cast<std::size_t>(n));
                    check(cudaMemcpy(g.data(), graph_hits.data, g.size() * sizeof(dw::NearestHit),
                                     cudaMemcpyDeviceToHost),
                          "copy from the device");
                    long same = 0;
                    for (int k = 0; k < n; ++k) {
                        const std::size_t i = static_cast<std::size_t>(k);
                        same += g[i].piece == b[i].piece && g[i].t == b[i].t ? 1 : 0;
                    }
                    std::printf("; the replay's hits equal to the direct launch's: %ld of %d\n", same, n);
                    cudaGraphExecDestroy(exec);
                } else {
                    std::printf("; the trace is not in the graph: not replayed\n");
                }
                cudaGraphDestroy(graph);
                cudaStreamDestroy(capture);
                const cudaError_t after = cudaDeviceSynchronize();
                std::printf("the device after the capture: %s\n", cudaGetErrorString(after));
            }
        });
    }

}  // namespace bolt
