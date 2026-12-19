// The nodes of the out-entries (backend/empty/table.cpp, NodeRule) on the device: a level of nodes at a time, one
// thread a node, which lands it or adds its parts to the next level.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        // One node's question: its column's piece and regions.
        struct Asker {
            const TableScene& sc;
            int column;
            const Face& own;
            V3 centroid;

            __device__ Asker(const TableScene& scene, int col)
                : sc(scene), column(col),
                  own(scene.faces[scene.pieces[scene.senders[scene.columns[col].sender].piece].face]),
                  centroid(point(own, scene.pieces[scene.senders[scene.columns[col].sender].piece].centroid)) {}

            // table.cpp's first_face: the face a line from the centroid along w first enters, or -1.
            __device__ int first(V3 w) const {
                int best = -1;
                Real best_t = INFINITY;
                for (int i = sc.region_first[column]; i < sc.region_first[column + 1]; ++i) {
                    const Cell& r = sc.regions[sc.region_of[i]];
                    if (!meets_box(r, w)) {
                        continue;
                    }
                    Real t_in = 0, t_out = INFINITY;
                    int in_face = -1;
                    bool miss = false;
                    for (int f = r.face; f < r.face + r.faces && !miss; ++f) {
                        const V3 n = sc.faces[f].plane_normal, p = sc.faces[f].plane_point;
                        const Real dn = dot(w, n), h = dot(p - centroid, n);
                        if (magnitude(dn) <= sc.plane_reach) {
                            miss = h < -sc.plane_reach * length(p - centroid);
                        } else if (dn < 0) {
                            if (h / dn > t_in) {
                                t_in = h / dn;
                                in_face = f;
                            }
                        } else {
                            t_out = least(t_out, h / dn);
                        }
                    }
                    if (!miss && in_face >= 0 && t_in < t_out && t_in < best_t) {
                        best_t = t_in;
                        best = in_face;
                    }
                }
                return best;
            }
            __device__ bool meets_box(const Cell& r, V3 w) const {
                const Real x[3] = {centroid.x, centroid.y, centroid.z}, d[3] = {w.x, w.y, w.z};
                const Real lo[3] = {r.lo.x, r.lo.y, r.lo.z}, hi[3] = {r.hi.x, r.hi.y, r.hi.z};
                Real t0 = 0, t1 = INFINITY;
                for (int a = 0; a < 3; ++a) {
                    if (d[a] == 0) {
                        if (x[a] < lo[a] || x[a] > hi[a]) {
                            return false;
                        }
                        continue;
                    }
                    const Real u = (lo[a] - x[a]) / d[a], v = (hi[a] - x[a]) / d[a];
                    t0 = most(t0, least(u, v));
                    t1 = least(t1, most(u, v));
                    if (t0 > t1) {
                        return false;
                    }
                }
                return true;
            }

            // The piece of face f that holds st (locate.cpp's find_entry), or -1.
            __device__ int holding(int f, V2 st) const {
                if (!(st.x >= 0 && st.x <= 1 && st.y >= 0 && st.y <= 1)) {
                    return -1;
                }
                const Face& g = sc.faces[f];
                const int cell = g.grid + interval_of(st.x, g.nu) + g.nu * interval_of(st.y, g.nv);
                int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
                Real best = -INFINITY;
                for (int i = sc.grid_first[cell]; i < sc.grid_first[cell + 1]; ++i) {
                    const int pid = sc.grid_piece[i];
                    const Piece& p = sc.pieces[pid];
                    Real margin = -INFINITY;
                    bool half = false;
                    for (int q = p.polygon; q < p.polygon + p.polygons; ++q) {
                        const V2* v = sc.vertices + sc.polygons[q].vertex;
                        const int n = sc.polygons[q].vertices;
                        Real m = INFINITY;
                        bool in = n >= 3;
                        for (int j = 0; j < n; ++j) {
                            const V2 a = v[j], e = v[j + 1 == n ? 0 : j + 1] - a;
                            if (e.x == 0 && e.y == 0) {
                                continue;
                            }
                            const V2 c = v[j + 1 == n ? 0 : j + 1];
                            // The same number for the edge taken either way (polygon.cpp's orient).
                            const bool forward = a.x < c.x || (a.x == c.x && a.y < c.y);
                            const Real o = forward ? cross(e, st - a) : -cross(a - c, st - c);
                            m = least(m, o / sqrt(dot(e, e)));
                            in = in && !(o < 0) && (o > 0 || e.y < 0 || (e.y == 0 && e.x > 0));
                        }
                        margin = most(margin, m);
                        half = half || in;
                    }
                    if (margin >= 0) {
                        ++closed;
                        found = pid;
                    }
                    if (half) {
                        ++open;
                        open_piece = pid;
                    }
                    if (margin > best) {
                        best = margin;
                        best_piece = pid;
                    }
                }
                if (closed == 1) {
                    return found;
                }
                if (closed > 1 && open == 1) {
                    return open_piece;
                }
                return best_piece >= 0 && best >= -sc.entry_settle / (g.nu > g.nv ? g.nu : g.nv) ? best_piece : -1;
            }
        };

        // The node's own line: the face it enters, and the size of the piece it meets there (made when needed).
        struct Probe {
            V3 d0;
            int f0;
            Real unit;
        };

        __device__ Real move(const Asker& ask, V3 e1, V3 e2, Probe& pr) {
            if (ask.first(e1) != pr.f0 || ask.first(e2) != pr.f0) {
                return INFINITY;
            }
            if (pr.f0 < 0) {
                return 0;
            }
            const Face& f = ask.sc.faces[pr.f0];
            const Real h = dot(f.origin - ask.centroid, f.normal);
            const Real t1 = h / dot(e1, f.normal), t2 = h / dot(e2, f.normal);
            if (pr.unit < 0) {
                const Real t0 = h / dot(pr.d0, f.normal);
                const int p = ask.holding(pr.f0, coords(f, ask.centroid + t0 * pr.d0));
                pr.unit = p >= 0 ? sqrt(ask.sc.pieces[p].area)
                                 : sqrt(length(f.eu) * length(f.ev) / (static_cast<Real>(f.nu) * f.nv));
            }
            return length(t1 * e1 - t2 * e2) / pr.unit;
        }

        __device__ int parts(const TableScene& sc, Real m, int room) {
            const Real ratio = m / sc.c * (Real(1) - sc.count_tie);
            if (!(ratio > 1) || room < 2) {
                return 1;
            }
            if (isinf(ratio)) {
                return 2;
            }
            return ratio >= room ? room : static_cast<int>(ceil(ratio));
        }

        __global__ void first_kernel(TableScene sc, Batch b) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= b.columns) {
                return;
            }
            const int col = b.column + i;
            const int K = sc.regions[sc.faces[sc.pieces[sc.senders[sc.columns[col].sender].piece].face].region].K;
            const int ku = sc.columns[col].square % K, kv = sc.columns[col].square / K;
            const Real half = Real(0.5);
            Real x[3] = {static_cast<Real>(ku) / K, static_cast<Real>(ku + 1) / K, 0};
            Real y[3] = {static_cast<Real>(kv) / K, static_cast<Real>(kv + 1) / K, 0};
            int nx = 1, ny = 1;
            if (x[0] < half && half < x[1]) {
                x[2] = x[1];
                x[1] = half;
                nx = 2;
            }
            if (y[0] < half && half < y[1]) {
                y[2] = y[1];
                y[1] = half;
                ny = 2;
            }
            const int at = take(&b.count->nodes, nx * ny, b.node_room, b.count, FULL_NODES);
            if (at < 0) {
                return;
            }
            for (int u = 0; u < nx; ++u) {
                for (int v = 0; v < ny; ++v) {
                    b.next[at + u * ny + v] = {x[u],
                                               x[u + 1],
                                               y[v],
                                               y[v + 1],
                                               0,
                                               1,
                                               col,
                                               static_cast<std::uint8_t>(nx),
                                               static_cast<std::uint8_t>(ny),
                                               1,
                                               0};
                }
            }
        }

        __global__ void divide_kernel(TableScene sc, Batch b, int count) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= count) {
                return;
            }
            const Node nd = b.nodes[i];
            const RectMeasure geo(nd.x0, nd.x1, nd.y0, nd.y1);
            const Real mass = geo.mass(nd.lo, nd.hi);
            if (!(mass > 0)) {
                return;
            }
            const Asker ask(sc, nd.column);
            const Real lo = most(nd.lo, geo.rmin), hi = least(nd.hi, geo.rmax);
            Rect rects[2];
            const int n = geo.part(nd.lo, nd.hi, rects);
            V2 ctr{0, 0}, box_lo{INFINITY, INFINITY}, box_hi{-INFINITY, -INFINITY};
            for (int k = 0; k < n; ++k) {
                const Rect& r = rects[k];
                ctr = ctr + r.share * V2{Real(0.5) * (r.x0 + r.x1), Real(0.5) * (r.y0 + r.y1)};
                box_lo = {least(box_lo.x, r.x0), least(box_lo.y, r.y0)};
                box_hi = {most(box_hi.x, r.x1), most(box_hi.y, r.y1)};
            }
            const V2 dc = square_to_disc(ctr);
            const Real lc = sqrt(dot(dc, dc));
            const auto at_rho = [&](Real r) { return lc > 0 ? disc_to_square((r / lc) * dc) : ctr; };
            const Real dbar = geo.mean_dn(nd.lo, nd.hi);
            const V2 pt = at_rho(sqrt(most(0, 1 - dbar * dbar)));
            const bool x_radial = magnitude(2 * ctr.x - 1) >= magnitude(2 * ctr.y - 1);
            const int room_radial = NODE_CAP / nd.pd, room_tangent = NODE_CAP / (x_radial ? nd.py : nd.px);
            int t_radial = 1, t_tangent = 1;
            if (sc.c > 0 && (room_radial >= 2 || room_tangent >= 2)) {
                Probe pr{direction_out(ask.own, pt), -1, -1};
                pr.f0 = ask.first(pr.d0);
                if (room_radial >= 2) {
                    t_radial =
                        parts(sc, move(ask, direction_out(ask.own, at_rho(lo)), direction_out(ask.own, at_rho(hi)), pr),
                              room_radial);
                }
                if (room_tangent >= 2) {
                    const V2 t1 = x_radial ? V2{pt.x, box_lo.y} : V2{box_lo.x, pt.y};
                    const V2 t2 = x_radial ? V2{pt.x, box_hi.y} : V2{box_hi.x, pt.y};
                    t_tangent =
                        parts(sc, move(ask, direction_out(ask.own, t1), direction_out(ask.own, t2), pr), room_tangent);
                }
            }
            if (t_radial < 2 && t_tangent < 2) {
                const int K = sc.regions[ask.own.region].K;
                const int at = take(&b.count->leaves, 1, b.leaf_room, b.count, FULL_LEAVES);
                if (at >= 0) {
                    b.leaves[at] = {nd, mass * static_cast<Real>(K * K) / 4, pt, ctr};
                }
                return;
            }
            const int at = take(&b.count->nodes, t_radial * t_tangent, b.node_room, b.count, FULL_NODES);
            if (at < 0) {
                return;
            }
            Node whole = nd;
            whole.divided = 1;
            if (t_tangent > 1) {
                if (x_radial) {
                    whole.y0 = box_lo.y;
                    whole.y1 = box_hi.y;
                } else {
                    whole.x0 = box_lo.x;
                    whole.x1 = box_hi.x;
                }
            }
            for (int j = 0; j < t_tangent; ++j) {
                Node slice = whole;
                if (t_tangent > 1) {
                    const Real f0 = static_cast<Real>(j) / t_tangent, f1 = static_cast<Real>(j + 1) / t_tangent;
                    if (x_radial) {
                        slice.y0 = j == 0 ? whole.y0 : whole.y0 + (whole.y1 - whole.y0) * f0;
                        slice.y1 = j + 1 == t_tangent ? whole.y1 : whole.y0 + (whole.y1 - whole.y0) * f1;
                        slice.py = static_cast<std::uint8_t>(nd.py * t_tangent);
                    } else {
                        slice.x0 = j == 0 ? whole.x0 : whole.x0 + (whole.x1 - whole.x0) * f0;
                        slice.x1 = j + 1 == t_tangent ? whole.x1 : whole.x0 + (whole.x1 - whole.x0) * f1;
                        slice.px = static_cast<std::uint8_t>(nd.px * t_tangent);
                    }
                }
                Node* out = b.next + at + j * t_radial;
                const RectMeasure own(slice.x0, slice.x1, slice.y0, slice.y1);
                const Real slo = most(slice.lo, own.rmin), shi = least(slice.hi, own.rmax);
                if (t_radial < 2 || !(shi > slo)) {
                    out[0] = slice;
                    // The places of the strata that are not: nodes that hold nothing.
                    for (int k = 1; k < t_radial; ++k) {
                        out[k] = slice;
                        out[k].hi = slice.lo;
                    }
                    continue;
                }
                const Real dlo = sqrt(most(0, 1 - shi * shi)), dhi = sqrt(most(0, 1 - slo * slo));
                slice.pd = static_cast<std::uint8_t>(nd.pd * t_radial);
                for (int k = 0; k < t_radial; ++k) {
                    const Real dk = dlo + (dhi - dlo) * k / t_radial, dk1 = dlo + (dhi - dlo) * (k + 1) / t_radial;
                    out[k] = slice;
                    out[k].hi = k == 0 ? shi : sqrt(most(0, 1 - dk * dk));
                    out[k].lo = k + 1 == t_radial ? slo : sqrt(most(0, 1 - dk1 * dk1));
                }
            }
        }

    }  // namespace

    void first_nodes(const TableScene& scene, const Batch& batch, cudaStream_t s) {
        first_kernel<<<(batch.columns + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch);
    }
    void divide_nodes(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        divide_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n);
    }

}  // namespace bolt::device_table
