#include "bolt/backend/read/lights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace bolt {

    namespace {

        // The depth (relative) within which a lattice cell's first meeting is the point's own
        // surface: a meeting nearer than the point by more is a blocker. A rounding tolerance.
        constexpr double EDGE_DEPTH_TOLERANCE = 1e-6;
        // The nearest a blocker may stand to an emitter's point, in spacings of the lattice the
        // point is one of, for the edge's ramp (the first order of the edge's position).
        constexpr double EDGE_FIRST_ORDER = 2.0;

        // Whether the first meetings of two lattice cells of one view are NOT one continuous
        // surface: one meets nothing and the other something; or both meet a surface and the meeting
        // of either lies off the plane of the other's (its point and unit normal) by more than the
        // lattice cell's own size at that distance (across the lines for a PARALLEL view, in angle for
        // a PERSPECTIVE one); where a normal is not known, another cell met. A shadow's edge on a
        // surface, a silhouette and a crease are such changes, whichever cell they belong to.
        bool surface_changes(const PencilView& v, const PencilHit& a, int ax, int ay,
                             const PencilHit& b, int bx, int by) {
            const bool ha = a.kind != PencilHit::Kind::NONE, hb = b.kind != PencilHit::Kind::NONE;
            if (ha != hb) {
                return true;
            }
            if (!ha) {
                return false;
            }
            const bool known = (a.normal.x != 0.0 || a.normal.y != 0.0 || a.normal.z != 0.0) &&
                               (b.normal.x != 0.0 || b.normal.y != 0.0 || b.normal.z != 0.0);
            if (!known) {
                return a.cell != b.cell;
            }
            const Vec3 pa = v.start(ax, ay) + a.distance * v.direction(ax, ay);
            const Vec3 pb = v.start(bx, by) + b.distance * v.direction(bx, by);
            const Real across = 2.0 * length(v.ax) / static_cast<Real>(v.width);
            const Real size = v.kind == PencilKind::PARALLEL
                                  ? across
                                  : across * std::max(a.distance, b.distance);
            const Vec3 d = pb - pa;
            return std::max(std::abs(dot(a.normal, d)), std::abs(dot(b.normal, d))) > size;
        }

    }  // namespace

    LightMaps::LightMaps(const Carrier& carrier, const std::vector<ReadLightMap>& maps,
                         const std::vector<char>& field_carried, bool edge, int patch_split)
        : carrier_(carrier),
          maps_(static_cast<std::size_t>(carrier.count())),
          edges_(static_cast<std::size_t>(carrier.count())),
          mapped_(static_cast<std::size_t>(carrier.count()), 0),
          edge_ramp_(edge),
          patch_split_(std::max(0, patch_split)),
          pencil_base_(static_cast<std::size_t>(carrier.count()), 0) {
        for (const ReadLightMap& m : maps) {
            if (m.cell >= 0 && m.cell < carrier.count() && m.map != nullptr) {
                maps_[static_cast<std::size_t>(m.cell)].push_back(m.map);
            }
        }
        for (int c = 0; c < carrier.count(); ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            const UnifiedCell& cell = carrier.cell(c);
            const bool field = i < field_carried.size() && field_carried[i];
            if (field || cell.source.pencils.empty() ||
                maps_[i].size() != cell.source.pencils.size()) {
                continue;
            }
            bool shapes = true;
            for (std::size_t k = 0; k < maps_[i].size(); ++k) {
                const PencilMap& map = *maps_[i][k];
                const bool parallel = cell.source.pencils[k].shape == SourcePencil::Shape::PARALLEL;
                shapes = shapes && !map.pencil.views.empty() &&
                         (map.pencil.views.front().kind == PencilKind::PARALLEL) == parallel;
            }
            if (shapes) {
                mapped_[i] = 1;
                cells_.push_back(c);
                // The edge field of each PARALLEL map whose pencil declares a width: for every lattice
                // cell the offset to the nearest cell that has a 4-neighbour with another first
                // meeting (the change of lit and shadow for a receiver in it), by two passes of the
                // 8-point sequential distance transform, made once a map.
                edges_[i].resize(maps_[i].size());
                for (std::size_t k = 0; (edge || patch_split_ > 0) && k < maps_[i].size(); ++k) {
                    const PencilMap& map = *maps_[i][k];
                    const SourcePencil& sp = cell.source.pencils[k];
                    const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
                    if (!(parallel ? sp.width > 0.0 : sp.spacing > 0.0)) {
                        continue;
                    }
                    edges_[i][k].resize(map.pencil.views.size());
                    for (std::size_t vw = 0; vw < map.pencil.views.size(); ++vw) {
                        EdgeField& f = edges_[i][k][vw];
                        const PencilView& v = map.pencil.views[vw];
                        f.width = v.width;
                        f.height = v.height;
                        const int w = f.width, h = f.height;
                        const std::size_t n = static_cast<std::size_t>(w) * h;
                        const std::int16_t far = 16000;
                        f.dx.assign(n, far);
                        f.dy.assign(n, far);
                        f.partner.assign(n, -1);
                        const auto changes = [&](int x, int y, int ox, int oy) {
                            return surface_changes(v, map.at(vw, x, y), x, y, map.at(vw, ox, oy), ox, oy);
                        };
                        for (int y = 0; y < h; ++y) {
                            for (int x = 0; x < w; ++x) {
                                const int nx[4] = {x - 1, x + 1, x, x}, ny[4] = {y, y, y - 1, y + 1};
                                for (int q = 0; q < 4; ++q) {
                                    if (nx[q] < 0 || nx[q] >= w || ny[q] < 0 || ny[q] >= h) {
                                        continue;
                                    }
                                    if (changes(x, y, nx[q], ny[q])) {
                                        const std::size_t at = static_cast<std::size_t>(y) * w + x;
                                        f.dx[at] = 0;
                                        f.dy[at] = 0;
                                        f.partner[at] = ny[q] * w + nx[q];
                                        break;
                                    }
                                }
                            }
                        }
                        const auto relax = [&](int x, int y, int ox, int oy) {
                            const int sx = x + ox, sy = y + oy;
                            if (sx < 0 || sx >= w || sy < 0 || sy >= h) {
                                return;
                            }
                            const std::size_t from = static_cast<std::size_t>(sy) * w + sx;
                            if (f.dx[from] == far) {
                                return;
                            }
                            const int cx = f.dx[from] + ox, cy = f.dy[from] + oy;
                            const std::size_t at = static_cast<std::size_t>(y) * w + x;
                            const long mine = f.dx[at] == far ? std::numeric_limits<long>::max()
                                                              : static_cast<long>(f.dx[at]) * f.dx[at] +
                                                                    static_cast<long>(f.dy[at]) * f.dy[at];
                            if (static_cast<long>(cx) * cx + static_cast<long>(cy) * cy < mine) {
                                f.dx[at] = static_cast<std::int16_t>(cx);
                                f.dy[at] = static_cast<std::int16_t>(cy);
                                f.partner[at] = f.partner[from];
                            }
                        };
                        for (int y = 0; y < h; ++y) {
                            for (int x = 0; x < w; ++x) {
                                relax(x, y, -1, 0);
                                relax(x, y, 0, -1);
                                relax(x, y, -1, -1);
                                relax(x, y, 1, -1);
                            }
                            for (int x = w - 1; x >= 0; --x) {
                                relax(x, y, 1, 0);
                            }
                        }
                        for (int y = h - 1; y >= 0; --y) {
                            for (int x = w - 1; x >= 0; --x) {
                                relax(x, y, 1, 0);
                                relax(x, y, 0, 1);
                                relax(x, y, -1, 1);
                                relax(x, y, 1, 1);
                            }
                            for (int x = 0; x < w; ++x) {
                                relax(x, y, -1, 0);
                            }
                        }
                    }
                }
            }
        }
        if (patch_split_ > 0) {
            triangle_of_.resize(static_cast<std::size_t>(carrier.count()));
            for (int c = 0; c < carrier.count(); ++c) {
                const auto& triangles = carrier.cell(c).abilities.triangles;
                for (std::size_t q = 0; q < triangles.size(); ++q) {
                    triangle_of_[static_cast<std::size_t>(c)][triangles[q].key] = static_cast<int>(q);
                }
            }
            for (const int c : cells_) {
                pencil_base_[static_cast<std::size_t>(c)] = pencil_total_;
                pencil_total_ += carrier.cell(c).source.pencils.size();
            }
            shards_ = std::make_unique<PatchShard[]>(PATCH_SHARDS);
        }
    }

    namespace {

        // The ramp of a PARALLEL pencil, the edge ONE object found the same from both sides. A lattice
        // cell is lit for the point when what its line first meets is not nearer than the point (within
        // a rounding tolerance), shadow when nearer (a blocker). The edge is the boundary between a lit
        // cell and a shadowed cell, half way between their centres; the point's position in the lattice
        // (fi, fj, the cell centres at the integers) gives the signed distance t to the nearest such
        // boundary (positive on the lit side), and the blocker is the SHADOWED cell's meeting (it is
        // what casts the edge), used by both sides for the span (depth - blocker) x width. The share
        // is clamp(1/2 + t / span, 0, 1) on both sides, antisymmetric about the edge, so across an edge
        // the mean share equals the hard visibility's. `nearest` (the distance transform of the cells
        // whose first meeting differs, in cells) only bounds where to look.
        Real ramp_by_edge(const PencilMap& map, std::size_t vw, Real fi, Real fj, Real depth,
                          Real cell_size, Real width, Real nearest, bool point_lit, int w, int h,
                          Vec3 xw, Vec3 normal) {
            const PencilView& pv = map.pencil.views[vw];
            // The distance along the line of cell (x, y) to the receiver's PLANE (through the point,
            // with its normal): a cell whose first meeting is nearer than that is a blocker; the
            // receiver's own surface, tilted against the lines, is nearer in some cells and farther
            // in others and is not. Without a usable normal the plane is the point's depth.
            const Real across_normal = dot(pv.forward, normal);
            const bool planar = std::abs(across_normal) > 1e-3;
            const auto plane_depth = [&](int x, int y) -> Real {
                if (!planar) {
                    return depth;
                }
                const Vec3 start = pv.start(x, y);
                return dot(xw - start, normal) / across_normal;
            };
            const Real tol = EDGE_DEPTH_TOLERANCE * std::max<Real>(1.0, std::abs(depth));
            const Real reach = 0.5 * depth * width;
            if ((nearest - 1.5) * cell_size >= reach) {
                return -1.0;
            }
            const int i = static_cast<int>(std::floor(fi + 0.5)), j = static_cast<int>(std::floor(fj + 0.5));
            const int limit = static_cast<int>(std::ceil(reach / cell_size)) + 2;
            // The point's own cell must hold the state the point has (an unsure cell resolved by a
            // line against the map's meeting is not one continuous surface with its neighbours).
            if (i < 0 || i >= w || j < 0 || j >= h || (map.at(vw, i, j).distance >= plane_depth(i, j) - tol) != point_lit) {
                return -1.0;
            }
            const auto lit_for = [&](int x, int y) {
                return map.at(vw, x, y).distance >= plane_depth(x, y) - tol;
            };
            Real best = std::numeric_limits<Real>::infinity(), best_blocker = 0.0;
            bool best_lit_side = true;
            for (int r = 0; r <= limit; ++r) {
                if (static_cast<Real>(r) - 1.5 > best) {
                    break;
                }
                for (int oy = -r; oy <= r; ++oy) {
                    const int y = j + oy;
                    if (y < 0 || y >= h) {
                        continue;
                    }
                    const bool edge_row = oy == -r || oy == r;
                    for (int ox = -r; ox <= r; ox += (edge_row || r == 0) ? 1 : 2 * r) {
                        const int x = i + ox;
                        if (x < 0 || x >= w) {
                            continue;
                        }
                        const bool here = lit_for(x, y);
                        // The boundary with the right neighbour (vertical, at x + 1/2) and with the
                        // lower one (horizontal, at y + 1/2).
                        for (int side = 0; side < 2; ++side) {
                            const int nx = x + (side == 0 ? 1 : 0), ny = y + (side == 1 ? 1 : 0);
                            if (nx >= w || ny >= h) {
                                continue;
                            }
                            const bool other = lit_for(nx, ny);
                            if (other == here) {
                                continue;
                            }
                            // The distance from the point to the boundary's segment.
                            const Real bx = side == 0 ? x + 0.5 : x, by = side == 0 ? y : y + 0.5;
                            Real d1, d2;
                            if (side == 0) {
                                d1 = std::abs(fi - bx);
                                d2 = std::max<Real>(0.0, std::abs(fj - by) - 0.5);
                            } else {
                                d1 = std::abs(fj - by);
                                d2 = std::max<Real>(0.0, std::abs(fi - bx) - 0.5);
                            }
                            const Real dist = std::sqrt(d1 * d1 + d2 * d2);
                            if (dist < best) {
                                best = dist;
                                const int sx = here ? nx : x, sy = here ? ny : y;
                                best_blocker = plane_depth(sx, sy) - map.at(vw, sx, sy).distance;
                                // Which side of this boundary the point is on: the side of its own cell.
                                best_lit_side = point_lit;
                            }
                        }
                    }
                }
            }
            if (!std::isfinite(best)) {
                return -1.0;
            }
            const Real span = best_blocker * width;
            const Real away = best * cell_size;
            if (!(span > 0.0) || away >= 0.5 * span) {
                return -1.0;
            }
            return std::clamp<Real>(0.5 + (best_lit_side ? away : -away) / span, 0.0, 1.0);
        }

    }  // namespace

    // The share of the pencil's directions that see the point (1 lit, 0 shadow): the pencil's node
    // stands for a width of directions, and turning the direction by delta moves a shadow's edge on
    // the receiver by d_b delta (d_b the blocker's distance from the point), so a point at the signed
    // distance t from the edge (across it, lit side positive, in the lattice plane where the map
    // cells are) sees the share clamp(1/2 + t / (d_b width), 0, 1) of the node. The edge and the
    // blocker's depth are the map's: the nearest cell whose first meeting changes (the field of the
    // constructor), and its depth. Where no change is within the ramp, or the nearest change is not a
    // blocker of this point, the map's own answer.
    Real LightMaps::ramp(const std::vector<EdgeField>& fields, const PencilMap& map,
                         const SourcePencil& sp, Vec3 xw, Real t, Vec3 normal) const {
        // The view that holds the point, its lattice cell, the point's distance along its line and
        // the length of one lattice cell in the units the width is given in: PARALLEL across the
        // lines (the width an angle, the blocker's depth multiplies it); a point's cube in angle at
        // the cell (the width a length on the emitter; the shift of the angular position of the
        // blocker's edge against the point's is spacing x (1 / d_b - 1 / d_x)).
        const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
        std::size_t vw = fields.size();
        int i = 0, j = 0;
        Real depth = 0.0, cell_size = 0.0;
        for (std::size_t k = 0; k < fields.size() && vw == fields.size(); ++k) {
            const PencilView& v = map.pencil.views[k];
            if (parallel) {
                const Vec3 foot = xw - dot(xw - v.origin, v.forward) * v.forward - v.origin;
                const Real a = dot(foot, v.ax) / dot(v.ax, v.ax), b = dot(foot, v.ay) / dot(v.ay, v.ay);
                i = static_cast<int>(std::floor(v.index_i(a) + 0.5));
                j = static_cast<int>(std::floor(v.index_j(b) + 0.5));
                depth = dot(xw - v.origin, v.forward);
                cell_size = 2.0 * length(v.ax) / static_cast<Real>(v.width);
            } else {
                const Vec3 d = xw - v.origin;
                const Real f = dot(d, v.forward);
                if (!(f > 0.0)) {
                    continue;
                }
                const Real a = dot(d, v.ax) / (f * dot(v.ax, v.ax)), b = dot(d, v.ay) / (f * dot(v.ay, v.ay));
                if (std::abs(a) > 1.0 || std::abs(b) > 1.0) {
                    continue;
                }
                i = static_cast<int>(std::floor(v.index_i(a) + 0.5));
                j = static_cast<int>(std::floor(v.index_j(b) + 0.5));
                depth = length(d);
                // The angle one lattice cell spans at the point: its tangent-plane length over
                // 1 + the squared tangent-plane distance of the point.
                const Real ua = a * length(v.ax), ub = b * length(v.ay);
                cell_size = 2.0 * length(v.ax) / static_cast<Real>(v.width) / (1.0 + ua * ua + ub * ub);
            }
            if (i >= 0 && i < v.width && j >= 0 && j < v.height) {
                vw = k;
            }
        }
        if (vw == fields.size()) {
            return t;
        }
        const EdgeField& f = fields[vw];
        if (parallel) {
            const PencilView& pv = map.pencil.views[vw];
            const Vec3 foot = xw - dot(xw - pv.origin, pv.forward) * pv.forward - pv.origin;
            const Real fi = pv.index_i(dot(foot, pv.ax) / dot(pv.ax, pv.ax));
            const Real fj = pv.index_j(dot(foot, pv.ay) / dot(pv.ay, pv.ay));
            const std::size_t at0 = static_cast<std::size_t>(j) * f.width + i;
            if (f.partner[at0] < 0) {
                return t;
            }
            const Real nearest = std::sqrt(static_cast<Real>(f.dx[at0]) * f.dx[at0] +
                                           static_cast<Real>(f.dy[at0]) * f.dy[at0]);
            const Real share = ramp_by_edge(map, vw, fi, fj, depth, cell_size, sp.width, nearest, t > 0.5, f.width, f.height, xw, normal);
            return share < 0.0 ? t : share;
        }
        const std::size_t at = static_cast<std::size_t>(j) * f.width + i;
        if (f.partner[at] < 0) {
            return t;
        }
        const Real tol = EDGE_DEPTH_TOLERANCE * std::max<Real>(1.0, std::abs(depth));
        const PencilHit& own = map.at(vw, i, j);
        const PencilView& view = map.pencil.views[vw];
        // The cell across the nearest change: the nearest source cell itself when its first
        // meeting differs from this cell's, else its partner.
        const int sx = i + f.dx[at], sy = j + f.dy[at];
        const PencilHit& at_src = map.at(vw, sx, sy);
        const bool src_differs = surface_changes(view, own, i, j, at_src, sx, sy);
        const PencilHit& across =
            src_differs ? at_src : map.at(vw, f.partner[at] % f.width, f.partner[at] / f.width);
        const Real cells = std::sqrt(static_cast<Real>(f.dx[at]) * f.dx[at] +
                                     static_cast<Real>(f.dy[at]) * f.dy[at]) +
                           (src_differs ? Real(-0.5) : Real(0.5));
        const Real away = std::max<Real>(0.0, cells) * cell_size;
        // The blocker: for a lit point the nearer first meeting across the change, for a shadowed
        // point its own cell's first meeting (the change must then be to a cell that is lit for it).
        const bool across_lit = across.distance >= depth - tol;
        Real blocker;
        if (t > 0.5) {
            if (across_lit) {
                return t;
            }
            blocker = across.distance;
        } else {
            if (!across_lit || own.distance >= depth - tol) {
                return t;
            }
            blocker = own.distance;
        }
        // First order holds while the blocker is farther from the point's origin than the patch the
        // point stands for is wide (EDGE_FIRST_ORDER spacings): a blocker nearer than that moves
        // its edge by more than the linear law covers, and the map's hard edge is kept.
        if (!parallel && blocker < EDGE_FIRST_ORDER * sp.spacing) {
            return t;
        }
        const Real span = parallel ? (depth - blocker) * sp.width
                                   : sp.spacing * (1.0 / blocker - 1.0 / depth);
        if (!(span > 0.0) || away >= 0.5 * span) {
            return t;
        }
        const Real signed_t = t > 0.5 ? away : -away;
        return std::clamp<Real>(0.5 + signed_t / span, 0.0, 1.0);
    }

    Colour LightMaps::visibility(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                 PencilLookupCounts* counts) const {
        const UnifiedCell& E = carrier_.cell(e);
        const SourcePencil& sp = carrier_.cell(s).source.pencils[k];
        const Visible v = visible_exact(*maps_[static_cast<std::size_t>(s)][k], carrier_, xw, e, key,
                                        counts, &a.visibility.key);
        Colour transmittance = v.transmittance;
        const auto& field = edges_[static_cast<std::size_t>(s)];
        if (edge_ramp_ && k < field.size() && !field[k].empty() && transmittance.x == transmittance.y &&
            transmittance.y == transmittance.z && (transmittance.x == 0.0 || transmittance.x == 1.0)) {
            const Real share = ramp(field[k], *maps_[static_cast<std::size_t>(s)][k], sp, xw, transmittance.x,
                                    E.placement.to_world_direction(a.visibility.geometric_normal));
            transmittance = {share, share, share};
        }
        return transmittance;
    }

    LightMaps::PatchState LightMaps::patch_state(int s, std::size_t k, int e, const Answer& a, Vec3 xw,
                                                 std::uint64_t key, ReadStats* stats) const {
        const auto& field = edges_[static_cast<std::size_t>(s)];
        if (k >= field.size() || field[k].empty()) {
            return PatchState::MIXED;
        }
        const UnifiedCell& E = carrier_.cell(e);
        const auto found = triangle_of_[static_cast<std::size_t>(e)].find(a.visibility.key);
        if (found == triangle_of_[static_cast<std::size_t>(e)].end()) {
            return PatchState::MIXED;
        }
        const LentTriangle& lt = E.abilities.triangles[static_cast<std::size_t>(found->second)];
        const Vec3 w0 = E.placement.to_world(lt.p[0]), w1 = E.placement.to_world(lt.p[1]),
                   w2 = E.placement.to_world(lt.p[2]);
        // The point's barycentric coordinates in the triangle, and the patch they fall in.
        const Vec3 e1 = w1 - w0, e2 = w2 - w0, d = xw - w0;
        const Real d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2), dd1 = dot(d, e1), dd2 = dot(d, e2);
        const Real det = d11 * d22 - d12 * d12;
        if (!(std::abs(det) > 0.0)) {
            return PatchState::MIXED;
        }
        const Real b1 = (d22 * dd1 - d12 * dd2) / det, b2 = (d11 * dd2 - d12 * dd1) / det;
        const int n = patch_split_;
        const Real u = b1 * n, v = b2 * n;
        const int i = std::clamp(static_cast<int>(std::floor(u)), 0, n - 1);
        const int j = std::clamp(static_cast<int>(std::floor(v)), 0, n - 1);
        const bool down = (u - i) + (v - j) > 1.0;
        const std::uint32_t tile = static_cast<std::uint32_t>((i * n + j) * 2 + (down ? 1 : 0));
        const PatchKey pk{e, a.visibility.key, tile};
        std::atomic<std::uint8_t>* states = nullptr;
        {
            PatchShard& shard = shards_[PatchKeyHash{}(pk) % PATCH_SHARDS];
            std::lock_guard<std::mutex> lock(shard.mutex);
            auto it = shard.tiles.find(pk);
            if (it == shard.tiles.end()) {
                std::unique_ptr<std::atomic<std::uint8_t>[]> made(new std::atomic<std::uint8_t>[pencil_total_]);
                for (std::size_t q = 0; q < pencil_total_; ++q) {
                    made[q].store(0, std::memory_order_relaxed);
                }
                it = shard.tiles.emplace(pk, std::move(made)).first;
            }
            states = it->second.get();
        }
        const std::size_t g = pencil_base_[static_cast<std::size_t>(s)] + k;
        const std::uint8_t known = states[g].load(std::memory_order_relaxed);
        if (known != 0) {
            return static_cast<PatchState>(known);
        }
        // The probes: the patch's corners, edge middles and centre, in the barycentric lattice.
        // Up: (i, j), (i + 1, j), (i, j + 1). Down: (i + 1, j + 1), (i, j + 1), (i + 1, j).
        Real pu[3], pv[3];
        if (!down) {
            pu[0] = i; pv[0] = j; pu[1] = i + 1.0; pv[1] = j; pu[2] = i; pv[2] = j + 1.0;
        } else {
            pu[0] = i + 1.0; pv[0] = j + 1.0; pu[1] = i; pv[1] = j + 1.0; pu[2] = i + 1.0; pv[2] = j;
        }
        std::array<Vec3, 7> probes;
        {
            std::array<Vec3, 3> corner;
            for (int q = 0; q < 3; ++q) {
                corner[q] = w0 + (pu[q] / n) * e1 + (pv[q] / n) * e2;
            }
            probes[0] = corner[0];
            probes[1] = corner[1];
            probes[2] = corner[2];
            probes[3] = 0.5 * (corner[0] + corner[1]);
            probes[4] = 0.5 * (corner[1] + corner[2]);
            probes[5] = 0.5 * (corner[2] + corner[0]);
            probes[6] = (1.0 / 3.0) * (corner[0] + corner[1] + corner[2]);
        }
        const PencilMap& map = *maps_[static_cast<std::size_t>(s)][k];
        const SourcePencil& sp = carrier_.cell(s).source.pencils[k];
        const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
        // ONE look-up, at the patch's centre (by the look-up and the ramp as a point is); the other
        // probes are read from the map's own cells (no look-up): the lattice cell of each probe holds
        // the same state against the plane of the receiver's triangle.
        PatchState state = PatchState::UNKNOWN;
        {
            PencilLookupCounts counts;
            const Colour t = visibility(s, k, e, a, probes[6], key, &counts);
            stats->map_asked += counts.asked;
            stats->map_seen += counts.seen;
            stats->map_hidden += counts.hidden;
            stats->map_unsure += counts.unsure;
            ++stats->patch_probes;
            state = counts.unsure > 0 ? PatchState::MIXED
                    : (t.x == 1.0 && t.y == 1.0 && t.z == 1.0) ? PatchState::LIT
                    : (t.x == 0.0 && t.y == 0.0 && t.z == 0.0) ? PatchState::SHADOW
                                                                : PatchState::MIXED;
        }
        std::size_t vw = map.pencil.views.size();
        Real fi[7], fj[7], depth_max = 0.0;
        if (state != PatchState::MIXED) {
            const Vec3 normal = normalize(cross(e1, e2));
            for (int q = 6; q >= 0 && state != PatchState::MIXED; --q) {
                bool placed = false;
                for (std::size_t w = 0; w < map.pencil.views.size() && !placed; ++w) {
                    if (q < 6 && w != vw) {
                        continue;
                    }
                    const PencilView& pv = map.pencil.views[w];
                    Real a_, b_, depth;
                    if (parallel) {
                        const Vec3 foot = probes[q] - dot(probes[q] - pv.origin, pv.forward) * pv.forward - pv.origin;
                        a_ = dot(foot, pv.ax) / dot(pv.ax, pv.ax);
                        b_ = dot(foot, pv.ay) / dot(pv.ay, pv.ay);
                        depth = dot(probes[q] - pv.origin, pv.forward);
                    } else {
                        const Vec3 dd = probes[q] - pv.origin;
                        const Real f = dot(dd, pv.forward);
                        if (!(f > 0.0)) {
                            continue;
                        }
                        a_ = dot(dd, pv.ax) / (f * dot(pv.ax, pv.ax));
                        b_ = dot(dd, pv.ay) / (f * dot(pv.ay, pv.ay));
                        depth = length(dd);
                    }
                    if (std::abs(a_) > 1.0 || std::abs(b_) > 1.0) {
                        continue;
                    }
                    vw = w;
                    fi[q] = pv.index_i(a_);
                    fj[q] = pv.index_j(b_);
                    depth_max = std::max(depth_max, depth);
                    placed = true;
                    if (q < 6) {
                        // The probe's cell against the plane of the receiver's triangle: the same
                        // state as the centre's.
                        const int ci = std::clamp(static_cast<int>(std::floor(fi[q] + 0.5)), 0, pv.width - 1);
                        const int cj = std::clamp(static_cast<int>(std::floor(fj[q] + 0.5)), 0, pv.height - 1);
                        const Vec3 start = parallel ? pv.start(ci, cj) : pv.origin;
                        const Vec3 along = parallel ? pv.forward : pv.direction(ci, cj);
                        const Real across_normal = dot(along, normal);
                        if (std::abs(across_normal) < 1e-3) {
                            state = PatchState::MIXED;
                            break;
                        }
                        const Real plane_depth = dot(w0 - start, normal) / across_normal;
                        const Real tol = EDGE_DEPTH_TOLERANCE * std::max<Real>(1.0, std::abs(plane_depth));
                        const bool lit = map.at(w, ci, cj).distance >= plane_depth - tol;
                        if (lit != (state == PatchState::LIT)) {
                            state = PatchState::MIXED;
                        }
                    }
                }
                if (!placed) {
                    state = PatchState::MIXED;
                }
            }
        }
        if (state != PatchState::MIXED) {
            // No change of what the lines meet within the footprint, and beyond it the ramp's reach
            // and a cell and a half.
            const EdgeField& f = field[k][vw];
            const PencilView& pv = map.pencil.views[vw];
            Real ci = 0.0, cj = 0.0;
            for (int q = 0; q < 7; ++q) {
                ci += fi[q] / 7.0;
                cj += fj[q] / 7.0;
            }
            Real spread = 0.0;
            for (int q = 0; q < 7; ++q) {
                spread = std::max(spread, std::hypot(fi[q] - ci, fj[q] - cj));
            }
            const int ii = std::clamp(static_cast<int>(std::floor(ci + 0.5)), 0, f.width - 1);
            const int jj = std::clamp(static_cast<int>(std::floor(cj + 0.5)), 0, f.height - 1);
            const std::size_t at = static_cast<std::size_t>(jj) * f.width + ii;
            if (f.partner[at] >= 0) {
                const Real nearest = std::sqrt(static_cast<Real>(f.dx[at]) * f.dx[at] +
                                               static_cast<Real>(f.dy[at]) * f.dy[at]);
                // The ramp's reach in cells: PARALLEL half of the blocker's gap x width (at most the
                // point's depth x width), a point's cube half of the spacing's angle at the nearest
                // blocker seen in the change.
                Real reach;
                const Real cell_size = 2.0 * length(pv.ax) / static_cast<Real>(pv.width);
                if (parallel) {
                    reach = 0.5 * depth_max * sp.width / cell_size;
                } else {
                    const int sx = std::clamp(ii + f.dx[at], 0, f.width - 1), sy = std::clamp(jj + f.dy[at], 0, f.height - 1);
                    const Real blocker = std::min(map.at(vw, sx, sy).distance,
                                                  map.at(vw, f.partner[at] % f.width, f.partner[at] / f.width).distance);
                    reach = std::isfinite(blocker) && blocker > 0.0
                                ? 0.5 * sp.spacing / blocker * 3.0 / cell_size
                                : 0.0;
                }
                if (!(nearest > spread + 1.5 + reach)) {
                    state = PatchState::MIXED;
                }
            }
        }
        if (state == PatchState::UNKNOWN) {
            state = PatchState::MIXED;
        }
        states[g].store(static_cast<std::uint8_t>(state), std::memory_order_relaxed);
        return state;
    }

    Colour LightMaps::direct(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key,
                             ReadStats* stats) const {
        const UnifiedCell& E = carrier_.cell(e);
        Colour total{};
        if (!E.rays.kernel) {
            return total;
        }
        for (const int s : cells_) {
            const UnifiedCell& S = carrier_.cell(s);
            for (std::size_t k = 0; k < S.source.pencils.size(); ++k) {
                const SourcePencil& sp = S.source.pencils[k];
                const Vec3 xl = S.placement.to_local(xw);
                Vec3 target;
                Colour radiance{};
                if (sp.shape == SourcePencil::Shape::PARALLEL) {
                    // The point beyond the scene's sphere along the direction the light comes
                    // from; the radiance the irradiance on a surface across the lines.
                    const Vec3 look = -1.0 * sp.axis;
                    target = xl + (2.0 * sp.radius + length(xl - sp.centre)) * look;
                    radiance = sp.strength;
                } else {
                    const Vec3 d = sp.origin - xl;
                    const Real r2 = dot(d, d);
                    if (!(r2 > 0.0)) {
                        continue;
                    }
                    Real law = 1.0;
                    if (sp.shape == SourcePencil::Shape::CONE && sp.law) {
                        law = sp.law(dot(sp.axis, (-1.0 / std::sqrt(r2)) * d));
                    } else if (sp.shape == SourcePencil::Shape::HEMISPHERE) {
                        // The hemisphere about the axis to the horizon: nothing behind it.
                        const Real cosine = dot(sp.axis, (-1.0 / std::sqrt(r2)) * d);
                        law = cosine > 0.0 ? (sp.law ? sp.law(cosine) : cosine) : Real(0.0);
                    }
                    target = sp.origin;
                    radiance = (law / r2) * sp.strength;
                }
                if (radiance.x <= 0.0 && radiance.y <= 0.0 && radiance.z <= 0.0) {
                    continue;
                }
                const Vec3 pw = S.placement.to_world(target);
                const KernelValue kv = E.rays.kernel(a.handle, Toward{true, E.placement.to_local(pw)});
                if (kv.value.x <= 0.0 && kv.value.y <= 0.0 && kv.value.z <= 0.0) {
                    continue;
                }
                Colour transmittance;
                const PatchState state =
                    patch_split_ > 0 ? patch_state(s, k, e, a, xw, key, stats) : PatchState::UNKNOWN;
                if (state == PatchState::LIT) {
                    ++stats->patch_lit;
                    transmittance = {1.0, 1.0, 1.0};
                } else if (state == PatchState::SHADOW) {
                    ++stats->patch_shadow;
                    continue;
                } else {
                    if (patch_split_ > 0) {
                        ++stats->patch_mixed;
                    }
                    PencilLookupCounts counts;
                    transmittance = visibility(s, k, e, a, xw, key, &counts);
                    stats->map_asked += counts.asked;
                    stats->map_seen += counts.seen;
                    stats->map_hidden += counts.hidden;
                    stats->map_unsure += counts.unsure;
                    stats->map_reasons.resize(UNSURE_KINDS, 0);
                    for (int q = 0; q < UNSURE_KINDS; ++q) {
                        stats->map_reasons[static_cast<std::size_t>(q)] += counts.by_reason[q];
                    }
                }
                if (transmittance.x <= 0.0 && transmittance.y <= 0.0 && transmittance.z <= 0.0) {
                    continue;
                }
                total = total + weight * kv.value * transmittance * radiance;
            }
        }
        return total;
    }

}  // namespace bolt
