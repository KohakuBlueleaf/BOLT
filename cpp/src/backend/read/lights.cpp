#include "bolt/backend/read/lights.hpp"

#include <algorithm>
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
                         const std::vector<char>& field_carried, bool edge)
        : carrier_(carrier),
          maps_(static_cast<std::size_t>(carrier.count())),
          edges_(static_cast<std::size_t>(carrier.count())),
          mapped_(static_cast<std::size_t>(carrier.count()), 0) {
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
                for (std::size_t k = 0; edge && k < maps_[i].size(); ++k) {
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
    }

    namespace {

        // The ramp of a PARALLEL pencil by the point's own lit and shadow STATE: a lattice cell is lit
        // for the point when what its line first meets is not nearer than the point (within a
        // rounding tolerance), shadow when it is nearer (a blocker). The edge the ramp is about is the
        // nearest cell whose state is not the point's own, found by rings of lattice cells outward from
        // the point's cell (the nearest change of ANY kind, the distance field, only bounds where to
        // look: the nearest change need not be an edge of light for this point). The blocker's depth
        // is that cell's meeting for a lit point, the point's own cell's for a shadowed one; the ramp is
        // clamp(1/2 +- t / ((depth - blocker) width), 0, 1) with t the distance to the cell's edge.
        Real ramp_by_state(const PencilView& v, const PencilMap& map, std::size_t vw, int i, int j,
                           Real depth, Real cell_size, Real width, Real t, const std::vector<std::int16_t>& dx,
                           const std::vector<std::int16_t>& dy, const std::vector<int>& partner, int w, int h) {
            (void)v;
            const std::size_t at = static_cast<std::size_t>(j) * w + i;
            if (partner[at] < 0) {
                return t;
            }
            const Real tol = EDGE_DEPTH_TOLERANCE * std::max<Real>(1.0, std::abs(depth));
            const bool lit = t > 0.5;
            const PencilHit& own = map.at(vw, i, j);
            if (!lit && !(own.distance < depth - tol)) {
                return t;
            }
            // The most a ramp can reach: a blocker at the point's own depth would span depth x width.
            const Real reach = 0.5 * depth * width;
            const Real nearest = std::sqrt(static_cast<Real>(dx[at]) * dx[at] + static_cast<Real>(dy[at]) * dy[at]);
            if ((nearest - 0.5) * cell_size >= reach) {
                return t;
            }
            const int limit = static_cast<int>(std::ceil(reach / cell_size)) + 1;
            Real best2 = std::numeric_limits<Real>::infinity();
            const PencilHit* found = nullptr;
            for (int r = 1; r <= limit; ++r) {
                if (static_cast<Real>(r - 1) * (r - 1) > best2) {
                    break;
                }
                for (int oy = -r; oy <= r; ++oy) {
                    const int y = j + oy;
                    if (y < 0 || y >= h) {
                        continue;
                    }
                    const bool edge_row = oy == -r || oy == r;
                    for (int ox = -r; ox <= r; ox += edge_row ? 1 : 2 * r) {
                        const int x = i + ox;
                        if (x < 0 || x >= w) {
                            continue;
                        }
                        const PencilHit& c = map.at(vw, x, y);
                        const bool cell_lit = c.distance >= depth - tol;
                        const Real d2 = static_cast<Real>(ox) * ox + static_cast<Real>(oy) * oy;
                        if (cell_lit != lit && d2 < best2) {
                            best2 = d2;
                            found = &c;
                        }
                    }
                }
            }
            if (found == nullptr) {
                return t;
            }
            const Real blocker = lit ? found->distance : own.distance;
            const Real span = (depth - blocker) * width;
            const Real away = std::max<Real>(0.0, std::sqrt(best2) - 0.5) * cell_size;
            if (!(span > 0.0) || away >= 0.5 * span) {
                return t;
            }
            return std::clamp<Real>(0.5 + (lit ? away : -away) / span, 0.0, 1.0);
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
                         const SourcePencil& sp, Vec3 xw, Real t) const {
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
            return ramp_by_state(map.pencil.views[vw], map, vw, i, j, depth, cell_size, sp.width, t, f.dx, f.dy, f.partner, f.width, f.height);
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
                PencilLookupCounts counts;
                const Visible v = visible_exact(*maps_[static_cast<std::size_t>(s)][k], carrier_,
                                                xw, e, key, &counts, &a.visibility.key);
                stats->map_asked += counts.asked;
                stats->map_seen += counts.seen;
                stats->map_hidden += counts.hidden;
                stats->map_unsure += counts.unsure;
                stats->map_reasons.resize(UNSURE_KINDS, 0);
                for (int k = 0; k < UNSURE_KINDS; ++k) {
                    stats->map_reasons[static_cast<std::size_t>(k)] += counts.by_reason[k];
                }
                Colour transmittance = v.transmittance;
                const auto& field = edges_[static_cast<std::size_t>(s)];
                if (k < field.size() && !field[k].empty() &&
                    transmittance.x == transmittance.y && transmittance.y == transmittance.z &&
                    (transmittance.x == 0.0 || transmittance.x == 1.0)) {
                    const Real share = ramp(field[k], *maps_[static_cast<std::size_t>(s)][k], sp, xw,
                                            transmittance.x);
                    transmittance = {share, share, share};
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
