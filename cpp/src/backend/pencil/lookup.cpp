#include "bolt/backend/pencil/lookup.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bolt/backend/carry/transmittance.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {

        // The lattice coordinates (a, b) of the point in the view and its distance
        // along the line (PERSPECTIVE) or from the lattice's plane (PARALLEL); false
        // when the point is not ahead of the origin or lies outside the lattice.
        bool locate(const PencilView& v, Vec3 point, Real* a, Real* b, Real* distance) {
            const Vec3 rel = point - v.origin;
            if (v.kind == PencilKind::PERSPECTIVE) {
                const Real lambda = dot(rel, v.forward);
                if (!(lambda > 0.0)) {
                    return false;
                }
                *a = dot(rel, v.ax) / (lambda * dot(v.ax, v.ax));
                *b = dot(rel, v.ay) / (lambda * dot(v.ay, v.ay));
                *distance = length(rel);
            } else {
                *distance = dot(rel, v.forward);
                if (!(*distance > 0.0)) {
                    return false;
                }
                *a = dot(rel, v.ax) / dot(v.ax, v.ax);
                *b = dot(rel, v.ay) / dot(v.ay, v.ay);
            }
            return v.in_face(*a, *b);
        }

        int nearest(Real index, int count) {
            return std::clamp(static_cast<int>(std::lround(index)), 0, count - 1);
        }

    }  // namespace

    const char* unsure_name(Unsure why) {
        switch (why) {
            case Unsure::NOT:
                return "none";
            case Unsure::UNCOVERED:
                return "uncovered";
            case Unsure::NO_CELLS:
                return "no cells";
            case Unsure::UNLENT:
                return "a cell that does not lend across";
            case Unsure::MANY_PLANES:
                return "too many planes or surfaces";
            case Unsure::PARTIAL:
                return "partial cover";
            case Unsure::ON_PLANE:
                return "origin on the plane";
            case Unsure::SURFACE_EDGE:
                return "silhouette or boundary across the cell";
            case Unsure::SURFACE_FOLD:
                return "own surface folded";
            case Unsure::SURFACE_OTHER:
                return "another surface may stand between";
            case Unsure::NO_OWN:
                return "own triangle not given";
        }
        return "";
    }

    namespace {

        // The rule by surface (see lookup.hpp): `own` the component of the point's
        // triangle or -1, `distance` the point's distance.
        Sight by_surface(const PencilCell& c, int own, Real distance, Unsure* why) {
            *why = Unsure::NO_OWN;
            if (c.group_overflow) {
                *why = Unsure::MANY_PLANES;
                return Sight::UNSURE;
            }
            const Real slack = numerics().pencil_distance_round * distance;
            bool own_found = false, own_single = false, own_open = false,
                 may_stand = false;
            for (int k = 0; k < c.groups; ++k) {
                const PencilCell::Group& g = c.group[k];
                if (g.component == own) {
                    own_found = true;
                    own_open = g.open;
                    own_single = !g.open && g.sheets == 1;
                    continue;
                }
                if (g.nearest >= distance - slack) {
                    continue;
                }
                if (!g.open && g.sheets >= 1 && g.farthest < distance - slack) {
                    *why = Unsure::NOT;
                    return Sight::HIDDEN;
                }
                may_stand = true;
            }
            if (!own_found) {
                return Sight::UNSURE;
            }
            if (!own_single) {
                *why = own_open ? Unsure::SURFACE_EDGE : Unsure::SURFACE_FOLD;
                return Sight::UNSURE;
            }
            if (may_stand) {
                *why = Unsure::SURFACE_OTHER;
                return Sight::UNSURE;
            }
            *why = Unsure::NOT;
            return Sight::SEEN;
        }

    }  // namespace

    LookupResult lookup(const PencilMap& map, Vec3 point, const PencilTriangleId* own) {
        LookupResult r;
        for (std::size_t w = 0; w < map.pencil.views.size(); ++w) {
            const PencilView& v = map.pencil.views[w];
            Real a, b, distance;
            if (!locate(v, point, &a, &b, &distance)) {
                continue;
            }
            r.covered = true;
            r.view = w;
            r.i = nearest(v.index_i(a), v.width);
            r.j = nearest(v.index_j(b), v.height);
            if (map.cells.empty()) {
                r.why = Unsure::NO_CELLS;
                return r;
            }
            const PencilCell& c = map.cells[w].at(r.i, r.j);
            if (c.overflow && c.partial) {
                r.why = Unsure::MANY_PLANES;
                return r;
            }
            if (c.overflow) {
                // The planes do not tell; the surfaces may.
                Unsure why;
                int component = -1;
                if (own != nullptr) {
                    const int t = map.triangle_of(own->cell, own->key);
                    if (t >= 0 && !map.component.empty()) {
                        component = map.component[w][static_cast<std::size_t>(t)];
                    }
                }
                const Sight by = by_surface(c, component, distance, &why);
                r.why = Unsure::MANY_PLANES;
                if (by != Sight::UNSURE) {
                    r.sight = by;
                    r.why = Unsure::NOT;
                } else if (own != nullptr) {
                    r.why = why;
                }
                return r;
            }
            // Each plane that overlaps the cell is either behind the point (the segment
            // from the origin does not cross it: the origin's side holds the point), or
            // the segment crosses it: it blocks when one triangle covers the cell, and
            // may when none does (the line may pass beside the triangle).
            const Vec3 target = pencil_target(v, point);
            const Real tol =
                numerics().pencil_distance_round * (length(point) + length(target));
            bool may_block = false, may_partial = false;
            // The share of the light that gets through the partly covered surfaces the segment
            // certainly crosses (13.5: the product of 1 - cover).
            Real factor = 1.0;
            r.sight = Sight::SEEN;
            r.why = Unsure::NOT;
            for (int k = 0; k < c.count; ++k) {
                const PencilCell::Plane& pl = c.plane[k];
                const Real from_target = dot(pl.normal, target) - pl.offset;
                const Real from_point = dot(pl.normal, point) - pl.offset;
                const Real scale =
                    tol + numerics().pencil_distance_round * std::abs(pl.offset);
                if (std::abs(from_target) <= scale) {
                    r.sight = Sight::UNSURE;
                    r.why = Unsure::ON_PLANE;
                    return r;
                }
                const Real in_front = from_target > 0.0 ? from_point : -from_point;
                if (in_front >= -scale) {
                    continue;
                }
                // A partly covered plane is never an opaque blocker: where its coverage is one
                // constant and a triangle of it covers the cell the segment is multiplied by
                // 1 - cover; else the cell cannot decide and the line of the general path does.
                if (pl.varies || pl.cover < 1.0) {
                    if (!pl.varies && pl.covered) {
                        factor *= 1.0 - pl.cover;
                    } else {
                        may_block = true;
                        may_partial = true;
                    }
                    continue;
                }
                if (pl.covered) {
                    r.sight = Sight::HIDDEN;
                    return r;
                }
                may_block = true;
            }
            if (may_block) {
                r.sight = Sight::UNSURE;
                r.why = Unsure::PARTIAL;
            }
            if (r.sight != Sight::UNSURE) {
                r.factor = factor;
                return r;
            }
            // A cell with a partly covered surface does not take the surfaces' rule (which takes
            // every lent triangle for an opaque blocker): the line resolves it.
            if (may_partial || c.partial) {
                return r;
            }
            // The rule by surface, with the point's own component where it is known.
            int component = -1;
            if (own != nullptr) {
                const int t = map.triangle_of(own->cell, own->key);
                if (t >= 0 && !map.component.empty()) {
                    component = map.component[w][static_cast<std::size_t>(t)];
                }
            }
            Unsure why;
            const Sight by = by_surface(c, component, distance, &why);
            if (by != Sight::UNSURE) {
                r.sight = by;
                r.why = Unsure::NOT;
            } else if (own != nullptr) {
                r.why = why;
            }
            return r;
        }
        return r;
    }

    Vec3 pencil_target(const PencilView& view, Vec3 point) {
        if (view.kind == PencilKind::PERSPECTIVE) {
            return view.origin;
        }
        return point - dot(point - view.origin, view.forward) * view.forward;
    }

    bool segment_crosses_region(const UnifiedCell& cell, Vec3 a, Vec3 b) {
        const Vec3 o = cell.placement.to_local(a);
        const Vec3 span = cell.placement.to_local(b) - o;
        const Real len = length(span);
        if (!(len > 0.0)) {
            return false;
        }
        const Vec3 d = (1.0 / len) * span;
        constexpr Real inf = std::numeric_limits<Real>::infinity();
        Real t_in = -inf, t_out = inf;
        for (const FaceGeometry& fg : cell.geometry.faces) {
            const Vec3 m = fg.normal();
            const Real dn = dot(d, m), num = dot(fg.origin - o, m);
            if (dn < 0.0) {
                t_in = std::max(t_in, num / dn);
            } else if (dn > 0.0) {
                t_out = std::min(t_out, num / dn);
            } else if (num < 0.0) {
                return false;
            }
        }
        return t_in < t_out && t_out > 0.0 && t_in < len;
    }

    Colour general_transmittance(const Carrier& carrier, int cell, Vec3 point,
                                 Vec3 target, int target_cell, std::uint64_t key) {
        const UnifiedCell& C = carrier.cell(cell);
        const Vec3 span = target - point;
        const Real len = length(span);
        if (!(len > 0.0)) {
            return {1.0, 1.0, 1.0};
        }
        LineSegment seg;
        seg.origin = C.placement.to_local(point);
        seg.direction = C.placement.to_local_direction((1.0 / len) * span);
        seg.length = len;
        if (target_cell == cell) {
            // The target lies in the same cell: the segment does not leave it.
            return C.rays.transmit ? C.rays.transmit(seg) : Colour{};
        }
        RayExit ex;
        if (ray_exit(C.geometry, seg.origin, seg.direction, ex)) {
            seg.face = ex.face;
            seg.st = ex.st;
        }
        return segment_transmittance(carrier, cell, seg, target, target_cell, key);
    }

    LookupResult visible(const PencilMap& map, const Carrier& carrier, Vec3 point,
                         const PencilTriangleId* own) {
        LookupResult r = lookup(map, point, own);
        if (r.sight == Sight::UNSURE) {
            return r;
        }
        const Vec3 target = pencil_target(map.pencil.views[r.view], point);
        for (const int c : map.unlent_cells) {
            if (segment_crosses_region(carrier.cell(c), point, target)) {
                r.sight = Sight::UNSURE;
                r.why = Unsure::UNLENT;
                break;
            }
        }
        return r;
    }

    std::string PencilLookupCounts::reasons() const {
        std::string out;
        for (int k = 0; k < UNSURE_KINDS; ++k) {
            if (by_reason[k] > 0) {
                out += (out.empty() ? "" : ", ") +
                       std::string(unsure_name(static_cast<Unsure>(k))) + " " +
                       std::to_string(by_reason[k]);
            }
        }
        return out.empty() ? "none" : out;
    }

    void PencilLookupCounts::add(const PencilLookupCounts& o) {
        asked += o.asked;
        seen += o.seen;
        hidden += o.hidden;
        unsure += o.unsure;
        for (int k = 0; k < UNSURE_KINDS; ++k) {
            by_reason[k] += o.by_reason[k];
        }
    }

    Visible visible_exact(const PencilMap& map, const Carrier& carrier, Vec3 point,
                          int cell, std::uint64_t key, PencilLookupCounts* counts,
                          const std::uint64_t* triangle_key) {
        const PencilTriangleId id{cell, triangle_key != nullptr ? *triangle_key : 0};
        const LookupResult r =
            visible(map, carrier, point, triangle_key != nullptr ? &id : nullptr);
        Visible out;
        out.sight = r.sight;
        out.why = r.why;
        out.covered = r.covered;
        if (counts != nullptr) {
            counts->asked += 1;
            if (r.sight == Sight::SEEN) {
                counts->seen += 1;
            } else if (r.sight == Sight::HIDDEN) {
                counts->hidden += 1;
            } else {
                counts->unsure += 1;
                counts->by_reason[static_cast<int>(r.why)] += 1;
            }
        }
        if (r.sight != Sight::UNSURE) {
            out.transmittance =
                r.sight == Sight::SEEN ? Colour{r.factor, r.factor, r.factor} : Colour{};
            return out;
        }
        const std::size_t w = r.covered ? r.view : 0;
        const PencilView& v = map.pencil.views[w];
        const Vec3 target = pencil_target(v, point);
        const int target_cell = v.kind == PencilKind::PERSPECTIVE
                                    ? map.origin_cell[w]
                                    : carrier.inside(target);
        out.resolved = true;
        out.transmittance =
            general_transmittance(carrier, cell, point, target, target_cell, key);
        return out;
    }

}  // namespace bolt
