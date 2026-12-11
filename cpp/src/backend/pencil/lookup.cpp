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
            return std::abs(*a) <= 1.0 && std::abs(*b) <= 1.0;
        }

        int nearest(Real index, int count) {
            return std::clamp(static_cast<int>(std::lround(index)), 0, count - 1);
        }

    }  // namespace

    LookupResult lookup(const PencilMap& map, Vec3 point) {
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
            const PencilCell& c = map.cells[w][static_cast<std::size_t>(r.j) *
                                                   static_cast<std::size_t>(v.width) +
                                               static_cast<std::size_t>(r.i)];
            if (c.overflow) {
                r.why = Unsure::MANY_PLANES;
                return r;
            }
            // Each plane that overlaps the cell is either behind the point (the segment
            // from the origin does not cross it: the origin's side holds the point), or
            // the segment crosses it: it blocks when one triangle covers the cell, and
            // may when none does (the line may pass beside the triangle).
            const Vec3 target = pencil_target(v, point);
            const Real tol =
                numerics().pencil_distance_round * (length(point) + length(target));
            bool may_block = false;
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

    LookupResult visible(const PencilMap& map, const Carrier& carrier, Vec3 point) {
        LookupResult r = lookup(map, point);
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
                          int cell, std::uint64_t key, PencilLookupCounts* counts) {
        const LookupResult r = visible(map, carrier, point);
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
                r.sight == Sight::SEEN ? Colour{1.0, 1.0, 1.0} : Colour{};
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
