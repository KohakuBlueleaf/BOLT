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
            r.distance = distance;
            r.view = w;
            r.i = nearest(v.index_i(a), v.width);
            r.j = nearest(v.index_j(b), v.height);
            const PencilHit& h = map.at(w, r.i, r.j);
            r.map_distance = h.distance;
            if (h.kind == PencilHit::Kind::NONE) {
                // The nearest lattice line meets nothing: nothing stands between.
                r.decided = true;
                r.visible = true;
                return r;
            }
            const bool surface = h.kind == PencilHit::Kind::SURFACE ||
                                 h.kind == PencilHit::Kind::ABSORBED;
            if (!surface || !(length(h.normal) > 0.0)) {
                return r;
            }
            const Real spacing = v.half_diagonal();
            const Real round = numerics().pencil_distance_round * h.distance;
            // How far the point's distance may pass the map's and still lie on the
            // surface the lattice line met (infinite where the lattice does not resolve
            // the slope).
            constexpr Real inf = std::numeric_limits<Real>::infinity();
            if (v.kind == PencilKind::PERSPECTIVE) {
                const Vec3 D = v.raw_direction(v.coord_a(r.i), v.coord_b(r.j));
                const Real length_D = length(D);
                const Real c = std::abs(dot(h.normal, D)) / length_D;
                const Real angle = spacing / length_D;
                r.tolerance = c > angle
                                  ? h.distance * angle * (1.0 + c) / (c - angle) + round
                                  : inf;
            } else {
                const Real c = std::abs(dot(h.normal, v.forward));
                r.tolerance =
                    c > 0.0
                        ? spacing * std::sqrt(std::max<Real>(0.0, 1.0 - c * c)) / c +
                              round
                        : inf;
            }
            // Where the lattice does not resolve the slope the map cannot say.
            if (!std::isfinite(r.tolerance)) {
                return r;
            }
            r.decided = true;
            r.visible = distance <= h.distance + r.tolerance;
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

    Visible visible(const PencilMap& map, const Carrier& carrier, Vec3 point, int cell,
                    std::uint64_t key) {
        Visible out;
        const LookupResult r = lookup(map, point);
        out.covered = r.covered;
        const PencilView& v = map.pencil.views[r.covered ? r.view : 0];
        const Vec3 target = pencil_target(v, point);
        // A segment that crosses a cell that does not lend is the general path's: the
        // map holds what such a cell meets, but not what it lets through.
        bool crosses_unlent = false;
        for (std::size_t k = 0; k < map.unlent_cells.size() && !crosses_unlent; ++k) {
            crosses_unlent = segment_crosses_region(carrier.cell(map.unlent_cells[k]),
                                                    point, target);
        }
        if (r.decided && !crosses_unlent) {
            out.how = Visible::How::LOOKUP;
            out.transmittance = r.visible ? Colour{1.0, 1.0, 1.0} : Colour{};
            return out;
        }
        const int target_cell = v.kind == PencilKind::PERSPECTIVE
                                    ? map.origin_cell[r.covered ? r.view : 0]
                                    : carrier.inside(target);
        out.how = Visible::How::GENERAL;
        out.transmittance =
            general_transmittance(carrier, cell, point, target, target_cell, key);
        return out;
    }

}  // namespace bolt
