#include <algorithm>
#include <cmath>

#include "bolt/backend/pencil/visibility_map.hpp"

namespace bolt {

    bool surface_changes(const PencilView& v, const PencilHit& a, int ax, int ay, const PencilHit& b,
                         int bx, int by) {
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
        const Real across = std::max(v.step_a() * length(v.ax), v.step_b() * length(v.ay));
        const Real size = v.kind == PencilKind::PARALLEL ? across : across * std::max(a.distance, b.distance);
        const Vec3 d = pb - pa;
        return std::max(std::abs(dot(a.normal, d)), std::abs(dot(b.normal, d))) > size;
    }

}  // namespace bolt
