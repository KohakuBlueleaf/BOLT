#include "bolt/backend/carry/transmittance.hpp"

#include <algorithm>

namespace bolt {

    namespace {

        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

        // What a cell lets through of the segment: a cell that gives no transmit
        // blocks.
        Colour transmit(const UnifiedCell& cell, const LineSegment& segment) {
            return cell.rays.transmit ? cell.rays.transmit(segment) : Colour{};
        }

    }  // namespace

    Colour segment_transmittance(const Carrier& carrier, int e, const LineSegment& leaving, Vec3 target,
                                 int target_cell, std::uint64_t key) {
        const UnifiedCell& E = carrier.cell(e);
        Colour T{1.0, 1.0, 1.0};
        if (leaving.face < 0) {
            return T * transmit(E, leaving);
        }
        const Vec3 exit_local = E.geometry.faces[static_cast<std::size_t>(leaving.face)].point(leaving.st);
        T = T * transmit(E, leaving);
        Vec3 pos = E.placement.to_world(exit_local);
        const Vec3 start = E.placement.to_world(leaving.origin);
        const Vec3 dir = normalize(target - start);
        const Real full = length(target - start);
        Across x = carrier.across(e, leaving.face, pos, key);
        int skip = e;
        // Every cell the segment crosses is one entry and one exit, so the count of
        // cells bounds the loop.
        for (int guard = 0; guard <= 2 * carrier.count(); ++guard) {
            if (x.cell < 0) {
                CarrierHit h;
                const Real remaining = length(target - pos);
                if (!carrier.first_region(pos, dir, skip, key, &h) ||
                    (h.cell != target_cell && h.distance >= remaining)) {
                    return T;
                }
                x = {h.cell, h.face, h.st};
                pos = h.point;
            }
            const UnifiedCell& C = carrier.cell(x.cell);
            if (x.cell == target_cell) {
                // A face light ends at entry. A target strictly inside the region still
                // has a final chord: transmit the whole segment, without an exit face.
                if (carrier.inside(target) == target_cell) {
                    const LineSegment last{
                        C.placement.to_local(start), C.placement.to_local_direction(dir), full, -1, {}};
                    return T * transmit(C, last);
                }
                return T;
            }
            const Vec3 o = C.placement.to_local(pos);
            const Vec3 d = C.placement.to_local_direction(dir);
            RayExit ex;
            if (!ray_exit(C.geometry, o, d, ex)) {
                return {};
            }
            const LineSegment sg{C.placement.to_local(start), d, full, ex.face, ex.st};
            T = T * transmit(C, sg);
            if (largest(T) <= 0.0) {
                return T;
            }
            pos = C.placement.to_world(ex.point);
            const int left = x.cell;
            x = carrier.across(left, ex.face, pos, key);
            skip = left;
        }
        return {};
    }

}  // namespace bolt
