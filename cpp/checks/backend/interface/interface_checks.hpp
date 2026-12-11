// The set-up the interface's checks share: the count of pieces that lie across a cut line of
// their face.
#pragma once

#include "bolt/backend/interface/interface.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/types.hpp"

namespace bolt::interface_checks {

    // Pieces with points on both sides of one of their face's cut lines inside its stretch
    // (each piece's polygons clipped to the stretch, then to the two sides, both of area
    // above 1e-12 of the polygon): must be none.
    inline long across_cuts(const Interface& itf, long& lines) {
        long bad = 0;
        lines = 0;
        for (const auto& c : itf.face_cuts) {
            lines += static_cast<long>(c.size());
        }
        for (const PositionPiece& p : itf.pieces) {
            for (const FaceCut& l : itf.face_cuts[itf.face_index(p.cell, p.face)]) {
                const Vec2 dir = l.b - l.a;
                bool both = false;
                for (const Polygon& poly : p.polygons) {
                    const Polygon q = clip(clip(poly, HalfPlane{dir, l.a}),
                                           HalfPlane{-1.0 * dir, l.b});
                    if (q.empty()) {
                        continue;
                    }
                    const Real a = area(poly);
                    both = both || (area(clip(q, l.line)) > numerics().check_cut_side_area * a &&
                                    area(clip(q, l.line.flipped())) >
                                        numerics().check_cut_side_area * a);
                }
                bad += both ? 1 : 0;
            }
        }
        return bad;
    }


}  // namespace bolt::interface_checks
