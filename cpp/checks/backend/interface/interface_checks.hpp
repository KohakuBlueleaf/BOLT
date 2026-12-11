// The set-up the interface's checks share: the hand-made refinement of a scene's grids and
// the count of pieces that lie across a cut line of their face.
#pragma once

#include "bolt/backend/interface/interface.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/types.hpp"

namespace bolt::interface_checks {

    // The refinement made by hand for the checks: on the floor's top face every leaf under and
    // around (one base cell beyond) the first region standing on it split twice (the 3 x 3
    // base cells at the face's centre where none stands); the whole of the last region's
    // face 1 split once; the base cell (0, 0) of the ceiling's face 2 split three times down
    // one corner.
    inline std::vector<LeafSplit> hand_refinement(const Scene& scene, int n, int K) {
        const Interface itf = build_interface(scene, n, K);
        std::vector<LeafSplit> out;
        int floor = -1, ceiling = -1;
        for (std::size_t r = 0; r < itf.regions.size(); ++r) {
            floor = itf.regions[r].name == "floor" ? static_cast<int>(r) : floor;
            ceiling = itf.regions[r].name == "ceiling" ? static_cast<int>(r) : ceiling;
        }
        if (floor >= 0) {
            const int fi = itf.face_index(floor, 3);
            const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
            int u0 = nu / 2 - 1, u1 = nu / 2 + 1, v0 = nv / 2 - 1, v1 = nv / 2 + 1;
            for (const int pid : itf.face_parts[fi]) {
                const Part& p = itf.parts[pid];
                if (!p.shared || p.cell_b < 0 || itf.regions[p.cell_a == floor ? p.cell_b : p.cell_a].name.rfind("wall", 0) == 0 ||
                    itf.regions[p.cell_a == floor ? p.cell_b : p.cell_a].name == "ceiling") {
                    continue;
                }
                // The base cells of this contact, one more around.
                int a0 = nu, a1 = -1, b0 = nv, b1 = -1;
                for (const PositionPiece& q : itf.pieces) {
                    if (q.cell == floor && q.face == 3 && q.part == pid) {
                        a0 = std::min(a0, q.iu);
                        a1 = std::max(a1, q.iu);
                        b0 = std::min(b0, q.iv);
                        b1 = std::max(b1, q.iv);
                    }
                }
                if (a1 >= 0) {
                    u0 = a0 - 1;
                    u1 = a1 + 1;
                    v0 = b0 - 1;
                    v1 = b1 + 1;
                    break;
                }
            }
            for (int iv = std::max(0, v0); iv <= std::min(nv - 1, v1); ++iv) {
                for (int iu = std::max(0, u0); iu <= std::min(nu - 1, u1); ++iu) {
                    out.push_back({floor, 3, iu, iv, {0, 0, 0}});
                    for (int c = 0; c < 4; ++c) {
                        out.push_back({floor, 3, iu, iv, {1, c % 2, c / 2}});
                    }
                }
            }
        }
        const int last = static_cast<int>(itf.regions.size()) - 1;
        const int fl = itf.face_index(last, 1);
        for (int iv = 0; iv < itf.face_nv[fl]; ++iv) {
            for (int iu = 0; iu < itf.face_nu[fl]; ++iu) {
                out.push_back({last, 1, iu, iv, {0, 0, 0}});
            }
        }
        if (ceiling >= 0) {
            out.push_back({ceiling, 2, 0, 0, {0, 0, 0}});
            out.push_back({ceiling, 2, 0, 0, {1, 0, 0}});
            out.push_back({ceiling, 2, 0, 0, {2, 0, 0}});
        }
        return out;
    }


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
