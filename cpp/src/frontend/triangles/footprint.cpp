#include "bolt/frontend/triangles/footprint.hpp"

#include "bolt/geometry/region.hpp"

namespace bolt {

    std::vector<ConvexSet> footprints(const std::vector<Piece>& pieces, const Region& region) {
        std::vector<ConvexSet> out(static_cast<std::size_t>(region.face_count()));
        for (const Piece& pc : pieces) {
            if (pc.face < 0) {
                continue;
            }
            Polygon p = counter_clockwise({pc.st[0], pc.st[1], pc.st[2]});
            if (signed_area(p) > 0.0) {
                out[static_cast<std::size_t>(pc.face)].push_back(std::move(p));
            }
        }
        for (int f = 0; f < region.face_count(); ++f) {
            ConvexSet& set = out[static_cast<std::size_t>(f)];
            if (!set.empty()) {
                set = intersect(set, ConvexSet{face_polygon_st(region, f)});
            }
        }
        return out;
    }

}  // namespace bolt
