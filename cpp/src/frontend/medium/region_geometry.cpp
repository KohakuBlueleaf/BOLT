#include "region_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/geometry/region.hpp"

namespace bolt {

    namespace medium_detail {

        CellGeometry region_geometry(const Region& region, int n, int K) {
            if (n < 1 || K < 1) {
                throw std::invalid_argument(
                    "medium cell: n and K are counts of 1 or more");
            }
            CellGeometry g;
            g.K = K;
            Real longest = 0.0;
            for (int f = 0; f < region.face_count(); ++f) {
                const RegionFace rf = region.face(f);
                longest = std::max({longest, length(rf.eu), length(rf.ev)});
            }
            const Real side = longest / static_cast<Real>(n);
            for (int f = 0; f < region.face_count(); ++f) {
                const RegionFace rf = region.face(f);
                FaceGeometry face;
                face.origin = rf.origin - region.centre;
                face.eu = rf.eu;
                face.ev = rf.ev;
                face.hand = dot(cross(rf.eu, rf.ev), rf.normal) >= 0.0 ? 1 : -1;
                face.polygon = face_polygon_st(region, f);
                face.grid.nu =
                    std::max(1, static_cast<int>(std::lround(length(rf.eu) / side)));
                face.grid.nv =
                    std::max(1, static_cast<int>(std::lround(length(rf.ev) / side)));
                g.faces.push_back(std::move(face));
            }
            return g;
        }

    }  // namespace medium_detail

}  // namespace bolt
