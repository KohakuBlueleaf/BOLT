#include "inside_length.hpp"

#include <algorithm>

namespace bolt {

    namespace medium_detail {

        Real inside_length(const CellGeometry& geometry, const LineSegment& s) {
            Real t0 = 0.0, t1 = s.length;
            for (const FaceGeometry& f : geometry.faces) {
                const Vec3 m = f.normal();
                const Real height = dot(s.origin - f.origin, m);
                const Real rate = dot(s.direction, m);
                if (rate == 0.0) {
                    if (height >= 0.0) {
                        return 0.0;
                    }
                    continue;
                }
                const Real t = -height / rate;
                if (rate > 0.0) {
                    t1 = std::min(t1, t);
                } else {
                    t0 = std::max(t0, t);
                }
            }
            return t1 > t0 ? t1 - t0 : Real(0.0);
        }

    }  // namespace medium_detail

}  // namespace bolt
