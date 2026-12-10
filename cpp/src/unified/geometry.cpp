#include "bolt/unified/geometry.hpp"

#include <limits>

namespace bolt {

    bool ray_exit(const CellGeometry& geometry, Vec3 o, Vec3 d, RayExit& out) {
        bool found = false;
        Real best = std::numeric_limits<Real>::infinity();
        for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
            const FaceGeometry& face = geometry.faces[f];
            const Vec3 m = face.normal();
            const Real dn = dot(d, m);
            if (!(dn > 0.0)) {
                continue;
            }
            const Real t = dot(face.origin - o, m) / dn;
            if (t < best) {
                best = t;
                out.distance = t;
                out.face = static_cast<int>(f);
                found = true;
            }
        }
        if (found) {
            const FaceGeometry& face =
                geometry.faces[static_cast<std::size_t>(out.face)];
            out.point = o + out.distance * d;
            out.st = face.coords(out.point);
        }
        return found;
    }

}  // namespace bolt
