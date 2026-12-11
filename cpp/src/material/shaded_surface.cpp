#include "bolt/material/shaded_surface.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/squares.hpp"

namespace bolt {

    Vec3 turned_to(Vec3 n_g, Vec3 n) {
        return dot(n, n_g) < 0.0 ? -1.0 * n : n;
    }

    Frame frame_about_normal(Vec3 n) {
        const Vec3 helper = std::abs(n.x) < 0.5 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        const Vec3 t1 = normalize(cross(helper, n));
        return {t1, cross(n, t1), n};
    }

    Real shading_ratio(Vec3 n_g, Vec3 n_s, Vec3 w) {
        const Real g = dot(n_g, w), s = dot(n_s, w);
        return g > 0.0 && s > 0.0 ? s / g : Real(0.0);
    }

    Real shading_cosines(Vec3 n_g, Vec3 n_s, Vec3 wo, Vec3 wi) {
        const Real qo = shading_ratio(n_g, n_s, wo), qi = shading_ratio(n_g, n_s, wi);
        return qo > 0.0 && qi > 0.0 ? std::min(qo, qi) : Real(0.0);
    }

    Real shading_scale(Vec3 n_g, Vec3 n_s, Vec3 wo, Vec3 wi) {
        const Real qo = shading_ratio(n_g, n_s, wo), qi = shading_ratio(n_g, n_s, wi);
        return qo > 0.0 && qi > 0.0 ? std::min<Real>(1.0, qo / qi) : Real(0.0);
    }

    LawResponse shaded_response(const Material& base, const Frame& shading, Vec3 n_g, Vec3 wo,
                                Vec3 wi) {
        LawResponse r;
        const Real co = dot(shading.m, wo), ci = dot(shading.m, wi);
        if (base.gltf) {
            r = rough_response(base, shading, wo, wi);
        } else if (co > 0.0 && ci > 0.0) {
            r.f = (1.0 / PI) * base.rho;
            r.pdf = ci / PI;
        }
        const Real k = shading_cosines(n_g, shading.m, wo, wi);
        r.f = k * r.f;
        return r;
    }

    LawSample shaded_sample(const Material& base, const Frame& shading, Vec3 n_g, Vec3 wo,
                            Real u_lobe, Vec2 u) {
        LawSample out;
        if (!(dot(shading.m, wo) > 0.0)) {
            return out;
        }
        if (base.gltf) {
            out = rough_sample(base, shading, wo, u_lobe, u);
        } else {
            out.direction = square_direction(shading, u);
            out.pdf = dot(shading.m, out.direction) / PI;
            out.weight = base.rho;
        }
        const Real scale = shading_scale(n_g, shading.m, wo, out.direction);
        out.weight = scale * out.weight;
        return out;
    }

}  // namespace bolt
