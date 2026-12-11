#include "bolt/material/dielectric.hpp"

#include <algorithm>
#include <cmath>

namespace bolt {

    Real fresnel_dielectric(Real cos_i, Real n_i, Real n_t) {
        const Real sin_t2 = (1.0 - cos_i * cos_i) * (n_i * n_i) / (n_t * n_t);
        if (sin_t2 > 1.0) {
            return 1.0;
        }
        const Real cos_t = std::sqrt(1.0 - sin_t2);
        const Real rs = (n_i * cos_i - n_t * cos_t) / (n_i * cos_i + n_t * cos_t);
        const Real rp = (n_t * cos_i - n_i * cos_t) / (n_t * cos_i + n_i * cos_t);
        return 0.5 * (rs * rs + rp * rp);
    }

    DielectricInterface dielectric_interface(Vec3 d, Vec3 n, Real n_i, Real n_t) {
        DielectricInterface out;
        const Real cos_i = -dot(d, n);
        out.reflected = d + (2.0 * cos_i) * n;
        const Real eta = n_t / n_i;
        const Real sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta);
        if (sin_t2 > 1.0) {
            out.total = true;
            out.fresnel = 1.0;
            return out;
        }
        const Real cos_t = std::sqrt(1.0 - sin_t2);
        out.fresnel = fresnel_dielectric(cos_i, n_i, n_t);
        out.refracted = normalize((1.0 / eta) * d + (cos_i / eta - cos_t) * n);
        return out;
    }

    bool is_smooth_dielectric(const Material& m) {
        return m.gltf && m.transmission == 1.0 && m.roughness == 0.0 && m.metallic == 0.0;
    }

    Colour volume_factor(const Material& m, Real length) {
        return {std::exp(-m.attenuation.x * length), std::exp(-m.attenuation.y * length),
                std::exp(-m.attenuation.z * length)};
    }

    Colour refraction_weight(const Material& m, Real n_i, Real n_t, bool radiance) {
        const Real k = radiance ? (n_i / n_t) * (n_i / n_t) : Real(1.0);
        return {k * std::sqrt(m.rho.x), k * std::sqrt(m.rho.y), k * std::sqrt(m.rho.z)};
    }

}  // namespace bolt
