#include "glass.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace analytic_detail {

        Real fresnel(Real c, Real nu) {
            const Real sin2_t = (1.0 - c * c) / (nu * nu);
            const Real cos_t = std::sqrt(std::max<Real>(0.0, 1.0 - sin2_t));
            const Real rs = (c - nu * cos_t) / (c + nu * cos_t);
            const Real rp = (nu * c - cos_t) / (nu * c + cos_t);
            return Real(0.5) * (rs * rs + rp * rp);
        }

        Vec3 refract(Vec3 d, Vec3 n, Real eta) {
            const Real ci = -dot(d, n);
            const Real ct = std::sqrt(std::max<Real>(0.0,
                                                     1.0 - eta * eta
                                                             * (1.0 - ci * ci)));
            return eta * d + (eta * ci - ct) * n;
        }

        int chain_length(Real F) {
            if (!(F > 0.0)) {
                return 1;
            }
            return std::max(1, static_cast<int>(std::ceil(
                                   std::log(numerics().sharp_chain_cut_weight) /
                                   std::log(F))));
        }

        void chain_exit(Vec3 q, Vec3 d, Vec3 n, Real radius, Real nu, int h,
                        Vec3* point,
                        Vec3* direction) {
            Vec3 D = refract(d, n, 1.0 / nu);
            Vec3 p = q;
            for (int k = 1;; ++k) {
                // The chord's other end: p is on the sphere about 0 and D points in.
                p = p - (2.0 * dot(p, D)) * D;
                const Vec3 out = (1.0 / radius) * p;
                if (k == h) {
                    *point = p;
                    *direction = refract(D, -1.0 * out, nu);
                    return;
                }
                D = D - (2.0 * dot(D, out)) * out;
            }
        }

    }  // namespace analytic_detail

}  // namespace bolt
