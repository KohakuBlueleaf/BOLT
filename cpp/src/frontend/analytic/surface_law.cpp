#include "surface_law.hpp"

#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/gltf.hpp"

namespace bolt {

    namespace analytic_detail {

        LawKind law_of(const Material& m) {
            if (m.emitted.x != 0.0 || m.emitted.y != 0.0 || m.emitted.z != 0.0) {
                throw std::invalid_argument(
                    "analytic: a surface that emits is the emitter kind's");
            }
            if (m.base_texture >= 0) {
                throw std::invalid_argument(
                    "analytic: a texture needs the point's uv, which a formula's "
                    "surface "
                    "does not give");
            }
            if (m.mirror) {
                return LawKind::MIRROR;
            }
            return m.gltf ? LawKind::ROUGH : LawKind::LAMBERT;
        }

        LineDraw smooth_draw(const Material& m, LawKind kind, const Frame& side,
                             Vec3 wo,
                             Vec3 origin, Vec2 u) {
            LineDraw d;
            d.origin = origin;
            if (kind == LawKind::ROUGH) {
                const std::uint64_t seed = pack_real(wo.x) ^ mix64(pack_real(wo.y));
                const Real lobe = keyed_uniform(pack_real(u.x), pack_real(u.y),
                                                seed, PURPOSE_LOBE);
                const LawSample s = rough_sample(m, side, wo, lobe, u);
                d.direction = s.direction;
                d.weight = s.weight;
                d.density = s.pdf;
                return d;
            }
            d.direction = square_direction(side, u);
            d.weight = m.rho;
            d.density = dot(d.direction, side.m) / PI;
            return d;
        }

        void smooth_response(const Material& m, LawKind kind, const Frame& side,
                             Vec3 wo,
                             Vec3 wi, Colour* value, Real* density) {
            const Real cosine = dot(wi, side.m);
            if (kind == LawKind::ROUGH) {
                const LawResponse r = rough_response(m, side, wo, wi);
                *value = cosine > 0.0 ? cosine * r.f : Colour{};
                *density = r.pdf;
                return;
            }
            if (cosine > 0.0) {
                *value = (cosine / PI) * m.rho;
                *density = cosine / PI;
            } else {
                *value = Colour{};
                *density = 0.0;
            }
        }

    }  // namespace analytic_detail

}  // namespace bolt
