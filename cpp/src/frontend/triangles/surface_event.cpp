#include "surface_event.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/material/normal_map.hpp"
#include "bolt/material/shaded_surface.hpp"
#include "bolt/scene/base_colour.hpp"
#include "texture_channel.hpp"

namespace bolt {

    namespace detail {

        namespace {

            // The fixed point of the handle's direction components: [-1, 1] on 32 bits (2^31 steps).
            constexpr Real FIXED_ONE = 2147483648.0;

            std::uint64_t quantise(Real x) {
                const Real clamped = std::clamp<Real>(x, -1.0, 1.0);
                return static_cast<std::uint64_t>(
                    std::llround((clamped + 1.0) * 0.5 * FIXED_ONE));
            }
            // A barycentric coordinate lies in [0, 1] up to rounding: [-1, 2] on 32 bits.
            std::uint64_t quantise_barycentric(Real b) {
                const Real clamped = std::clamp<Real>(b, -1.0, 2.0);
                return static_cast<std::uint64_t>(
                    std::llround((clamped + 1.0) / 3.0 * FIXED_ONE));
            }
            Real dequantise_barycentric(std::uint64_t q) {
                return static_cast<Real>(q) / FIXED_ONE * 3.0 - 1.0;
            }

            Real dequantise(std::uint64_t q) {
                return static_cast<Real>(q) / FIXED_ONE * 2.0 - 1.0;
            }

            std::uint64_t bits(Real r) {
                std::uint64_t w = 0;
                std::memcpy(&w, &r, sizeof(Real));
                return w;
            }

            // The barycentric weights (of corners 1 and 2) of the point x of the plane of
            // the triangle p.
            Vec2 barycentric(const std::array<Vec3, 3>& p, Vec3 x) {
                const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0], r = x - p[0];
                const Real d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2);
                const Real r1 = dot(r, e1), r2 = dot(r, e2);
                const Real det = d11 * d22 - d12 * d12;
                return {(r1 * d22 - r2 * d12) / det, (r2 * d11 - r1 * d12) / det};
            }

            // The material's base colour at the point (the scene's texture where it has
            // one): the one place the kind asks it.
            Colour base_of(const Scene& scene, const RegionContent& content,
                           const Piece& pc, Vec3 point) {
                const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                if (m.base_texture < 0) {
                    return m.rho;
                }
                const Triangle& t = scene.triangles[static_cast<std::size_t>(pc.triangle)];
                const Vec2 b = barycentric(t.p, point + content.origin());
                return base_colour(scene, pc.triangle, {Real(1.0 - b.x - b.y), b.x, b.y});
            }

            // The channels' positive part: the law's terms are non-negative, a negative
            // value is rounding of a difference of two of them.
            Colour positive(Colour c) {
                return {std::max<Real>(0.0, c.x), std::max<Real>(0.0, c.y),
                        std::max<Real>(0.0, c.z)};
            }

            // The diffuse base f_d(wo, wi) of the metallic-roughness law (the header).
            Colour diffuse_base(const Material& m, const Frame& side, Vec3 wo, Vec3 wi) {
                Material dielectric = m;
                dielectric.metallic = 0.0;
                Material bare = dielectric;
                bare.rho = Colour{};
                const Colour with = rough_response(dielectric, side, wo, wi).f;
                const Colour without = rough_response(bare, side, wo, wi).f;
                return (1.0 - m.metallic) * positive(with - without);
            }

        }  // namespace

        SurfaceKind surface_kind(const Material& m) {
            if (m.gltf && m.transmission > 0.0) {
                if (is_smooth_dielectric(m)) {
                    return SurfaceKind::GLASS;
                }
                if (is_rough_dielectric(m)) {
                    return SurfaceKind::FROSTED;
                }
                throw std::invalid_argument(
                    "a transmitting surface that is neither the smooth nor the frosted "
                    "dielectric is not built");
            }
            return m.gltf ? SurfaceKind::ROUGH
                          : (m.mirror ? SurfaceKind::MIRROR : SurfaceKind::LAMBERT);
        }

        bool transmits(SurfaceKind kind) {
            return kind == SurfaceKind::GLASS || kind == SurfaceKind::FROSTED;
        }

        int ray_line_count(SurfaceKind kind) {
            switch (kind) {
                case SurfaceKind::LAMBERT:
                    return 0;
                case SurfaceKind::GLASS:
                    return 2;
                default:
                    return 1;
            }
        }

        LineLayout line_layout(const Material& m) {
            LineLayout l;
            const SurfaceKind kind = surface_kind(m);
            if (m.coat.present() && kind != SurfaceKind::LAMBERT && kind != SurfaceKind::ROUGH) {
                throw std::invalid_argument(
                    "a clear coat over a mirror or a dielectric is not built");
            }
            l.base = ray_line_count(kind);
            l.coat = m.coat.present();
            l.straight = m.opacity.partial();
            int next = l.base;
            if (l.coat) {
                l.coat_index = next++;
            }
            if (l.straight) {
                l.straight_index = next++;
            }
            l.n = next;
            return l;
        }

        int event_lines(const Material& m) {
            return line_layout(m).n;
        }

        namespace {

            // The texture coordinates of the point of a piece (the parent's, by its barycentrics).
            Vec2 uv_at(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point) {
                const Triangle& t = scene.triangles[static_cast<std::size_t>(pc.triangle)];
                const Vec2 b = barycentric(t.p, point + origin);
                return (1.0 - b.x - b.y) * t.uv[0] + b.x * t.uv[1] + b.y * t.uv[2];
            }

            // The clear coat of a material at a point: its factor and roughness, each times
            // its texture's channel there.
            Coat coat_of(const Scene& scene, const Material& m, const Piece& pc, Vec3 origin,
                         Vec3 point) {
                Coat c{m.coat.factor, m.coat.roughness};
                if (m.coat.factor_texture >= 0 || m.coat.roughness_texture >= 0) {
                    const Vec2 uv = uv_at(scene, pc, origin, point);
                    if (m.coat.factor_texture >= 0) {
                        c.factor *= texture_channel(
                            scene.textures[static_cast<std::size_t>(m.coat.factor_texture)], uv,
                            Channel::RED);
                    }
                    if (m.coat.roughness_texture >= 0) {
                        c.roughness *= texture_channel(
                            scene.textures[static_cast<std::size_t>(m.coat.roughness_texture)],
                            uv, Channel::GREEN);
                    }
                }
                return c;
            }

            // The shading normal of a point (13.4, 13.7), in the front's orientation: the
            // interpolated vertex normal where the triangle is smooth, carried through the
            // material's normal map where it has one. `front` the triangle's front normal. False
            // where the triangle is flat and has no map, or where the result is the front
            // normal itself (a flat map, no frame): the point has no shading normal and its
            // event is the unshaded one, bit for bit.
            bool shading_normal_at(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point,
                                   Vec3 front, Vec3* out) {
                const Triangle& t = scene.triangles[static_cast<std::size_t>(pc.triangle)];
                const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                if (!t.smooth() && !m.normal.present()) {
                    return false;
                }
                const Vec2 b = barycentric(t.p, point + origin);
                const Real w0 = 1.0 - b.x - b.y;
                Vec3 n = front;
                if (t.smooth()) {
                    n = normalize(w0 * t.normal[0] + b.x * t.normal[1] + b.y * t.normal[2]);
                }
                if (m.normal.present()) {
                    const Vec2 uv = w0 * t.uv[0] + b.x * t.uv[1] + b.y * t.uv[2];
                    const Vec3 tangent =
                        w0 * t.tangent[0] + b.x * t.tangent[1] + b.y * t.tangent[2];
                    const Real sign = w0 * t.tangent_w[0] + b.x * t.tangent_w[1] +
                                      b.y * t.tangent_w[2];
                    const Texture& tex = scene.textures[static_cast<std::size_t>(m.normal.texture)];
                    const Colour texel{texture_channel(tex, uv, Channel::RED),
                                       texture_channel(tex, uv, Channel::GREEN),
                                       texture_channel(tex, uv, Channel::BLUE)};
                    n = mapped_normal(tangent_frame(n, tangent, sign, t.p, t.uv), texel,
                                      m.normal.scale);
                }
                *out = n;
                return n.x != front.x || n.y != front.y || n.z != front.z;
            }

        }  // namespace

        Real surface_cover(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point,
                           bool back) {
            const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
            const bool dead = back && !scene.triangles[static_cast<std::size_t>(pc.triangle)].two_sided &&
                              !transmits(surface_kind(m));
            return dead ? 0.0 : coverage_at(scene, pc, origin, point);
        }

        Real coverage_at(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point) {
            const OpacityLaw& law = scene.materials[static_cast<std::size_t>(pc.material)].opacity;
            if (!law.partial()) {
                return 1.0;
            }
            Real alpha = law.factor;
            if (law.texture >= 0) {
                alpha = surface_alpha(
                    law, texture_channel(scene.textures[static_cast<std::size_t>(law.texture)],
                                         uv_at(scene, pc, origin, point), Channel::ALPHA));
            }
            return coverage(law, alpha);
        }

        Handle pack_surface(const Piece& pc, int piece, bool back, Vec3 point, Vec3 along,
                            bool radiance, Real inside_length) {
            const Vec2 b = barycentric(pc.p, point);
            Handle h;
            h.word[0] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(piece)) |
                        (back ? (std::uint64_t(1) << 32) : 0);
            const std::uint64_t arrival =
                (quantise(dot(along, pc.frame.t1)) << 32) | quantise(dot(along, pc.frame.t2));
            if (!pc.two_sided) {
                std::memcpy(&h.word[1], &b.x, sizeof(Real));
                std::memcpy(&h.word[2], &b.y, sizeof(Real));
                h.word[3] = arrival;
                return h;
            }
            h.word[0] |= radiance ? (std::uint64_t(1) << 33) : 0;
            h.word[1] = (quantise_barycentric(b.x) << 32) | quantise_barycentric(b.y);
            h.word[2] = arrival;
            std::memcpy(&h.word[3], &inside_length, sizeof(Real));
            return h;
        }

        int piece_of(const Handle& handle) {
            return static_cast<int>(static_cast<std::uint32_t>(handle.word[0]));
        }

        MetSurface met_surface(const Scene& scene, const RegionContent& content,
                               const Handle& handle) {
            MetSurface s;
            s.piece = piece_of(handle);
            s.back = ((handle.word[0] >> 32) & 1u) != 0;
            const Piece& pc = content.pieces()[static_cast<std::size_t>(s.piece)];
            Vec2 b;
            std::uint64_t arrival = handle.word[3];
            if (!pc.two_sided) {
                std::memcpy(&b.x, &handle.word[1], sizeof(Real));
                std::memcpy(&b.y, &handle.word[2], sizeof(Real));
            } else {
                b = {dequantise_barycentric(handle.word[1] >> 32),
                     dequantise_barycentric(handle.word[1] & 0xffffffffu)};
                arrival = handle.word[2];
                s.radiance = ((handle.word[0] >> 33) & 1u) != 0;
                std::memcpy(&s.inside_length, &handle.word[3], sizeof(Real));
            }
            s.point = pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]);
            const Real a = dequantise(arrival >> 32),
                       c = dequantise(arrival & 0xffffffffu);
            const Real z = std::sqrt(std::max<Real>(0.0, 1.0 - a * a - c * c));
            s.front = pc.frame;
            s.along = a * pc.frame.t1 + c * pc.frame.t2 + (s.back ? z : -z) * pc.frame.m;
            s.side = side_frame(pc.frame, s.back);
            s.material = scene.materials[static_cast<std::size_t>(pc.material)];
            s.material.rho = base_of(scene, content, pc, s.point);
            s.kind = surface_kind(s.material);
            s.layout = line_layout(s.material);
            const Real cover = coverage_at(scene, pc, content.origin(), s.point);
            const bool dead = s.back && !scene.triangles[static_cast<std::size_t>(pc.triangle)].two_sided &&
                              !transmits(s.kind);
            s.cover = dead ? 0.0 : cover;
            s.pass = s.layout.straight ? 1.0 - cover : 0.0;
            if (s.layout.coat) {
                s.coat = coat_of(scene, scene.materials[static_cast<std::size_t>(pc.material)], pc,
                                 content.origin(), s.point);
            }
            // A shading normal (smooth triangle, normal map) gives the law its frame. A dielectric's
            // facets are in the front's orientation (air above, glass below, whichever side the
            // line met); an opaque surface's in the orientation of the side met.
            s.law = s.side;
            Vec3 shading;
            if (shading_normal_at(scene, pc, content.origin(), s.point, pc.frame.m, &shading)) {
                s.shaded = true;
                if (transmits(s.kind)) {
                    s.facets = surface_facets(pc.frame.m, turned_to(pc.frame.m, shading));
                    s.law = frame_about_normal(s.back ? -1.0 * s.facets.n_s : s.facets.n_s);
                } else {
                    s.law = frame_about_normal(turned_to(s.side.m, shading));
                    s.facets = surface_facets(s.side.m, s.law.m);
                }
            }
            return s;
        }

        namespace {

        // The surface's own line i (< the base's ray lines, else its field-law line).
        LineDraw own_line(const MetSurface& s, const Handle& handle, int i, Vec2 u,
                          Vec3 along) {
            LineDraw d;
            d.origin = s.point;
            const Vec3 n = s.law.m;
            const auto cosine_draw = [&] {
                d.direction = s.shaded ? lambert_direction(s.law, false, u)
                                       : lambert_direction(s.front, s.back, u);
                d.density = dot(d.direction, n) / PI;
            };
            switch (s.kind) {
                case SurfaceKind::LAMBERT:
                    cosine_draw();
                    d.weight = s.material.rho;
                    return d;
                case SurfaceKind::MIRROR:
                    if (i == 0) {
                        d.direction = along - (2.0 * dot(along, n)) * n;
                        d.weight = s.material.rho;
                        d.density = 1.0;
                    } else {
                        cosine_draw();
                    }
                    return d;
                case SurfaceKind::GLASS: {
                    const bool inside = s.back;
                    const Real ior = s.material.ior;
                    const DielectricInterface di = dielectric_interface(
                        s.along, n, inside ? ior : 1.0, inside ? 1.0 : ior);
                    const Colour volume = inside ? volume_factor(s.material, s.inside_length)
                                                 : Colour{1.0, 1.0, 1.0};
                    d.density = 1.0;
                    if (i == 0) {
                        d.direction = di.reflected;
                        d.weight = di.fresnel * volume;
                    } else if (i == 1) {
                        d.direction = di.total ? di.reflected : di.refracted;
                        if (!di.total) {
                            d.weight = ((1.0 - di.fresnel) *
                                        refraction_weight(s.material, inside ? ior : 1.0,
                                                          inside ? 1.0 : ior, s.radiance)) *
                                       volume;
                        }
                    } else {
                        cosine_draw();
                    }
                    return d;
                }
                case SurfaceKind::FROSTED: {
                    if (i != 0) {
                        cosine_draw();
                        return d;
                    }
                    const Real branch =
                        keyed_uniform(handle.word[0], bits(u.x), bits(u.y), PURPOSE_LOBE);
                    const LawSample draw = rough_dielectric_sample(
                        s.material, s.law, s.back, -1.0 * s.along, branch, u, s.radiance);
                    d.direction = draw.direction;
                    d.density = draw.pdf;
                    d.weight = draw.weight * (s.back ? volume_factor(s.material, s.inside_length)
                                                     : Colour{1.0, 1.0, 1.0});
                    return d;
                }
                case SurfaceKind::ROUGH: {
                    const Vec3 wo = -1.0 * along;
                    if (i == 0) {
                        const Real lobe =
                            keyed_uniform(handle.word[0], bits(u.x), bits(u.y), PURPOSE_LOBE);
                        const LawSample draw =
                            rough_sample(s.material, s.law, wo, lobe, u);
                        d.direction = draw.direction;
                        d.density = draw.pdf;
                        if (draw.pdf > 0.0) {
                            const Real cosine = dot(draw.direction, n);
                            d.weight = positive(
                                draw.weight -
                                (cosine / draw.pdf) *
                                    diffuse_base(s.material, s.law, wo, draw.direction));
                        }
                        return d;
                    }
                    cosine_draw();
                    if (dot(d.direction, n) > 0.0) {
                        d.weight = PI * diffuse_base(s.material, s.law, wo, d.direction);
                    }
                    return d;
                }
            }
            return d;
        }

        }  // namespace

        // The line i of a dielectric at a shaded point (13.4, "Dielectrics"): the photon walk in
        // the sawtooth with the base's event at the mapped facet: the glass's two branches (line
        // 0 the reflection, line 1 the refraction) or the frosted lobe's draw.
        LineDraw shaded_dielectric_line(const MetSurface& s, const Handle& handle, int i, Vec2 u) {
            LineDraw d;
            d.origin = s.point;
            d.density = 1.0;
            const Real ior = s.material.ior;
            const Colour volume = s.back ? volume_factor(s.material, s.inside_length)
                                         : Colour{1.0, 1.0, 1.0};
            const FacetLaw law = [&](Vec3 travel, Vec3 normal, bool from_glass) {
                const Vec3 n = from_glass ? -1.0 * normal : normal;
                FacetEvent e{travel, Colour{}};
                if (s.kind == SurfaceKind::GLASS) {
                    const DielectricInterface di = dielectric_interface(
                        travel, n, from_glass ? ior : 1.0, from_glass ? 1.0 : ior);
                    if (i == 0) {
                        e.direction = di.reflected;
                        e.weight = Colour{di.fresnel, di.fresnel, di.fresnel};
                    } else {
                        e.direction = di.total ? di.reflected : di.refracted;
                        if (!di.total) {
                            e.weight = (1.0 - di.fresnel) *
                                       refraction_weight(s.material, from_glass ? ior : 1.0,
                                                         from_glass ? 1.0 : ior, s.radiance);
                        }
                    }
                } else {
                    const Real branch =
                        keyed_uniform(handle.word[0], bits(u.x), bits(u.y), PURPOSE_LOBE);
                    const LawSample draw = rough_dielectric_sample(
                        s.material, frame_about_normal(n), from_glass, -1.0 * travel, branch, u,
                        s.radiance);
                    e.direction = draw.direction;
                    e.weight = draw.weight;
                    d.density = draw.pdf;
                }
                return e;
            };
            const Real x0 = keyed_uniform(handle.word[0], bits(u.x), bits(u.y), PURPOSE_BRANCH);
            const FacetWalk w = facet_walk(s.facets, s.along, s.back, x0, law);
            d.direction = w.direction;
            d.weight = volume * w.weight;
            return d;
        }

        LineDraw surface_line(const MetSurface& s, const Handle& handle, int i, Vec2 u) {
            const LineLayout& L = s.layout;
            if (s.shaded && transmits(s.kind) && !s.facets.flat && i < L.base) {
                if (s.facets.closed) {
                    LineDraw d;
                    d.origin = s.point;
                    d.direction = s.along;
                    d.density = 1.0;
                    return d;
                }
                LineDraw d = shaded_dielectric_line(s, handle, i, u);
                d.weight = s.cover * d.weight;
                return d;
            }
            // The law's normal: the shading normal where the point has one (13.4), else the side's.
            const Vec3 n = s.law.m;
            const Vec3 wo = -1.0 * s.along;
            if (L.straight && i == L.straight_index) {
                // The pass: the line goes on, untouched, with the share the surface leaves.
                LineDraw d;
                d.origin = s.point;
                d.direction = s.along;
                d.weight = Colour{s.pass, s.pass, s.pass};
                d.density = 1.0;
                return d;
            }
            // A shaded point: the facet the line's viewer sees first and a point of it; the base
            // law is drawn from the direction that facet shows, the draw followed through the
            // geometry (13.4).
            FacetStart start{wo, 0.0};
            if (s.shaded) {
                start = facet_start(s.facets, wo,
                                    keyed_uniform(handle.word[0], bits(u.x), bits(u.y), PURPOSE_BRANCH));
            }
            const Vec3 view = start.view;
            LineDraw d;
            BasePdf pdf;
            if (L.coat && i == L.coat_index) {
                d.origin = s.point;
                const LawSample draw = coat_lobe_sample(s.coat, s.law, view, u);
                d.direction = draw.direction;
                d.density = draw.pdf;
                d.weight = s.cover * draw.weight;
                pdf = [&](Vec3 a, Vec3 b) { return coat_lobe(s.coat, s.law, a, b).pdf; };
            } else {
                const int base_line = i == L.n ? L.base : i;
                d = own_line(s, handle, base_line, u, -1.0 * view);
                Real scale = s.cover;
                if (L.coat && dot(d.direction, n) > 0.0) {
                    scale *= coat_attenuation(s.coat, dot(view, n), dot(d.direction, n));
                }
                d.weight = scale * d.weight;
                if (s.kind == SurfaceKind::ROUGH && base_line == 0) {
                    pdf = [&](Vec3 a, Vec3 b) { return rough_response(s.material, s.law, a, b).pdf; };
                } else if (s.kind != SurfaceKind::MIRROR || base_line != 0) {
                    pdf = [&](Vec3 a, Vec3 b) {
                        return dot(n, a) > 0.0 && dot(n, b) > 0.0 ? dot(n, b) / PI : Real(0.0);
                    };
                }
            }
            if (s.shaded) {
                Vec3 wi;
                const bool valid = facet_exit(s.facets, start, d.direction, &wi);
                d.direction = wi;
                if (!valid) {
                    d.weight = Colour{};
                }
                if (pdf) {
                    d.density = facets_density(s.facets, wo, wi, pdf);
                }
            }
            return d;
        }

        KernelValue surface_kernel(const MetSurface& s, const RegionContent& content,
                                   const Toward& to) {
            KernelValue k;
            const Vec3 p = s.point;
            const Vec3 w = to.is_point ? normalize(to.where - p) : to.where;
            if (s.shaded) {
                // The mapped facet's field-law part, F cos_g (13.4): the base's smooth part (with
                // the coat's attenuation) at the directions the facets show.
                const Vec3 n = s.law.m;
                const Real cos_g = dot(s.side.m, w);
                if (cos_g > 0.0 && (s.kind == SurfaceKind::LAMBERT || s.kind == SurfaceKind::ROUGH)) {
                    const BaseF smooth = [&](Vec3 a, Vec3 b) {
                        if (!(dot(n, a) > 0.0) || !(dot(n, b) > 0.0)) {
                            return Colour{};
                        }
                        Colour f = s.kind == SurfaceKind::LAMBERT
                                       ? (1.0 / PI) * s.material.rho
                                       : diffuse_base(s.material, s.law, a, b);
                        if (s.layout.coat) {
                            f = coat_attenuation(s.coat, dot(a, n), dot(b, n)) * f;
                        }
                        return f;
                    };
                    const Vec3 wo = -1.0 * s.along;
                    k.value = (s.cover * cos_g) * facets_response(s.facets, wo, w, smooth);
                    k.density = facets_density(s.facets, wo, w, [&](Vec3 a, Vec3 b) {
                        return dot(n, a) > 0.0 && dot(n, b) > 0.0 ? dot(n, b) / PI : Real(0.0);
                    });
                }
            } else {
                const Real cosine = dot(w, s.law.m);
                Real scale = s.cover;
                if (s.layout.coat && cosine > 0.0) {
                    scale *= coat_attenuation(s.coat, dot(-1.0 * s.along, s.law.m), cosine);
                }
                if (cosine > 0.0) {
                    switch (s.kind) {
                        case SurfaceKind::LAMBERT:
                            k.value = (cosine / PI) * s.material.rho;
                            k.density = cosine / PI;
                            break;
                        case SurfaceKind::MIRROR:
                        case SurfaceKind::GLASS:
                        case SurfaceKind::FROSTED:
                            break;
                        case SurfaceKind::ROUGH:
                            k.value = cosine * diffuse_base(s.material, s.law, -1.0 * s.along, w);
                            k.density = cosine / PI;
                            break;
                    }
                }
                k.value = scale * k.value;
            }
            k.leaving.origin = p;
            k.leaving.direction = w;
            if (to.is_point) {
                k.leaving.length = length(to.where - p);
            }
            // It leaves the cell by the face it reaches, unless the target lies strictly
            // inside the region.
            RayExit exit;
            if (ray_exit(content.geometry(), p, w, exit) &&
                !(k.leaving.length < exit.distance)) {
                k.leaving.face = exit.face;
                k.leaving.st = exit.st;
            }
            return k;
        }

    }  // namespace detail

}  // namespace bolt
