#include "bolt/material/gltf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // The tables' nodes: cos = (i / 47)^2 and roughness = (j / 47)^2, a midpoint
        // grid of 96 x 96 visible normals at each (13.1).
        constexpr int NODES = 48, QUADRATURE = 96;
        constexpr int ALBEDO_COSINES = 16;
        // The dielectric layer's F0 (glTF's default index 1.5) and F90.
        constexpr Real F0_DIELECTRIC = 0.04;

        Real alpha_of(Real roughness) {
            return std::max(roughness * roughness, numerics().rough_alpha_min);
        }

        Real mean(Colour c) {
            return (c.x + c.y + c.z) / 3.0;
        }

        Colour schlick(Colour f0, Real c) {
            const Real x = std::max<Real>(0.0, 1.0 - c);
            const Real x5 = x * x * x * x * x;
            return f0 + x5 * (Colour{1.0, 1.0, 1.0} - f0);
        }

        // GGX's distribution of normals at n.h = c.
        Real ggx_d(Real c, Real a2) {
            const Real q = c * c * (a2 - 1.0) + 1.0;
            return a2 / (PI * q * q);
        }

        // Smith's masking of one direction of cosine c.
        Real smith_g1(Real c, Real a2) {
            return 2.0 * c / (c + std::sqrt(a2 + (1.0 - a2) * c * c));
        }

        // Smith's Lambda of one direction of cosine c > 0.
        Real smith_lambda(Real c, Real a2) {
            return (std::sqrt(a2 + (1.0 - a2) * c * c) - c) / (2.0 * c);
        }

        // The height-correlated Smith visibility, 1 / (4 cos_o cos_i) included.
        Real smith_v(Real co, Real ci, Real a2) {
            const Real a = ci * std::sqrt(co * co * (1.0 - a2) + a2);
            const Real b = co * std::sqrt(ci * ci * (1.0 - a2) + a2);
            return 0.5 / (a + b);
        }

        Vec3 to_world(const Frame& f, Vec3 v) {
            return v.x * f.t1 + v.y * f.t2 + v.z * f.m;
        }

        Vec3 to_local(const Frame& f, Vec3 v) {
            return {dot(v, f.t1), dot(v, f.t2), dot(v, f.m)};
        }

        // A normal drawn from GGX's distribution of those visible from v (a unit
        // vector of the local frame, v.z >= 0) at the square point u (Heitz 2018).
        Vec3 visible_normal(Real alpha, Vec3 v, Vec2 u) {
            const Vec3 vh = normalize(Vec3{alpha * v.x, alpha * v.y, v.z});
            const Real len2 = vh.x * vh.x + vh.y * vh.y;
            const Vec3 a = len2 > 0.0 ? (1.0 / std::sqrt(len2)) * Vec3{-vh.y, vh.x, 0.0}
                                      : Vec3{1.0, 0.0, 0.0};
            const Vec3 b = cross(vh, a);
            const Real r = std::sqrt(u.x), phi = 2.0 * PI * u.y;
            const Real t1 = r * std::cos(phi);
            const Real s = 0.5 * (1.0 + vh.z);
            const Real t2 = (1.0 - s) * std::sqrt(std::max<Real>(0.0, 1.0 - t1 * t1)) +
                            s * r * std::sin(phi);
            const Vec3 nh = t1 * a + t2 * b +
                            std::sqrt(std::max<Real>(0.0, 1.0 - t1 * t1 - t2 * t2)) * vh;
            return normalize(Vec3{alpha * nh.x, alpha * nh.y, std::max<Real>(0.0, nh.z)});
        }

        // The tables (13.1): A1 and A5 at every node, their means over cos by
        // roughness node.
        struct Tables {
            std::array<Real, NODES * NODES> a1, a5;
            std::array<Real, NODES> mean1, mean5;
        };

        // The cosine-weighted mean 2 integral of A mu dmu of the piecewise linear A
        // through the nodes of one roughness (row j of `a`), exact.
        Real mean_over_cos(const std::array<Real, NODES * NODES>& a, int j) {
            Real sum = 0.0;
            for (int i = 0; i + 1 < NODES; ++i) {
                const Real x0 = static_cast<Real>(i) / (NODES - 1),
                           x1 = static_cast<Real>(i + 1) / (NODES - 1);
                const Real m0 = x0 * x0, m1 = x1 * x1;
                const Real a0 = a[static_cast<std::size_t>(j * NODES + i)],
                           a1 = a[static_cast<std::size_t>(j * NODES + i + 1)];
                const Real slope = (a1 - a0) / (m1 - m0);
                sum += a0 * (m1 * m1 - m0 * m0) / 2.0 +
                       slope * ((m1 * m1 * m1 - m0 * m0 * m0) / 3.0 -
                                m0 * (m1 * m1 - m0 * m0) / 2.0);
            }
            return 2.0 * sum;
        }

        Tables build_tables() {
            Tables t;
#pragma omp parallel for schedule(dynamic, 1)
            for (int n = 0; n < NODES * NODES; ++n) {
                const int j = n / NODES, i = n % NODES;
                const Real x = static_cast<Real>(i) / (NODES - 1),
                           y = static_cast<Real>(j) / (NODES - 1);
                const Real co = x * x, rough = y * y;
                const Real alpha = alpha_of(rough), a2 = alpha * alpha;
                const Vec3 wo{std::sqrt(std::max<Real>(0.0, 1.0 - co * co)), 0.0, co};
                const Real g1o = smith_g1(co, a2);
                Real s1 = 0.0, s5 = 0.0;
                for (int p = 0; p < QUADRATURE; ++p) {
                    for (int q = 0; q < QUADRATURE; ++q) {
                        const Vec3 h = visible_normal(
                            alpha, wo,
                            {Real((p + 0.5) / QUADRATURE), Real((q + 0.5) / QUADRATURE)});
                        const Real oh = dot(wo, h);
                        const Vec3 wi = (2.0 * oh) * h - wo;
                        if (!(wi.z > 0.0)) {
                            continue;
                        }
                        // G2 / G1 = 1 / (1 + Lambda_i G1(wo)).
                        const Real ratio = 1.0 / (1.0 + smith_lambda(wi.z, a2) * g1o);
                        const Real x1 = std::max<Real>(0.0, 1.0 - oh);
                        s1 += ratio;
                        s5 += ratio * x1 * x1 * x1 * x1 * x1;
                    }
                }
                t.a1[static_cast<std::size_t>(n)] = s1 / (QUADRATURE * QUADRATURE);
                t.a5[static_cast<std::size_t>(n)] = s5 / (QUADRATURE * QUADRATURE);
            }
            for (int j = 0; j < NODES; ++j) {
                t.mean1[static_cast<std::size_t>(j)] = mean_over_cos(t.a1, j);
                t.mean5[static_cast<std::size_t>(j)] = mean_over_cos(t.a5, j);
            }
            return t;
        }

        const Tables& tables() {
            static const Tables t = build_tables();
            return t;
        }

        // The coordinate of a value in [0, 1] on the nodes' axis (value = (node / 47)^2).
        Real axis(Real value) {
            return (NODES - 1) * std::sqrt(std::min<Real>(1.0, std::max<Real>(0.0, value)));
        }

        Real bilinear(const std::array<Real, NODES * NODES>& t, Real x, Real y) {
            const int i = std::min(NODES - 2, static_cast<int>(x));
            const int j = std::min(NODES - 2, static_cast<int>(y));
            const Real fx = x - i, fy = y - j;
            auto at = [&](int a, int b) { return t[static_cast<std::size_t>(b * NODES + a)]; };
            return (1.0 - fy) * ((1.0 - fx) * at(i, j) + fx * at(i + 1, j)) +
                   fy * ((1.0 - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
        }

        Real linear(const std::array<Real, NODES>& t, Real y) {
            const int j = std::min(NODES - 2, static_cast<int>(y));
            const Real fy = y - j;
            return (1.0 - fy) * t[static_cast<std::size_t>(j)] +
                   fy * t[static_cast<std::size_t>(j + 1)];
        }

        // The material's constants of the law (13.1).
        struct Layers {
            Real metallic;
            Colour base;
            Colour f0_dielectric;
            Real roughness;
            Real a2;
            LayerAlbedo mean;
            // Kulla and Conty's F_ms of the metal lobe and of the dielectric layer.
            Colour fms_metal, fms_dielectric;
        };

        Colour multiple_scattering_weight(Colour f, Real e1_avg) {
            auto one = [&](Real v) -> Real {
                return v * v * e1_avg / (1.0 - v * (1.0 - e1_avg));
            };
            return {one(f.x), one(f.y), one(f.z)};
        }

        Layers layers_of(const Material& m) {
            Layers l;
            l.metallic = m.metallic;
            l.base = m.rho;
            const Real d = F0_DIELECTRIC;
            l.f0_dielectric = {d, d, d};
            l.roughness = m.roughness;
            const Real alpha = alpha_of(m.roughness);
            l.a2 = alpha * alpha;
            l.mean = layer_mean(m.roughness);
            const Colour one{1.0, 1.0, 1.0};
            l.fms_metal =
                multiple_scattering_weight(m.rho + (1.0 / 21.0) * (one - m.rho),
                                           l.mean.a1);
            l.fms_dielectric = multiple_scattering_weight(
                l.f0_dielectric + (1.0 / 21.0) * (one - l.f0_dielectric), l.mean.a1);
            return l;
        }

        // The dielectric layer's albedo E at the cosine, multiple scattering included,
        // from the tables' values there (13.1).
        Colour layer_e(const Layers& l, LayerAlbedo a) {
            return (a.a1 - a.a5) * l.f0_dielectric + Colour{a.a5, a.a5, a.a5} +
                   (1.0 - a.a1) * l.fms_dielectric;
        }

        // The sampler's shares at cos_o: the single-scattering reflections' albedo,
        // and the albedo of what the cosine technique carries (multiple scattering and
        // the diffuse base).
        void technique_albedos(const Layers& l, LayerAlbedo a, Colour* specular,
                               Colour* cosine) {
            const Colour e = layer_e(l, a);
            const Colour metal_ss = (a.a1 - a.a5) * l.base + Colour{a.a5, a.a5, a.a5};
            const Colour dielectric_ss =
                (a.a1 - a.a5) * l.f0_dielectric + Colour{a.a5, a.a5, a.a5};
            *specular = l.metallic * metal_ss + (1.0 - l.metallic) * dielectric_ss;
            const Colour one{1.0, 1.0, 1.0};
            *cosine = (1.0 - a.a1) * (l.metallic * l.fms_metal +
                                      (1.0 - l.metallic) * l.fms_dielectric) +
                      (1.0 - l.metallic) * (l.base * (one - e));
        }

        Real specular_share(const Layers& l, Real co) {
            Colour s, c;
            technique_albedos(l, layer_albedo(co, l.roughness), &s, &c);
            const Real ms = mean(s), mc = mean(c);
            return ms + mc > 0.0 ? ms / (ms + mc) : 1.0;
        }

    }  // namespace

    LayerAlbedo layer_albedo(Real cos_o, Real roughness) {
        const Tables& t = tables();
        const Real x = axis(cos_o), y = axis(roughness);
        return {bilinear(t.a1, x, y), bilinear(t.a5, x, y)};
    }

    LayerAlbedo layer_mean(Real roughness) {
        const Tables& t = tables();
        const Real y = axis(roughness);
        return {linear(t.mean1, y), linear(t.mean5, y)};
    }

    LawResponse rough_response(const Material& m, const Frame& side, Vec3 wo, Vec3 wi) {
        LawResponse r;
        const Real co = dot(side.m, wo), ci = dot(side.m, wi);
        if (!(co > 0.0) || !(ci > 0.0)) {
            return r;
        }
        const Layers l = layers_of(m);
        const Vec3 h = normalize(wo + wi);
        const Real ch = std::max<Real>(0.0, dot(side.m, h)), oh = dot(wo, h);
        const Real D = ggx_d(ch, l.a2), V = smith_v(co, ci, l.a2);
        // The reflections: the metal's and the dielectric layer's, by their Fresnel
        // terms at o.h, with their multiple scattering.
        const Colour fresnel = l.metallic * schlick(l.base, oh) +
                               (1.0 - l.metallic) * schlick(l.f0_dielectric, oh);
        const LayerAlbedo ao = layer_albedo(co, l.roughness),
                          ai = layer_albedo(ci, l.roughness);
        const Real denominator = 1.0 - l.mean.a1;
        const Real k = denominator > 0.0
                           ? (1.0 - ao.a1) * (1.0 - ai.a1) / (PI * denominator)
                           : 0.0;
        const Colour ms =
            k * (l.metallic * l.fms_metal + (1.0 - l.metallic) * l.fms_dielectric);
        // The diffuse base under the layer (the coupling).
        const Colour eo = layer_e(l, ao), ei = layer_e(l, ai);
        const Colour e_mean = layer_e(l, l.mean);
        auto base_of = [&](Real c, Real o, Real i, Real mean_e) -> Real {
            const Real den = 1.0 - mean_e;
            return den > 0.0 ? (1.0 - l.metallic) * c * (1.0 - o) * (1.0 - i) / (PI * den)
                             : Real(0.0);
        };
        const Colour diffuse{base_of(l.base.x, eo.x, ei.x, e_mean.x),
                             base_of(l.base.y, eo.y, ei.y, e_mean.y),
                             base_of(l.base.z, eo.z, ei.z, e_mean.z)};
        r.f = (D * V) * fresnel + ms + diffuse;
        const Real ps = specular_share(l, co);
        r.pdf = ps * smith_g1(co, l.a2) * D / (4.0 * co) + (1.0 - ps) * ci / PI;
        return r;
    }

    LawSample rough_sample(const Material& m, const Frame& side, Vec3 wo, Real u_lobe,
                           Vec2 u) {
        LawSample out;
        const Real co = dot(side.m, wo);
        if (!(co > 0.0)) {
            return out;
        }
        const Layers l = layers_of(m);
        Vec3 wi;
        if (u_lobe < specular_share(l, co)) {
            const Vec3 h = to_world(
                side, visible_normal(alpha_of(m.roughness), to_local(side, wo), u));
            wi = (2.0 * dot(wo, h)) * h - wo;
        } else {
            const Real r = std::sqrt(u.x), phi = 2.0 * PI * u.y;
            const Real z = std::sqrt(std::max<Real>(0.0, 1.0 - u.x));
            wi = to_world(side, Vec3{r * std::cos(phi), r * std::sin(phi), z});
        }
        out.direction = wi;
        const LawResponse resp = rough_response(m, side, wo, wi);
        out.pdf = resp.pdf;
        if (resp.pdf > 0.0) {
            out.weight = (dot(side.m, wi) / resp.pdf) * resp.f;
        }
        return out;
    }

    Colour rough_albedo(const Material& m, Real cos_o) {
        const Layers l = layers_of(m);
        Colour specular, cosine;
        technique_albedos(l, layer_albedo(cos_o, l.roughness), &specular, &cosine);
        return specular + cosine;
    }

    Real albedo_bound(const Material& m) {
        if (!m.gltf) {
            return std::max({m.rho.x, m.rho.y, m.rho.z});
        }
        if (m.transmission > 0.0) {
            // A refraction carries the base colour's square root (13.2).
            return std::sqrt(std::max({m.rho.x, m.rho.y, m.rho.z}));
        }
        Real a = 0.0;
        for (int k = 0; k < ALBEDO_COSINES; ++k) {
            const Colour e = rough_albedo(m, (k + 0.5) / ALBEDO_COSINES);
            a = std::max({a, e.x, e.y, e.z});
        }
        return a;
    }

}  // namespace bolt
