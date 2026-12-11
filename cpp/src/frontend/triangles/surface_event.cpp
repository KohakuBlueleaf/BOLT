#include "surface_event.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/base_colour.hpp"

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
            return m.gltf ? SurfaceKind::ROUGH
                          : (m.mirror ? SurfaceKind::MIRROR : SurfaceKind::LAMBERT);
        }

        int ray_line_count(SurfaceKind kind) {
            return kind == SurfaceKind::LAMBERT ? 0 : 1;
        }

        Handle pack_surface(const Piece& pc, int piece, bool back, Vec3 point,
                            Vec3 along) {
            const Vec2 b = barycentric(pc.p, point);
            Handle h;
            h.word[0] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(piece)) |
                        (back ? (std::uint64_t(1) << 32) : 0);
            std::memcpy(&h.word[1], &b.x, sizeof(Real));
            std::memcpy(&h.word[2], &b.y, sizeof(Real));
            h.word[3] = (quantise(dot(along, pc.frame.t1)) << 32) |
                        quantise(dot(along, pc.frame.t2));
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
            std::memcpy(&b.x, &handle.word[1], sizeof(Real));
            std::memcpy(&b.y, &handle.word[2], sizeof(Real));
            s.point = pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]);
            const Real a = dequantise(handle.word[3] >> 32),
                       c = dequantise(handle.word[3] & 0xffffffffu);
            const Real z = std::sqrt(std::max<Real>(0.0, 1.0 - a * a - c * c));
            s.front = pc.frame;
            s.along = a * pc.frame.t1 + c * pc.frame.t2 + (s.back ? z : -z) * pc.frame.m;
            s.side = side_frame(pc.frame, s.back);
            s.material = scene.materials[static_cast<std::size_t>(pc.material)];
            s.material.rho = base_of(scene, content, pc, s.point);
            s.kind = surface_kind(s.material);
            return s;
        }

        LineDraw surface_line(const MetSurface& s, const Handle& handle, int i, Vec2 u) {
            LineDraw d;
            d.origin = s.point;
            const Vec3 n = s.side.m;
            const auto cosine_draw = [&] {
                d.direction = lambert_direction(s.front, s.back, u);
                d.density = dot(d.direction, n) / PI;
            };
            switch (s.kind) {
                case SurfaceKind::LAMBERT:
                    cosine_draw();
                    d.weight = s.material.rho;
                    return d;
                case SurfaceKind::MIRROR:
                    if (i == 0) {
                        d.direction = s.along - (2.0 * dot(s.along, n)) * n;
                        d.weight = s.material.rho;
                        d.density = 1.0;
                    } else {
                        cosine_draw();
                    }
                    return d;
                case SurfaceKind::ROUGH: {
                    const Vec3 wo = -1.0 * s.along;
                    if (i == 0) {
                        const Real lobe =
                            keyed_uniform(handle.word[0], bits(u.x), bits(u.y), PURPOSE_LOBE);
                        const LawSample draw =
                            rough_sample(s.material, s.side, wo, lobe, u);
                        d.direction = draw.direction;
                        d.density = draw.pdf;
                        if (draw.pdf > 0.0) {
                            const Real cosine = dot(draw.direction, n);
                            d.weight = positive(
                                draw.weight -
                                (cosine / draw.pdf) *
                                    diffuse_base(s.material, s.side, wo, draw.direction));
                        }
                        return d;
                    }
                    cosine_draw();
                    if (dot(d.direction, n) > 0.0) {
                        d.weight = PI * diffuse_base(s.material, s.side, wo, d.direction);
                    }
                    return d;
                }
            }
            return d;
        }

        KernelValue surface_kernel(const MetSurface& s, const RegionContent& content,
                                   const Toward& to) {
            KernelValue k;
            const Vec3 p = s.point;
            const Vec3 w = to.is_point ? normalize(to.where - p) : to.where;
            const Real cosine = dot(w, s.side.m);
            if (cosine > 0.0) {
                switch (s.kind) {
                    case SurfaceKind::LAMBERT:
                        k.value = (cosine / PI) * s.material.rho;
                        k.density = cosine / PI;
                        break;
                    case SurfaceKind::MIRROR:
                        break;
                    case SurfaceKind::ROUGH:
                        k.value = cosine * diffuse_base(s.material, s.side,
                                                        -1.0 * s.along, w);
                        k.density = cosine / PI;
                        break;
                }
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
