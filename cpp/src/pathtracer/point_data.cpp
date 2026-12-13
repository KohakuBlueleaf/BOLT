#include "bolt/pathtracer/point_data.hpp"

#include <array>
#include <cmath>

#include "bolt/material/normal_map.hpp"
#include "bolt/material/opacity.hpp"

namespace bolt {

    namespace {

        // The texel index for a position i on an axis of n texels.
        long wrapped(long i, long n, Wrap mode) {
            if (mode == Wrap::CLAMP) {
                return i < 0 ? 0 : i >= n ? n - 1 : i;
            }
            if (mode == Wrap::MIRROR) {
                const long m = ((i % (2 * n)) + 2 * n) % (2 * n);
                return m < n ? m : 2 * n - 1 - m;
            }
            return ((i % n) + n) % n;
        }

        // The bytes of the texel (i, j), wrapped, as c / 255: red, green, blue and alpha (a
        // grey picture's value in the three colours; alpha 1 where the picture has none).
        std::array<Real, 4> texel_bytes(const Texture& t, long i, long j) {
            const Image& im = t.image;
            const int x = static_cast<int>(wrapped(i, im.width, t.wrap_u));
            const int y = static_cast<int>(wrapped(j, im.height, t.wrap_v));
            auto at = [&](int c) { return static_cast<Real>(im.at(x, y, c)) / Real(255.0); };
            if (im.channels < 3) {
                const Real g = at(0);
                return {g, g, g, im.channels == 2 ? at(1) : Real(1.0)};
            }
            return {at(0), at(1), at(2), im.channels == 4 ? at(3) : Real(1.0)};
        }

        // The texture's bytes at uv, by the texture's own filter (the texel under the
        // coordinate, or the bilinear mean of the four around it), with no decoding.
        std::array<Real, 4> texture_bytes(const Texture& t, Vec2 uv) {
            const Real x = uv.x * static_cast<Real>(t.image.width), y = uv.y * static_cast<Real>(t.image.height);
            if (t.nearest) {
                return texel_bytes(t, static_cast<long>(std::floor(x)), static_cast<long>(std::floor(y)));
            }
            const Real fx = x - 0.5, fy = y - 0.5;
            const long i = static_cast<long>(std::floor(fx)), j = static_cast<long>(std::floor(fy));
            const Real ax = fx - static_cast<Real>(i), ay = fy - static_cast<Real>(j);
            const std::array<Real, 4> a = texel_bytes(t, i, j), b = texel_bytes(t, i + 1, j),
                                      c = texel_bytes(t, i, j + 1), d = texel_bytes(t, i + 1, j + 1);
            std::array<Real, 4> out{};
            for (std::size_t k = 0; k < 4; ++k) {
                out[k] = ((1.0 - ay) * (1.0 - ax)) * a[k] + ((1.0 - ay) * ax) * b[k] + (ay * (1.0 - ax)) * c[k] +
                         (ay * ax) * d[k];
            }
            return out;
        }

        Vec2 uv_at(const Triangle& t, Vec3 w) {
            return {w.x * t.uv[0].x + w.y * t.uv[1].x + w.z * t.uv[2].x,
                    w.x * t.uv[0].y + w.y * t.uv[1].y + w.z * t.uv[2].y};
        }

        const Texture& texture_of(const Scene& s, int index) {
            return s.textures[static_cast<std::size_t>(index)];
        }

    }  // namespace

    Real point_coverage(const Scene& scene, int triangle, Vec3 w) {
        const Triangle& t = scene.triangles[static_cast<std::size_t>(triangle)];
        const OpacityLaw& law = scene.materials[static_cast<std::size_t>(t.material)].opacity;
        if (!law.partial()) {
            return 1.0;
        }
        const Real texture_alpha =
            law.texture < 0 ? Real(1.0) : texture_bytes(texture_of(scene, law.texture), uv_at(t, w))[3];
        return coverage(law, surface_alpha(law, texture_alpha));
    }

    Coat point_coat(const Scene& scene, int triangle, Vec3 w) {
        const Triangle& t = scene.triangles[static_cast<std::size_t>(triangle)];
        const ClearCoatLaw& law = scene.materials[static_cast<std::size_t>(t.material)].coat;
        Coat coat{law.factor, law.roughness};
        if (law.factor_texture >= 0) {
            coat.factor *= texture_bytes(texture_of(scene, law.factor_texture), uv_at(t, w))[0];
        }
        if (law.roughness_texture >= 0) {
            coat.roughness *= texture_bytes(texture_of(scene, law.roughness_texture), uv_at(t, w))[1];
        }
        return coat;
    }

    Vec3 point_shading_normal(const Scene& scene, int triangle, Vec3 w, Vec3 front) {
        const Triangle& t = scene.triangles[static_cast<std::size_t>(triangle)];
        const NormalMap& map = scene.materials[static_cast<std::size_t>(t.material)].normal;
        const Vec3 n = t.smooth() ? normalize(w.x * t.normal[0] + w.y * t.normal[1] + w.z * t.normal[2]) : front;
        if (!map.present()) {
            return n;
        }
        Vec3 tangent{};
        Real sign = 1.0;
        if (t.has_tangent()) {
            tangent = w.x * t.tangent[0] + w.y * t.tangent[1] + w.z * t.tangent[2];
            sign = w.x * t.tangent_w[0] + w.y * t.tangent_w[1] + w.z * t.tangent_w[2];
        }
        const TangentFrame frame = tangent_frame(n, tangent, sign, t.p, t.uv);
        const std::array<Real, 4> c = texture_bytes(texture_of(scene, map.texture), uv_at(t, w));
        return mapped_normal(frame, Colour{c[0], c[1], c[2]}, map.scale);
    }

}  // namespace bolt
