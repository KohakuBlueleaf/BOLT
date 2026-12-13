// The parts the kit's complex scenes are built from: the textures and the sky map.
#include "kit_complex.hpp"
#include <cmath>
#include "bolt/scene/vertex_normals.hpp"
#include "kit.hpp"
#include "props.hpp"
#include "kit_complex_parts.hpp"

namespace bolt {

    namespace kit_complex_detail {

        using namespace kit_detail;

        // The textures: this repository's own patterns, the kit's colours and scales.
        Tex noise_texture(Kit& k, int size, Real scale, Rgb a, Rgb b, int seed) {
            return make_texture(k, size, [=](Real u, Real v) {
                const Real n00 = fractal(u * scale, v * scale, 5, seed),
                           n10 = fractal((u - 1) * scale, v * scale, 5, seed),
                           n01 = fractal(u * scale, (v - 1) * scale, 5, seed),
                           n11 = fractal((u - 1) * scale, (v - 1) * scale, 5, seed);
                const Real n = (n00 * (1 - u) + n10 * u) * (1 - v) + (n01 * (1 - u) + n11 * u) * v;
                return mix(a, b, std::min<Real>(1.0, std::max<Real>(0.0, (n - 0.3) / 0.4)));
            });
        }

        Tex wood_texture(Kit& k, int size, Rgb light, Rgb dark, int planks, int seed) {
            return make_texture(k, size, [=](Real u, Real v) {
                const int plank = static_cast<int>(u * planks);
                const Real grain = std::sin(2.0 * PI * (5.0 * v + 3.0 * fractal(u * planks, v * 3.0, 4, seed + plank)));
                const Real edge = std::fabs(u * planks - plank - 0.5) > 0.47 ? 0.5 : 1.0;
                return mix(dark, light, edge * (0.5 + 0.5 * grain));
            });
        }

        // A sky map of W x H pixels: a gradient from the horizon to the zenith, the ground
        // below it, a glow of radius `radius` about `toward_sun`, everything times `scale`.
        void sky_map(Scene& s, int W, int H, Rgb zenith, Rgb horizon, Rgb ground, Vec3 toward_sun, Real radius,
                     Rgb glow, Real scale) {
            const Vec3 sun = normalize(toward_sun);
            s.sky.width = W;
            s.sky.height = H;
            for (int j = 0; j < H; ++j) {
                for (int i = 0; i < W; ++i) {
                    const Real th = PI * (j + 0.5) / H, ph = 2.0 * PI * (i + 0.5) / W;
                    const Vec3 d = vec(std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph));
                    Rgb c = d.y >= 0.0 ? mix(horizon, zenith, std::sqrt(d.y)) : ground;
                    if (dot(d, sun) > std::cos(radius)) {
                        c = glow;
                    }
                    s.sky.rgb.push_back(Real(scale * c.r));
                    s.sky.rgb.push_back(Real(scale * c.g));
                    s.sky.rgb.push_back(Real(scale * c.b));
                }
            }
        }

        Builder::Asset one(const Shape& shape, int material) {
            Builder::Asset a;
            a.parts.push_back({shape, material});
            return a;
        }

        Builder::Asset exact(Builder::Asset a, Vec3 lo, Vec3 hi) {
            a.exact = true;
            a.lo = lo;
            a.hi = hi;
            return a;
        }

        Builder::Asset margin(Builder::Asset a, Real m) {
            a.margin = m;
            return a;
        }

        Shape box_shape(Vec3 lo, Vec3 hi, Real upm) {
            Shape s;
            s.add(box_shell(lo, hi, upm));
            return s;
        }

    }  // namespace kit_complex_detail

}  // namespace bolt
