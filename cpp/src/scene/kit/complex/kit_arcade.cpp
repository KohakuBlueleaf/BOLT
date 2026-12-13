// The arcade of the scene kit (docs/implementation.md 10.1), in the kit's cutting.
#include "kit_complex.hpp"
#include <cmath>
#include "bolt/scene/vertex_normals.hpp"
#include "kit.hpp"
#include "props.hpp"
#include "kit_complex_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace kit_complex_detail;

    namespace {

        Tex marble_texture(Kit& k, int size, Rgb base, Rgb vein, int tiles, int seed) {
            return make_texture(k, size, [=](Real u, Real v) {
                const Real n = fractal(u * tiles * 2.0, v * tiles * 2.0, 5, seed);
                const Real t = std::pow(std::fabs(std::sin(PI * (3.0 * n + 2.0 * u * tiles))), 12.0);
                return mix(base, vein, t);
            });
        }

    }  // namespace

    Scene kit_arcade(int w, int h) {
        constexpr int N = 8;
        constexpr Real P = 3.0, D = 4.5, HC = 3.0, HA = 1.4;
        Builder b("arcade");
        Kit& k = b.k;
        Materials m{k};
        const int stone = m.plastic(0.6, noise_texture(k, 256, 10.0, {0.62, 0.58, 0.5}, {0.75, 0.72, 0.64}, 51));
        const int plaster = m.textured(noise_texture(k, 256, 6.0, {0.7, 0.55, 0.4}, {0.78, 0.64, 0.48}, 52));
        const int marble = m.plastic(0.25, marble_texture(k, 512, {0.82, 0.8, 0.76}, {0.35, 0.33, 0.32}, 4, 53));

        // The ground and the roof, the back wall and the closed end.
        k.slab("ground", vec(-3.0, -0.2, -D - 0.3), vec(N * P + 3.0, 0.0, 6.0), marble, 0.5);
        k.slab("roof", vec(-0.3, HC + HA, -D - 0.3), vec(N * P + 0.3, HC + HA + 0.3, 0.3), stone, 1.0);
        k.slab("back_wall", vec(-0.3, 0.0, -D - 0.3), vec(N * P + 0.3, HC + HA, -D), plaster, 1.0);
        k.slab("end_wall", vec(-0.6, 0.0, -D - 0.3), vec(-0.3, HC + HA + 0.3, 0.3), plaster, 1.0);

        // The columns and the arches over them: one operator each, placed many times.
        const ColumnParts col = kit_detail::column(HC, 0.6, 20, 256, 96);
        Builder::Asset column_a;
        column_a.parts = {{col.stone, stone}, {col.shaft, stone}};
        column_a = exact(column_a, vec(-0.3, 0.0, -0.3), vec(0.3, HC, 0.3));
        const Builder::Asset arch_a =
            exact(one(arch_block(P, HA, 0.3, -0.3, 0.3, 128), stone), vec(0.0, 0.0, -0.3), vec(P, HA, 0.3));
        for (int i = 0; i <= N; ++i) {
            b.place(column_a, vec(i * P, 0.0, 0.0), 0, "column_" + std::to_string(i));
            if (i < N) {
                b.place(arch_a, vec(i * P, HC, 0.0), 0, "arch_" + std::to_string(i));
            }
        }

        // Urns on plinths and benches along the back wall, two glass orbs on pedestals.
        Builder::Asset urn_a;
        urn_a.parts = {{box_shape(vec(-0.25, 0.0, -0.25), vec(0.25, 0.4, 0.25)), stone},
                       {moved(urn(256), vec(0.0, 0.4, 0.0)), m.coated({0.15, 0.25, 0.45}, 0.5, 0.05)}};
        urn_a = exact(urn_a, vec(-0.25, 0.0, -0.25), vec(0.25, 1.1, 0.25));
        Shape bench;
        bench.add(box_shell(vec(-0.7, 0.42, -0.225), vec(0.7, 0.5, 0.225), 2.0));
        bench.add(box_shell(vec(-0.6, 0.0, -0.18), vec(-0.45, 0.42, 0.18), 2.0));
        bench.add(box_shell(vec(0.45, 0.0, -0.18), vec(0.6, 0.42, 0.18), 2.0));
        const Builder::Asset bench_a = exact(one(bench, stone), vec(-0.7, 0.0, -0.225), vec(0.7, 0.5, 0.225));
        for (int i = 0; i < N; ++i) {
            b.place(urn_a, vec(i * P + 0.5 * P, 0.0, -D + 0.25), 0, "urn_" + std::to_string(i));
            if (i > 0) {
                b.place(bench_a, vec(i * P, 0.0, -D + 0.225), 0, "bench_" + std::to_string(i));
            }
        }
        Builder::Asset orb_a;
        orb_a.parts = {{box_shape(vec(-0.2, 0.0, -0.2), vec(0.2, 0.9, 0.2)), stone},
                       {[] {
                            Shape s;
                            s.add(sphere_shell(vec(0.0, 1.1, 0.0), 0.2, 96, 192));
                            return s;
                        }(),
                        m.glass({1.0, 1.0, 1.0})}};
        orb_a = exact(orb_a, vec(-0.2, 0.0, -0.2), vec(0.2, 1.31, 0.2));
        b.place(orb_a, vec(2.0 * P, 0.0, -0.5 * D), 0, "glass_orb_0");
        b.place(orb_a, vec(5.0 * P, 0.0, -0.5 * D), 0, "glass_orb_1");

        // The low sun from the open side (irradiance 5 x (1 .88 .7)) and the sky.
        const Vec3 sun = normalize(vec(0.5, -0.6, -0.62));
        k.scene.directionals.push_back({sun, {5.0, 4.4, 3.5}, 0.0});
        sky_map(k.scene, 512, 256, {0.18, 0.32, 0.75}, {0.7, 0.75, 0.85}, {0.25, 0.22, 0.18}, -1.0 * sun, 0.1,
                {3.0, 2.4, 1.6}, 0.8);
        k.camera({N * P - 0.2, 1.6, -2.9}, {3.0, 1.2, -1.4}, 50.0, w, h);
        return b.done();
    }

}  // namespace bolt
