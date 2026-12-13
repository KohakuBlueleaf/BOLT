// The kit's scenes of the articles: the phenomena, the ladder of roughness, the spheres, the contract's room and the
// rooms of the figures.
#include "bolt/scene/kit_scenes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include "bolt/core/squares.hpp"
#include "bolt/scene/gltf.hpp"
#include "bolt/scene/scenes.hpp"
#include "kit.hpp"
#include "complex/kit_complex.hpp"
#include "kit_gltf.hpp"
#include "scene_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace kit_scene_detail;

    namespace {

        // The research rooms give a lamp's emission as its exitance.
        void lamp(Kit& k, Real cx, Real cz, Real y, Real hx, Real hz, Real emission, const std::string& name = "lamp") {
            ceiling_lamp(k, name, cx, cz, y, hx, hz, emission / PI);
        }

        constexpr Rgb WHITE{0.8, 0.8, 0.8}, BRIGHT{0.85, 0.85, 0.85}, BASE{0.73, 0.73, 0.73};

        constexpr Rgb RED{0.63, 0.065, 0.05}, GREEN{0.14, 0.45, 0.091};

        constexpr Rgb TEAL{0.08, 0.42, 0.45}, CREAM{0.78, 0.7, 0.55}, OCHRE{0.7, 0.5, 0.15};

        constexpr Rgb ROSE{0.72, 0.3, 0.36}, SKY{0.35, 0.55, 0.78};

        constexpr Rgb T_RED{0.8, 0.08, 0.05}, T_GREEN{0.08, 0.6, 0.08}, T_BLUE{0.08, 0.15, 0.75};

        // The 2 m room of the phenomena strip (x and z in [-1, 1], height 2, red left and
        // green right wall, the front left out, a 0.5 m lamp of exitance 15) and its camera
        // outside the open front.
        void two_metre_room(Kit& k) {
            room(k, -1.0, 1.0, 2.0, -1.0, 1.0, {RED, GREEN, BASE, BASE, BASE, BASE}, false);
            lamp(k, 0.0, 0.0, 2.0, 0.25, 0.25, 15.0);
        }

    }  // namespace

    namespace kit_scene_detail {

        // Five gold balls (base colour 1 .766 .336) of roughness .05, .2, .4, .7, 1.
        Scene blog_phen_metal(int w, int h) {
            Kit k("blog_phen_metal");
            two_metre_room(k);
            const Real rough[5] = {0.05, 0.2, 0.4, 0.7, 1.0};
            // The balls touch: ball i holds x from edge(i) to edge(i + 1), each edge written once.
            const auto edge = [](int i) { return Real(-0.9 + 0.36 * i); };
            for (int i = 0; i < 5; ++i) {
                const std::size_t first = k.mark();
                k.ball(vec(-0.72 + 0.36 * i, 0.16, 0.0), 0.16, k.rough({1.0, 0.766, 0.336}, 1.0, rough[i]));
                k.object("gold" + std::to_string(i), first, true, MARGIN,
                         {{0, false, edge(i)}, {0, true, edge(i + 1)}});
            }
            k.camera({0.0, 1.0, 2.9}, {0.0, 1.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

        // The mixed material room: a table, a glossy red ball (plastic .7 .05 .04, roughness
        // .3), a glowing cube turned 20 degrees (emission 10 x (1 .6 .3)) in one cell, and a
        // brushed metal plate (.91 .92 .92, roughness .15) leaning on the back wall.
        Scene blog_phen_mixed(int w, int h) {
            Kit k("blog_phen_mixed");
            two_metre_room(k);
            const Real tx = -0.2, tz = -0.1, top = 0.5;
            std::size_t first = k.mark();
            const int wood = k.diffuse({0.40, 0.22, 0.10});
            k.solid(vec(tx - 0.45, top - 0.05, tz - 0.3), vec(tx + 0.45, top, tz + 0.3), wood);
            for (int sx = -1; sx <= 1; sx += 2) {
                for (int sz = -1; sz <= 1; sz += 2) {
                    const Real x = tx + 0.4 * sx, z = tz + 0.25 * sz;
                    k.solid(vec(x - 0.025, 0.0, z - 0.025), vec(x + 0.025, top - 0.05, z + 0.025), wood);
                }
            }
            k.ball(vec(tx - 0.15, top + 0.12, tz + 0.05), 0.12, k.rough({0.7, 0.05, 0.04}, 0.0, 0.3));
            const Real a = 20.0 * PI / 180.0, c = std::cos(a), s = std::sin(a);
            k.solid(vec(tx + 0.22, top + 0.05, tz + 0.1), {Vec3{c, 0.0, -s}, Y, Vec3{s, 0.0, c}}, {0.05, 0.05, 0.05},
                    k.emissive({1.0, 0.6, 0.3}, 10.0));
            k.object("table", first, true);
            // The plate 0.6 x 0.8 x 0.02 tilted about x so that its top leans toward the
            // back wall at z = -1.
            const Real L = 0.8, d = 0.2, sn = d / L, cs = std::sqrt(1.0 - sn * sn);
            const Vec3 centre = vec(0.6, L / 2 * cs + 0.003, -1.0 + d / 2 + 0.011);
            const std::array<Vec3, 3> axis{X, Vec3{0.0, cs, -sn}, Vec3{0.0, sn, cs}};
            first = k.mark();
            k.solid(centre, axis, {0.3, 0.4, 0.01}, k.rough({0.91, 0.92, 0.92}, 1.0, 0.15));
            Vec3 lo = k.scene.triangles[first].p[0], hi = lo;
            for (std::size_t i = first; i < k.scene.triangles.size(); ++i) {
                for (const Vec3& p : k.scene.triangles[i].p) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            k.region("plate", vec(lo.x - 0.02, 0.0, -1.0), vec(hi.x + 0.02, hi.y + 0.02, hi.z + 0.02));
            k.camera({0.0, 1.0, 2.9}, {0.0, 1.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

        // Five metal balls (base colour .9) of roughness .16, .11, .045, .025, .012 in a
        // room of slate side walls, a teal back wall, an orange front wall.
        Scene blog_ladder(int w, int h) {
            Kit k("blog_ladder");
            const Rgb SLATE{0.32, 0.36, 0.42}, ORANGE{0.8, 0.38, 0.08};
            room(k, -2.0, 2.0, 2.3, -1.2, 2.2, {SLATE, SLATE, TEAL, ORANGE, CREAM, BASE});
            lamp(k, 0.0, 0.9, 2.3, 0.3, 0.3, 16.0);
            const Real rough[5] = {0.16, 0.11, 0.045, 0.025, 0.012};
            for (int i = 0; i < 5; ++i) {
                const std::size_t first = k.mark();
                k.ball(vec(-1.12 + 0.56 * i, 0.22, 0.0), 0.22, k.rough({0.9, 0.9, 0.9}, 1.0, rough[i]));
                k.object("g" + std::to_string(i), first, true);
            }
            k.camera({0.0, 0.68, 2.05}, {0.0, 0.3, -0.2}, 44.0, w, h);
            return k.scene;
        }

        // A room with a mirror ball, a glass ball, a glossy gold ball and a blue diffuse ball.
        Scene blog_spheres(int w, int h) {
            Kit k("blog_spheres");
            room(k, -1.7, 1.7, 2.2, -1.3, 2.6, {RED, GREEN, BASE, BASE, BASE, BASE});
            lamp(k, 0.0, 0.3, 2.2, 0.3, 0.3, 15.0);
            ball(k, "mirror", vec(-0.75, 0.45, -0.55), 0.45, k.mirror({0.85, 0.85, 0.85}));
            ball(k, "glass", vec(0.2, 0.32, 0.1), 0.32, k.glass({0.9, 0.9, 0.9}));
            ball(k, "gold", vec(0.95, 0.35, -0.6), 0.35, k.rough({0.9, 0.65, 0.3}, 1.0, 0.2));
            ball(k, "blue", vec(-1.05, 0.22, 0.45), 0.22, k.diffuse(T_BLUE));
            k.camera({0.0, 1.15, 2.5}, {0.0, 0.45, -0.4}, 42.0, w, h);
            return k.scene;
        }

        // The five-ball toy scene of the phenomena strip in one cell: diffuse blue and
        // yellow, a mirror (rho .5), a glass ball, a glossy metal ball (.5, roughness .2).
        Scene blog_phen_spheres(int w, int h) {
            Kit k("blog_phen_spheres");
            two_metre_room(k);
            const Vec3 c[5] = {vec(-0.55, 0.30, -0.45), vec(0.50, 0.25, -0.55), vec(0.00, 0.35, 0.05),
                               vec(-0.50, 0.25, 0.55), vec(0.55, 0.22, 0.50)};
            const Real r[5] = {0.30, 0.25, 0.35, 0.25, 0.22};
            const int m[5] = {k.diffuse({0.10, 0.20, 0.60}), k.diffuse({0.70, 0.60, 0.10}), k.mirror({0.5, 0.5, 0.5}),
                              k.glass({1.0, 1.0, 1.0}), k.rough({0.5, 0.5, 0.5}, 1.0, 0.2)};
            const std::size_t first = k.mark();
            for (int i = 0; i < 5; ++i) {
                k.ball(c[i], r[i], m[i]);
            }
            k.object("balls", first, true);
            k.camera({0.0, 1.0, 2.9}, {0.0, 1.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

        // The cell contract's toy room (1.5 x 1.0 x 1.5 m): an open grey box (floating), a mirror
        // panel (rho .9), a glass ball, a water basin of five boards, an area lamp of radiance 12,
        // a fog cell (optical thickness 1 across, albedo .9, isotropic) that holds a diffuse cube. The
        // water is a closed body of glass of index 1.33 between the boards with a wavy top (a smooth
        // height mesh).
        Scene blog_contract_room(int w, int h) {
            Kit k("blog_contract_room");
            room(k, 0.0, 1.5, 1.0, 0.0, 1.5,
                 {{0.75, 0.15, 0.12},
                  {0.15, 0.70, 0.20},
                  {0.75, 0.75, 0.75},
                  {0.75, 0.75, 0.75},
                  {0.75, 0.75, 0.75},
                  {0.75, 0.75, 0.75}});
            ceiling_lamp(k, "lamp", 0.75, 0.75, 1.0, 0.15, 0.15, 12.0);
            const int grey = k.diffuse({0.6, 0.6, 0.6});
            const Vec3 lo = vec(0.1, 0.05, 0.1), hi = vec(0.4, 0.3, 0.4);
            const Real t = 0.01;
            std::size_t first = k.mark();
            k.solid(lo, vec(hi.x, lo.y + t, hi.z), grey);
            k.solid(vec(lo.x, lo.y + t, lo.z), vec(lo.x + t, hi.y, hi.z), grey);
            k.solid(vec(hi.x - t, lo.y + t, lo.z), hi, grey);
            k.solid(vec(lo.x + t, lo.y + t, lo.z), vec(hi.x - t, hi.y, lo.z + t), grey);
            k.solid(vec(lo.x + t, lo.y + t, hi.z - t), vec(hi.x - t, hi.y, hi.z), grey);
            k.object("open_box", first, false);
            first = k.mark();
            k.solid(vec(1.05, 0.05, 0.2475), vec(1.45, 0.45, 0.2525), k.mirror({0.9, 0.9, 0.9}));
            k.object("mirror", first, false);
            ball(k, "glass", vec(1.25, 0.2, 0.75), 0.15, k.glass({1.0, 1.0, 1.0}));
            // The basin: five boards, each its own cell; the water is the cell between them.
            const int basin = k.diffuse({0.25, 0.45, 0.65});
            const Real bx0 = 0.05, bx1 = 0.45, bz0 = 0.55, bz1 = 0.95, by0 = 0.02, by1 = 0.20;
            k.slab("basin_bottom", vec(bx0, by0, bz0), vec(bx1, by0 + t, bz1), basin);
            k.slab("basin_x0", vec(bx0, by0 + t, bz0), vec(bx0 + t, by1, bz1), basin);
            k.slab("basin_x1", vec(bx1 - t, by0 + t, bz0), vec(bx1, by1, bz1), basin);
            k.slab("basin_z0", vec(bx0 + t, by0 + t, bz0), vec(bx1 - t, by1, bz0 + t), basin);
            k.slab("basin_z1", vec(bx0 + t, by0 + t, bz1 - t), vec(bx1 - t, by1, bz1), basin);
            // The water: a closed body of glass of index 1.33 whose top is the height surface of
            // two sines (amplitudes 5 mm and 3 mm about the level 0.12 m), 64 x 64 quads.
            // The body floats a millimetre off the boards on every side: glass in exact contact with
            // a diffuse board (the same plane, faces turned away) is a contact the path tracer does
            // not cross (a ray leaving the board at distance 0 is not counted into the glass).
            const Real gap = 0.001;
            const Vec3 wlo = vec(bx0 + t + gap, by0 + t + gap, bz0 + t + gap),
                       whi = vec(bx1 - t - gap, 0.12, bz1 - t - gap);
            const Real level = 0.12, amp1 = 0.005, amp2 = 0.003, lx = whi.x - wlo.x, lz = whi.z - wlo.z;
            k.height_body(wlo, whi, 64, k.glass({1.0, 1.0, 1.0}, 1.33), [=](Real x, Real z) {
                const Real u = (x - wlo.x) / lx, v = (z - wlo.z) / lz;
                const Real p1 = 2.0 * PI * (3.0 * u + v) + 0.7, p2 = 2.0 * PI * (u - 2.0 * v) + 2.1;
                return std::array<Real, 3>{Real(level + amp1 * std::sin(p1) + amp2 * std::sin(p2)),
                                           Real(2.0 * PI * (3.0 * amp1 * std::cos(p1) + amp2 * std::cos(p2)) / lx),
                                           Real(2.0 * PI * (amp1 * std::cos(p1) - 2.0 * amp2 * std::cos(p2)) / lz)};
            });
            k.region("water", wlo, vec(whi.x, level + amp1 + amp2, whi.z));
            k.fog("camera_fog", vec(0.5, 0.5, 1.0), vec(1.0, 1.0, 1.5), 1.0, {0.9, 0.9, 0.9}, 0.0);
            k.camera({0.75, 0.62, 1.42}, {0.75, 0.40, 0.30}, 80.0, w, h);
            return k.scene;
        }

        Scene blog_mirror(int w, int h) {
            Kit k("blog_mirror");
            room(k, -1.8, 1.8, 2.3, -1.4, 2.2, {ROSE, SKY, CREAM, TEAL, WHITE, WHITE});
            lamp(k, 0.3, -0.2, 2.3, 0.25, 0.25, 14.0);
            ball(k, "mirror", {0.0, 0.5, 0.0}, 0.5, k.mirror({0.9, 0.9, 0.9}));
            block(k, "cube", {-1.3, 0.0, -1.1}, {-0.85, 0.45, -0.65}, OCHRE);
            k.camera({0.0, 0.95, 1.95}, {0.0, 0.5, 0.0}, 40.0, w, h);
            return k.scene;
        }

        Scene blog_bleed(int w, int h) {
            Kit k("blog_bleed");
            room(k, -1.7, 1.7, 2.2, -1.3, 2.6, {T_RED, T_GREEN, WHITE, WHITE, WHITE, WHITE});
            lamp(k, 0.0, 0.0, 2.2, 0.25, 0.25, 15.0);
            block(k, "white_box", {-1.65, 0.0, -0.55}, {-1.05, 1.1, 0.05}, BRIGHT);
            ball(k, "white_ball", {1.05, 0.6, -0.25}, 0.6, k.diffuse(BRIGHT));
            k.camera({0.0, 1.1, 2.5}, {0.0, 0.85, -1.3}, 50.0, w, h);
            return k.scene;
        }

        Scene blog_nextroom(int w, int h) {
            Kit k("blog_nextroom");
            room(k, -3.2, 1.7, 2.2, -1.3, 1.3, {WHITE, WHITE, WHITE, BASE, BASE, BASE});
            lamp(k, -2.4, -0.5, 2.2, 0.25, 0.25, 25.0);
            // The wall across the room at x = -0.9 with a doorway z in (-0.35, 0.55),
            // y < 1.75.
            k.wall("door_wall", {-0.95, 0.0, -1.3}, {-0.85, 2.2, 1.3}, 2, {{-0.35, 0.55, 0.0, 1.75}},
                   k.diffuse({0.75, 0.62, 0.45}));
            block(k, "crate", {0.7, 0.0, -1.25}, {1.2, 0.45, -0.75}, {0.7, 0.7, 0.7});
            ball(k, "ball", {0.25, 0.3, 0.35}, 0.3, k.diffuse({0.75, 0.75, 0.75}));
            ball(k, "ball_far", {-2.0, 0.35, 0.4}, 0.35, k.diffuse(T_BLUE));
            k.camera({1.6, 1.5, -0.9}, {-1.5, 0.4, 0.6}, 62.0, w, h);
            return k.scene;
        }

        // The operator-swap room (2 x 1.5 x 1.5 m): an open grey box of five boards and
        // a mirror panel in the middle of the room, a lamp of radiance 10.
        Scene blog_swap_room(int w, int h) {
            Kit k("blog_swap_room");
            room(k, 0.0, 2.0, 1.5, 0.0, 1.5,
                 {{0.75, 0.15, 0.12},
                  {0.15, 0.70, 0.20},
                  {0.75, 0.75, 0.75},
                  {0.75, 0.75, 0.75},
                  {0.75, 0.75, 0.75},
                  {0.75, 0.75, 0.75}});
            ceiling_lamp(k, "lamp", 0.75, 0.75, 1.5, 0.2, 0.2, 10.0);
            const Vec3 lo{0.60, 0.55, 0.60}, hi{0.90, 0.85, 0.90};
            const Real t = 0.01;
            const int grey = k.diffuse({0.6, 0.6, 0.6});
            std::size_t first = k.mark();
            k.solid(lo, {hi.x, lo.y + t, hi.z}, grey);
            k.solid({lo.x, lo.y + t, lo.z}, {lo.x + t, hi.y, hi.z}, grey);
            k.solid({hi.x - t, lo.y + t, lo.z}, hi, grey);
            k.solid({lo.x + t, lo.y + t, lo.z}, {hi.x - t, hi.y, lo.z + t}, grey);
            k.solid({lo.x + t, lo.y + t, hi.z - t}, {hi.x - t, hi.y, hi.z}, grey);
            k.object("open_box", first, false);
            first = k.mark();
            k.solid({1.2475, 0.5, 0.5}, {1.2525, 1.0, 1.0}, k.mirror({0.9, 0.9, 0.9}));
            k.object("mirror", first, false);
            k.camera({0.22, 1.05, 1.38}, {1.30, 0.62, 0.55}, 70.0, w, h);
            return k.scene;
        }

        // The read-out comparison's room (4 x 2 x 4 m, walls 5 cm): a box, a floating
        // plate and a 2 cm leg.
        Scene blog_readout_room(int w, int h) {
            Kit k("blog_readout_room");
            const Rgb rho{0.7, 0.7, 0.7};
            room(k, -2.0, 2.0, 2.0, -2.0, 2.0, {rho, rho, rho, rho, rho, rho}, true, 0.05);
            ceiling_lamp(k, "lamp", 0.0, 0.0, 2.0, 0.25, 0.25, 10.0);
            block(k, "box", {-0.65, 0.0, -0.20}, {-0.25, 0.40, 0.20}, rho);
            block(k, "plate", {0.25, 0.80, -0.30}, {0.75, 0.81, 0.20}, rho);
            block(k, "leg", {0.00, 0.0, 0.55}, {0.02, 0.70, 0.57}, rho, 0.01);
            k.camera({0.05, 1.3, 1.6}, {-0.05, 0.45, -0.6}, 64.0, w, h);
            return k.scene;
        }

    }  // namespace kit_scene_detail

}  // namespace bolt
