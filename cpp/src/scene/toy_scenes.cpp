// The toy scenes (include/bolt/scene/toy_scenes.hpp): each a few surfaces, each with the closed form of what a
// right read gives, written beside the scene that has it. The numbers of a scene (its constants) are shared by
// the scene and its closed form, so that the one cannot change without the other. Radiance is the unit of the
// picture (a Lambert surface of albedo rho under irradiance E has radiance rho E / pi); a lamp's radiance L.
#include "bolt/scene/toy_scenes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <limits>
#include <stdexcept>
#include <utility>

#include "bolt/core/squares.hpp"
#include "kit.hpp"

namespace bolt {

    namespace {

        using namespace kit_detail;

        // A Lambert surface of albedo rho that emits `emitted` (a channel each).
        int lambert(Kit& k, Colour rho, Colour emitted = {}) {
            Material m;
            m.rho = rho;
            m.emitted = emitted;
            k.scene.materials.push_back(m);
            return static_cast<int>(k.scene.materials.size()) - 1;
        }

        // A partly covered sheet: a metallic-roughness material of BASE COLOUR 0 and coverage `cover` (BLEND, alpha
        // factor `cover`, no texture: the coverage is `cover` at every point and every angle). The sheet only
        // covers: a line through it keeps 1 - cover of its light and the rest is absorbed; it reflects nothing.
        // (With a base colour above 0 the pixel at P holds, besides the direct light, the light the sheets
        // reflect: the lamp of the mirror scene lights the sheets' undersides at 0.8 and 1.2 and they light P;
        // the first version had 0.3 and its expected value was not what the picture holds, see below.)
        int sheet_material(Kit& k, Real cover) {
            Material m;
            m.rho = {0.0, 0.0, 0.0};
            // A plain Lambert surface of albedo 0, NOT a glTF metallic-roughness one: that model has a dielectric
            // specular lobe (F0 = 0.04) that a base colour of 0 does not remove, and the sheets then reflect the
            // lamp's image to P (see the mirror scene).
            m.opacity.mode = AlphaMode::BLEND;
            m.opacity.factor = cover;
            k.scene.materials.push_back(m);
            return static_cast<int>(k.scene.materials.size()) - 1;
        }

        // A horizontal sheet (two-sided: a line passes it from either side) of half side `half` at height y,
        // with a thin region round it.
        void horizontal_sheet(Kit& k, const std::string& name, Real y, Real half, int material) {
            const std::size_t first = k.scene.triangles.size();
            k.quad({-half, y, -half}, 2.0 * half * X, 2.0 * half * Z, -1.0 * Y, material, -1);
            for (std::size_t t = first; t < k.scene.triangles.size(); ++t) {
                k.scene.triangles[t].two_sided = true;
            }
            k.region(name, {-half, Real(y - 0.02), -half}, {half, Real(y + 0.02), half});
        }

        // A rectangle facing down just under height y, centre (cx, cz), half sides hx and hz, of radiance
        // `radiance` (a channel each), in a thin region touching height y.
        void lamp_down(Kit& k, const std::string& name, Real cx, Real cz, Real y, Real hx, Real hz, Real radiance) {
            const int lit = lambert(k, {}, {radiance, radiance, radiance});
            k.quad({Real(cx - hx), Real(y - 0.002), Real(cz - hz)}, 2.0 * hx * X, 2.0 * hz * Z, -1.0 * Y, lit, -1);
            k.region(name, {Real(cx - hx), Real(y - 0.02), Real(cz - hz)}, {Real(cx + hx), y, Real(cz + hz)});
        }

        // The irradiance a diffuse rectangle of radiance L and half sides hx, hz gives at the point h below
        // its centre, on a surface normal to the axis. The corner formula: a point at height h under a corner
        // of a rectangle of sides A h and B h has the configuration factor
        //   F = 1 / (2 pi) [ A / sqrt(1 + A^2) atan(B / sqrt(1 + A^2)) + B / sqrt(1 + B^2) atan(A / sqrt(1 + B^2)) ],
        // so the irradiance pi L F = (L / 2) bracket(A, B). The point under the CENTRE of the rectangle is four
        // corners, of sides a h and b h (a = hx / h, b = hz / h): E = 4 (L / 2) bracket(a, b) = 2 L bracket(a, b).
        // Checks: a small lamp (area 4 hx hz) gives bracket = 2 a b, E = 4 L a b = L A / h^2; a and b to
        // infinity at a fixed ratio give bracket -> atan(b / a) + atan(a / b) = pi / 2, so E -> pi L.
        Real rectangle_irradiance(Real L, Real hx, Real hz, Real h) {
            const Real a = hx / h, b = hz / h;
            const Real sa = std::sqrt(1.0 + a * a), sb = std::sqrt(1.0 + b * b);
            return 2.0 * L * (a / sa * std::atan(b / sa) + b / sb * std::atan(a / sb));
        }

        // The beam of a spot lamp of equal inner and outer angle alpha (s = 1 inside) of intensity I about
        // its axis, on a plane across the axis at distance d: its flux is I Omega, Omega = 2 pi (1 - cos alpha),
        // its centroid is the axis' point, and its mean squared distance to the axis is
        // d^2 (1 / cos alpha + cos alpha - 2) / (1 - cos alpha) = d^2 (1 - cos alpha) / cos alpha
        // (the irradiance I cos^3 t / d^2 on the plane is I per solid angle: E dA = I dOmega).
        constexpr Real BEAM_ALPHA = 0.05, BEAM_I = 10.0;
        Real beam_flux() { return BEAM_I * 2.0 * PI * (1.0 - std::cos(BEAM_ALPHA)); }
        Real beam_second_moment(Real d) { return d * d * (1.0 - std::cos(BEAM_ALPHA)) / std::cos(BEAM_ALPHA); }

        // ---- toy_uniform -------------------------------------------------------------------------------
        // A closed box of interior [-1, 1] x [0, 2] x [-1, 1] whose six walls all emit e = 1 and reflect rho =
        // 0.5. Light is the same everywhere (the furnace): the radiance of every point of every wall, and so
        // of every pixel, is L = e / (1 - rho) = 2, and every patch reads the same value.
        constexpr Real UNIFORM_E = 1.0, UNIFORM_RHO = 0.5;
        Scene toy_uniform(int w, int h) {
            Kit k("toy_uniform");
            const int wall = lambert(k, {UNIFORM_RHO, UNIFORM_RHO, UNIFORM_RHO}, {UNIFORM_E, UNIFORM_E, UNIFORM_E});
            const Real t = 0.1;
            k.slab("floor", {-1 - t, -t, -1 - t}, {1 + t, 0.0, 1 + t}, wall);
            k.slab("ceiling", {-1 - t, 2.0, -1 - t}, {1 + t, Real(2.0) + t, 1 + t}, wall);
            k.slab("back", {-1 - t, 0.0, -1 - t}, {1 + t, 2.0, -1.0}, wall);
            k.slab("front", {-1 - t, 0.0, 1.0}, {1 + t, 2.0, 1 + t}, wall);
            k.slab("left", {-1 - t, 0.0, -1.0}, {-1.0, 2.0, 1.0}, wall);
            k.slab("right", {1.0, 0.0, -1.0}, {1 + t, 2.0, 1.0}, wall);
            k.camera({0.0, 1.0, 0.8}, {0.0, 0.9, -1.0}, 60.0, w, h);
            return k.scene;
        }

        // ---- toy_ramp ----------------------------------------------------------------------------------
        // A strip x in [0, 1], z in [-0.5, 0.5] of base colour 0.99 x (a texture, linear in x) under a sun of
        // irradiance E straight down. With nothing else in the scene its radiance is L(x) = 0.99 x E / pi: a
        // linear ramp (the texture is 8-bit sRGB: its own quantisation is under half a percent). WHICH
        // COORDINATE RUNS ALONG WHICH AXIS (kit.hpp, Kit::solid): on a box's face of axis a (the top face is a = 1)
        // the coordinate u is the position along axis (a + 1) % 3 and v along axis (a + 2) % 3 (times uv_per_metre,
        // here 1): on the top face u runs along z and v along x. The texture is a function of v alone (the second
        // argument of image_of; rows run with v, v = (row + 0.5) / 256, bilinear between texels), so the ramp
        // runs along x, and the strip's x in [0, 1] covers v in [0, 1].
        constexpr Real RAMP_E = 3.0;
        Scene toy_ramp(int w, int h) {
            Kit k("toy_ramp");
            const int ramp = k.texture(image_of(256, false, [](Real, Real v) { return Rgb{v, v, v}; }));
            k.slab("strip", {0.0, -0.1, -0.5}, {1.0, 0.0, 0.5}, k.diffuse_textured({0.99, 0.99, 0.99}, ramp), 1.0);
            k.scene.directionals.push_back({{0.0, -1.0, 0.0}, {RAMP_E, RAMP_E, RAMP_E}, 0.0});
            k.camera({0.5, 1.6, 0.0}, {0.5, 0.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

        // ---- toy_narrow_beam ---------------------------------------------------------------------------
        // A spot lamp 2 above the middle of a floor (grey 0.5), a beam of half angle 0.05 rad: narrower than a
        // patch, laid across the seams of the floor's patches at its middle. The flux that lands is I Omega,
        // its centroid is the floor's middle, the reflected flux is rho I Omega.
        constexpr Real BEAM_HEIGHT = 2.0, BEAM_RHO = 0.5;
        Scene toy_narrow_beam(int w, int h) {
            Kit k("toy_narrow_beam");
            k.slab("floor", {-1.0, -0.1, -1.0}, {1.0, 0.0, 1.0}, k.diffuse({BEAM_RHO, BEAM_RHO, BEAM_RHO}));
            SpotLamp s;
            s.position = {0.0, BEAM_HEIGHT, 0.0};
            s.axis = {0.0, -1.0, 0.0};
            s.inner_angle = s.outer_angle = BEAM_ALPHA;
            s.intensity = {BEAM_I, BEAM_I, BEAM_I};
            k.scene.spots.push_back(s);
            k.camera({0.0, 1.5, 1.2}, {0.0, 0.0, 0.0}, 50.0, w, h);
            return k.scene;
        }

        // ---- toy_identity_10 ---------------------------------------------------------------------------
        // Ten empty cells in a row (z from 0 to 3, each 0.3 deep) that a spot beam (half angle 0.05) crosses
        // along its axis to a wall at z = 3 (the spot is 0.2 before the first cell: d = 3.2). An interface of
        // two empty cells is the identity, so after ten the beam is what it was: flux I Omega, centroid on the
        // axis (x 0, y 1), mean squared distance to the axis d^2 (1 - cos alpha) / cos alpha.
        constexpr Real IDENTITY_D = 3.2;
        Scene toy_identity_10(int w, int h) {
            Kit k("toy_identity_10");
            for (int i = 0; i < 10; ++i) {
                k.region("cell_" + std::to_string(i), {-0.5, 0.5, Real(0.3 * i)}, {0.5, 1.5, Real(0.3 * (i + 1))});
            }
            k.slab("wall", {-1.0, 0.0, 3.0}, {1.0, 2.0, 3.1}, k.diffuse({0.5, 0.5, 0.5}));
            SpotLamp s;
            s.position = {0.0, 1.0, -0.2};
            s.axis = {0.0, 0.0, 1.0};
            s.inner_angle = s.outer_angle = BEAM_ALPHA;
            s.intensity = {BEAM_I, BEAM_I, BEAM_I};
            k.scene.spots.push_back(s);
            // The camera is on the lit side (the beam lands on the wall's z = 3 face), in front of the first cell,
            // looking along +z through the ten cells; 60 degrees show the whole wall (x in [-1, 1], y in [0, 2]).
            k.camera({0.0, 1.0, -0.3}, {0.0, 1.0, 3.0}, 60.0, w, h);
            return k.scene;
        }

        // ---- toy_corner_layers -------------------------------------------------------------------------
        // A floor (white 0.7, x in [-20, 20], z in [-2, 2]) meeting a back wall B (red 0.8, 0.1, 0.1, height 4,
        // its face at z = -2) at a right-angle corner, a third layer (blue 0.1, 0.1, 0.8) 0.1 behind B's back,
        // and a sun along -z (irradiance E): grazing on the floor (no direct light there), normal on B, so
        // L_B = rho_B E / pi. The floor point at distance s from the corner receives, by the first bounce, the
        // irradiance pi L_B F(s), F(s) the view factor of the FINITE wall (half width W = 20, height H = 4) on the
        // centre line (corner_view_factor: the unbounded wall's (1 - s / sqrt(s^2 + H^2)) / 2 is its W -> infinity
        // limit and is not used), so its radiance is rho_F L_B F(s) plus the later bounces (a few percent, which only
        // add B's colour); a gather that saw the layer behind would have a blue part, one that saw nothing
        // would have none. The layer is shadowed from the sun by the wall, so it has an emission of its own, blue
        // (0, 0, 0.4), that no light of the scene changes: a read of the wrong layer is told by its colour. THIS
        // FIRST-BOUNCE VALUE CANNOT TEST THE MULTIPLY-REFLECTED CORNER MODE (the light that goes wall - floor -
        // wall ...): it is the first bounce and a bound on the rest, nothing more. THE REST OF THE BOUNCES has a bound: a point of the wall sees the floor in at most
        // half its hemisphere, a point of the floor the wall in at most half, so the wall's radiance is at most
        // L_B1 / (1 - rho_B rho_F / 4) (L_B <= L_B1 + rho_B / 2 max L_F, max L_F <= rho_F / 2 max L_B), and the
        // floor's radiance lies between the first bounce and the first bounce over (1 - rho_B rho_F / 4): 1.163
        // of it in red, 1.018 in green and blue. Both ends are printed: the comparison's tolerance is that band.
        constexpr Real CORNER_E = 3.0, CORNER_H = 4.0;
        constexpr Real CORNER_FLOOR = 0.7, CORNER_B[3] = {0.8, 0.1, 0.1};
        constexpr Real CORNER_W = 20.0;  // the wall's and floor's half width
        // The first-bounce factor of the FINITE wall (half width W, height H) for the floor point on the centre
        // line x = 0 at distance s from the corner: the integral over the wall (x in [-W, W], y in [0, H]) of
        // s y / [pi (s^2 + x^2 + y^2)^2] dx dy (cos at the floor s... the cosines are y / r on the floor point's
        // normal and s / r on the wall's, over pi r^2). Integrating over y first, then x, gives, with q =
        // sqrt(s^2 + H^2): F = [atan(W / s) - (s / q) atan(W / q)] / pi. (0.49374 at s = .05, 0.43788 at .5, 0.27598
        // at 2; W to infinity gives the 2-D value (1 - s / q) / 2.)
        Real corner_view_factor(Real s) {
            const Real q = std::sqrt(s * s + CORNER_H * CORNER_H);
            return (std::atan(CORNER_W / s) - s / q * std::atan(CORNER_W / q)) / PI;
        }
        Scene toy_corner_layers(int w, int h) {
            Kit k("toy_corner_layers");
            k.slab("floor", {-20.0, -0.1, -2.0}, {20.0, 0.0, 2.0}, k.diffuse({CORNER_FLOOR, CORNER_FLOOR, CORNER_FLOOR}));
            k.slab("wall", {-20.0, 0.0, -2.1}, {20.0, CORNER_H, -2.0},
                   k.diffuse({CORNER_B[0], CORNER_B[1], CORNER_B[2]}));
            k.slab("layer", {-20.0, 0.0, -2.3}, {20.0, CORNER_H, -2.2}, lambert(k, {0.1, 0.1, 0.8}, {0.0, 0.0, 0.4}));
            k.scene.directionals.push_back({{0.0, 0.0, -1.0}, {CORNER_E, CORNER_E, CORNER_E}, 0.0});
            // From above and in front, looking steeply down at the corner so that a pixel's footprint on the floor
            // is a centimetre (the floor's z from -1.95 to 0 is in view, the wall above it).
            k.camera({0.0, 5.0, 1.5}, {0.0, 0.0, -1.0}, 40.0, w, h);
            return k.scene;
        }

        // ---- toy_two_sheets, toy_two_sheets_mirror ------------------------------------------------------
        // A floor and a square lamp (radiance 4, half side 0.25) facing down at height 2 over the floor's
        // point P = (0, 0, 0), and two partly covered sheets between them, at heights 0.8 (cover 0.25) and 1.2
        // (cover 0.5). A line from P to the lamp passes both, so the direct coefficient is
        // (1 - 0.25)(1 - 0.5) = 0.375 at every angle, and the direct irradiance at P is 0.375 E0 with
        // E0 = rectangle_irradiance (the lamp unobstructed).
        // WHAT THE PIXEL AT P HOLDS. The sheets have base colour 0 (they only cover) and nothing else is in the
        // scene but the floor (albedo 0.5, nothing above the lamp): the light that reaches P is the lamp's through
        // both sheets, 0.375 E0, and nothing else. The floor's own light goes up and is absorbed by the sheets in
        // part, the rest leaves; none of it comes back. So the pixel holds EXACTLY the direct light, radiance
        // rho_f 0.375 E0 / pi, and the line "direct irradiance at P" is the same quantity as the picture's pi L / rho_f.
        // (The first version had sheets of base colour 0.3: the cell-free path tracer then gave 0.0919 at depth 1,
        // the closed form's value to 0.1 %, and 0.0956 at all depths: the sheets' and the floor's interreflection
        // is +4.1 % on that scene, which the expected value, called "direct", did not hold.)
        // The floor albedo of the lamp scenes (two_sheets, two_sheets_mirror, occluders): the measured
        // irradiance of a floor point is pi L / FLOOR_RHO.
        constexpr Real FLOOR_RHO = 0.5;
        constexpr Real SHEET_LAMP_L = 4.0, SHEET_LAMP_H = 2.0, SHEET_LAMP_HALF = 0.25, SHEET_COVER_A = 0.25,
                       SHEET_COVER_B = 0.5, SHEET_Y_A = 0.8, SHEET_Y_B = 1.2;
        Real sheet_coefficient() { return (1.0 - SHEET_COVER_A) * (1.0 - SHEET_COVER_B); }
        Scene toy_two_sheets(int w, int h) {
            Kit k("toy_two_sheets");
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({FLOOR_RHO, FLOOR_RHO, FLOOR_RHO}));
            lamp_down(k, "lamp", 0.0, 0.0, SHEET_LAMP_H, SHEET_LAMP_HALF, SHEET_LAMP_HALF, SHEET_LAMP_L);
            horizontal_sheet(k, "sheet_a", SHEET_Y_A, 1.5, sheet_material(k, SHEET_COVER_A));
            horizontal_sheet(k, "sheet_b", SHEET_Y_B, 1.5, sheet_material(k, SHEET_COVER_B));
            k.camera({1.0, 0.4, 1.0}, {0.0, 0.05, 0.0}, 50.0, w, h);  // below the sheets: P is seen with nothing between
            return k.scene;
        }

        // The same with a mirror (reflectance 0.9) over the sheets at height 2 and the lamp on the floor
        // instead, at (1, 0, 0), a small square (half side 0.15) facing up, radiance 4: P sees the lamp's image
        // in the mirror, 4 away (the image at height 4, 1 aside), through both sheets twice (up and down), so
        // the coefficient is 0.375^2 and the second lamp is counted: the direct irradiance at P is
        // rho_m 0.375^2 L A cos(t_P) cos(t_L) / r^2, A = 0.3^2, r^2 = 4^2 + 1, cos t = 4 / r (the small-lamp
        // value: its relative error is of the order (0.3 / r)^2). The lamp on the floor gives P no light
        // otherwise (both are on the floor: grazing).
        // WHAT THE PIXEL AT P HOLDS (settled by the cell-free path tracer by depth, 8 batches of 16384 samples a
        // depth, and by the scene's variants with and without each sheet). The scene has a lamp, a mirror, a floor
        // and two sheets that only cover. Every path to P: (1) lamp -> mirror -> P, through each sheet twice;
        // (2) lamp -> mirror -> floor point y -> mirror -> P, and the same with k trips floor -> mirror -> floor
        // (the floor's albedo 0.5 and the mirror's 0.9 each trip): the series below. Nothing else carries light: the
        // sheets absorb what they cover, the lamp faces up and gives the floor no direct light (grazing), P is not in
        // view of the lamp. The series is closed by quadrature: with T(y, x) the product of (1 - cover) over the
        // sheets that each of the two legs of the path y -> M -> x crosses INSIDE the sheet's 1.5 half side (a floor
        // point beyond about 1.9 misses it: the transmission is not a constant 0.375^2),
        //   E_1(x) = rho_m L int_lamp K(z, x) T(z, x) dA_z,   K(y, x) = 16 / (16 + |x - y|^2)^2
        //             (the mirror's image is 4 away: cos cos / r^2 = 16 / r^4),
        //   E_{k+1}(x) = (rho_f rho_m / pi) int_floor E_k(y) K(y, x) T(y, x) dA_y,   E(P) = sum_k E_k(P),
        // which gives 0.0025188 for the first term (the small-lamp formula with the constant c^2: 0.0025225), 0.000133 for the second,
        // 0.0000113 the third, ... and 0.002665 in all, 5.8 % over the first. (A first version of this scene had
        // sheets of glTF material with base colour 0; the pixel then held 0.0032 (+20 %) at depth 2 because the
        // glTF dielectric's specular lobe reflected the lamp's image in the sheets to P: with a sheet only a the
        // excess was 7 %, with b only 14 %, with none 2 % (noise); the sheets are now plain black Lambert surfaces.)
        constexpr Real MIRROR_RHO = 0.9, MIRROR_LAMP_HALF = 0.15;
        // The series of the comment above: {the first term E_1(P), the sum over the trips}. A midpoint quadrature
        // (the floor in cells of 0.15, the lamp 20 x 20; the sum moves by under 0.01 % at 0.10), made once.
        struct MirrorSeries {
            double first, total;
        };
        const MirrorSeries& mirror_series() {
            static const MirrorSeries series = [] {
                const double rm = MIRROR_RHO, rf = FLOOR_RHO, half = 1.5;
                const auto inside = [&](double x, double z) { return std::fabs(x) <= half && std::fabs(z) <= half; };
                // The transmission of the path y -> M -> x through the two sheets (each leg crosses each).
                const auto transmission = [&](double yx, double yz, double xx, double xz) {
                    const double mx = 0.5 * (yx + xx), mz = 0.5 * (yz + xz);
                    double t = 1.0;
                    const double heights[2] = {SHEET_Y_A, SHEET_Y_B}, covers[2] = {SHEET_COVER_A, SHEET_COVER_B};
                    for (int s = 0; s < 2; ++s) {
                        const double f = heights[s] / 2.0;
                        t *= inside(yx + f * (mx - yx), yz + f * (mz - yz)) ? 1.0 - covers[s] : 1.0;
                        t *= inside(xx + f * (mx - xx), xz + f * (mz - xz)) ? 1.0 - covers[s] : 1.0;
                    }
                    return t;
                };
                const auto kernel = [](double dx, double dz) {
                    const double r = 16.0 + dx * dx + dz * dz;
                    return 16.0 / (r * r);
                };
                const double g = 0.15;
                const int n = static_cast<int>(std::lround(6.0 / g));
                std::vector<double> ys(static_cast<std::size_t>(n) * n), yz(ys.size());
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        ys[static_cast<std::size_t>(i) * n + j] = -3.0 + g * (i + 0.5);
                        yz[static_cast<std::size_t>(i) * n + j] = -3.0 + g * (j + 0.5);
                    }
                }
                const int m = 20;
                const double side = 2.0 * MIRROR_LAMP_HALF / m, area = side * side;
                const auto e1 = [&](double x, double z) {
                    double sum = 0.0;
                    for (int a = 0; a < m; ++a) {
                        for (int b = 0; b < m; ++b) {
                            const double lx = 1.0 - MIRROR_LAMP_HALF + side * (a + 0.5);
                            const double lz = -MIRROR_LAMP_HALF + side * (b + 0.5);
                            sum += kernel(x - lx, z - lz) * transmission(lx, lz, x, z) * area;
                        }
                    }
                    return rm * SHEET_LAMP_L * sum;
                };
                std::vector<double> e(ys.size());
                for (std::size_t k = 0; k < e.size(); ++k) {
                    e[k] = e1(ys[k], yz[k]);
                }
                MirrorSeries out{e1(0.0, 0.0), 0.0};
                out.total = out.first;
                for (int trip = 2; trip <= 8; ++trip) {
                    double at_p = 0.0;
                    std::vector<double> next(e.size());
                    for (std::size_t x = 0; x < e.size(); ++x) {
                        double sum = 0.0;
                        for (std::size_t y = 0; y < e.size(); ++y) {
                            sum += e[y] * kernel(ys[y] - ys[x], yz[y] - yz[x]) * transmission(ys[y], yz[y], ys[x], yz[x]);
                        }
                        next[x] = rf * rm / PI * sum * g * g;
                    }
                    for (std::size_t y = 0; y < e.size(); ++y) {
                        at_p += e[y] * kernel(ys[y], yz[y]) * transmission(ys[y], yz[y], 0.0, 0.0);
                    }
                    out.total += rf * rm / PI * at_p * g * g;
                    e = next;
                }
                return out;
            }();
            return series;
        }
        Real mirror_irradiance() {
            const Real r2 = 4.0 * 4.0 + 1.0, c = 4.0 / std::sqrt(r2);
            const Real A = 4.0 * MIRROR_LAMP_HALF * MIRROR_LAMP_HALF;
            return MIRROR_RHO * sheet_coefficient() * sheet_coefficient() * SHEET_LAMP_L * A * c * c / r2;
        }
        Scene toy_two_sheets_mirror(int w, int h) {
            Kit k("toy_two_sheets_mirror");
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({FLOOR_RHO, FLOOR_RHO, FLOOR_RHO}));
            k.slab("mirror", {-3.0, 2.0, -3.0}, {3.0, 2.1, 3.0}, k.mirror({MIRROR_RHO, MIRROR_RHO, MIRROR_RHO}));
            const int lit = lambert(k, {}, {SHEET_LAMP_L, SHEET_LAMP_L, SHEET_LAMP_L});
            k.quad({Real(1.0 - MIRROR_LAMP_HALF), 0.002, Real(-MIRROR_LAMP_HALF)}, 2.0 * MIRROR_LAMP_HALF * X,
                   2.0 * MIRROR_LAMP_HALF * Z, Y, lit, -1);
            k.region("lamp", {Real(1.0 - MIRROR_LAMP_HALF), 0.0, Real(-MIRROR_LAMP_HALF)},
                     {Real(1.0 + MIRROR_LAMP_HALF), 0.02, Real(MIRROR_LAMP_HALF)});
            horizontal_sheet(k, "sheet_a", SHEET_Y_A, 1.5, sheet_material(k, SHEET_COVER_A));
            horizontal_sheet(k, "sheet_b", SHEET_Y_B, 1.5, sheet_material(k, SHEET_COVER_B));
            k.camera({-1.0, 0.4, 1.0}, {0.0, 0.05, 0.0}, 50.0, w, h);  // below the sheets
            return k.scene;
        }

        // ---- toy_occluders_* ---------------------------------------------------------------------------
        // A square area lamp (half side `half`) facing down at height 2 over a floor; plates (thin boxes
        // spanning z in [-1.6, 1.6], so every blocking is a blocking of the lamp's x range) at heights hb, each
        // blocking an x interval [lo, hi]. From the floor point P = (xP, 0, 0) a point x of a plate at height hb
        // is seen at x_lamp = xP + (x - xP) k, k = 2 / hb, in the lamp's plane. So the lamp's lit part is the
        // lamp less the union of the plates' projected intervals (clipped to [-half, half]), whole in z. What a
        // right read gives is the IRRADIANCE fraction: the lamp's area weighted by cos(t_P) cos(t_L) / r^2 =
        // h^2 / (h^2 + d^2)^2 (d the horizontal distance of the lamp's point to P) over the lit part, divided by
        // the same over the whole lamp. It is computed here by a midpoint quadrature (400 x 400 on the whole
        // lamp, the same density on each lit interval; the lit intervals are exact) and printed as such; the
        // AREA fraction is printed beside it (it is the irradiance fraction for a lamp small against h).
        // (a) nothing between; (b) a plate at 1.0 with two slits (open x in [-0.3, -0.1] and [0.1, 0.3]);
        // (c) two plates whose projections overlap (at 0.8 blocking [-0.5, 0] and at 1.4 blocking [-0.2, 0.2]),
        // at xP = 0, 0.1, 0.2, where the lit part is the right end of the lamp (never 0); (d) a lamp of half
        // side 0.01, which lies inside one direction node of the gather (0.02 / 2 = 0.01 rad), under a plate at
        // 1.0 blocking x >= 0, with the points at xP = -0.005, 0, 0.005.
        struct Plate {
            Real height, lo, hi;
        };
        struct OccluderSetup {
            Real half;
            std::vector<Plate> plates;
            std::vector<Real> points;
        };
        constexpr Real OCCLUDER_LAMP_H = 2.0, OCCLUDER_REACH = 1.5, OCCLUDER_LAMP_L = 4.0;
        OccluderSetup occluder_setup(const std::string& variant) {
            if (variant == "none") {
                return {0.5, {}, {-0.3, 0.0, 0.4}};
            }
            if (variant == "slits") {
                return {0.5,
                        {{1.0, -OCCLUDER_REACH, -0.3}, {1.0, -0.1, 0.1}, {1.0, 0.3, OCCLUDER_REACH}},
                        {-0.3, 0.0, 0.4}};
            }
            if (variant == "overlap") {
                return {0.5, {{0.8, -0.5, 0.0}, {1.4, -0.2, 0.2}}, {0.0, 0.1, 0.2}};
            }
            return {0.01, {{1.0, 0.0, OCCLUDER_REACH}}, {-0.005, 0.0, 0.005}};
        }
        // The lit intervals of the lamp's x range from P = (xP, 0, 0): the lamp less the projected plates.
        std::vector<std::pair<Real, Real>> lit_intervals(const OccluderSetup& s, Real xP) {
            std::vector<std::pair<Real, Real>> blocked;
            for (const Plate& p : s.plates) {
                const Real k = OCCLUDER_LAMP_H / p.height;
                const Real a = std::max(xP + (p.lo - xP) * k, -s.half), b = std::min(xP + (p.hi - xP) * k, s.half);
                if (b > a) {
                    blocked.push_back({a, b});
                }
            }
            std::sort(blocked.begin(), blocked.end());
            std::vector<std::pair<Real, Real>> lit;
            Real end = -s.half;
            for (const auto& iv : blocked) {
                if (iv.first > end) {
                    lit.push_back({end, iv.first});
                }
                end = std::max(end, iv.second);
            }
            if (end < s.half) {
                lit.push_back({end, s.half});
            }
            return lit;
        }
        // The area fraction of the lamp that is lit.
        Real lit_fraction(const OccluderSetup& s, Real xP) {
            Real length = 0.0;
            for (const auto& iv : lit_intervals(s, xP)) {
                length += iv.second - iv.first;
            }
            return length / (2.0 * s.half);
        }
        // The irradiance fraction at xP: the weight h^2 / (h^2 + d^2)^2 summed (midpoint, 400 samples across
        // the lamp's width, the same density in each lit interval, 400 across z) over the lit part, over the
        // same over the whole lamp (always positive: the weight is).
        // The integral of the weight h^2 / (h^2 + d^2)^2 over the lamp's strip u in [u0, u1] (all v): the
        // irradiance at P is the lamp's radiance times it.
        Real weight_integral(const OccluderSetup& s, Real xP, Real u0, Real u1) {
            const int N = 400;
            const int nu = std::max(16, static_cast<int>(std::lround(N * (u1 - u0) / (2.0 * s.half))));
            double sum = 0.0;
            for (int i = 0; i < nu; ++i) {
                const double u = u0 + (u1 - u0) * (i + 0.5) / nu;
                for (int j = 0; j < N; ++j) {
                    const double v = -s.half + 2.0 * s.half * (j + 0.5) / N;
                    const double d2 = (u - xP) * (u - xP) + v * v;
                    const double r2 = OCCLUDER_LAMP_H * OCCLUDER_LAMP_H + d2;
                    sum += OCCLUDER_LAMP_H * OCCLUDER_LAMP_H / (r2 * r2) * (u1 - u0) / nu;
                }
            }
            return static_cast<Real>(sum * 2.0 * s.half / N);
        }
        Real irradiance_fraction(const OccluderSetup& s, Real xP) {
            Real lit = 0.0;
            for (const auto& iv : lit_intervals(s, xP)) {
                lit += weight_integral(s, xP, iv.first, iv.second);
            }
            return lit / weight_integral(s, xP, -s.half, s.half);
        }
        Scene toy_occluders(const std::string& variant, int w, int h) {
            const OccluderSetup s = occluder_setup(variant);
            Kit k("toy_occluders_" + variant);
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({FLOOR_RHO, FLOOR_RHO, FLOOR_RHO}));
            lamp_down(k, "lamp", 0.0, 0.0, OCCLUDER_LAMP_H, s.half, s.half, OCCLUDER_LAMP_L);
            const int grey = k.diffuse({0.3, 0.3, 0.3});
            int n = 0;
            for (const Plate& p : s.plates) {
                const Vec3 lo{p.lo, Real(p.height - 0.01), Real(-1.6)}, hi{p.hi, Real(p.height + 0.01), Real(1.6)};
                k.solid(lo, hi, grey);
                k.region("plate_" + std::to_string(n++), lo, hi);
            }
            // Below every plate and near the points. The small lamp's three points are 0.005 apart and the window is
            // +-0.002 wide in x: a pixel must be a few millimetres, so that camera looks steeply down from 0.5 away
            // (the other variants' points are 0.1 or more apart and keep the oblique one).
            if (variant == "small_lamp") {
                k.camera({0.05, 0.5, 0.25}, {0.0, 0.0, 0.0}, 20.0, w, h);
            } else {
                k.camera({0.9, 0.5, 1.0}, {0.1, 0.0, 0.0}, 40.0, w, h);
            }
            return k.scene;
        }

        // ---- toy_fog_slab, toy_fog_sheet ---------------------------------------------------------------
        // A path of length D = 3 through a fog of extinction sigma = 0.7 that absorbs only (albedo 0), from a
        // camera outside it to an emitting wall of radiance 1 (rho 0) at its end. With an index-matched clear
        // closed glass slab of thickness L = 0.4 in the path (no medium inside a closed solid), the straight
        // transmission is exp(-sigma (D - L)); with a thin sheet of the same glass instead (not closed), it is
        // exp(-sigma D). The glass is a surface of base colour 0.99, which tints a transmission at each of
        // its surfaces if the material model does so: the closed forms below are of the fog alone and the tint
        // is given as a second value (0.99^2 for the slab's two surfaces, 0.99^2 for the sheet's two sides).
        constexpr Real FOG_D = 3.0, FOG_SIGMA = 0.7, FOG_L = 0.4, FOG_TINT = 0.99;
        Scene fog_scene(bool slab, int w, int h) {
            Kit k(slab ? "toy_fog_slab" : "toy_fog_sheet");
            k.region("fog", {0.0, -0.5, -0.5}, {FOG_D, 0.5, 0.5});
            k.scene.media.push_back({static_cast<int>(k.scene.regions.size()) - 1, FOG_SIGMA, {}, 0.0, {}});
            const int clear = k.glass({FOG_TINT, FOG_TINT, FOG_TINT}, 1.0);
            if (slab) {
                k.solid({1.0, -0.3, -0.3}, {Real(1.0 + FOG_L), 0.3, 0.3}, clear);
            } else {
                const std::size_t first = k.scene.triangles.size();
                k.quad({1.2, -0.3, -0.3}, 0.6 * Y, 0.6 * Z, -1.0 * X, clear, -1);
                for (std::size_t t = first; t < k.scene.triangles.size(); ++t) {
                    k.scene.triangles[t].two_sided = true;
                }
            }
            const int lit = lambert(k, {}, {1.0, 1.0, 1.0});
            k.slab("wall", {FOG_D, -0.6, -0.6}, {Real(FOG_D + 0.1), 0.6, 0.6}, lit);
            k.camera({-0.5, 0.0, 0.0}, {FOG_D, 0.0, 0.0}, 10.0, w, h);
            return k.scene;
        }

        // ---- toy_black_channel -------------------------------------------------------------------------
        // A wall of base colour (0, 0.6, 0.6) lit by a sun straight on (irradiance pi), beside an emitting
        // patch of albedo 0 and radiance 0.5. No channel is read as known where the albedo is zero: the wall's
        // radiance is exactly (0, 0.6, 0.6) (its red channel 0, not a small number) and the patch's exactly 0.5
        // in each channel.
        Scene toy_black_channel(int w, int h) {
            Kit k("toy_black_channel");
            k.slab("wall", {-1.0, 0.0, -0.1}, {1.0, 2.0, 0.0}, k.diffuse({0.0, 0.6, 0.6}));
            const int lit = lambert(k, {}, {0.5, 0.5, 0.5});
            k.quad({0.2, 0.5, 0.002}, 0.4 * X, 0.5 * Y, Z, lit, -1);
            k.region("patch", {0.2, 0.5, 0.0}, {0.6, 1.0, 0.02});
            k.scene.directionals.push_back({{0.0, 0.0, -1.0}, {PI, PI, PI}, 0.0});
            k.camera({0.0, 1.0, 3.0}, {0.0, 1.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

    }  // namespace

    std::vector<std::string> toy_scene_names() {
        return {"toy_uniform",           "toy_ramp",           "toy_narrow_beam",       "toy_identity_10",
                "toy_corner_layers",     "toy_two_sheets",     "toy_two_sheets_mirror", "toy_occluders_none",
                "toy_occluders_slits",   "toy_occluders_overlap", "toy_occluders_small_lamp", "toy_fog_slab",
                "toy_fog_sheet",         "toy_black_channel"};
    }

    Scene toy_scene_by_name(const std::string& name, int w, int h) {
        if (name == "toy_uniform") return toy_uniform(w, h);
        if (name == "toy_ramp") return toy_ramp(w, h);
        if (name == "toy_narrow_beam") return toy_narrow_beam(w, h);
        if (name == "toy_identity_10") return toy_identity_10(w, h);
        if (name == "toy_corner_layers") return toy_corner_layers(w, h);
        if (name == "toy_two_sheets") return toy_two_sheets(w, h);
        if (name == "toy_two_sheets_mirror") return toy_two_sheets_mirror(w, h);
        if (name == "toy_occluders_none") return toy_occluders("none", w, h);
        if (name == "toy_occluders_slits") return toy_occluders("slits", w, h);
        if (name == "toy_occluders_overlap") return toy_occluders("overlap", w, h);
        if (name == "toy_occluders_small_lamp") return toy_occluders("small_lamp", w, h);
        if (name == "toy_fog_slab") return fog_scene(true, w, h);
        if (name == "toy_fog_sheet") return fog_scene(false, w, h);
        if (name == "toy_black_channel") return toy_black_channel(w, h);
        throw std::invalid_argument("unknown toy scene '" + name + "'");
    }

    std::vector<ToyExpected> toy_expected(const std::string& name) {
        std::vector<ToyExpected> out;
        if (name == "toy_uniform") {
            out.push_back({"radiance of every patch and pixel", UNIFORM_E / (1.0 - UNIFORM_RHO),
                           "e / (1 - rho): the furnace"});
        } else if (name == "toy_ramp") {
            for (const Real x : {0.25, 0.5, 0.75}) {
                out.push_back({"radiance at x = " + std::to_string(x).substr(0, 4), Real(0.99 * x * RAMP_E / PI),
                               "0.99 x E / pi (the texture is linear in x)"});
            }
        } else if (name == "toy_narrow_beam") {
            out.push_back({"flux landed on the floor", beam_flux(), "I 2 pi (1 - cos alpha)"});
            out.push_back({"flux reflected by the floor", BEAM_RHO * beam_flux(), "rho I 2 pi (1 - cos alpha)"});
            out.push_back({"centroid x", 0.0, "the axis' point"});
            out.push_back({"centroid z", 0.0, "the axis' point"});
            out.push_back({"mean squared distance to the axis", beam_second_moment(BEAM_HEIGHT),
                           "d^2 (1 - cos alpha) / cos alpha"});
        } else if (name == "toy_identity_10") {
            out.push_back({"flux on the wall after ten cells", beam_flux(), "I 2 pi (1 - cos alpha): unchanged"});
            out.push_back({"centroid x", 0.0, "the axis"});
            out.push_back({"centroid y", 1.0, "the axis"});
            out.push_back({"mean squared distance to the axis", beam_second_moment(IDENTITY_D),
                           "d^2 (1 - cos alpha) / cos alpha: unchanged by ten identity interfaces"});
        } else if (name == "toy_corner_layers") {
            const char* const channel[3] = {"red", "green", "blue"};
            for (const Real s : {0.05, 0.5, 2.0}) {
                for (int c = 0; c < 3; ++c) {
                    const Real L_B = CORNER_B[c] * CORNER_E / PI;
                    const Real first = CORNER_FLOOR * L_B * corner_view_factor(s);
                    const std::string at = std::string(channel[c]) + ", s = " + std::to_string(s).substr(0, 4);
                    out.push_back({"floor radiance, first bounce (lower end), " + at, first,
                                   "rho_F L_B F(s), F = [atan(W / s) - (s / q) atan(W / q)] / pi, q = sqrt(s^2 + H^2), the finite wall; the layer behind must add nothing",
                                   1});
                    out.push_back({"floor radiance, all bounces (upper end), " + at,
                                   Real(first / (1.0 - CORNER_B[c] * CORNER_FLOOR / 4.0)),
                                   "first bounce / (1 - rho_B rho_F / 4): the wall and the floor each see the other in "
                                   "at most half their hemisphere",
                                   2});
                }
            }
        } else if (name == "toy_two_sheets") {
            const Real E0 = rectangle_irradiance(SHEET_LAMP_L, SHEET_LAMP_HALF, SHEET_LAMP_HALF, SHEET_LAMP_H);
            out.push_back({"direct coefficient", sheet_coefficient(), "(1 - 0.25)(1 - 0.5)"});
            out.push_back({"direct irradiance at P, unobstructed", E0, "rectangle formula"});
            out.push_back({"direct irradiance at P", sheet_coefficient() * E0, "0.375 E0"});
        } else if (name == "toy_two_sheets_mirror") {
            const MirrorSeries& series = mirror_series();
            const Real no_sheets = mirror_irradiance() / (sheet_coefficient() * sheet_coefficient());
            out.push_back({"coefficient of the light at P over the mirror's, no sheets", static_cast<Real>(series.total) / no_sheets,
                           "the series of all trips (1.058 times the first term) over the small-lamp value with no sheets"});
            out.push_back({"irradiance at P, all trips", static_cast<Real>(series.total),
                           "lamp -> mirror -> P and k trips floor -> mirror -> floor, by quadrature with the sheets' exact crossings"});
            out.push_back({"irradiance at P, the mirror path alone (lamp -> mirror -> P)", static_cast<Real>(series.first),
                           "the first term: a picture holds all trips, so this line is n/a"});
        } else if (name.rfind("toy_occluders_", 0) == 0) {
            const OccluderSetup s = occluder_setup(name.substr(14));
            for (const Real x : s.points) {
                const std::string at = " at x = " + std::to_string(x).substr(0, 6);
                out.push_back({"irradiance fraction" + at, irradiance_fraction(s, x),
                               "the lit part of the lamp (its area less the plates' intervals projected on the lamp's "
                               "plane) weighted by h^2 / (h^2 + d^2)^2, over the whole lamp's: quadrature"});
                out.push_back({"area fraction" + at, lit_fraction(s, x),
                               "the lit area over the lamp's area (the irradiance fraction for a small lamp)"});
            }
        } else if (name == "toy_fog_slab") {
            out.push_back({"straight transmission (fog alone)", std::exp(-FOG_SIGMA * (FOG_D - FOG_L)),
                           "exp(-sigma (D - L)): no medium inside the closed slab"});
            out.push_back({"with the glass's base colour on two surfaces", std::exp(-FOG_SIGMA * (FOG_D - FOG_L)) *
                                                                             FOG_TINT * FOG_TINT,
                           "times 0.99^2 if the material tints its transmission"});
        } else if (name == "toy_fog_sheet") {
            out.push_back({"straight transmission (fog alone)", std::exp(-FOG_SIGMA * FOG_D),
                           "exp(-sigma D): a thin sheet displaces nothing"});
            out.push_back({"with the glass's base colour on two sides",
                           std::exp(-FOG_SIGMA * FOG_D) * FOG_TINT * FOG_TINT,
                           "times 0.99^2 if the material tints its transmission"});
        } else if (name == "toy_black_channel") {
            out.push_back({"wall radiance, red", 0.0, "rho_red = 0: exactly 0"});
            out.push_back({"wall radiance, green", 0.6, "rho E / pi"});
            out.push_back({"wall radiance, blue", 0.6, "rho E / pi"});
            out.push_back({"emitting patch radiance, each channel", 0.5, "its emission; rho 0"});
        } else {
            throw std::invalid_argument("unknown toy scene '" + name + "'");
        }
        return out;
    }

    namespace {

        // ---- the measured values (toy_measured) ---------------------------------------------------------
        // The geometry of the camera of a picture: the line of the point (fi, fj) of the image (pixel (i, j)'s
        // centre is (i + 0.5, j + 0.5)) is forward + (2 fi / w - 1) tan_x right - (2 fj / h - 1) tan_y up
        // (scene/types.hpp), and a plane of the scene is given by an axis and a value.
        struct PlaneView {
            const Camera& cam;
            const std::vector<Real>& rgb;
            int axis;
            Real value;
            // The face the plane's measure is of: its extent in the plane's two other axes (u the axis (axis + 1)
            // % 3, v the axis (axis + 2) % 3). A pixel counts only where its whole footprint lies INSIDE it: a
            // pixel whose line meets the plane outside the face (or only partly inside) sees something else.
            Real lo_u, hi_u, lo_v, hi_v;

            // The point where the line of the image point (fi, fj) meets the plane; false when it does not
            // (parallel, or behind the eye).
            bool meet(Real fi, Real fj, Vec3* out) const {
                const Vec3 d = cam.forward + (2.0 * fi / cam.width - 1.0) * cam.tan_half_x * cam.right -
                               (2.0 * fj / cam.height - 1.0) * cam.tan_half_y * cam.up;
                if (d[axis] == 0.0) {
                    return false;
                }
                const Real s = (value - cam.eye[axis]) / d[axis];
                if (!(s > 0.0)) {
                    return false;
                }
                *out = cam.eye + s * d;
                return true;
            }

            // What a pixel covers on the plane: its centre, the area (the parallelogram of the corners (i, j),
            // (i + 1, j), (i, j + 1)) and the bounding box of its four corners in (u, v); false when a corner or
            // the centre misses the plane or lies outside the face.
            struct Cover {
                Vec3 centre;
                Real area = 0.0;
                Real u_lo = 0.0, u_hi = 0.0, v_lo = 0.0, v_hi = 0.0;
            };
            bool cover(int i, int j, Cover* out) const {
                const int au = (axis + 1) % 3, av = (axis + 2) % 3;
                Vec3 c, p[4];
                if (!meet(i + 0.5, j + 0.5, &c) || !meet(i, j, &p[0]) || !meet(i + 1.0, j, &p[1]) ||
                    !meet(i + 1.0, j + 1.0, &p[2]) || !meet(i, j + 1.0, &p[3])) {
                    return false;
                }
                out->u_lo = out->v_lo = std::numeric_limits<Real>::max();
                out->u_hi = out->v_hi = std::numeric_limits<Real>::lowest();
                for (const Vec3& q : p) {
                    out->u_lo = std::min(out->u_lo, q[au]);
                    out->u_hi = std::max(out->u_hi, q[au]);
                    out->v_lo = std::min(out->v_lo, q[av]);
                    out->v_hi = std::max(out->v_hi, q[av]);
                }
                if (out->u_lo < lo_u || out->u_hi > hi_u || out->v_lo < lo_v || out->v_hi > hi_v) {
                    return false;
                }
                out->centre = c;
                out->area = length(cross(p[1] - p[0], p[3] - p[0]));
                return true;
            }

            // The pixel's value: channel c, or (c < 0) the mean of the three.
            Real pixel(int i, int j, int c) const {
                const std::size_t k = (static_cast<std::size_t>(j) * cam.width + i) * 3;
                return c >= 0 ? rgb[k + static_cast<std::size_t>(c)] : (rgb[k] + rgb[k + 1] + rgb[k + 2]) / 3.0;
            }

            // The measure at the point (u0, v0) of the face over the window of half widths (wu, wv): the mean of
            // the pixels on the face, each weighted by the share of its footprint (the bounding box of its four
            // corners) that lies inside the window. A pixel whose footprint is wider than the window (in u or in
            // v) is not a measure of the point and is left out; when no pixel is left the value is NaN and `why`
            // says why (no pixel of the face reaches the window; or the pixels that reach it are all wider).
            Real window(Real u0, Real v0, Real wu, Real wv, int c, std::string* why = nullptr) const {
                double sum = 0.0, weight = 0.0;
                long reaching = 0, wide = 0;
                Real widest_u = 0.0, widest_v = 0.0;
                for (int j = 0; j < cam.height; ++j) {
                    for (int i = 0; i < cam.width; ++i) {
                        Cover cv;
                        if (!cover(i, j, &cv)) {
                            continue;
                        }
                        const Real ou = std::min(cv.u_hi, u0 + wu) - std::max(cv.u_lo, u0 - wu);
                        const Real ov = std::min(cv.v_hi, v0 + wv) - std::max(cv.v_lo, v0 - wv);
                        if (!(ou > 0.0) || !(ov > 0.0)) {
                            continue;
                        }
                        ++reaching;
                        const Real fu = cv.u_hi - cv.u_lo, fv = cv.v_hi - cv.v_lo;
                        if (fu > 2.0 * wu || fv > 2.0 * wv) {
                            ++wide;
                            widest_u = std::max(widest_u, fu);
                            widest_v = std::max(widest_v, fv);
                            continue;
                        }
                        const double share = static_cast<double>(ou) * ov / (static_cast<double>(fu) * fv);
                        sum += share * pixel(i, j, c);
                        weight += share;
                    }
                }
                if (weight > 0.0) {
                    return static_cast<Real>(sum / weight);
                }
                if (why) {
                    char text[200];
                    if (wide > 0) {
                        std::snprintf(text, sizeof text,
                                      "the %ld pixels that reach the window are wider than it (footprint up to %.3g x %.3g "
                                      "against the window %.3g x %.3g)",
                                      wide, static_cast<double>(widest_u), static_cast<double>(widest_v),
                                      static_cast<double>(2.0 * wu), static_cast<double>(2.0 * wv));
                    } else {
                        std::snprintf(text, sizeof text, "no pixel lying wholly on the face reaches the window (%ld did)",
                                      reaching);
                    }
                    *why = text;
                }
                return std::numeric_limits<Real>::quiet_NaN();
            }

            // The moments of the light a lit face of albedo rho received: the sums over the pixels that lie on
            // the face of E = pi L / rho times the area each covers (only the face's own pixels).
            struct Moments {
                Real flux = 0.0, reflected = 0.0, centroid_u = 0.0, centroid_v = 0.0, spread = 0.0;
            };
            Moments moments(Real rho, Real axis_u, Real axis_v) const {
                const int au = (axis + 1) % 3, av = (axis + 2) % 3;
                double flux = 0.0, reflected = 0.0, mu = 0.0, mv = 0.0, spread = 0.0;
                for (int j = 0; j < cam.height; ++j) {
                    for (int i = 0; i < cam.width; ++i) {
                        Cover cv;
                        if (!cover(i, j, &cv)) {
                            continue;
                        }
                        const Real u = cv.centre[au], v = cv.centre[av];
                        const double radiance = pixel(i, j, -1);
                        const double e = PI * radiance / rho * cv.area;
                        flux += e;
                        reflected += PI * radiance * cv.area;
                        mu += e * u;
                        mv += e * v;
                        spread += e * ((u - axis_u) * (u - axis_u) + (v - axis_v) * (v - axis_v));
                    }
                }
                Moments m;
                const Real nan = std::numeric_limits<Real>::quiet_NaN();
                m.flux = static_cast<Real>(flux);
                m.reflected = static_cast<Real>(reflected);
                m.centroid_u = flux > 0.0 ? static_cast<Real>(mu / flux) : nan;
                m.centroid_v = flux > 0.0 ? static_cast<Real>(mv / flux) : nan;
                m.spread = flux > 0.0 ? static_cast<Real>(spread / flux) : nan;
                return m;
            }
        };

        constexpr Real NOT_MEASURED = std::numeric_limits<Real>::quiet_NaN();

    }  // namespace

    std::vector<Real> toy_measured(const std::string& name, const Camera& cam, const std::vector<Real>& rgb,
                                   std::vector<std::string>* notes) {
        if (rgb.size() != static_cast<std::size_t>(cam.width) * cam.height * 3) {
            throw std::invalid_argument("toy_measured: the picture is not the camera's size");
        }
        std::vector<Real> out;
        std::vector<std::string> why;  // one note a line: "" or the reason the line is n/a
        const Real nan = NOT_MEASURED;
        // A window measure: the value, and its reason into the notes when it is n/a.
        const auto measure = [&](const PlaneView& view, Real u0, Real v0, Real wu, Real wv, int c) {
            std::string reason;
            const Real v = view.window(u0, v0, wu, wv, c, &reason);
            out.push_back(v);
            why.push_back(reason);
            return v;
        };
        if (name == "toy_uniform") {
            double sum = 0.0;
            for (const Real v : rgb) {
                sum += v;
            }
            out.push_back(static_cast<Real>(sum / static_cast<double>(rgb.size())));
        } else if (name == "toy_ramp") {
            const PlaneView floor{cam, rgb, 1, 0.0, -0.5, 0.5, 0.0, 1.0};  // the strip: u = z, v = x
            for (const Real x : {0.25, 0.5, 0.75}) {
                measure(floor, 0.0, x, 0.2, 0.02, -1);
            }
        } else if (name == "toy_narrow_beam") {
            const PlaneView floor{cam, rgb, 1, 0.0, -1.0, 1.0, -1.0, 1.0};  // u = z, v = x
            const PlaneView::Moments m = floor.moments(BEAM_RHO, 0.0, 0.0);
            out.push_back(m.flux);
            out.push_back(m.reflected);
            out.push_back(m.centroid_v);  // x
            out.push_back(m.centroid_u);  // z
            out.push_back(m.spread);
        } else if (name == "toy_identity_10") {
            const PlaneView wall{cam, rgb, 2, 3.0, -1.0, 1.0, 0.0, 2.0};  // u = x, v = y
            const PlaneView::Moments m = wall.moments(0.5, 0.0, 1.0);
            out.push_back(m.flux);
            out.push_back(m.centroid_u);
            out.push_back(m.centroid_v);
            out.push_back(m.spread);
        } else if (name == "toy_corner_layers") {
            const PlaneView floor{cam, rgb, 1, 0.0, -2.0, 2.0, -CORNER_W, CORNER_W};  // u = z, v = x
            for (const Real s : {0.05, 0.5, 2.0}) {
                for (int c = 0; c < 3; ++c) {
                    const Real v = measure(floor, -2.0 + s, 0.0, std::max<Real>(0.1 * s, 0.025), 0.3, c);
                    out.push_back(v);  // the upper end's line: one measurement between the two ends
                    why.push_back(why.back());
                }
            }
        } else if (name == "toy_two_sheets") {
            const PlaneView floor{cam, rgb, 1, 0.0, -3.0, 3.0, -3.0, 3.0};
            std::string reason;
            const Real e = PI * floor.window(0.0, 0.0, 0.05, 0.05, -1, &reason) / FLOOR_RHO;
            const Real e0 = rectangle_irradiance(SHEET_LAMP_L, SHEET_LAMP_HALF, SHEET_LAMP_HALF, SHEET_LAMP_H);
            out.push_back(e / e0);  // the measured irradiance over the unobstructed closed form
            out.push_back(nan);     // the unobstructed lamp is not in this picture
            out.push_back(e);
            why.push_back(reason);
            why.push_back("the unobstructed lamp is not in this picture");
            why.push_back(reason);
        } else if (name == "toy_two_sheets_mirror") {
            const PlaneView floor{cam, rgb, 1, 0.0, -3.0, 3.0, -3.0, 3.0};
            std::string reason;
            const Real e = PI * floor.window(0.0, 0.0, 0.05, 0.05, -1, &reason) / FLOOR_RHO;
            out.push_back(e / (mirror_irradiance() / (sheet_coefficient() * sheet_coefficient())));
            out.push_back(e);
            out.push_back(nan);
            why.push_back(reason);
            why.push_back(reason);
            why.push_back("the picture holds all trips, not the first term alone");
        } else if (name.rfind("toy_occluders_", 0) == 0) {
            const OccluderSetup s = occluder_setup(name.substr(14));
            const PlaneView floor{cam, rgb, 1, 0.0, -3.0, 3.0, -3.0, 3.0};  // u = z, v = x
            const Real window_x = s.half < 0.1 ? 0.002 : 0.02;
            for (const Real x : s.points) {
                std::string reason;
                const Real e = PI * floor.window(0.0, x, 0.05, window_x, -1, &reason) / FLOOR_RHO;
                out.push_back(e / (OCCLUDER_LAMP_L * weight_integral(s, x, -s.half, s.half)));
                out.push_back(nan);  // the area fraction is not a thing a picture gives
                why.push_back(reason);
                why.push_back("the area fraction is not a thing a picture gives");
            }
        } else if (name == "toy_fog_slab" || name == "toy_fog_sheet") {
            const PlaneView wall{cam, rgb, 0, FOG_D, -0.6, 0.6, -0.6, 0.6};  // u = y, v = z
            measure(wall, 0.0, 0.0, 0.1, 0.1, -1);
            out.push_back(out.back());
            why.push_back(why.back());
        } else if (name == "toy_black_channel") {
            const PlaneView wall{cam, rgb, 2, 0.0, -1.0, 1.0, 0.0, 2.0};     // u = x, v = y
            const PlaneView patch{cam, rgb, 2, 0.002, 0.2, 0.6, 0.5, 1.0};   // the emitting quad
            for (int c = 0; c < 3; ++c) {
                measure(wall, -0.5, 1.0, 0.05, 0.05, c);
            }
            measure(patch, 0.4, 0.75, 0.05, 0.05, -1);
        } else {
            throw std::invalid_argument("unknown toy scene '" + name + "'");
        }
        why.resize(out.size());
        if (notes) {
            *notes = why;
        }
        if (out.size() != toy_expected(name).size()) {
            throw std::logic_error("toy_measured: " + name + " measures " + std::to_string(out.size()) +
                                   " values for " + std::to_string(toy_expected(name).size()) + " expected lines");
        }
        return out;
    }

}  // namespace bolt
