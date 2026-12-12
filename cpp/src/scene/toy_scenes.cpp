// The toy scenes (include/bolt/scene/toy_scenes.hpp): each a few surfaces, each with the closed form of what a
// right read gives, written beside the scene that has it. The numbers of a scene (its constants) are shared by
// the scene and its closed form, so that the one cannot change without the other. Radiance is the unit of the
// picture (a Lambert surface of albedo rho under irradiance E has radiance rho E / pi); a lamp's radiance L.
#include "bolt/scene/toy_scenes.hpp"

#include <algorithm>
#include <cmath>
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

        // A partly covered sheet: a metallic-roughness material of base colour 0.3 and coverage `cover` (BLEND,
        // alpha factor `cover`, no texture: the coverage is `cover` at every point and every angle).
        int sheet_material(Kit& k, Real cover) {
            Material m;
            m.rho = {0.3, 0.3, 0.3};
            m.gltf = true;
            m.metallic = 0.0;
            m.roughness = 1.0;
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
            k.slab("ceiling", {-1 - t, 2.0, -1 - t}, {1 + t, 2.0 + t, 1 + t}, wall);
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
            k.camera({0.0, 1.0, 4.0}, {0.0, 1.0, 3.0}, 30.0, w, h);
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
            k.camera({0.0, 1.5, 3.0}, {0.0, 0.3, -2.0}, 45.0, w, h);
            return k.scene;
        }

        // ---- toy_two_sheets, toy_two_sheets_mirror ------------------------------------------------------
        // A floor and a square lamp (radiance 4, half side 0.25) facing down at height 2 over the floor's
        // point P = (0, 0, 0), and two partly covered sheets between them, at heights 0.8 (cover 0.25) and 1.2
        // (cover 0.5). A line from P to the lamp passes both, so the direct coefficient is
        // (1 - 0.25)(1 - 0.5) = 0.375 at every angle, and the direct irradiance at P is 0.375 E0 with
        // E0 = rectangle_irradiance (the lamp unobstructed).
        constexpr Real SHEET_LAMP_L = 4.0, SHEET_LAMP_H = 2.0, SHEET_LAMP_HALF = 0.25, SHEET_COVER_A = 0.25,
                       SHEET_COVER_B = 0.5, SHEET_Y_A = 0.8, SHEET_Y_B = 1.2;
        Real sheet_coefficient() { return (1.0 - SHEET_COVER_A) * (1.0 - SHEET_COVER_B); }
        Scene toy_two_sheets(int w, int h) {
            Kit k("toy_two_sheets");
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({0.5, 0.5, 0.5}));
            lamp_down(k, "lamp", 0.0, 0.0, SHEET_LAMP_H, SHEET_LAMP_HALF, SHEET_LAMP_HALF, SHEET_LAMP_L);
            horizontal_sheet(k, "sheet_a", SHEET_Y_A, 1.5, sheet_material(k, SHEET_COVER_A));
            horizontal_sheet(k, "sheet_b", SHEET_Y_B, 1.5, sheet_material(k, SHEET_COVER_B));
            k.camera({2.5, 1.0, 2.5}, {0.0, 0.5, 0.0}, 50.0, w, h);
            return k.scene;
        }

        // The same with a mirror (reflectance 0.9) over the sheets at height 2 and the lamp on the floor
        // instead, at (1, 0, 0), a small square (half side 0.15) facing up, radiance 4: P sees the lamp's image
        // in the mirror, 4 away (the image at height 4, 1 aside), through both sheets twice (up and down), so
        // the coefficient is 0.375^2 and the second lamp is counted: the direct irradiance at P is
        // rho_m 0.375^2 L A cos(t_P) cos(t_L) / r^2, A = 0.3^2, r^2 = 4^2 + 1, cos t = 4 / r (the small-lamp
        // value: its relative error is of the order (0.3 / r)^2). The lamp on the floor gives P no light
        // otherwise (both are on the floor: grazing).
        constexpr Real MIRROR_RHO = 0.9, MIRROR_LAMP_HALF = 0.15;
        Real mirror_irradiance() {
            const Real r2 = 4.0 * 4.0 + 1.0, c = 4.0 / std::sqrt(r2);
            const Real A = 4.0 * MIRROR_LAMP_HALF * MIRROR_LAMP_HALF;
            return MIRROR_RHO * sheet_coefficient() * sheet_coefficient() * SHEET_LAMP_L * A * c * c / r2;
        }
        Scene toy_two_sheets_mirror(int w, int h) {
            Kit k("toy_two_sheets_mirror");
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({0.5, 0.5, 0.5}));
            k.slab("mirror", {-3.0, 2.0, -3.0}, {3.0, 2.1, 3.0}, k.mirror({MIRROR_RHO, MIRROR_RHO, MIRROR_RHO}));
            const int lit = lambert(k, {}, {SHEET_LAMP_L, SHEET_LAMP_L, SHEET_LAMP_L});
            k.quad({Real(1.0 - MIRROR_LAMP_HALF), 0.002, Real(-MIRROR_LAMP_HALF)}, 2.0 * MIRROR_LAMP_HALF * X,
                   2.0 * MIRROR_LAMP_HALF * Z, Y, lit, -1);
            k.region("lamp", {Real(1.0 - MIRROR_LAMP_HALF), 0.0, Real(-MIRROR_LAMP_HALF)},
                     {Real(1.0 + MIRROR_LAMP_HALF), 0.02, Real(MIRROR_LAMP_HALF)});
            horizontal_sheet(k, "sheet_a", SHEET_Y_A, 1.5, sheet_material(k, SHEET_COVER_A));
            horizontal_sheet(k, "sheet_b", SHEET_Y_B, 1.5, sheet_material(k, SHEET_COVER_B));
            k.camera({-2.5, 1.0, 2.5}, {0.0, 0.5, 0.0}, 50.0, w, h);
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
        constexpr Real OCCLUDER_LAMP_H = 2.0, OCCLUDER_REACH = 1.5;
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
        Real irradiance_fraction(const OccluderSetup& s, Real xP) {
            const int N = 400;
            const auto integral = [&](Real u0, Real u1) {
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
                return sum * 2.0 * s.half / N;
            };
            double lit = 0.0;
            for (const auto& iv : lit_intervals(s, xP)) {
                lit += integral(iv.first, iv.second);
            }
            return static_cast<Real>(lit / integral(-s.half, s.half));
        }
        Scene toy_occluders(const std::string& variant, int w, int h) {
            const OccluderSetup s = occluder_setup(variant);
            Kit k("toy_occluders_" + variant);
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({0.5, 0.5, 0.5}));
            lamp_down(k, "lamp", 0.0, 0.0, OCCLUDER_LAMP_H, s.half, s.half, 4.0);
            const int grey = k.diffuse({0.3, 0.3, 0.3});
            int n = 0;
            for (const Plate& p : s.plates) {
                const Vec3 lo{p.lo, Real(p.height - 0.01), Real(-1.6)}, hi{p.hi, Real(p.height + 0.01), Real(1.6)};
                k.solid(lo, hi, grey);
                k.region("plate_" + std::to_string(n++), lo, hi);
            }
            k.camera({2.5, 1.2, 2.5}, {0.0, 0.5, 0.0}, 50.0, w, h);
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
                out.push_back({"radiance at x = " + std::to_string(x).substr(0, 4), 0.99 * x * RAMP_E / PI,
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
                                   "rho_F L_B F(s), F = [atan(W / s) - (s / q) atan(W / q)] / pi, q = sqrt(s^2 + H^2), the finite wall; the layer behind must add nothing"});
                    out.push_back({"floor radiance, all bounces (upper end), " + at,
                                   first / (1.0 - CORNER_B[c] * CORNER_FLOOR / 4.0),
                                   "first bounce / (1 - rho_B rho_F / 4): the wall and the floor each see the other in "
                                   "at most half their hemisphere"});
                }
            }
        } else if (name == "toy_two_sheets") {
            const Real E0 = rectangle_irradiance(SHEET_LAMP_L, SHEET_LAMP_HALF, SHEET_LAMP_HALF, SHEET_LAMP_H);
            out.push_back({"direct coefficient", sheet_coefficient(), "(1 - 0.25)(1 - 0.5)"});
            out.push_back({"direct irradiance at P, unobstructed", E0, "rectangle formula"});
            out.push_back({"direct irradiance at P", sheet_coefficient() * E0, "0.375 E0"});
        } else if (name == "toy_two_sheets_mirror") {
            out.push_back({"direct coefficient of the path", sheet_coefficient() * sheet_coefficient(), "0.375^2"});
            out.push_back({"direct irradiance at P by the mirror", mirror_irradiance(),
                           "rho_m 0.375^2 L A cos cos / r^2 (small lamp)"});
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

}  // namespace bolt
