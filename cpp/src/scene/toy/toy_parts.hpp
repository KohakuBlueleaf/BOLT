// The parts the toy scenes share (private to the scene module): the scenes' constants, the surfaces and lamps they
// are made of, the closed forms their expected values and their builders both use, and the builders the registry
// calls by name.
#pragma once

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

    namespace toy_detail {

    using namespace kit_detail;

        // A Lambert surface of albedo rho that emits `emitted` (a channel each).
        int lambert(Kit& k, Colour rho, Colour emitted = {});

        // A rectangle facing down just under height y, centre (cx, cz), half sides hx and hz, of radiance
        // `radiance` (a channel each), in a thin region touching height y.
        void lamp_down(Kit& k, const std::string& name, Real cx, Real cz, Real y, Real hx, Real hz, Real radiance);

        // The irradiance a diffuse rectangle of radiance L and half sides hx, hz gives at the point h below
        // its centre, on a surface normal to the axis. The corner formula: a point at height h under a corner
        // of a rectangle of sides A h and B h has the configuration factor
        //   F = 1 / (2 pi) [ A / sqrt(1 + A^2) atan(B / sqrt(1 + A^2)) + B / sqrt(1 + B^2) atan(A / sqrt(1 + B^2)) ],
        // so the irradiance pi L F = (L / 2) bracket(A, B). The point under the CENTRE of the rectangle is four
        // corners, of sides a h and b h (a = hx / h, b = hz / h): E = 4 (L / 2) bracket(a, b) = 2 L bracket(a, b).
        // Checks: a small lamp (area 4 hx hz) gives bracket = 2 a b, E = 4 L a b = L A / h^2; a and b to
        // infinity at a fixed ratio give bracket -> atan(b / a) + atan(a / b) = pi / 2, so E -> pi L.
        Real rectangle_irradiance(Real L, Real hx, Real hz, Real h);

        // The beam of a spot lamp of equal inner and outer angle alpha (s = 1 inside) of intensity I about
        // its axis, on a plane across the axis at distance d: its flux is I Omega, Omega = 2 pi (1 - cos alpha),
        // its centroid is the axis' point, and its mean squared distance to the axis is
        // d^2 (1 / cos alpha + cos alpha - 2) / (1 - cos alpha) = d^2 (1 - cos alpha) / cos alpha
        // (the irradiance I cos^3 t / d^2 on the plane is I per solid angle: E dA = I dOmega).
        constexpr Real BEAM_ALPHA = 0.05, BEAM_I = 10.0;

        // ---- toy_uniform -------------------------------------------------------------------------------
        // A closed box of interior [-1, 1] x [0, 2] x [-1, 1] whose six walls all emit e = 1 and reflect rho =
        // 0.5. Light is the same everywhere (the furnace): the radiance of every point of every wall, and so
        // of every pixel, is L = e / (1 - rho) = 2, and every patch reads the same value.
        constexpr Real UNIFORM_E = 1.0, UNIFORM_RHO = 0.5;

        Scene toy_uniform(int w, int h);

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

        Scene toy_ramp(int w, int h);

        // ---- toy_narrow_beam ---------------------------------------------------------------------------
        // A spot lamp 2 above the middle of a floor (grey 0.5), a beam of half angle 0.05 rad: narrower than a
        // patch, laid across the seams of the floor's patches at its middle. The flux that lands is I Omega,
        // its centroid is the floor's middle, the reflected flux is rho I Omega.
        constexpr Real BEAM_HEIGHT = 2.0, BEAM_RHO = 0.5;

        Scene toy_narrow_beam(int w, int h);

        Scene toy_identity_10(int w, int h);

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

        constexpr Real CORNER_W = 20.0;

        Scene toy_corner_layers(int w, int h);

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

        Real sheet_coefficient();

        Scene toy_two_sheets(int w, int h);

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

        Real mirror_irradiance();

        Scene toy_two_sheets_mirror(int w, int h);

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

        OccluderSetup occluder_setup(const std::string& variant);

        // The irradiance fraction at xP: the weight h^2 / (h^2 + d^2)^2 summed (midpoint, 400 samples across
        // the lamp's width, the same density in each lit interval, 400 across z) over the lit part, over the
        // same over the whole lamp (always positive: the weight is).
        // The integral of the weight h^2 / (h^2 + d^2)^2 over the lamp's strip u in [u0, u1] (all v): the
        // irradiance at P is the lamp's radiance times it.
        Real weight_integral(const OccluderSetup& s, Real xP, Real u0, Real u1);

        Scene toy_occluders(const std::string& variant, int w, int h);

        // ---- toy_fog_slab, toy_fog_sheet ---------------------------------------------------------------
        // A path of length D = 3 through a fog of extinction sigma = 0.7 that absorbs only (albedo 0), from a
        // camera outside it to an emitting wall of radiance 1 (rho 0) at its end. With an index-matched clear
        // closed glass slab of thickness L = 0.4 in the path (no medium inside a closed solid), the straight
        // transmission is exp(-sigma (D - L)); with a thin sheet of the same glass instead (not closed), it is
        // exp(-sigma D). The glass is a surface of base colour 0.99, which tints a transmission at each of
        // its surfaces if the material model does so: the closed forms below are of the fog alone and the tint
        // is given as a second value (0.99^2 for the slab's two surfaces, 0.99^2 for the sheet's two sides).
        constexpr Real FOG_D = 3.0, FOG_SIGMA = 0.7, FOG_L = 0.4, FOG_TINT = 0.99;

        Scene fog_scene(bool slab, int w, int h);

        // ---- toy_black_channel -------------------------------------------------------------------------
        // A wall of base colour (0, 0.6, 0.6) lit by a sun straight on (irradiance pi), beside an emitting
        // patch of albedo 0 and radiance 0.5. No channel is read as known where the albedo is zero: the wall's
        // radiance is exactly (0, 0.6, 0.6) (its red channel 0, not a small number) and the patch's exactly 0.5
        // in each channel.
        Scene toy_black_channel(int w, int h);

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

    }  // namespace toy_detail

}  // namespace bolt
