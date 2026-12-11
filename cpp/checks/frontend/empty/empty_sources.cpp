// Check: the empty space's sources (frontend/empty). Each source in the ray form the
// back
// end asks of it: emit (the lamp side's lines), toward (the read's connection) and the
// sink's answer. The evidence:
// (1) each cell is legal; the environment map's pixels, its draws and its lookup are
// one
// function; the lines' total weight is the source's power (exactly where every line
// weighs the same, within the standard error of the batches where it does not) and
//       their geometry and angular law are the source's own;
// (2) toward() is the closed form of each source, and the connection's mean equals the
//       irradiance the source gives;
//   (3) the rays-only picture of a floor under each source (and of a floor with a black
//       screen standing on it) against the closed form, by blocks, with the standard
//       errors of the picture (a delta light has none: the picture is exact);
//   (4) the lamp side's ledger closes on every layout, and what it emits is the power.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/unified/legal.hpp"
#include "frontend/empty/empty_scenes.hpp"

using namespace bolt;
using namespace empty_check;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The number of standard errors a sampled quantity may stand from its truth.
    constexpr Real STANDARD_ERRORS = 5.0;

    Real sum3(Colour c) {
        return c.x + c.y + c.z;
    }

    bool near(Real a, Real b, Real rel) {
        return std::abs(a - b) <= rel * (std::abs(a) + std::abs(b));
    }
    bool near(Colour a, Colour b, Real rel) {
        return near(a.x, b.x, rel) && near(a.y, b.y, rel) && near(a.z, b.z, rel);
    }

    const std::vector<std::string> SINGLE = {"point", "spot", "directional", "constant",
                                             "map", "sky", "all", "mix", "disc"};

    // The lamp side's lattice of one source (lamp_side's own rule: P x P place cells by
    // d x d direction cells, jittered by numbers keyed by the stream and the line).
    Line lattice_line(const UnifiedCell& cell, int k, int P, int d,
            std::uint64_t stream) {
        const auto jitter = [&](std::uint64_t purpose) {
            return keyed_uniform(stream, 0, static_cast<std::uint64_t>(k), purpose);
        };
        const int a = k / (d * d), b = k % (d * d);
        const Vec2 u{Real((a / P + jitter(PURPOSE_EMITTER_U)) / P),
                     Real((a % P + jitter(PURPOSE_EMITTER_V)) / P)};
        const Vec2 v{Real((b / d + jitter(PURPOSE_DIRECTION_U)) / d),
                     Real((b % d + jitter(PURPOSE_DIRECTION_V)) / d)};
        return cell.source.emit(k, P * P * d * d, u, v);
    }

    // ---- (1) legality, the map, the lines -----------------------------------------

    void section_legal() {
        std::printf("(1a) legality of the empty space with each source\n");
        for (const std::string& which : SINGLE) {
            const UnifiedCell cell = make_sources(which).unified();
            LegalOptions o;
            o.build = {2, 2, 8, 1};
            o.standard_errors = STANDARD_ERRORS;
            const LegalReport r = legal(cell, CellEntries{}, o);
            expect(r.ok() && !cell.geometry.has_region() &&
                       cell.abilities.has(Ability::EMPTY) &&
                       !cell.abilities.has(Ability::SOURCE_FIELD) &&
                       cell.source.field.empty(),
                   which + ": legal, no region, ability EMPTY, no field form of the "
                           "source");
        }
    }

    void section_map() {
        std::printf("(1b) the environment map: lookup, draws and density are one "
                "function\n");
        for (const bool sky : {false, true}) {
            const EnvironmentMap map = make_map(sky);
            Real solid = 0.0, prob = 0.0;
            for (int j = 0; j < map.height(); ++j) {
                solid += map.width() * map.pixel_solid_angle(j);
            }
            expect(near(solid, 4.0 * PI, numerics().check_legal_round),
                   std::string(sky ? "sky" : "spot") + ": the pixels' solid angles sum "
                           "to 4 pi");
            // The density integrates to 1 (pixels of positive luminance only).
            std::map<int, Real> mass;
            const int draws = 400000;
            long mismatch = 0;
            std::vector<long> hits(static_cast<std::size_t>(map.width() * map.height()),
                    0);
            for (int k = 0; k < draws; ++k) {
                const Vec2 u{keyed_uniform(3, 0, k, 1), keyed_uniform(3, 0, k, 2)};
                const EnvironmentMap::Draw d = map.draw(u);
                const Colour looked = map.radiance(d.direction);
                if (!(looked.x == d.radiance.x && looked.y == d.radiance.y &&
                      looked.z == d.radiance.z) ||
                    !near(map.density(d.direction), d.density, numerics(
                            ).check_legal_round)) {
                    ++mismatch;
                }
                const Real theta = std::acos(d.direction.y);
                Real phi = std::atan2(d.direction.z, d.direction.x);
                if (phi < 0.0) {
                    phi += 2.0 * PI;
                }
                hits[static_cast<std::size_t>(interval_of(theta / PI, map.height()) *
                                                  map.width() +
                                              interval_of(phi / (2.0 * PI), map.width(
                                                      )))] += 1;
            }
            Real worst = 0.0;
            for (int j = 0; j < map.height(); ++j) {
                for (int i = 0; i < map.width(); ++i) {
                    const Vec3 centre{
                        std::sin(PI * (j + 0.5) / map.height()) *
                            std::cos(2.0 * PI * (i + 0.5) / map.width()),
                        std::cos(PI * (j + 0.5) / map.height()),
                        std::sin(PI * (j + 0.5) / map.height()) *
                            std::sin(2.0 * PI * (i + 0.5) / map.width())};
                    const Real p = map.density(centre) * map.pixel_solid_angle(j);
                    prob += p;
                    const Real n = static_cast<Real>(draws);
                    const Real se = std::sqrt(std::max<Real>(p * (1.0 - p), 1e-30) / n);
                    const Real freq = hits[static_cast<std::size_t>(j * map.width()
                            + i)] / n;
                    worst = std::max(worst, std::abs(freq - p) / se);
                }
            }
            expect(near(prob, 1.0, numerics().check_legal_round) && mismatch == 0 &&
                       worst < STANDARD_ERRORS + 1.0,
                   std::string(sky ? "sky" : "spot") +
                       ": density sums to 1; drawn radiance = looked-up and density = "
                               "density(d) on " +
                       std::to_string(draws) + " draws; pixel frequencies within " +
                       std::to_string(worst).substr(0, 4) + " standard errors");
            // E[L / q] over the draws is the integral of L.
            Colour mean{};
            for (int k = 0; k < draws; ++k) {
                const EnvironmentMap::Draw d = map.draw(
                    {keyed_uniform(4, 0, k, 1), keyed_uniform(4, 0, k, 2)});
                mean = mean + (1.0 / (d.density * draws)) * d.radiance;
            }
            const Colour exact = map.integral();
            expect(near(mean, exact, 0.01), std::string(sky ? "sky" : "spot") +
                                                ": the draws' mean of L / q is the "
                                                        "integral of L (1 %)");
        }
    }

    // The lines of one source over `batches` independent lattices: the total weight per
    // batch, the lines' directions, and what each pixel of an environment received.
    struct Lines {
        std::vector<Colour> total;
        std::vector<Line> first;
    };

    void section_lines() {
        std::printf("(1c) the lamp side's lines: the power, the geometry and the "
                "angular law\n");
        const int P = 24, d = 16, batches = 6;
        const int of = P * P * d * d;
        for (const std::string& which : SINGLE) {
            const UnifiedCell cell = make_sources(which).unified();
            std::vector<Colour> total;
            bool unit = true, light = true;
            for (int b = 0; b < batches; ++b) {
                Colour t{};
                for (int k = 0; k < of; ++k) {
                    const Line l = lattice_line(cell, k, P, d, 100 + b);
                    t = t + l.weight;
                    unit = unit && std::abs(length(l.direction) - 1.0) <= 1e-9;
                    light = light && l.start == Line::Start::INSIDE &&
                            l.carries == Line::Carries::LIGHT && l.weight.x >= 0.0 &&
                            l.weight.y >= 0.0 && l.weight.z >= 0.0;
                }
                total.push_back(t);
            }
            const Colour power = cell.source.bounds.power;
            bool ok = true;
            Real worst = 0.0;
            for (int c = 0; c < 3; ++c) {
                Real m = 0.0, v = 0.0;
                for (const Colour& t : total) {
                    m += t[c] / batches;
                }
                for (const Colour& t : total) {
                    v += (t[c] - m) * (t[c] - m) / (batches - 1);
                }
                const Real se = std::sqrt(v / batches);
                const Real dev = std::abs(m - power[c]);
                const Real allowed = STANDARD_ERRORS * se + 1e-9 * power[c];
                ok = ok && dev <= allowed;
                worst = std::max(worst, dev / std::max(se, 1e-9 * power[c]));
            }
            expect(ok && unit && light,
                   which + ": " + std::to_string(of) + " lines x " + std::to_string(
                           batches) +
                       " lattices carry the power (worst " + std::to_string(
                               worst).substr(0, 5) +
                       " standard errors), unit directions, carrying light");
        }
        // The point light: every line starts at its place.
        {
            const UnifiedCell cell = make_sources("point").unified();
            bool at_place = true;
            Colour mean_direction{};
            for (int k = 0; k < of; ++k) {
                const Line l = lattice_line(cell, k, P, d, 7);
                at_place = at_place && near(l.origin, POINT.position, 1e-12);
                mean_direction = mean_direction + (1.0 / of) * l.direction;
            }
            expect(at_place && length(mean_direction) < 3.0 / std::sqrt(
                    static_cast<Real>(of)),
                   "point: every line starts at its place; the mean direction is 0");
        }
        // The spot: lines inside the cone, the law of the cosine.
        {
            const SpotSource spot = make_spot();
            const UnifiedCell cell = make_sources("spot").unified();
            const Real ci = std::cos(spot.inner_angle), co = std::cos(spot.outer_angle);
            const Real ramp = (ci - co) / 3.0, flat = 1.0 - ci;
            const auto share_above = [&](Real c0) {
                if (c0 >= ci) {
                    return (1.0 - c0) / (ramp + flat);
                }
                const Real t0 = (c0 - co) / (ci - co);
                return (flat + ramp * (1.0 - t0 * t0 * t0)) / (ramp + flat);
            };
            const Real cuts[3] = {ci, Real(0.5 * (ci + co)), Real(co + 0.2 * (ci
                    - co))};
            long above[3] = {0, 0, 0};
            bool inside = true;
            for (int k = 0; k < of; ++k) {
                const Line l = lattice_line(cell, k, P, d, 9);
                const Real c = dot(l.direction, spot.axis);
                inside = inside && c >= co - 1e-12 && near(l.origin, spot.position,
                        1e-12);
                for (int i = 0; i < 3; ++i) {
                    above[i] += c >= cuts[i] ? 1 : 0;
                }
            }
            bool law = true;
            Real worst = 0.0;
            for (int i = 0; i < 3; ++i) {
                const Real p = share_above(cuts[i]);
                const Real se = std::sqrt(p * (1.0 - p) / of);
                worst = std::max(worst, std::abs(above[i] / static_cast<Real>(of)
                        - p) / se);
                law = law && std::abs(above[i] / static_cast<Real>(of) - p)
                        <= STANDARD_ERRORS * se;
            }
            expect(inside && law,
                   "spot: lines start at its place inside the outer cone; the shares "
                           "above three "
                   "cosines are the law's (worst " + std::to_string(worst).substr(0,
                           4) +
                       " standard errors)");
            // The power is I times the law's integral over the sphere.
            const Real solid = 2.0 * PI * (flat + ramp);
            expect(near(cell.source.bounds.power, solid * spot.intensity, 1e-12),
                   "spot: the power is I x 2 pi ((1 - cos inner) + (cos inner - cos "
                           "outer) / 3)");
        }
        // The directional light: parallel lines along its direction, from the disc.
        {
            const DirectionalSource dir = make_directional();
            const UnifiedCell cell = make_sources("directional").unified();
            const Vec3 look = -1.0 * dir.direction;
            bool parallel = true, on_disc = true;
            Real mean_a = 0.0, mean_r2 = 0.0;
            for (int k = 0; k < of; ++k) {
                const Line l = lattice_line(cell, k, P, d, 11);
                parallel = parallel && near(l.direction, dir.direction, 1e-12);
                const Vec3 rel = l.origin - CENTRE;
                const Real along = dot(rel, look);
                const Vec3 across = rel - along * look;
                on_disc = on_disc && near(along, RADIUS, 1e-9) && length(across)
                        <= RADIUS * (1 + 1e-9);
                mean_r2 += dot(across, across) / of;
                mean_a += along / of;
            }
            expect(parallel && on_disc && near(mean_r2, 0.5 * RADIUS * RADIUS, 1e-3),
                   "directional: parallel lines along its direction, on the disc of "
                           "radius R at distance "
                   "R across it, uniform in area (mean r^2 = R^2 / 2)");
        }
        // The directional light as a disc: lines from the directions of the cap, uniform in
        // solid angle (the mean cosine to the axis is (1 + cos h) / 2, none beyond h), each from
        // the disc across its own direction, the power the same as the delta's.
        {
            const DirectionalSource dir = make_disc();
            const UnifiedCell cell = make_sources("disc").unified();
            const Vec3 axis = -1.0 * dir.direction;
            const Real ch = std::cos(dir.half_angle);
            bool in_cap = true, on_disc = true;
            Real mean_cos = 0.0, mean_cos2 = 0.0;
            for (int k = 0; k < of; ++k) {
                const Line l = lattice_line(cell, k, P, d, 15);
                const Vec3 look = -1.0 * l.direction;
                const Real c = dot(look, axis);
                in_cap = in_cap && c >= ch - 1e-12;
                mean_cos += c / of;
                mean_cos2 += c * c / of;
                const Vec3 rel = l.origin - CENTRE;
                on_disc = on_disc && near(dot(rel, look), RADIUS, 1e-9) &&
                          length(rel - dot(rel, look) * look) <= RADIUS * (1 + 1e-9);
            }
            // c uniform on [cos h, 1]: the mean (1 + ch) / 2, the mean square (1 + ch + ch^2) / 3.
            expect(in_cap && on_disc && near(mean_cos, 0.5 * (1.0 + ch), 1e-6) &&
                       near(mean_cos2, (1.0 + ch + ch * ch) / 3.0, 1e-5) &&
                       near(cell.source.bounds.power, make_sources("directional").unified().source.bounds.power, 1e-12),
                   "disc: lines from the directions of the cap, uniform in solid angle (mean cosine and mean square "
                   "cosine of c uniform on [cos h, 1]), each from the disc of radius R across its own direction; "
                   "the power E pi R^2 as the delta's");
        }
        // The constant environment: lines from every direction, uniform; each a disc.
        {
            const UnifiedCell cell = make_sources("constant").unified();
            Vec3 mean{};
            Real mean_yy = 0.0;
            bool inside_out = true;
            for (int k = 0; k < of; ++k) {
                const Line l = lattice_line(cell, k, P, d, 13);
                mean = mean + (1.0 / of) * l.direction;
                mean_yy += l.direction.y * l.direction.y / of;
                const Vec3 look = -1.0 * l.direction;
                const Vec3 rel = l.origin - CENTRE;
                const Real along = dot(rel, look);
                inside_out = inside_out && near(along, RADIUS, 1e-9);
            }
            expect(inside_out && length(mean) < 3.0 / std::sqrt(static_cast<Real>(of))
                    &&
                       near(mean_yy, 1.0 / 3.0, 2e-3),
                   "constant: line directions uniform on the sphere (mean 0, mean y^2 "
                           "1/3), each from the "
                   "disc across it");
        }
        // The map: the weight per pixel is the pixel's power.
        {
            const EnvironmentMap map = make_map(true);
            const UnifiedCell cell = make_sources("sky").unified();
            std::vector<std::vector<Real>> by_batch;
            for (int b = 0; b < batches; ++b) {
                std::vector<Real> per(static_cast<std::size_t>(map.width() * map.height(
                        )), 0.0);
                for (int k = 0; k < of; ++k) {
                    const Line l = lattice_line(cell, k, P, d, 200 + b);
                    const Vec3 look = -1.0 * l.direction;
                    const Real theta = std::acos(std::clamp<Real>(look.y, -1.0, 1.0));
                    Real phi = std::atan2(look.z, look.x);
                    if (phi < 0.0) {
                        phi += 2.0 * PI;
                    }
                    per[static_cast<std::size_t>(interval_of(theta / PI, map.height())
                            * map.width() +
                                                 interval_of(phi / (2.0 * PI),
                                                         map.width()))] +=
                        sum3(l.weight);
                }
                by_batch.push_back(per);
            }
            Real worst = 0.0;
            const int bright = SPOT_ROW * map.width() + SPOT_COLUMN;
            for (const int pixel : {bright, 0, 40, 200, 300}) {
                const int j = pixel / map.width();
                const Colour L = map.integral();
                (void)L;
                Real m = 0.0, v = 0.0;
                for (const auto& per : by_batch) {
                    m += per[static_cast<std::size_t>(pixel)] / batches;
                }
                for (const auto& per : by_batch) {
                    v += std::pow(per[static_cast<std::size_t>(pixel)] - m, 2) / (
                            batches - 1);
                }
                const Vec3 centre{std::sin(PI * (j + 0.5) / map.height()) *
                                      std::cos(2.0 * PI * (pixel % map.width()
                                              + 0.5) / map.width()),
                                  std::cos(PI * (j + 0.5) / map.height()),
                                  std::sin(PI * (j + 0.5) / map.height()) *
                                      std::sin(2.0 * PI * (pixel % map.width()
                                              + 0.5) / map.width())};
                const Real truth = PI * RADIUS * RADIUS * map.pixel_solid_angle(j) *
                                   sum3(map.radiance(centre));
                const Real se = std::sqrt(v / batches);
                worst = std::max(worst, std::abs(m - truth) / std::max(se, 1e-12
                        * truth));
            }
            expect(worst < STANDARD_ERRORS,
                   "sky: the weight the lines carry from a pixel's directions is "
                   "pi R^2 L Omega of the pixel (the bright one and four others; "
                   "worst " + std::to_string(
                           worst).substr(0, 4) +
                       " standard errors)");
        }
    }

    // ---- (2) toward and the sink ------------------------------------------------

    void section_toward() {
        std::printf("(2) toward(): the closed form of each source, and the "
                    "connection's mean\n");
        const Vec3 x{0.4, 0.0, -0.7};
        const Real tol = numerics().check_legal_round;
        {
            const UnifiedCell cell = make_sources("point").unified();
            const SourceToward t = cell.source.toward(x, {0.3, 0.6});
            const Vec3 dv = POINT.position - x;
            expect(!t.reachable && t.measure == DensityMeasure::AREA &&
                       near(t.radiance, (1.0 / dot(dv, dv)) * POINT.intensity, tol) &&
                       near(t.density, 1.0, tol) && near(t.point, POINT.position, tol),
                   "point: unreachable by a line, radiance I / r^2, density 1");
        }
        {
            const SpotSource spot = make_spot();
            const UnifiedCell cell = make_sources("spot").unified();
            const Vec3 inside = spot.position + 1.3 * spot.axis;
            const SourceToward in = cell.source.toward(inside, {0.3, 0.6});
            const SourceToward out = cell.source.toward(spot.position + Vec3{3.0, -0.5,
                    0.0}, {0.3, 0.6});
            const Vec3 q = spot.position + 2.0 * Vec3{std::sin(Real(0.4)), -std::cos(
                    Real(0.4)), 0.0};
            const SourceToward ramp = cell.source.toward(q, {0.3, 0.6});
            const Real cosine = dot(spot.axis, normalize(q - spot.position));
            const Real ci = std::cos(spot.inner_angle), co = std::cos(spot.outer_angle);
            const Real s = std::clamp<Real>((cosine - co) / (ci - co), 0.0, 1.0);
            const Real r2 = dot(q - spot.position, q - spot.position);
            expect(near(in.radiance, (1.0 / dot(inside - spot.position, inside
                    - spot.position)) *
                                         spot.intensity, tol) &&
                       sum3(out.radiance) == 0.0 &&
                       near(ramp.radiance, (s * s / r2) * spot.intensity, tol)
                               && !in.reachable,
                   "spot: inside the inner cone I / r^2, outside the outer cone 0, in "
                           "the ramp I s^2 / r^2 "
                   "(s linear in the cosine)");
        }
        {
            const DirectionalSource dir = make_directional();
            const UnifiedCell cell = make_sources("directional").unified();
            const SourceToward t = cell.source.toward(x, {0.3, 0.6});
            const Vec3 to_light = normalize(t.point - x);
            expect(!t.reachable && t.measure == DensityMeasure::SOLID_ANGLE &&
                       near(to_light, -1.0 * dir.direction, 1e-12) &&
                       near(t.radiance, dir.irradiance, tol) &&
                       length(t.point - CENTRE) > RADIUS && near(t.density, 1.0, tol),
                   "directional: unreachable, the point beyond the sphere toward the "
                           "light, radiance E, "
                   "SOLID_ANGLE density 1");
        }
        {
            // The disc: reachable by a line, density 1 / Omega over the cap, radiance E / Omega;
            // the connection's mean cosine-weighted radiance is the cap's integral, E (n.c) (1 + cos h) / 2
            // for a surface whose normal n has the whole cap above its horizon.
            const DirectionalSource dir = make_disc();
            const UnifiedCell cell = make_sources("disc").unified();
            const Real ch = std::cos(dir.half_angle), omega = 2.0 * PI * (1.0 - ch);
            const Vec3 c = -1.0 * dir.direction;
            Real mean = 0.0;
            bool in_cap = true;
            const int n = 200000;
            for (int k = 0; k < n; ++k) {
                const SourceToward t = cell.source.toward(
                    x, {keyed_uniform(8, 0, k, 1), keyed_uniform(8, 0, k, 2)});
                const Vec3 w = normalize(t.point - x);
                in_cap = in_cap && dot(w, c) >= ch - 1e-12;
                mean += std::max<Real>(0.0, w.y) * t.radiance.x / t.density / n;
            }
            const SourceToward t = cell.source.toward(x, {0.3, 0.6});
            expect(in_cap && t.reachable && t.measure == DensityMeasure::SOLID_ANGLE &&
                       near(t.density, 1.0 / omega, tol) && near(t.radiance, (1.0 / omega) * dir.irradiance, tol) &&
                       near(mean, dir.irradiance.x * c.y * 0.5 * (1.0 + ch), 1e-3),
                   "disc: reachable, density 1 / Omega over the cap, radiance E / Omega; the connection's mean "
                   "cosine-weighted radiance is E (n.c) (1 + cos h) / 2 (0.1 %)");
        }
        {
            const UnifiedCell cell = make_sources("constant").unified();
            Real mean = 0.0;
            const int n = 200000;
            for (int k = 0; k < n; ++k) {
                const SourceToward t = cell.source.toward(
                    x, {keyed_uniform(5, 0, k, 1), keyed_uniform(5, 0, k, 2)});
                const Vec3 w = normalize(t.point - x);
                mean += std::max<Real>(0.0, w.y) * t.radiance.x / t.density / n;
            }
            const SourceToward t = cell.source.toward(x, {0.3, 0.6});
            expect(t.reachable && t.measure == DensityMeasure::SOLID_ANGLE &&
                       near(t.density, 1.0 / (4.0 * PI), tol) && near(t.radiance,
                               CONSTANT.radiance, tol) &&
                       near(mean, PI * CONSTANT.radiance.x, 0.01),
                   "constant: reachable, density 1 / 4 pi; the connection's mean "
                           "cosine-weighted radiance is "
                   "pi L (1 %)");
        }
        {
            // The map: E over u of cos L / density is the irradiance on an upward
            // surface.
            const EnvironmentMap map = make_map(true);
            const UnifiedCell cell = make_sources("sky").unified();
            Real mean = 0.0;
            const int n = 400000;
            for (int k = 0; k < n; ++k) {
                const SourceToward t = cell.source.toward(
                    x, {keyed_uniform(6, 0, k, 1), keyed_uniform(6, 0, k, 2)});
                const Vec3 w = normalize(t.point - x);
                mean += std::max<Real>(0.0, w.y) * t.radiance.x / t.density / n;
            }
            Real exact = 0.0;
            for (int j = 0; j < map.height(); ++j) {
                for (int i = 0; i < map.width(); ++i) {
                    // The pixel's cos mean by a fine rule inside it.
                    const int s = 24;
                    const Real top = std::cos(PI * j / map.height()),
                               bottom = std::cos(PI * (j + 1) / map.height());
                    Real c = 0.0;
                    for (int a = 0; a < s; ++a) {
                        c += std::max<Real>(0.0, top - (a + 0.5) / s * (top
                                - bottom)) / s;
                    }
                    const Vec3 centre{std::sin(PI * (j + 0.5) / map.height()) *
                                          std::cos(2.0 * PI * (i + 0.5) / map.width()),
                                      std::cos(PI * (j + 0.5) / map.height()),
                                      std::sin(PI * (j + 0.5) / map.height()) *
                                          std::sin(2.0 * PI * (i + 0.5) / map.width())};
                    exact += map.radiance(centre).x * map.pixel_solid_angle(j) * c;
                }
            }
            expect(near(mean, exact, 0.01),
                   "sky: the connection's mean cosine-weighted radiance equals the "
                           "table's irradiance (1 %): " +
                       std::to_string(mean).substr(0, 7) + " against " + std::to_string(
                               exact).substr(0, 7));
        }
        {
            // The sink.
            const UnifiedCell dark = make_sources("point").unified();
            const UnifiedCell all = make_sources("all").unified();
            const UnifiedCell constant = make_sources("constant").unified();
            const EnvironmentMap map = make_map(true);
            struct Row : Receiver {
                void add(const Unknown&, Colour) override {}
            } row;
            Line l;
            l.start = Line::Start::INSIDE;
            l.origin = {0.1, 0.2, 0.3};
            l.direction = normalize(Vec3{0.3, 0.8, -0.5});
            l.weight = {1.0, 2.0, 4.0};
            const Answer none = dark.rays.answer(l, row);
            const Answer a = constant.rays.answer(l, row);
            const Answer b = all.rays.answer(l, row);
            const Colour expected = CONSTANT.radiance + map.radiance(l.direction);
            const Real q = (1.0 / 5.0) * (1.0 / (4.0 * PI) + map.density(l.direction));
            expect(none.kind == Answer::Kind::ENDED && a.kind == Answer::Kind::EMIT &&
                       near(a.radiance, l.weight * CONSTANT.radiance, tol) &&
                       b.kind == Answer::Kind::EMIT &&
                       near(b.radiance, l.weight * expected, tol) && near(b.density, q,
                               tol) &&
                       std::isinf(b.distance),
                   "the sink: a point light alone ends the line; the environments' "
                           "radiance along it (constant "
                   "+ map) times the weight, the density the connection would draw it "
                           "with");
            // The disc: a line leaving along a direction of the cap finds E / Omega, one outside the
            // cap finds nothing (an EMIT of zero radiance), and a delta is never found.
            const DirectionalSource dir = make_disc();
            const UnifiedCell disc = make_sources("disc").unified();
            const Real omega = 2.0 * PI * (1.0 - std::cos(dir.half_angle));
            Line in = l, out = l;
            in.direction = -1.0 * dir.direction;
            out.direction = normalize(Vec3{0.3, 0.8, -0.5});
            const Answer ai = disc.rays.answer(in, row), ao = disc.rays.answer(out, row);
            const UnifiedCell delta = make_sources("directional").unified();
            expect(ai.kind == Answer::Kind::EMIT && near(ai.radiance, (1.0 / omega) * (l.weight * dir.irradiance), tol) &&
                       near(ai.density, 1.0 / omega, tol) && sum3(ao.radiance) == 0.0 && ao.density == 0.0 &&
                       delta.rays.answer(in, row).kind == Answer::Kind::ENDED,
                   "the sink: a line along the disc's axis finds E / Omega with density 1 / Omega, one outside the "
                   "cap finds nothing, and the delta is never found by a line");
        }
    }

    // ---- (3) the rays-only picture against the closed form ------------------------

    // The floor's radiance at the point x of its top face (y = 0, normal +y), the
    // surface a Lambert reflector of albedo FLOOR_RHO that nothing else lights: the
    // direct light of the source `which`, once. `screen`: the black screen stands
    // there.
    struct Closed {
        // The sources that light the floor (one name, or the five of "mix").
        std::vector<std::string> parts;
        bool screen = false;
        Screen where;
        EnvironmentMap map = make_map(false);

        bool blocked(Vec3 x, Vec3 d, Real length) const {
            return screen && screen_blocks(where, x, d, length);
        }

        // The map's bright pixel, by a fine rule over its solid angle.
        Real map_irradiance(Vec3 x) const {
            const int s = 48;
            const int j = SPOT_ROW, i = SPOT_COLUMN;
            const Real top = std::cos(PI * j / map.height()),
                       bottom = std::cos(PI * (j + 1) / map.height());
            Real e = 0.0;
            for (int a = 0; a < s; ++a) {
                const Real c = top - (a + 0.5) / s * (top - bottom);
                const Real sn = std::sqrt(1.0 - c * c);
                for (int b = 0; b < s; ++b) {
                    const Real phi = 2.0 * PI * (i + (b + 0.5) / s) / map.width();
                    const Vec3 w{sn * std::cos(phi), c, sn * std::sin(phi)};
                    if (w.y > 0.0 && !blocked(x, w, std::numeric_limits<Real>::infinity(
                            ))) {
                        e += w.y / (s * s);
                    }
                }
            }
            return e * map.pixel_solid_angle(j);
        }

        Colour floor(Vec3 x) const {
            Colour sum{};
            for (const std::string& part : parts) {
                sum = sum + floor_of(part, x);
            }
            return sum;
        }

        Colour floor_of(const std::string& which, Vec3 x) const {
            const Colour rho = FLOOR_RHO;
            if (which == "point" || which == "spot") {
                const bool spot = which == "spot";
                const Vec3 p = spot ? make_spot().position : POINT.position;
                const Colour I = spot ? make_spot().intensity : POINT.intensity;
                const Vec3 d = p - x;
                const Real r = length(d), r2 = r * r;
                const Vec3 w = (1.0 / r) * d;
                if (blocked(x, w, r)) {
                    return {};
                }
                Real a = 1.0;
                if (spot) {
                    a = spot_attenuation(make_spot(), -dot(w, make_spot().axis));
                }
                return (a * w.y / (PI * r2)) * (rho * I);
            }
            if (which == "directional") {
                const DirectionalSource dir = make_directional();
                const Vec3 to_light = -1.0 * dir.direction;
                if (blocked(x, to_light, std::numeric_limits<Real>::infinity())) {
                    return {};
                }
                return (to_light.y / PI) * (rho * dir.irradiance);
            }
            if (which == "disc") {
                // The cap by a fine rule over its solid angle, the screen's shade by direction.
                const DirectionalSource dir = make_disc();
                const Vec3 c = -1.0 * dir.direction;
                const Vec3 h = std::abs(c.x) < 0.5 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
                const Vec3 t1 = normalize(cross(h, c)), t2 = cross(c, t1);
                const Real ch = std::cos(dir.half_angle);
                const int s = 64;
                Real e = 0.0;
                for (int a = 0; a < s; ++a) {
                    const Real cz = 1.0 - (a + 0.5) / s * (1.0 - ch);
                    const Real sn = std::sqrt(1.0 - cz * cz);
                    for (int b = 0; b < s; ++b) {
                        const Real phi = 2.0 * PI * (b + 0.5) / s;
                        const Vec3 w = cz * c + (sn * std::cos(phi)) * t1 + (sn * std::sin(phi)) * t2;
                        if (w.y > 0.0 && !blocked(x, w, std::numeric_limits<Real>::infinity())) {
                            e += w.y / (s * s);
                        }
                    }
                }
                return (e / PI) * (rho * dir.irradiance);
            }
            if (which == "constant") {
                return rho * CONSTANT.radiance;
            }
            // map
            return (map_irradiance(x) / PI) * (rho * SPOT_RADIANCE);
        }

        Colour sky(Vec3 d) const {
            Colour sum{};
            for (const std::string& which : parts) {
                if (which == "constant") {
                    sum = sum + CONSTANT.radiance;
                }
                if (which == "map") {
                    sum = sum + map.radiance(d);
                }
            }
            return sum;
        }

        // The picture's pixel by the camera's own line: the screen's rectangle (black)
        // or the floor's top face first, else the sink.
        Colour pixel(const CarryCamera& camera, int i, int j) const {
            const Vec3 o = camera.position, d = camera.direction(i, j);
            Real t_floor = std::numeric_limits<Real>::infinity();
            if (d.y < 0.0) {
                t_floor = -o.y / d.y;
                const Vec3 q = o + t_floor * d;
                if (!(std::abs(q.x) <= 3.0 && std::abs(q.z) <= 3.0)) {
                    t_floor = std::numeric_limits<Real>::infinity();
                }
            }
            if (screen && d.z != 0.0) {
                const Real t = (where.z - o.z) / d.z;
                const Vec3 q = o + t * d;
                if (t > 0.0 && t < t_floor && q.x >= where.x0 && q.x <= where.x1 &&
                    q.y >= where.y0 && q.y <= where.y1) {
                    return {};
                }
            }
            if (std::isinf(t_floor)) {
                return sky(d);
            }
            return floor(o + t_floor * d);
        }
    };

    struct Rendered {
        CarryPicture truth;
        std::vector<Real> closed;
        int blocks = 0;
        PictureComparison c;
        long shadow_pixels = 0;
        Real shadow_worst = 0.0, lit_min = 0.0;
    };

    ArrangementCounts make_counts() {
        ArrangementCounts c;
        c.n = 6;
        c.K = 4;
        c.passage = {3, 3, 64, 1};
        c.handover_m = 4;
        c.table_q = 4;
        c.table_s = 4;
        return c;
    }

    void section_pictures() {
        std::printf("(3) the rays-only picture of the layouts against the closed form, "
                "by blocks\n");
        const int width = 96, height = 72;
        const ArrangementCounts counts = make_counts();
        struct Case {
            const char* layout;
            const char* which;
        };
        const Case cases[] = {{"floor", "point"},       {"floor", "spot"},   {"floor",
                "directional"}, {"floor", "disc"},
                              {"floor", "constant"},    {"floor", "map"},    {"floor",
                                      "mix"},
                              {"screen", "point"},
                              {"screen", "spot"},       {"screen", "directional"}, {"screen", "disc"},
                                      {"screen", "map"}};
        for (const Case& cs : cases) {
            BoundArrangement b = bind(make_layout(cs.layout, make_sources(cs.which),
                    width, height, counts, 0.0),
                                      counts);
            const Carrier carrier(b.pointers());
            WalkOptions walk;
            walk.max_events = 64;
            walk.max_steps = 4096;
            walk.stream = 5;
            // The environments draw one direction a connection: more samples.
            const int samples = std::string(cs.which) == "constant" || std::string(
                    cs.which) == "mix" ? 64 : 16;
            const CarryPicture truth = carry_render(carrier, b.camera, samples, walk);
            Closed closed;
            closed.parts = std::string(cs.which) == "mix"
                               ? std::vector<std::string>{"point", "spot",
                                       "directional", "constant", "map"}
                               : std::vector<std::string>{cs.which};
            closed.screen = std::string(cs.layout) == "screen";
            std::vector<Real> mean(static_cast<std::size_t>(3 * width * height));
            std::vector<Real> err(mean.size(), 0.0);
            long shadow = 0;
            Real shadow_worst = 0.0, lit_min = std::numeric_limits<Real>::infinity();
            for (int j = 0; j < height; ++j) {
                for (int i = 0; i < width; ++i) {
                    const Colour c = closed.pixel(b.camera, i, j);
                    const std::size_t p = static_cast<std::size_t>(3 * (j * width + i));
                    mean[p] = c.x;
                    mean[p + 1] = c.y;
                    mean[p + 2] = c.z;
                    const Real got = (truth.mean[p] + truth.mean[p + 1] + truth.mean[p
                            + 2]) / 3.0;
                    if (c.x + c.y + c.z == 0.0) {
                        ++shadow;
                        shadow_worst = std::max(shadow_worst, std::abs(got));
                    } else {
                        lit_min = std::min(lit_min, (c.x + c.y + c.z) / 3.0);
                    }
                }
            }
            const PictureComparison c = compare_pictures({width, height, truth.mean,
                    truth.error},
                                                         {width, height, mean, err}, 8);
            Real max_error = 0.0;
            for (const Real e : truth.error) {
                max_error = std::max(max_error, e);
            }
            std::printf("    %-7s %-12s deviation %+.3e (%+.2f se) of mean %.4f; "
                        "blocks beyond 3 se %d of %d, worst %.2f; largest pixel error "
                        "%.2e; %ld dark pixels, largest of the truth there %.2e "
                        "(the least lit closed form %.3f)\n",
                        cs.layout, cs.which, c.deviation, c.z, c.truth_mean, c.beyond3,
                                c.blocks, c.worst,
                        max_error, shadow, shadow_worst, lit_min);
            const bool delta = max_error == 0.0;
            expect(std::abs(c.z) < STANDARD_ERRORS && c.beyond3 <= std::max(1,
                    c.blocks / 100) &&
                       (!delta || c.worst < 1.0),
                   std::string(cs.layout) + " under " + cs.which + ": the rays-only "
                           "picture is the closed form" +
                       (delta ? " (no noise: exact)" : " within its standard errors"));
            if (closed.screen) {
                expect(shadow > 0 && shadow_worst <= 1e-9 + STANDARD_ERRORS * max_error,
                       std::string("screen under ") + cs.which + ": where the closed "
                               "form is dark (the screen and "
                       "its shadow, " + std::to_string(shadow) + " pixels) the picture "
                               "is dark");
            }
        }
    }

    // ---- (4) the lamp side's ledger -------------------------------------------------

    void section_ledger() {
        std::printf("(4) the lamp side: the ledger closes and the emitted power is the "
                "sources' power\n");
        const ArrangementCounts counts = make_counts();
        for (const std::string layout : {"floor", "screen", "corner"}) {
            for (const std::string which : {"point", "spot", "directional", "disc", "constant",
                    "map", "sky", "all", "mix"}) {
                BoundArrangement b = bind(make_layout(layout, make_sources(which), 8, 8,
                        counts, 0.5), counts);
                const Carrier carrier(b.pointers());
                LampCounts lc;
                lc.lines = 200000;
                lc.direction_side = 8;
                lc.max_events = 64;
                lc.max_steps = 4096;
                lc.stream = 3;
                const LampSide lamp = lamp_side(carrier, b.scene, lc);
                Colour power{};
                for (const UnifiedCell& c : b.cells) {
                    power = power + c.source.bounds.power;
                }
                const LampLedger& L = lamp.ledger;
                const Real closes = sum3(L.out() - L.emitted) / sum3(L.emitted);
                const bool fixed = which != "map" && which != "sky" && which != "all"
                        && which != "mix";
                const Real rel = std::abs(sum3(L.emitted) - sum3(power)) / sum3(power);
                std::printf("    %-7s %-12s emitted %.5e (power %.5e, %+.2e), ledger "
                        "closes to %+.1e: sink %.3f "
                            "absorbed %.3f cut %.3f lost %.3f S %.3f laid %.3f of the "
                                    "emitted\n",
                            layout.c_str(), which.c_str(), sum3(L.emitted), sum3(power),
                            sum3(L.emitted) / sum3(power) - 1.0, closes, sum3(
                                    L.sink) / sum3(L.emitted),
                            sum3(L.absorbed) / sum3(L.emitted), sum3(L.cut) / sum3(
                                    L.emitted),
                            sum3(L.lost) / sum3(L.emitted), sum3(L.s_power()) / sum3(
                                    L.emitted),
                            sum3(L.laid_in) / sum3(L.emitted));
                expect(std::abs(closes) <= numerics().check_lamp_ledger &&
                           (fixed ? rel <= numerics().check_lamp_ledger : rel < 0.02),
                       layout + " under " + which + ": the ledger closes; emitted = "
                               "power" +
                           (fixed ? " to rounding" : " within the lines' sampling (2 "
                                   "%)"));
            }
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    section_legal();
    section_map();
    section_lines();
    section_toward();
    section_pictures();
    section_ledger();
    std::printf("%s\n", bad == 0 ? "empty_sources: ok" : "empty_sources: FAILED");
    return bad == 0 ? 0 : 1;
}
