// Check: a scene's lamps without geometry and its sky are the empty space's sources in the
// scene's unified form (frontend/empty, docs/implementation.md 1.3 and 5.3), on the four
// kit scenes point_room, spot_room, sun_room and sky_room, on the faces and with no camera.
// The evidence:
// (1) the empty space's cell of unified_scene carries every lamp: its power is the one 1.3
//     gives (4 pi I; I 2 pi ((1 - cos inner) + (cos inner - cos outer) / 3); pi R^2 E; pi R^2
//     the integral of the sky), and the cell is legal;
// (2) the power the lamp's lines put through each face of each region (the first region a
//     line enters, by the regions' planes alone) and the power the connections measure
//     there (the irradiance toward() gives at the face's points, integrated) are each held
//     against the closed form of the direct light (I cos / r^2, E cos, the integral of L cos
//     over the visible sky), integrated over the face with the same planes' visibility,
//     with the standard errors of independent batches; the closed form is made on two
//     quadrature rules, the spread between them is its own error;
// (3) the weights of the sky's lines and connections are bounded (the largest over the
//     mean, and the same for a uniform draw as the comparison);
// (4) what the disc of the directional light changes against the delta on sun_room;
// (5) a lamp the cell cannot take is refused with the lamp named.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/empty/scene_sources.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/legal.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-110s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The number of standard errors a sampled quantity may stand from its truth.
    constexpr Real STANDARD_ERRORS = 6.0;

    Real sum3(Colour c) {
        return c.x + c.y + c.z;
    }

    bool near(Real a, Real b, Real rel) {
        return std::abs(a - b) <= rel * (std::abs(a) + std::abs(b));
    }

    // The sphere that holds every region, as unified_scene takes it.
    void bounding_sphere(const Scene& scene, Vec3* centre, Real* radius) {
        const Real inf = std::numeric_limits<Real>::infinity();
        Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
        for (const Region& r : scene.regions) {
            for (int f = 0; f < r.face_count(); ++f) {
                for (const Vec3& p : r.polygon(f)) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
        }
        *centre = 0.5 * (lo + hi);
        *radius = 0.5 * length(hi - lo);
    }

    // ---- the regions' planes: where a segment is blocked ---------------------------------

    // Whether the segment o + t d, t in (0, tmax), runs through the interior of the region
    // by more than a sliver (the planes alone; touching is not blocking).
    bool crosses(const Region& r, Vec3 o, Vec3 d, Real tmax) {
        Real lo = 0.0, hi = tmax;
        for (int f = 0; f < r.face_count(); ++f) {
            const Region::Plane p = r.plane(f);
            const Real denom = dot(p.normal, d), num = dot(p.normal, p.point - o);
            if (denom == 0.0) {
                if (num < 0.0) {
                    return false;
                }
                continue;
            }
            const Real t = num / denom;
            if (denom > 0.0) {
                hi = std::min(hi, t);
            } else {
                lo = std::max(lo, t);
            }
        }
        return hi - lo > 1e-9 * (1.0 + (std::isfinite(tmax) ? tmax : 1.0));
    }

    bool blocked(const std::vector<Region>& regions, int skip, Vec3 o, Vec3 d, Real tmax) {
        for (std::size_t r = 0; r < regions.size(); ++r) {
            if (static_cast<int>(r) != skip && crosses(regions[r], o, d, tmax)) {
                return true;
            }
        }
        return false;
    }

    // The first region a ray from the empty space enters, and by which face; false when
    // none.
    bool first_entry(const std::vector<Region>& regions, Vec3 o, Vec3 d, int* region, int* face) {
        Real best = std::numeric_limits<Real>::infinity();
        bool found = false;
        for (std::size_t r = 0; r < regions.size(); ++r) {
            RegionExit e;
            if (region_entry(regions[r], o, d, e) && e.t < best) {
                best = e.t;
                *region = static_cast<int>(r);
                *face = e.face;
                found = true;
            }
        }
        return found;
    }

    // ---- the faces: quadrature points -----------------------------------------------------

    struct QPoint {
        Vec3 x;
        Real w;
    };

    // The values at the corners of a cell that differ by more than this share of the
    // largest (a shadow's edge, the edge of a piece another region covers) make the cell be
    // cut into four.
    constexpr Real JUMP = 0.5;

    template <class Value>
    void refine(const Value& value, Vec3 a, Vec3 b, Vec3 c, int depth, std::vector<QPoint>& out) {
        const Vec3 g = (1.0 / 3.0) * (a + b + c);
        const Real v[4] = {value(a), value(b), value(c), value(g)};
        const Real hi = std::max({v[0], v[1], v[2], v[3]}), lo = std::min({v[0], v[1], v[2], v[3]});
        if (depth > 0 && hi - lo > JUMP * hi) {
            const Vec3 ab = 0.5 * (a + b), bc = 0.5 * (b + c), ca = 0.5 * (c + a);
            refine(value, a, ab, ca, depth - 1, out);
            refine(value, ab, b, bc, depth - 1, out);
            refine(value, ca, bc, c, depth - 1, out);
            refine(value, ab, bc, ca, depth - 1, out);
            return;
        }
        out.push_back({g, 0.5 * length(cross(b - a, c - a))});
    }

    // The points of face f of a region: its polygon in fan triangles, each cut into k^2
    // triangles, each of those cut again up to `depth` times where `value` jumps; the
    // centroid of each cell with its area. (`value` is evaluated at the cell's corners and
    // centroid: it is the light's irradiance there.)
    template <class Value>
    std::vector<QPoint> face_points(const Region& r, int f, int k, int depth, const Value& value) {
        const std::vector<Vec3> poly = r.polygon(f);
        std::vector<QPoint> out;
        for (std::size_t m = 1; m + 1 < poly.size(); ++m) {
            const Vec3 a = poly[0], b = poly[m], c = poly[m + 1];
            const auto at = [&](int i, int j) { return a + (Real(i) / k) * (b - a) + (Real(j) / k) * (c - a); };
            for (int i = 0; i < k; ++i) {
                for (int j = 0; i + j < k; ++j) {
                    refine(value, at(i, j), at(i + 1, j), at(i, j + 1), depth, out);
                    if (i + j < k - 1) {
                        refine(value, at(i + 1, j), at(i + 1, j + 1), at(i, j + 1), depth, out);
                    }
                }
            }
        }
        return out;
    }

    // ---- the closed form of the direct light -----------------------------------------------

    // A light that is a place with an intensity law, or a set of directions of the sky with
    // a radiance and a solid angle each (the quadrature of an environment, a disc or a
    // delta: a delta is one direction of solid angle 1 and radiance E).
    struct Lights {
        struct Place {
            Vec3 position, axis;
            Real cos_inner = 1.0, cos_outer = 1.0;
            bool spot = false;
            Colour intensity;
        };
        struct Sky {
            Vec3 d;
            Real solid;
            Colour radiance;
        };
        std::vector<Place> places;
        std::vector<Sky> sky;
    };

    // The scene's lights as the closed forms see them, from the scene's data alone.
    // `cap_side` the cells a disc is cut into on a side, `sky_side` the sub-cells of a pixel.
    Lights lights_of(const Scene& s, Real radius, int cap_side, int sky_side) {
        Lights L;
        for (const PointLamp& p : s.points) {
            L.places.push_back({p.position, {}, 1.0, 1.0, false, p.intensity});
        }
        for (const SpotLamp& p : s.spots) {
            L.places.push_back({p.position, p.axis, std::cos(p.inner_angle), std::cos(p.outer_angle), true,
                                p.intensity});
        }
        for (const DirectionalLamp& p : s.directionals) {
            const Vec3 c = -1.0 * p.direction;
            if (p.half_angle == 0.0) {
                L.sky.push_back({c, 1.0, p.irradiance});
                continue;
            }
            const Real ch = std::cos(p.half_angle), omega = 2.0 * PI * (1.0 - ch);
            const Vec3 h = std::abs(c.x) < 0.5 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
            const Vec3 t1 = normalize(cross(h, c)), t2 = cross(c, t1);
            for (int a = 0; a < cap_side; ++a) {
                const Real cz = 1.0 - (a + 0.5) / cap_side * (1.0 - ch);
                const Real sn = std::sqrt(1.0 - cz * cz);
                for (int b = 0; b < cap_side; ++b) {
                    const Real phi = 2.0 * PI * (b + 0.5) / cap_side;
                    L.sky.push_back({cz * c + (sn * std::cos(phi)) * t1 + (sn * std::sin(phi)) * t2,
                                     omega / (cap_side * cap_side), (1.0 / omega) * p.irradiance});
                }
            }
        }
        (void)radius;
        if (!s.sky.empty()) {
            const int W = s.sky.width, H = s.sky.height;
            for (int j = 0; j < H; ++j) {
                const Real top = std::cos(PI * j / H), bottom = std::cos(PI * (j + 1) / H);
                for (int i = 0; i < W; ++i) {
                    const std::size_t q = static_cast<std::size_t>(3) * (j * W + i);
                    const Colour rad{s.sky.rgb[q], s.sky.rgb[q + 1], s.sky.rgb[q + 2]};
                    const Real omega = 2.0 * PI / W * (top - bottom);
                    for (int a = 0; a < sky_side; ++a) {
                        const Real cz = top - (a + 0.5) / sky_side * (top - bottom);
                        const Real sn = std::sqrt(1.0 - cz * cz);
                        for (int b = 0; b < sky_side; ++b) {
                            const Real phi = 2.0 * PI * (i + (b + 0.5) / sky_side) / W;
                            L.sky.push_back({{sn * std::cos(phi), cz, sn * std::sin(phi)},
                                             omega / (sky_side * sky_side), rad});
                        }
                    }
                }
            }
        } else if (s.environment.x > 0.0 || s.environment.y > 0.0 || s.environment.z > 0.0) {
            const int H = 24, W = 48;
            for (int a = 0; a < H; ++a) {
                const Real cz = 1.0 - 2.0 * (a + 0.5) / H, sn = std::sqrt(1.0 - cz * cz);
                for (int b = 0; b < W; ++b) {
                    const Real phi = 2.0 * PI * (b + 0.5) / W;
                    L.sky.push_back({{sn * std::cos(phi), cz, sn * std::sin(phi)}, 4.0 * PI / (H * W),
                                     s.environment});
                }
            }
        }
        return L;
    }

    // The irradiance at x on a surface of unit normal n from the direct light, a channel
    // each, nothing in the way but the regions' planes (the region `skip` is the surface's
    // own).
    Colour irradiance(const Lights& L, const std::vector<Region>& regions, int skip, Vec3 x, Vec3 n) {
        Colour e{};
        for (const Lights::Place& p : L.places) {
            const Vec3 dv = p.position - x;
            const Real r = length(dv);
            const Vec3 w = (1.0 / r) * dv;
            const Real c = dot(n, w);
            if (c <= 0.0) {
                continue;
            }
            Real a = 1.0;
            if (p.spot) {
                const Real cs = -dot(w, p.axis);
                a = cs >= p.cos_inner ? 1.0
                    : !(cs > p.cos_outer) ? 0.0
                    : std::pow((cs - p.cos_outer) / (p.cos_inner - p.cos_outer), 2.0);
            }
            if (a == 0.0 || blocked(regions, skip, x, w, r)) {
                continue;
            }
            e = e + (a * c / (r * r)) * p.intensity;
        }
        for (const Lights::Sky& s : L.sky) {
            const Real c = dot(n, s.d);
            if (c <= 0.0 || (s.radiance.x == 0.0 && s.radiance.y == 0.0 && s.radiance.z == 0.0) ||
                blocked(regions, skip, x, s.d, std::numeric_limits<Real>::infinity())) {
                continue;
            }
            e = e + (c * s.solid) * s.radiance;
        }
        return e;
    }

    // The quadrature of every face (indexed region * 8 + face): the points where the closed
    // form's irradiance jumps are refined.
    using Rules = std::vector<std::vector<QPoint>>;

    Rules make_rules(const Scene& s, const Lights& L, int k, int depth) {
        const std::vector<Region>& R = s.regions;
        Rules rules(R.size() * 8);
        // Every face apart: the refinement of a face reads only its own region.
#pragma omp parallel for schedule(dynamic, 1) collapse(2)
        for (long r = 0; r < static_cast<long>(R.size()); ++r) {
            for (int f = 0; f < 8; ++f) {
                if (f >= R[static_cast<std::size_t>(r)].face_count()) {
                    continue;
                }
                const Vec3 n = R[static_cast<std::size_t>(r)].plane(f).normal;
                rules[static_cast<std::size_t>(r) * 8 + static_cast<std::size_t>(f)] = face_points(
                    R[static_cast<std::size_t>(r)], f, k, depth,
                    [&](Vec3 x) { return sum3(irradiance(L, R, static_cast<int>(r), x, n)); });
            }
        }
        return rules;
    }

    // The power through every face by the closed form on `rules`.
    std::vector<Real> closed_form(const Scene& s, const Lights& L, const Rules& rules) {
        const std::vector<Region>& R = s.regions;
        std::vector<Real> power(R.size() * 8, 0.0);
        for (std::size_t r = 0; r < R.size(); ++r) {
            for (int f = 0; f < R[r].face_count(); ++f) {
                const std::vector<QPoint>& pts = rules[r * 8 + static_cast<std::size_t>(f)];
                const Vec3 n = R[r].plane(f).normal;
                std::vector<Real> e(pts.size(), 0.0);
#pragma omp parallel for schedule(dynamic, 8)
                for (long i = 0; i < static_cast<long>(pts.size()); ++i) {
                    e[static_cast<std::size_t>(i)] =
                        sum3(irradiance(L, R, static_cast<int>(r), pts[static_cast<std::size_t>(i)].x, n));
                }
                Real total = 0.0;
                for (std::size_t i = 0; i < pts.size(); ++i) {
                    total += e[i] * pts[i].w;
                }
                power[r * 8 + static_cast<std::size_t>(f)] = total;
            }
        }
        return power;
    }

    // ---- the estimates: the lines and the connections --------------------------------------

    // One lattice line of the cell's lamp side (its own rule: P x P place cells by d x d
    // direction cells, jittered by keyed numbers).
    Line lattice_line(const UnifiedCell& cell, long k, int P, int d, std::uint64_t stream) {
        const auto jitter = [&](std::uint64_t purpose) {
            return keyed_uniform(stream, 0, static_cast<std::uint64_t>(k), purpose);
        };
        const long a = k / (d * d), b = k % (d * d);
        const Vec2 u{Real((a / P + jitter(PURPOSE_EMITTER_U)) / P), Real((a % P + jitter(PURPOSE_EMITTER_V)) / P)};
        const Vec2 v{Real((b / d + jitter(PURPOSE_DIRECTION_U)) / d), Real((b % d + jitter(PURPOSE_DIRECTION_V)) / d)};
        return cell.source.emit(static_cast<int>(k), P * P * d * d, u, v);
    }

    struct Estimate {
        std::vector<Real> mean, se;
        Real sink = 0.0;
    };

    Estimate summarise(const std::vector<std::vector<Real>>& batches, std::size_t size) {
        Estimate e;
        e.mean.assign(size, 0.0);
        e.se.assign(size, 0.0);
        const Real B = static_cast<Real>(batches.size());
        for (std::size_t i = 0; i < size; ++i) {
            for (const auto& b : batches) {
                e.mean[i] += b[i] / B;
            }
            Real v = 0.0;
            for (const auto& b : batches) {
                v += (b[i] - e.mean[i]) * (b[i] - e.mean[i]) / (B - 1.0);
            }
            e.se[i] = std::sqrt(v / B);
        }
        return e;
    }

    // The power the lines put into each face: the first region a line enters, by which face.
    Estimate by_lines(const Scene& s, const UnifiedCell& cell, int P, int d, int batches, Real* sink) {
        const long of = static_cast<long>(P) * P * d * d;
        std::vector<std::vector<Real>> all;
        Real sunk = 0.0, total = 0.0;
        for (int b = 0; b < batches; ++b) {
            std::vector<Real> power(s.regions.size() * 8 + 1, 0.0);
            std::vector<Real> part(static_cast<std::size_t>(of), 0.0);
            std::vector<int> where(static_cast<std::size_t>(of), -1);
#pragma omp parallel for schedule(static)
            for (long k = 0; k < of; ++k) {
                const Line l = lattice_line(cell, k, P, d, 1000 + static_cast<std::uint64_t>(b));
                int r = -1, f = -1;
                part[static_cast<std::size_t>(k)] = sum3(l.weight);
                if (first_entry(s.regions, l.origin, l.direction, &r, &f)) {
                    where[static_cast<std::size_t>(k)] = r * 8 + f;
                }
            }
            for (long k = 0; k < of; ++k) {
                const int w = where[static_cast<std::size_t>(k)];
                power[static_cast<std::size_t>(w < 0 ? s.regions.size() * 8 : w)] += part[static_cast<std::size_t>(k)];
                total += part[static_cast<std::size_t>(k)];
            }
            sunk += power.back();
            all.push_back(power);
        }
        *sink = sunk / total;
        return summarise(all, s.regions.size() * 8);
    }

    // The power the connections measure in each face: the points of the face, one or
    // `draws` connections each, the contribution radiance cos / density unless the segment
    // is blocked by the regions' planes.
    Estimate by_connections(const Scene& s, const UnifiedCell& cell, const Rules& rules, int draws, int batches) {
        std::vector<std::vector<Real>> all;
        for (int b = 0; b < batches; ++b) {
            std::vector<Real> power(s.regions.size() * 8, 0.0);
            for (std::size_t r = 0; r < s.regions.size(); ++r) {
                for (int f = 0; f < s.regions[r].face_count(); ++f) {
                    const std::vector<QPoint>& pts = rules[r * 8 + static_cast<std::size_t>(f)];
                    const Vec3 n = s.regions[r].plane(f).normal;
                    std::vector<Real> e(pts.size(), 0.0);
#pragma omp parallel for schedule(dynamic, 8)
                    for (long i = 0; i < static_cast<long>(pts.size()); ++i) {
                        const Vec3 x = pts[static_cast<std::size_t>(i)].x;
                        Real sum = 0.0;
                        for (int m = 0; m < draws; ++m) {
                            const std::uint64_t id = (static_cast<std::uint64_t>(b) * 1000003ULL + r * 8 + f) * 64 + m;
                            const SourceToward t = cell.source.toward(
                                x, {keyed_uniform(77, id, static_cast<std::uint64_t>(i), 1),
                                    keyed_uniform(77, id, static_cast<std::uint64_t>(i), 2)});
                            const Vec3 dv = t.point - x;
                            const Real len = length(dv);
                            const Vec3 w = (1.0 / len) * dv;
                            const Real c = dot(n, w);
                            if (c <= 0.0 || blocked(s.regions, static_cast<int>(r), x, w, len)) {
                                continue;
                            }
                            sum += sum3(t.radiance) * c / t.density / draws;
                        }
                        e[static_cast<std::size_t>(i)] = sum;
                    }
                    Real total = 0.0;
                    for (std::size_t i = 0; i < pts.size(); ++i) {
                        total += e[i] * pts[i].w;
                    }
                    power[r * 8 + static_cast<std::size_t>(f)] = total;
                }
            }
            all.push_back(power);
        }
        return summarise(all, s.regions.size() * 8);
    }

    // ---- the sections ---------------------------------------------------------------------------

    struct Setup {
        std::shared_ptr<const Scene> scene;
        UnifiedScene u;
        Vec3 centre;
        Real radius = 0.0;
        const UnifiedCell& empty() const { return u.cells.back(); }
    };

    Setup make(const std::string& name) {
        Setup s;
        s.scene = std::make_shared<const Scene>(scene_by_name(name, 32, 18));
        s.u = unified_scene(s.scene, 4, 2);
        bounding_sphere(*s.scene, &s.centre, &s.radius);
        return s;
    }

    // Power by 1.3, from the scene's data only.
    Colour expected_power(const Scene& s, Real R) {
        Colour p{};
        for (const PointLamp& l : s.points) {
            p = p + (4.0 * PI) * l.intensity;
        }
        for (const SpotLamp& l : s.spots) {
            const Real ci = std::cos(l.inner_angle), co = std::cos(l.outer_angle);
            p = p + (2.0 * PI * ((1.0 - ci) + (ci - co) / 3.0)) * l.intensity;
        }
        for (const DirectionalLamp& l : s.directionals) {
            p = p + (PI * R * R) * l.irradiance;
        }
        if (!s.sky.empty()) {
            for (int j = 0; j < s.sky.height; ++j) {
                const Real omega = 2.0 * PI / s.sky.width *
                                   (std::cos(PI * j / s.sky.height) - std::cos(PI * (j + 1) / s.sky.height));
                for (int i = 0; i < s.sky.width; ++i) {
                    const std::size_t q = static_cast<std::size_t>(3) * (j * s.sky.width + i);
                    p = p + (PI * R * R * omega) * Colour{s.sky.rgb[q], s.sky.rgb[q + 1], s.sky.rgb[q + 2]};
                }
            }
        }
        p = p + (4.0 * PI * PI * R * R) * s.environment;
        return p;
    }

    void section_power(const std::string& name, const Setup& s) {
        const Colour want = expected_power(*s.scene, s.radius), got = s.empty().source.bounds.power;
        expect(sum3(want) > 0.0 && near(want.x, got.x, 1e-9) && near(want.y, got.y, 1e-9) &&
                   near(want.z, got.z, 1e-9),
               name + ": the empty space carries the scene's lamps: power " + std::to_string(sum3(got)).substr(0, 9) +
                   " = 1.3's " + std::to_string(sum3(want)).substr(0, 9));
        LegalOptions o;
        o.build = {2, 2, 8, 1};
        o.standard_errors = STANDARD_ERRORS;
        const LegalReport r = legal(s.empty(), CellEntries{}, o);
        expect(r.ok() && !s.empty().geometry.has_region() && s.empty().abilities.has(Ability::EMPTY),
               name + ": the empty space's cell is legal (no region, ability EMPTY)");
    }

    // Whether the scene's light is only places (point and spot lights): cheap to integrate, the shadows hard.
    bool sc_places(const Scene& s) {
        return s.directionals.empty() && s.sky.empty() && s.environment.x == 0.0 && s.environment.y == 0.0 &&
               s.environment.z == 0.0;
    }

    // Faces whose closed form carries at least 1e-3 of the strongest face.
    void section_faces(const std::string& name, const Setup& s, int k_coarse, int k_fine) {
        const bool places = sc_places(*s.scene);
        const int depth_coarse = places ? 4 : 2, depth_fine = places ? 6 : 3;
        const Scene& sc = *s.scene;
        const Lights coarse = lights_of(sc, s.radius, 8, 1), fine = lights_of(sc, s.radius, 16, 2);
        const Rules rule0 = make_rules(sc, coarse, k_coarse, depth_coarse), rule1 = make_rules(sc, fine, k_fine, depth_fine);
        const std::vector<Real> c0 = closed_form(sc, coarse, rule0), c1 = closed_form(sc, fine, rule1);
        Real top = 0.0, total = 0.0;
        for (const Real v : c1) {
            top = std::max(top, v);
            total += v;
        }
        const bool delta = !sc.sky.empty() || !sc.directionals.empty() ? false : true;
        Real sink = 0.0;
        const Estimate lines = by_lines(sc, s.empty(), 24, 16, 12, &sink);
        const Estimate conn = by_connections(sc, s.empty(), rule1, delta ? 1 : 16, 8);
        std::printf("    %s: power into the faces by the closed form %.4e (the coarse rule %.4e; %zu and %zu quadrature points); the "
                    "lines' share that enters no region %.3f\n",
                    name.c_str(), total, [&] { Real t = 0; for (const Real v : c0) t += v; return t; }(),
                    [&] { std::size_t n = 0; for (const auto& r : rule0) n += r.size(); return n; }(),
                    [&] { std::size_t n = 0; for (const auto& r : rule1) n += r.size(); return n; }(), sink);
        std::printf("    %-22s %-12s %-12s %-12s %-18s %-18s\n", "region, face", "closed", "(coarse rule)", "lines",
                    "connections", "z lines / z conn");
        int shown = 0;
        bool lines_ok = true, conn_ok = true, delta_exact = true;
        Real worst_l = 0.0, worst_c = 0.0, worst_d = 0.0;
        std::string worst_face;
        std::vector<int> order;
        for (std::size_t i = 0; i < c1.size(); ++i) {
            if (c1[i] >= 1e-3 * top) {
                order.push_back(static_cast<int>(i));
            }
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return c1[static_cast<std::size_t>(a)] > c1[static_cast<std::size_t>(b)]; });
        for (const int i : order) {
            const std::size_t u = static_cast<std::size_t>(i);
            const Real own = std::abs(c1[u] - c0[u]);
            const Real tol_l = STANDARD_ERRORS * lines.se[u] + 2.0 * own + 1e-9 * top;
            const Real zl = (lines.mean[u] - c1[u]) / std::max(lines.se[u], 1e-12 * top);
            const Real zc = (conn.mean[u] - c1[u]) / std::max(conn.se[u], 1e-12 * top);
            lines_ok = lines_ok && std::abs(lines.mean[u] - c1[u]) <= tol_l;
            const Real tol_c = delta ? 1e-9 * top : STANDARD_ERRORS * conn.se[u] + 2.0 * own + 1e-9 * top;
            conn_ok = conn_ok && std::abs(conn.mean[u] - c1[u]) <= tol_c;
            const Real ratio_l = std::abs(lines.mean[u] - c1[u]) / std::max(tol_l, 1e-300);
            if (ratio_l > worst_l) {
                worst_l = ratio_l;
                worst_face = sc.regions[u / 8].name + " f" + std::to_string(u % 8);
            }
            worst_c = std::max(worst_c, std::abs(conn.mean[u] - c1[u]) / std::max(tol_c, 1e-300));
            if (shown++ < 12) {
                std::printf("    %-22s %-12.4e %-12.4e %-12.4e %-18.4e %+.2f / %+.2f\n",
                            (sc.regions[u / 8].name + " f" + std::to_string(u % 8)).c_str(), c1[u], c0[u],
                            lines.mean[u], conn.mean[u], zl, zc);
            }
        }
        std::printf("    the face the lines stand furthest from the closed form (against its allowance): %s, %.3f\n",
                    worst_face.c_str(), worst_l);
        (void)delta_exact;
        (void)worst_d;
        expect(!order.empty() && lines_ok,
               name + ": the lamp's lines put through " + std::to_string(order.size()) +
                   " faces the closed form's power (within 6 standard errors plus the closed form's own "
                   "spread; worst " + std::to_string(worst_l).substr(0, 5) + " of the allowance)");
        expect(conn_ok, name + ": the connections measure the closed form's irradiance" +
                            (delta ? " exactly (a delta: no sampling)" : " within 6 standard errors") +
                            " (worst " + std::to_string(worst_c).substr(0, 5) + " of the allowance)");
    }

    // (3) the weights.
    void section_weights(const Setup& s) {
        const UnifiedCell& cell = s.empty();
        const int P = 24, d = 16;
        const long of = static_cast<long>(P) * P * d * d;
        Real maxw = 0.0, mean = 0.0;
        for (long k = 0; k < of; ++k) {
            const Real w = sum3(lattice_line(cell, k, P, d, 31).weight);
            maxw = std::max(maxw, w);
            mean += w / of;
        }
        Real max_c = 0.0, mean_c = 0.0;
        const Vec3 x{0.0, 0.0, 0.0};
        const int draws = 200000;
        for (int k = 0; k < draws; ++k) {
            const SourceToward t = cell.source.toward(
                x, {keyed_uniform(33, 0, static_cast<std::uint64_t>(k), 1), keyed_uniform(33, 0, static_cast<std::uint64_t>(k), 2)});
            const Real w = sum3(t.radiance) / t.density;
            max_c = std::max(max_c, w);
            mean_c += w / draws;
        }
        // The comparison: a uniform draw on the sphere would weigh L / (1 / 4 pi).
        const Scene& sc = *s.scene;
        Real uniform_max = 0.0, uniform_mean = 0.0;
        for (int j = 0; j < sc.sky.height; ++j) {
            for (int i = 0; i < sc.sky.width; ++i) {
                const std::size_t q = static_cast<std::size_t>(3) * (j * sc.sky.width + i);
                const Real w = 4.0 * PI * (sc.sky.rgb[q] + sc.sky.rgb[q + 1] + sc.sky.rgb[q + 2]);
                uniform_max = std::max(uniform_max, w);
                uniform_mean += w * (2.0 * PI / sc.sky.width * (std::cos(PI * j / sc.sky.height) - std::cos(PI * (j + 1) / sc.sky.height))) / (4.0 * PI);
            }
        }
        std::printf("    sky_room weights: lines largest / mean %.3f; connections largest / mean %.3f; a uniform "
                    "draw would give %.2f\n", maxw / mean, max_c / mean_c, uniform_max / uniform_mean);
        expect(maxw / mean < 4.0 && max_c / mean_c < 4.0 && maxw / mean < 0.5 * uniform_max / uniform_mean,
               "sky_room: the weights of the sky's lines and connections are bounded (largest over mean below 4, "
               "and below half of a uniform draw's)");
    }

    // (4) what the disc changes against the delta.
    void section_disc(const Setup& s) {
        Scene delta = *s.scene;
        for (DirectionalLamp& l : delta.directionals) {
            l.half_angle = 0.0;
        }
        const Lights disc = lights_of(*s.scene, s.radius, 12, 2), point = lights_of(delta, s.radius, 12, 2);
        const std::vector<Real> a = closed_form(*s.scene, disc, make_rules(*s.scene, disc, 8, 3)),
                                 b = closed_form(delta, point, make_rules(delta, point, 8, 3));
        Real ta = 0.0, tb = 0.0, worst = 0.0;
        std::string where;
        for (std::size_t i = 0; i < a.size(); ++i) {
            ta += a[i];
            tb += b[i];
            if (b[i] > 1e-3 * 3.0) {
                const Real rel = (a[i] - b[i]) / b[i];
                if (std::abs(rel) > std::abs(worst)) {
                    worst = rel;
                    where = s.scene->regions[i / 8].name + " f" + std::to_string(i % 8);
                }
            }
        }
        // The penumbra on the floor: the share of the floor's lit points the disc leaves
        // partly in shade.
        int floor_region = -1;
        for (std::size_t r = 0; r < s.scene->regions.size(); ++r) {
            if (s.scene->regions[r].name == "floor") {
                floor_region = static_cast<int>(r);
            }
        }
        long lit = 0, partly = 0;
        if (floor_region >= 0) {
            const Region& fr = s.scene->regions[static_cast<std::size_t>(floor_region)];
            for (int f = 0; f < fr.face_count(); ++f) {
                if (fr.plane(f).normal.y < 0.9) {
                    continue;
                }
                for (const QPoint& q : face_points(fr, f, 12, 0, [](Vec3) { return 1.0; })) {
                    const Colour full = irradiance(disc, s.scene->regions, floor_region, q.x, {0.0, 1.0, 0.0});
                    Real hit = 0.0, all = 0.0;
                    for (const Lights::Sky& d : disc.sky) {
                        all += d.solid;
                        if (!blocked(s.scene->regions, floor_region, q.x, d.d, std::numeric_limits<Real>::infinity())) {
                            hit += d.solid;
                        }
                    }
                    if (sum3(full) > 0.0) {
                        ++lit;
                        partly += hit < 0.999 * all ? 1 : 0;
                    }
                }
            }
        }
        std::printf("    sun_room, disc (half angle %.3f) against delta: power into the faces %.5e against %.5e "
                    "(%+.2e); the largest change of a face's power %+.2e at %s; the floor's lit points that stand "
                    "in the penumbra %ld of %ld; the perpendicular irradiance is E (1 + cos h) / 2 = %.6f E\n",
                    s.scene->directionals[0].half_angle, ta, tb, ta / tb - 1.0, worst, where.c_str(), partly, lit,
                    0.5 * (1.0 + std::cos(s.scene->directionals[0].half_angle)));
        expect(near(ta, tb, 5e-2), "sun_room: the disc moves the power into the faces by less than 5 % against the "
                                   "delta (measured above), the penumbra only");
    }

    // (5) refusals.
    bool refused(Scene s, const std::string& what, const std::string& name) {
        try {
            unified_scene(std::make_shared<const Scene>(std::move(s)), 4, 2);
        } catch (const std::invalid_argument& e) {
            const std::string m = e.what();
            std::printf("    %s -> %s\n", name.c_str(), m.c_str());
            return m.find(what) != std::string::npos;
        }
        return false;
    }

    void section_refusals() {
        Scene bad = scene_by_name("room", 32, 18);
        bad.points.push_back({{0, 1, 0}, {-1, 1, 1}});
        expect(refused(bad, "point light 0", "a negative intensity"), "a point light with a negative intensity is refused, the lamp named");
        bad = scene_by_name("room", 32, 18);
        bad.directionals.push_back({{0, -1, 0}, {1, 1, 1}, 2.0});
        expect(refused(bad, "angular size", "an angular size beyond pi / 2"), "a directional light of angular size beyond pi / 2 is refused");
        bad = scene_by_name("sky_room", 32, 18);
        bad.environment = {1.0, 1.0, 1.0};
        expect(refused(bad, "sky map", "a sky and a constant"), "a sky map with a non-zero constant environment is refused");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    for (const char* name : {"point_room", "spot_room", "sun_room", "sky_room"}) {
        std::printf("%s\n", name);
        const Setup s = make(name);
        section_power(name, s);
        section_faces(name, s, sc_places(*s.scene) ? 8 : 5, sc_places(*s.scene) ? 24 : 8);
        if (std::string(name) == "sky_room") {
            section_weights(s);
        }
        if (std::string(name) == "sun_room") {
            section_disc(s);
        }
    }
    std::printf("refusals\n");
    section_refusals();
    std::printf("%s\n", bad == 0 ? "scene_lamps: ok" : "scene_lamps: FAILED");
    return bad == 0 ? 0 : 1;
}
