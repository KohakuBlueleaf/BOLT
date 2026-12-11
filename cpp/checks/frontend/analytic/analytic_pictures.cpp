// Check: the analytic kind's pictures (frontend/analytic). The rays-only picture of a
// shape under the empty space's sources against the closed form, by blocks with the
// standard errors (exact where no noise is made); and the handmade rooms with a cell
// replaced by its analytic twin, against the handmade room's own rays-only picture.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/gltf.hpp"
#include "frontend/analytic/analytic_scenes.hpp"

using namespace bolt;
using namespace analytic_check;
using empty_check::make_map;
using empty_check::make_sources;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    constexpr Real STANDARD_ERRORS = 5.0;
    const Real INF = std::numeric_limits<Real>::infinity();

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

    CarryPicture render(const Arrangement& arrangement, int samples,
                        const ArrangementCounts& counts, std::uint64_t stream) {
        BoundArrangement b = bind(arrangement, counts);
        const Carrier carrier(b.pointers());
        WalkOptions walk;
        walk.max_events = 64;
        walk.max_steps = 4096;
        walk.stream = stream;
        return carry_render(carrier, b.camera, samples, walk);
    }

    struct Closed {
        std::vector<Real> mean;
        int width = 0, height = 0;
    };

    // The first hit of the camera's line on a sphere from outside, or false.
    bool hit_sphere(Vec3 o, Vec3 d, Vec3 c, Real r, Real* t) {
        const Vec3 rel = o - c;
        const Real b = dot(rel, d), cc = dot(rel, rel) - r * r;
        const Real disc = b * b - cc;
        if (!(disc > 0.0)) {
            return false;
        }
        *t = -b - std::sqrt(disc);
        return *t > 0.0;
    }

    void put(Closed& c, int i, int j, Colour v) {
        const std::size_t p = static_cast<std::size_t>(3 * (j * c.width + i));
        c.mean[p] = v.x;
        c.mean[p + 1] = v.y;
        c.mean[p + 2] = v.z;
    }

    // The unpolarised Fresnel reflectance, from the formulas of the two polarisations.
    Real fresnel(Real c, Real nu) {
        const Real st = std::sqrt(1.0 - c * c) / nu, ct = std::sqrt(1.0 - st * st);
        const Real rs = (c - nu * ct) / (c + nu * ct),
                rp = (nu * c - ct) / (nu * c + ct);
        return 0.5 * (rs * rs + rp * rp);
    }

    // The direction of the exit after k internal reflections of a line that entered a
    // sphere at the outward normal n along d: d turned about the axis perpendicular to
    // the plane of incidence, toward -n, by 2 (ti - tt) + k (pi - 2 tt) (the classical
    // deviation).
    Vec3 exit_direction(Vec3 d, Vec3 n, Real nu, int k) {
        const Real ti = std::acos(-dot(d, n)), tt = std::asin(std::sin(ti) / nu);
        const Real angle = 2.0 * (ti - tt) + k * (PI - 2.0 * tt);
        const Vec3 axis = normalize(cross(d, -1.0 * n));
        return std::cos(angle) * d + std::sin(angle) * cross(axis, d);
    }

    void compare(const std::string& what, const CarryPicture& truth,
                 const Closed& closed,
                 bool exact) {
        const PictureComparison c =
            compare_pictures({closed.width, closed.height, truth.mean, truth.error},
                             {closed.width, closed.height, closed.mean,
                              std::vector<Real>(closed.mean.size(), 0.0)},
                             8);
        Real max_error = 0.0;
        for (const Real e : truth.error) {
            max_error = std::max(max_error, e);
        }
        std::printf("    %-34s deviation %+.3e (%+.2f se) of mean %.4f; blocks "
                    "beyond 3 se %d of %d, "
                    "worst %.2f; largest pixel error %.2e\n",
                    what.c_str(), c.deviation, c.z, c.truth_mean, c.beyond3, c.blocks,
                            c.worst,
                    max_error);
        expect(std::abs(c.z) < STANDARD_ERRORS
               && c.beyond3 <= std::max(1, c.blocks / 100) &&
                   (!exact || (max_error == 0.0 && c.worst < 1.0)),
               what + ": the rays-only picture is the closed form" +
                   (exact ? " (no noise: exact)" : " within its standard errors"));
    }

    void shapes() {
        std::printf("(1) the rays-only picture of a shape against the closed form, by "
                    "blocks\n");
        const ArrangementCounts counts = make_counts();
        const int width = 96, height = 72;
        const Region box = box_region({-1.5, -1.5, -1.5}, {1.5, 1.5, 1.5});
        // A smooth map (positive, varying with both angles): the pictures' noise is
        // small, so a bias of the glass would show.
        std::vector<Real> rgb;
        for (int j = 0; j < 16; ++j) {
            for (int i = 0; i < 32; ++i) {
                const Real theta = PI * (j + 0.5) / 16.0,
                        phi = 2.0 * PI * (i + 0.5) / 32.0;
                const Real v = 0.6 + 0.25 * std::cos(2.0 * phi) * std::sin(theta) +
                               0.2 * std::cos(theta);
                rgb.insert(rgb.end(), {v, Real(0.8) * v, Real(0.6) * v + Real(0.05)});
            }
        }
        const EnvironmentMap map(32, 16, rgb);
        EmptySpace sky(empty_check::CENTRE, empty_check::RADIUS);
        sky.add(map);
        const Vec3 eye{0.2, 0.3, 5.0}, target{0.0, 0.0, 0.0};
        // A sphere (mirror, glass) under the map: the picture is the map seen in it.
        for (const bool glass : {false, true}) {
            SphereSurface s;
            s.centre = {0.1, 0.0, -0.1};
            s.radius = 0.8;
            if (glass) {
                s.law = Glass{1.5};
            } else {
                s.law = mirror({0.9, 0.85, 0.8});
            }
            const Arrangement a =
                alone(AnalyticCell::sphere(box, counts.n, counts.K, s).unified(), sky,
                      eye, target, width, height);
            const int samples = glass ? 64 : 4;
            const CarryPicture truth = render(a, samples, counts, 3);
            Closed closed;
            closed.width = width;
            closed.height = height;
            closed.mean.assign(static_cast<std::size_t>(3 * width * height), 0.0);
            const Real nu = 1.5;
            for (int j = 0; j < height; ++j) {
                for (int i = 0; i < width; ++i) {
                    const Vec3 d = a.camera.direction(i, j);
                    Real t = 0.0;
                    Colour value = map.radiance(d);
                    if (hit_sphere(eye, d, s.centre, s.radius, &t)) {
                        const Vec3 n = (1.0 / s.radius) * (eye + t * d - s.centre);
                        const Real c = -dot(d, n);
                        if (!glass) {
                            value = Colour{0.9, 0.85, 0.8}
                                    * map.radiance(d + (2.0 * c) * n);
                        } else {
                            const Real F = fresnel(c, nu);
                            const int H = std::max(
                                1, static_cast<int>(std::ceil(
                                       std::log(numerics().sharp_chain_cut_weight) /
                                       std::log(F))));
                            value = F * map.radiance(d + (2.0 * c) * n);
                            // The exits: (1 - F)^2 F^(h-1) toward the direction after h
                            // - 1
                            // internal reflections; the weight of the chain is cut at
                            // H, as the
                            // cell's is, and what is cut is the sum's tail.
                            Real w = (1.0 - F) * (1.0 - F);
                            for (int h = 1; h <= H; ++h) {
                                value = value + w
                                        * map.radiance(exit_direction(d, n, nu, h - 1));
                                w *= F;
                            }
                        }
                    }
                    put(closed, i, j, value);
                }
            }
            compare(glass ? "glass sphere (index 1.5) under the sky"
                    : "mirror sphere under the sky",
                    truth, closed, !glass);
        }
        // A Lambert plane inside the region, one-sided, under a directional light.
        {
            PlaneSurface s;
            s.point = {0.0, 0.0, 0.0};
            s.normal = normalize(Vec3{0.3, 1.0, 0.2});
            s.material = lambert({0.6, 0.5, 0.4});
            const Arrangement a = alone(AnalyticCell::plane(box, counts.n, counts.K,
                                                            s).unified(),
                                        empty_check::make_sources("directional"),
                                        {0.0, 3.5, 4.5}, target, width,
                                                height);
            const CarryPicture truth = render(a, 4, counts, 4);
            const DirectionalSource light = empty_check::make_directional();
            Closed closed;
            closed.width = width;
            closed.height = height;
            closed.mean.assign(static_cast<std::size_t>(3 * width * height), 0.0);
            for (int j = 0; j < height; ++j) {
                for (int i = 0; i < width; ++i) {
                    const Vec3 o = a.camera.position, d = a.camera.direction(i, j);
                    Colour v{};
                    const Real dn = dot(d, s.normal);
                    if (dn < 0.0) {
                        const Real t = -dot(o - s.point, s.normal) / dn;
                        const Vec3 q = o + t * d;
                        if (t > 0.0 && std::abs(q.x) <= 1.5 && std::abs(q.y) <= 1.5 &&
                            std::abs(q.z) <= 1.5) {
                            const Real cosine = std::max<Real>(0.0,
                                    -dot(light.direction, s.normal));
                            v = (cosine / PI) * (s.material.rho * light.irradiance);
                        }
                    }
                    put(closed, i, j, v);
                }
            }
            compare("Lambert plane inside, directional", truth, closed, true);
        }
        // A glTF plane in a face under a point light: f cos I / r^2.
        {
            const Region slab = box_region({-2.0, -1.0, -2.0}, {2.0, 0.0, 2.0});
            PlaneSurface s;
            s.in_face = 3;
            s.material = rough({0.8, 0.6, 0.3}, 0.5, 0.4);
            const Arrangement a = alone(AnalyticCell::plane(slab, counts.n, counts.K,
                                                            s).unified(),
                                        empty_check::make_sources("point"),
                                        {0.0, 2.0, 3.0}, {0.0, 0.0, 0.0},
                                                width, height);
            const CarryPicture truth = render(a, 4, counts, 5);
            Closed closed;
            closed.width = width;
            closed.height = height;
            closed.mean.assign(static_cast<std::size_t>(3 * width * height), 0.0);
            const Frame side{{1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};
            for (int j = 0; j < height; ++j) {
                for (int i = 0; i < width; ++i) {
                    const Vec3 o = a.camera.position, d = a.camera.direction(i, j);
                    Colour v{};
                    if (d.y < 0.0) {
                        const Real t = -o.y / d.y;
                        const Vec3 q = o + t * d;
                        if (std::abs(q.x) <= 2.0 && std::abs(q.z) <= 2.0) {
                            const Vec3 to_light = empty_check::POINT.position - q;
                            const Real r2 = dot(to_light, to_light);
                            const Vec3 wi = (1.0 / std::sqrt(r2)) * to_light;
                            const LawResponse r =
                                rough_response(s.material, side, -1.0 * d, wi);
                            v = (wi.y / r2) * (r.f * empty_check::POINT.intensity);
                        }
                    }
                    put(closed, i, j, v);
                }
            }
            compare("glTF plane in a face, point light", truth, closed, true);
        }
    }

    // The handmade room with one cell replaced by its analytic twin (the same box, bins
    // and surface), against the handmade room's own rays-only picture.
    void rooms() {
        std::printf("(2) a handmade room with a cell replaced by the analytic kind, "
                    "against the "
                    "handmade room, by blocks\n");
        const ArrangementCounts counts = make_counts();
        const int width = 80, height = 60, samples = 32;
        struct Case {
            std::string room, what;
        };
        for (const Case& cs : {Case{"room", "the floor (Lambert, in a face)"},
                               Case{"mirror_wall", "the mirror in the back wall"},
                               Case{"room_glass", "the glass ball on the floor"},
                               Case{"all", "floor, mirror and glass ball"}}) {
            const Arrangement original = original_room(cs.room, width, height, counts);
            const Arrangement twin = twin_room(cs.room, width, height, counts);
            const bool same_place = twin.cells.size() == original.cells.size();
            const CarryPicture a = render(twin, samples, counts, 21);
            const CarryPicture b = render(original, samples, counts, 22);
            const PictureComparison c =
                compare_pictures({width, height, a.mean, a.error},
                                 {width, height, b.mean, b.error}, 8);
            std::printf("    %-12s %-34s deviation %+.3e (%+.2f se) of mean %.4f; "
                        "blocks beyond 3 se %d "
                        "of %d, worst %.2f\n",
                        cs.room.c_str(), cs.what.c_str(), c.deviation, c.z,
                                c.truth_mean, c.beyond3,
                        c.blocks, c.worst);
            expect(same_place && std::abs(c.z) < STANDARD_ERRORS
                   && c.beyond3 <= std::max(1, c.blocks / 100),
                   cs.room + ": " + cs.what
                           + ": the analytic twin's picture is the handmade room's");
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    shapes();
    rooms();
    std::printf("%s\n",
                bad == 0 ? "analytic_pictures: ok" : "analytic_pictures: FAILED");
    return bad == 0 ? 0 : 1;
}
