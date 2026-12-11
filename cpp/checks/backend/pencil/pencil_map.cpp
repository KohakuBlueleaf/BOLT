// Check: a pencil of regular lines and its visibility map (docs/implementation.md 7.2).
//
// (a) The lattice's measure: the exact solid angles of the six faces of a cube pencil
//     sum to 4 pi.
// (b) THE IDENTITY of the two realisations: the camera's pencil, a point light's cube
//     pencil and a directional pencil by raster against by lines, on the scenes `room`
//     and `steps` and on `room` with a glass ball (a cell that does not lend) standing
//     on its floor: the same cell, key, side and distance at every lattice point but
//     those within the lattice's spacing of an edge (BAND) or on a seam shared by two
//     pieces (TIED), which are counted apart; no point is unexplained. Also: the
//     lattice points exactly on the edge two triangles share (none falls in a crack),
//     and an origin inside a cell's region.
// (c) The edge share falls with the lattice: its share of the lattice times the
//     lattice's width does not grow from the smallest lattice to the largest.
// (d) THE LOOK-UP: points sampled on the surfaces of `steps`, `slit`, `two_boxes`,
//     `room` with a glass ball and `rough_row`, seen from a point light by the map by
//     raster at cube sizes 32, 64 and 128: SEEN, HIDDEN or UNSURE; no answer that is
//     not UNSURE differs from the general path (the segment's transmittance through the
//     cells); the UNSURE points resolved by a line give the exact answer on every
//     point; the share that is UNSURE (the cost) does not grow with the size.
//
// Usage: check_pencil_map
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "bolt/backend/pencil/compare.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "common/pencil_scenes.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void verdict(const char* what, bool ok) {
        std::printf("  %s  %s\n", what, ok ? "ok" : "FAIL");
        if (!ok) {
            ++bad;
        }
    }

    // (a)
    void measure_check() {
        const Pencil cube = cube_pencil({0.3, -0.2, 0.9}, 24);
        Real sum = 0.0;
        for (const PencilView& v : cube.views) {
            for (int j = 0; j < v.height; ++j) {
                for (int i = 0; i < v.width; ++i) {
                    sum += v.measure(i, j);
                }
            }
        }
        const Real error = std::abs(sum - 4.0 * PI) / (4.0 * PI);
        std::printf("(a) the cube's lattice: sum of the exact solid angles %.12g, 4 pi "
                    "%.12g, relative difference %.2e\n",
                    sum, 4.0 * PI, error);
        verdict("(a)", error <= numerics().pencil_distance_round);
    }

    struct Pair {
        PencilMap lines, raster;
        PencilCounts by_lines, by_raster;
        MapComparison cmp;
    };

    Pair both(const Carrier& carrier, const Pencil& pencil) {
        Pair p;
        p.lines = make_map(carrier, pencil, PencilMode::LINES, &p.by_lines);
        p.raster = make_map(carrier, pencil, PencilMode::RASTER, &p.by_raster);
        p.cmp = compare_maps(p.raster, p.lines, false);
        return p;
    }

    Pair camera_pair(const PencilScene& s) {
        return both(*s.carrier, camera_pencil(s.unified.camera));
    }

    void print_pair(const char* name, const Pair& p) {
        const MapComparison& c = p.cmp;
        const Real edge =
            static_cast<Real>(c.tied + c.band) / static_cast<Real>(c.points);
        std::printf(
            "    %-34s points %ld: agree %ld, tied %ld, band %ld, unexplained %ld "
            "(edge share %.3e), sides wrong %ld, worst distance %.2e | lines: "
            "answers %ld, stretches %ld, cells crossed %ld | raster: triangles %ld "
            "(aside %ld), tested %ld, covered %ld, merged lines %ld\n",
            name, c.points, c.agree, c.tied, c.band, c.unexplained, edge, c.side_wrong,
            c.worst_distance, p.by_lines.answers, p.by_lines.empty_stretches,
            p.by_lines.cells_crossed, p.by_raster.triangles_submitted,
            p.by_raster.triangles_set_aside, p.by_raster.points_tested,
            p.by_raster.points_covered, p.by_raster.merged_lines);
    }

    bool identity_ok(const Pair& p) {
        return p.cmp.unexplained == 0 && p.cmp.side_wrong == 0 && p.cmp.agree > 0;
    }

    // (b2) Lattice points that lie exactly on the edge two triangles share: the floor's
    // diagonal under a parallel pencil straight down, its lattice (8 x 8, every number
    // a dyadic one) made to fall on both diagonals of the floor's rectangle. Every
    // point is met by exactly one of the two triangles (none falls in a crack) and the
    // two realisations agree on the distance.
    void tie_check() {
        const auto s = make_pencil_scene("room", 64, 40, false);
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (const Triangle& t : s->scene->triangles) {
            const Vec3 n = normalize(cross(t.p[1] - t.p[0], t.p[2] - t.p[0]));
            if (n.y > 0.5 && t.p[0].y == 0.0 && t.p[1].y == 0.0 && t.p[2].y == 0.0) {
                for (const Vec3& p : t.p) {
                    lo = {std::min(lo.x, p.x), 0.0, std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), 0.0, std::max(hi.z, p.z)};
                }
            }
        }
        const Vec3 centre{0.5 * (lo.x + hi.x), 2.0, 0.5 * (lo.z + hi.z)};
        const Pencil down =
            parallel_pencil({0.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, centre,
                            0.5 * (hi.x - lo.x), 0.5 * (hi.z - lo.z), 8, 8);
        const Pair p = both(*s->carrier, down);
        long cracks = 0;
        for (const PencilHit& h : p.raster.hits[0]) {
            cracks += h.kind == PencilHit::Kind::NONE ? 1 : 0;
        }
        std::printf(
            "(b2) the floor [%.3g, %.3g] x [%.3g, %.3g] under 8 x 8 parallel lines "
            "straight down, the lattice on its diagonals\n",
            lo.x, hi.x, lo.z, hi.z);
        print_pair("room floor, diagonals", p);
        std::printf("    lattice points that met nothing by raster (cracks): %ld\n",
                    cracks);
        verdict("no crack, no unexplained point",
                cracks == 0 && p.cmp.unexplained == 0);
    }

    // (b), (c)
    void identity_checks() {
        std::printf("(b) the two realisations of the map on one lattice\n");
        const struct {
            const char* scene;
            bool glass;
        } cases[] = {{"room", false}, {"steps", false}, {"room", true}};
        for (const auto& k : cases) {
            const auto s = make_pencil_scene(k.scene, 128, 80, k.glass);
            const std::string label =
                std::string(k.scene) + (k.glass ? " + glass ball" : "");
            const Pair camera = camera_pair(*s);
            print_pair((label + ", camera 128x80").c_str(), camera);
            verdict("camera pencil: no unexplained point, sides right",
                    identity_ok(camera));
            const Vec3 light = default_light_position(*s);
            const Pair cube = both(*s->carrier, cube_pencil(light, 40));
            print_pair((label + ", point light cube 6x40x40").c_str(), cube);
            verdict("point light pencil: no unexplained point, sides right",
                    identity_ok(cube));
            const Pair sun =
                both(*s->carrier, directional_pencil(normalize(s->centre - light),
                                                     s->centre, s->radius, 96));
            print_pair((label + ", directional 96x96").c_str(), sun);
            verdict("directional pencil: no unexplained point, sides right",
                    identity_ok(sun));
            if (k.glass) {
                verdict("the glass ball's lines were merged",
                        camera.by_raster.merged_lines > 0 &&
                            cube.by_raster.merged_lines > 0);
            }
        }

        tie_check();

        // The origin inside a cell's region and inside a closed mesh: every line starts
        // inside the cell and meets the back of a one-sided surface, which absorbs it.
        {
            const auto b = make_pencil_scene("box", 64, 40, false);
            const Pair inside = both(*b->carrier, cube_pencil({1.2, 0.6, 2.2}, 32));
            print_pair("box, light inside the closed box", inside);
            long absorbed = 0;
            for (const auto& view : inside.lines.hits) {
                for (const PencilHit& h : view) {
                    absorbed += h.kind == PencilHit::Kind::ABSORBED ? 1 : 0;
                }
            }
            verdict("every line starts inside the cell and is absorbed by a back face",
                    identity_ok(inside) && absorbed == inside.cmp.points &&
                        inside.lines.origin_cell[0] >= 0);
        }

        std::printf("(c) the edge share falls with the lattice (steps, camera)\n");
        const auto s = make_pencil_scene("steps", 64, 40, false);
        Real first = 0.0, last = 0.0;
        const int widths[] = {64, 128, 256};
        for (const int w : widths) {
            CarryCamera cam = s->unified.camera;
            cam.width = w;
            cam.height = w * 5 / 8;
            const Pair p = both(*s->carrier, camera_pencil(cam));
            const Real share = static_cast<Real>(p.cmp.tied + p.cmp.band) /
                               static_cast<Real>(p.cmp.points);
            std::printf(
                "    width %d: edge share %.4e, share x width %.4f, unexplained %ld\n",
                w, share, share * w, p.cmp.unexplained);
            if (w == widths[0]) {
                first = share * w;
            }
            last = share * w;
            verdict("no unexplained point", p.cmp.unexplained == 0);
        }
        verdict("share x width does not grow (at most 1.25 times its first value)",
                last <= 1.25 * first);
    }

    struct Sample {
        int cell = -1;
        std::uint64_t key = 0;
        Vec3 point{};
    };

    // Points on the lent triangles of the scene's cells, by area, keyed.
    std::vector<Sample> sample_surfaces(const Carrier& carrier, int count) {
        struct Tri {
            int cell;
            std::uint64_t key;
            std::array<Vec3, 3> p;
            Real cumulative;
        };
        std::vector<Tri> tris;
        Real total = 0.0;
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (!lends_triangles(cell) || !cell.geometry.has_region()) {
                continue;
            }
            for (const LentTriangle& lt : cell.abilities.triangles) {
                Tri t{c, lt.key, {}, 0.0};
                for (std::size_t k = 0; k < 3; ++k) {
                    t.p[k] = cell.placement.to_world(lt.p[k]);
                }
                total += 0.5 * length(cross(t.p[1] - t.p[0], t.p[2] - t.p[0]));
                t.cumulative = total;
                tris.push_back(t);
            }
        }
        std::vector<Sample> out;
        for (int k = 0; k < count; ++k) {
            const Real pick =
                keyed_uniform(7, static_cast<std::uint64_t>(k), 0, 1) * total;
            const auto it =
                std::lower_bound(tris.begin(), tris.end(), pick,
                                 [](const Tri& t, Real x) { return t.cumulative < x; });
            const Tri& t = it == tris.end() ? tris.back() : *it;
            Real u = keyed_uniform(7, static_cast<std::uint64_t>(k), 0, 2);
            Real v = keyed_uniform(7, static_cast<std::uint64_t>(k), 0, 3);
            if (u + v > 1.0) {
                u = 1.0 - u;
                v = 1.0 - v;
            }
            out.push_back({t.cell, t.key,
                           t.p[0] + u * (t.p[1] - t.p[0]) + v * (t.p[2] - t.p[0])});
        }
        return out;
    }

    // (d) The look-up of the map by raster against the general path, on several scenes
    // at three sizes of the cube: the map answers SEEN, HIDDEN or UNSURE and every
    // answer that is not UNSURE is the general path's (a leak is a sure answer that is
    // not); what is UNSURE is resolved by a line, so the exact answer is always the
    // general path's; the share that is UNSURE (the cost) does not grow with the size.
    void lookup_check() {
        std::printf("(d) the look-up of the map by raster against the general path\n");
        const struct {
            const char* scene;
            bool glass;
            int points;
        } cases[] = {{"steps", false, 40000},
                     {"slit", false, 40000},
                     {"two_boxes", false, 40000},
                     {"room", true, 40000},
                     {"rough_row", false, 20000}};
        const int sizes[] = {32, 64, 128};
        for (const auto& k : cases) {
            const auto s = make_pencil_scene(k.scene, 64, 40, k.glass);
            const Vec3 light = default_light_position(*s);
            const int light_cell = s->carrier->inside(light);
            const std::vector<Sample> samples = sample_surfaces(*s->carrier, k.points);
            std::printf("  %s%s, %zu points sampled on its surfaces\n", k.scene,
                        k.glass ? " + glass ball" : "", samples.size());
            Real first = 0.0, last = 0.0;
            for (const int size : sizes) {
                const PencilMap map = make_map(*s->carrier, cube_pencil(light, size),
                                               PencilMode::RASTER, nullptr);
                PencilLookupCounts counts;
                long leaks = 0, wrong_exact = 0, hidden_truth = 0;
                for (std::size_t n = 0; n < samples.size(); ++n) {
                    const Sample& x = samples[n];
                    const Visible v =
                        visible_exact(map, *s->carrier, x.point, x.cell, n, &counts);
                    const Colour truth = general_transmittance(
                        *s->carrier, x.cell, x.point, light, light_cell, n);
                    const bool exact = v.transmittance.x > 0.5, b = truth.x > 0.5;
                    hidden_truth += b ? 0 : 1;
                    wrong_exact += exact != b ? 1 : 0;
                    leaks += (v.sight != Sight::UNSURE && exact != b) ? 1 : 0;
                }
                const Real share =
                    static_cast<Real>(counts.unsure) / static_cast<Real>(counts.asked);
                std::printf(
                    "    cube %3d: SEEN %ld, HIDDEN %ld (%ld hidden by the "
                    "general path), UNSURE %ld (share %.4e, times size %.3f: "
                    "uncovered %ld, many planes %ld, partial %ld, unlent %ld, on "
                    "plane %ld); sure answers that are wrong %ld, exact answers "
                    "that are wrong %ld\n",
                    size, counts.seen, counts.hidden, hidden_truth, counts.unsure,
                    share, share * size,
                    counts.by_reason[static_cast<int>(Unsure::UNCOVERED)],
                    counts.by_reason[static_cast<int>(Unsure::MANY_PLANES)],
                    counts.by_reason[static_cast<int>(Unsure::PARTIAL)],
                    counts.by_reason[static_cast<int>(Unsure::UNLENT)],
                    counts.by_reason[static_cast<int>(Unsure::ON_PLANE)], leaks,
                    wrong_exact);
                verdict("no sure answer differs from the general path", leaks == 0);
                verdict("the look-up with its resolve is the general path's",
                        wrong_exact == 0);
                if (size == sizes[0]) {
                    first = share;
                }
                last = share;
            }
            verdict("the UNSURE share does not grow with the size", last <= first);
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    measure_check();
    identity_checks();
    lookup_check();
    std::printf("%s\n", bad == 0 ? "all ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
