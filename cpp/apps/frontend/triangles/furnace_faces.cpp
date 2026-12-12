// The furnace identity of a scene of the triangle kind, by face, with no camera and no read:
// a closed room whose every surface emits 1 and reflects nothing holds radiance 1 in every
// direction everywhere, so the particles' flux across every face (in and out) is the face's
// measure, the sum over its entries of the area times pi / K^2 (flux = radiance x measure),
// to the tally's errors; a dielectric that loses nothing (base colour 1, no volume) keeps it.
// The faces held are those of the cells that hold a transmitting body or a medium, which lie wholly in the
// furnace's constant field. The program makes the scene's unified cells as render_scene does, assembles them, follows
// the light particles of its sources through the cells' ray forms alone (the whole of every
// event's lines: backend/lamp/particle_tally) and holds the flux of every face to its
// measure. A lossy surface (a frosted one: the law shadows part of the light; a body of base
// colour below 1) shows its loss, printed beside the face.
// Usage: furnace_faces [--numerics=FILE] SCENE [key=value ...]
// Keys: n, K (the cells' bins), hm, s (the assembly's lattices), batches, particles (the
// tally: batches and particles a batch), events, steps (the walks' cuts), clear (1: the
// transmitting materials are made lossless: base colour 1 less LOSSLESS_LESS, no volume), fog (1: a box
// of lossless fog in the middle of the room, 2: also a box of emitting surfaces inside its
// region; g the medium's mean cosine in hundredths), top (the faces listed).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/material/clearcoat.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "common/triangle_scenes.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    // The thresholds of this program: each guards a rounding of the real type in use, so each is at least a few
    // units of the last place of 1 (ULPS) whatever the type.
    constexpr Real ULPS = 8 * std::numeric_limits<Real>::epsilon();
    // A "lossless" albedo is 1 less this: the scene refuses an albedo of 1 itself (the walk would never be cut).
    constexpr Real LOSSLESS_LESS = std::max(Real(1e-9), ULPS);
    // A triangle's centroid lies strictly inside a region when it is farther than this share of the region's scale
    // from every face.
    constexpr Real STRICT_INSIDE = std::max(Real(1e-6), ULPS);
    // The half sides x and y of a region are equal when they differ by less than this share of x.
    constexpr Real EQUAL_SIDES = std::max(Real(1e-9), ULPS);

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE [key=value ...]", 1, {"batches", "clear", "events", "fog", "g", "hm", "K", "n", "particles", "s", "steps", "top"}}, &taken)) {
        return 2;
    }
    std::vector<std::string> positional = taken.positional;
    std::map<std::string, std::string> keys = taken.keys;
    if (positional.size() != 1) {
        std::fprintf(stderr, "usage: %s SCENE [key=value ...]\n", argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, int fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atoi(it->second.c_str());
    };
    const int n = key("n", 8), K = key("K", 4), hm = key("hm", 8),
              s = key("s", 8), batches = key("batches", 16), particles = key("particles", 262144),
              events = key("events", 20000), steps = key("steps", 80000),
              clear = key("clear", 1), top = key("top", 8), fog = key("fog", 0);

    const std::vector<std::string> own = triangle_scenes::names();
    Scene scene = std::find(own.begin(), own.end(), positional[0]) != own.end()
                      ? triangle_scenes::make(positional[0], 64, 36)
                      : load_scene(positional[0], 64, 36);
    if (clear) {
        for (Material& m : scene.materials) {
            if (m.transmission > 0.0) {
                m.rho = {1.0 - LOSSLESS_LESS, 1.0 - LOSSLESS_LESS, 1.0 - LOSSLESS_LESS};
                m.attenuation = {};
            }
        }
    }
    // The furnace's radiance: a surface emits e and returns the share r of what arrives, so the
    // radiance is e / (1 - r) everywhere (1 where nothing reflects).
    Material reference;
    for (const Material& m : scene.materials) {
        if (m.emitted.x > 0.0 && m.transmission == 0.0) {
            reference = m;
            break;
        }
    }
    const Real radiance = reference.emitted.x / (1.0 - reference.rho.x);
    if (fog > 0) {
        // A box of fog in the middle of the room (the region holds the medium; with fog 2 also a
        // box of emitting surfaces inside it, so that the cell holds triangles and a medium).
        // Albedo 1 less LOSSLESS_LESS: the medium loses nothing, so the furnace's field stays constant.
        constexpr Real LARGEST = std::numeric_limits<Real>::max();
        Vec3 lo{LARGEST, LARGEST, LARGEST}, hi{-LARGEST, -LARGEST, -LARGEST};
        for (const Region& r : scene.regions) {
            for (int f = 0; f < r.face_count(); ++f) {
                for (const Vec3& p : r.polygon(f)) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
        }
        const Vec3 centre = 0.5 * (lo + hi), half = 0.12 * (hi - lo);
        Region box{"fog", centre, {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}}, half};
        const int index = static_cast<int>(scene.regions.size());
        scene.regions.push_back(box);
        Medium m;
        m.region = index;
        m.extinction = 2.0 / (2.0 * half.x);
        m.albedo = {1.0 - LOSSLESS_LESS, 1.0 - LOSSLESS_LESS, 1.0 - LOSSLESS_LESS};
        m.g = 0.01 * key("g", 30);
        scene.media.push_back(m);
        if (fog > 1) {
            scene.materials.push_back(reference);
            const int mat = static_cast<int>(scene.materials.size()) - 1;
            // A closed box of 0.4 of the region's half extents, its faces looking out.
            const Vec3 h = 0.4 * half;
            for (int a = 0; a < 3; ++a) {
                for (int side = 0; side < 2; ++side) {
                    const int b = (a + 1) % 3, c = (a + 2) % 3;
                    Vec3 e[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                    const Real sign = side ? 1.0 : -1.0;
                    const Vec3 n = sign * e[a], eb = (2.0 * h[b]) * e[b], ec = (2.0 * h[c]) * e[c];
                    const Vec3 corner = centre + (sign * h[a]) * e[a] - h[b] * e[b] - h[c] * e[c];
                    Vec3 u = eb, v = ec;
                    if (dot(cross(u, v), n) < 0.0) {
                        std::swap(u, v);
                    }
                    scene.triangles.push_back({{corner, corner + u, corner + u + v}, mat, false, index});
                    scene.triangles.push_back({{corner, corner + u + v, corner + v}, mat, false, index});
                }
            }
        }
    }
    const auto shared = std::make_shared<const Scene>(scene);
    UnifiedScene u = unified_scene(shared, n, K);
    AssembledScene assembled = assemble(u.cells, hm, s);
    std::vector<const UnifiedCell*> pointers;
    for (const UnifiedCell& c : u.cells) {
        pointers.push_back(&c);
    }
    const Carrier carrier(pointers);
    std::printf("radiance %.4g (the flux of a face is radiance x measure)\n", radiance);
    std::printf("scene %s: %zu cells, %d entries; counts n %d K %d, tally %d batches x %d "
                "particles, cuts %d events %d steps, clear %d\n",
                scene.name.c_str(), u.cells.size(), assembled.numbering.entry_count, n, K,
                batches, particles, events, steps, clear);

    // The cells that hold a transmitting body (the scenes' closed mesh of a body is the region
    // of the same number): the faces held are theirs, which lie wholly inside the furnace.
    std::vector<char> holds_glass(u.cells.size(), 0);
    for (const Medium& m : scene.media) {
        holds_glass[static_cast<std::size_t>(m.region)] = 1;
    }
    for (const Triangle& t : scene.triangles) {
        const Material& tm = scene.materials[static_cast<std::size_t>(t.material)];
        if (tm.transmission > 0.0 || tm.opacity.partial() || tm.coat.present()) {
            // The region that holds the triangle (its centroid strictly inside).
            const Vec3 centroid = (1.0 / 3.0) * (t.p[0] + t.p[1] + t.p[2]);
            for (std::size_t r = 0; r < scene.regions.size() && r < holds_glass.size(); ++r) {
                if (region_contains_strictly(scene.regions[r], centroid,
                                             STRICT_INSIDE * region_scale(scene.regions[r]))) {
                    holds_glass[r] = 1;
                }
            }
        }
    }
    // The blocks: for every face of every cell, its in-entries and its out-entries.
    struct Face {
        int cell, face;
        Real measure = 0.0;
        std::vector<int> in, out;
    };
    std::vector<Face> faces;
    std::map<std::pair<int, int>, std::size_t> at;
    for (std::size_t c = 0; c < u.cells.size(); ++c) {
        if (!u.cells[c].geometry.has_region() || !holds_glass[c]) {
            continue;
        }
        const CellEntries& e = assembled.cell_entries[c];
        const auto place = [&](int piece, int cell, int face) -> Face& {
            (void)piece;
            const auto it = at.find({cell, face});
            if (it != at.end()) {
                return faces[it->second];
            }
            at[{cell, face}] = faces.size();
            faces.push_back({cell, face, 0.0, {}, {}});
            return faces.back();
        };
        for (int i = 0; i < e.in_count(); ++i) {
            const int piece = e.in_ref[static_cast<std::size_t>(i)].piece;
            Face& f = place(piece, static_cast<int>(c), e.pieces[static_cast<std::size_t>(piece)].face);
            f.in.push_back(assembled.numbering.in_global[c][static_cast<std::size_t>(i)]);
            f.measure += e.in_measure[static_cast<std::size_t>(i)];
        }
        for (int o = 0; o < e.out_count(); ++o) {
            const int piece = e.out_ref[static_cast<std::size_t>(o)].piece;
            Face& f = place(piece, static_cast<int>(c), e.pieces[static_cast<std::size_t>(piece)].face);
            f.out.push_back(assembled.numbering.out_global[c][static_cast<std::size_t>(o)]);
        }
    }
    std::vector<std::vector<int>> blocks;
    for (const Face& f : faces) {
        blocks.push_back(f.in);
        blocks.push_back(f.out);
    }

    TallyCounts counts;
    counts.batches = batches;
    counts.particles = particles;
    counts.max_events = events;
    counts.max_steps = steps;
    counts.stream = 7;
    const auto t0 = std::chrono::steady_clock::now();
    const ParticleTally tally = particle_tally(carrier, assembled, counts, blocks);
    std::printf("tally: %.1f s; ledger: emitted %.6g = sink %.4g + absorbed %.6g + cut %.3g + "
                "lost %.3g + unresolved %.3g (%ld lines)\n",
                std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count(),
                mean3(tally.ledger.emitted), mean3(tally.ledger.sink),
                mean3(tally.ledger.absorbed), mean3(tally.ledger.cut),
                mean3(tally.ledger.lost), mean3(tally.ledger.unresolved),
                tally.ledger.unresolved_lines);

    if (faces.empty()) {
        std::printf("faces held 0: no transmitting or medium region; face statistics unavailable\n");
        return 0;
    }
    // The flux across each face against its measure (the furnace's value), a channel each
    // but reported in the mean; z in the tally's standard errors.
    struct Row {
        std::size_t face;
        bool in;
        Real flux, error, deviation, z;
    };
    std::vector<Row> rows;
    Real sum_dev2 = 0.0, sum_measure = 0.0, sum_flux = 0.0;
    int beyond = 0, held = 0;
    for (std::size_t k = 0; k < faces.size(); ++k) {
        for (int side = 0; side < 2; ++side) {
            const std::size_t b = 2 * k + static_cast<std::size_t>(side);
            const Real flux = mean3(tally.block_before.mean[b] + tally.block_after.mean[b]) / radiance;
            const Real err = mean3(tally.block_before.error[b] + tally.block_after.error[b]) / radiance;
            const Real dev = (flux - faces[k].measure) / faces[k].measure;
            const Real z = err > 0.0 ? (flux - faces[k].measure) / err : 0.0;
            if (faces[k].measure <= 0.0 || (side == 0 ? faces[k].in : faces[k].out).empty()) {
                continue;
            }
            rows.push_back({k, side == 0, flux, err, dev, z});
            ++held;
            beyond += std::abs(z) > 3.0 ? 1 : 0;
            sum_dev2 += faces[k].measure * dev * dev;
            sum_measure += faces[k].measure;
            sum_flux += flux;
        }
    }
    std::sort(rows.begin(), rows.end(),
              [](const Row& a, const Row& b) { return std::abs(a.z) > std::abs(b.z); });
    Real rms_z = 0.0;
    for (const Row& r : rows) {
        rms_z += r.z * r.z;
    }
    std::printf("faces held %d (in and out sides): measure-weighted rms deviation %.3e, rms z "
                "%.2f, beyond 3 errors %d; total flux over total measure %.6f\n",
                held, std::sqrt(sum_dev2 / sum_measure), std::sqrt(rms_z / std::max(1, held)),
                beyond, sum_flux / sum_measure);
    // A clear-coated surface (13.6) is lossy by the law's own albedo A(mu): a point of it leaves
    // (in the mean of the three channels, as the tally's flux) the radiance e + A(mu) L toward a viewer at cosine mu (e + r L = L: the surfaces' e is
    // (1 - r) L), so R / L = e_m / L + A(mu) (e_m the material's own emission, 0 for a metallic-roughness one). The truth with no cell: the ball is a sphere (the
    // region's inscribed one); the lines that leave its region's face f, taken by the invariant
    // measure (a point of the face uniform, a direction by cosine), are followed BACKWARD against
    // the sphere: one that meets it carries R / L (the law's albedo from its own sampler's mean
    // weight at the cosine of the meeting), any other 1. The flux over the measure of the out
    // side of the face is the mean of that, held against the tally's.
    for (const Material& m : scene.materials) {
        if (!m.coat.present() || m.transmission > 0.0) {
            continue;
        }
        const Coat coat{m.coat.factor, m.coat.roughness};
        const Frame up{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        constexpr int COSINES = 32, DRAWS = 200000;
        std::vector<Real> albedo(COSINES);
        for (int k = 0; k < COSINES; ++k) {
            const Real mu = (k + 0.5) / COSINES;
            const Vec3 wo{Real(std::sqrt(1.0 - mu * mu)), 0.0, mu};
            Real sum = 0.0;
            for (long d = 0; d < DRAWS; ++d) {
                sum += mean3(coated_sample(m, coat, up, wo, keyed_uniform(31, d, k, 1),
                                           keyed_uniform(31, d, k, 2),
                                           {keyed_uniform(31, d, k, 3), keyed_uniform(31, d, k, 4)})
                                 .weight);
            }
            albedo[static_cast<std::size_t>(k)] = sum / DRAWS;
        }
        // The radiance the lines of the room carry into the region: L less what the lossy surface
        // takes out of the furnace (measured: the in-faces' flux over their measure).
        Real in_flux = 0.0, in_measure = 0.0;
        for (const Row& row : rows) {
            if (row.in) {
                in_flux += row.flux;
                in_measure += faces[row.face].measure;
            }
        }
        const Real lambda = in_measure > 0.0 ? in_flux / in_measure : Real(1.0);
        const auto ratio_at = [&](Real mu) {
            const Real x = std::clamp<Real>(mu * COSINES - 0.5, 0.0, COSINES - 1.0);
            const int i = std::min(COSINES - 2, static_cast<int>(x));
            const Real t = x - i;
            const Real a = (1.0 - t) * albedo[static_cast<std::size_t>(i)] +
                           t * albedo[static_cast<std::size_t>(i) + 1];
            return mean3(m.emitted) / radiance + lambda * a;
        };
        for (std::size_t r = 0; r < scene.regions.size() && r < holds_glass.size(); ++r) {
            const Region& reg = scene.regions[r];
            if (!holds_glass[r] || !(std::abs(reg.half.x - reg.half.y) < EQUAL_SIDES * reg.half.x)) {
                continue;
            }
            const Real radius = reg.half.x;
            for (int f = 0; f < reg.face_count(); ++f) {
                const RegionFace rf = reg.face(f);
                const Frame fr = rf.frame();
                Real mean = 0.0, sq = 0.0;
                constexpr int LINES = 400000;
                for (long k = 0; k < LINES; ++k) {
                    const Vec3 p = rf.point({keyed_uniform(41, k, f, 1), keyed_uniform(41, k, f, 2)});
                    const Vec3 d = square_direction(fr, {keyed_uniform(41, k, f, 3), keyed_uniform(41, k, f, 4)});
                    // Backward: the sphere's first meeting of the line from p along -d.
                    const Vec3 o = p - reg.centre;
                    const Real b = dot(o, -1.0 * d), c = dot(o, o) - radius * radius;
                    const Real disc = b * b - c;
                    Real ratio = lambda;
                    if (disc > 0.0 && c > 0.0 && -b - std::sqrt(disc) > 0.0) {
                        const Real t = -b - std::sqrt(disc);
                        const Vec3 hit = o - t * d;
                        ratio = ratio_at(std::clamp<Real>(dot((1.0 / radius) * hit, d), 0.0, 1.0));
                    }
                    mean += ratio;
                    sq += ratio * ratio;
                }
                mean /= LINES;
                const Real se = std::sqrt(std::max<Real>(0.0, sq / LINES - mean * mean) / LINES);
                const auto it = at.find({static_cast<int>(r), f});
                if (it == at.end()) {
                    continue;
                }
                for (const Row& row : rows) {
                    if (row.face == it->second && !row.in) {
                        const Real tally = 1.0 + row.deviation;
                        const Real err = std::hypot(row.error / faces[row.face].measure, se);
                        std::printf("  coated ball's region, face %d out: flux / measure %.4f (error %.4f), "
                                    "the cell-free sphere's %.4f (error %.4f): %+.1f errors\n",
                                    f, tally, row.error / faces[row.face].measure, mean, se,
                                    (tally - mean) / err);
                    }
                }
            }
        }
    }
    std::printf("largest by z (cell, face, side: flux / measure - 1, error, z):\n");
    for (int k = 0; k < std::min<int>(top, static_cast<int>(rows.size())); ++k) {
        const Row& r = rows[static_cast<std::size_t>(k)];
        std::printf("  (%d, %d) %s: %+.4f, error %.4f, z %+.1f\n", faces[r.face].cell,
                    faces[r.face].face, r.in ? "in " : "out", r.deviation,
                    r.error / faces[r.face].measure, r.z);
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
