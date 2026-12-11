// The furnace identity of a scene of the triangle kind, by face, with no camera and no read:
// a closed room whose every surface emits 1 and reflects nothing holds radiance 1 in every
// direction everywhere, so the particles' flux across every face (in and out) is the face's
// measure, the sum over its entries of the area times pi / K^2 (flux = radiance x measure),
// to the tally's errors; a dielectric that loses nothing (base colour 1, no volume) keeps it.
// The faces held are those of the cells that hold a transmitting body, which lie wholly in the
// furnace's constant field. The program makes the scene's unified cells as render_scene does, assembles them, follows
// the light particles of its sources through the cells' ray forms alone (the whole of every
// event's lines: backend/lamp/particle_tally) and holds the flux of every face to its
// measure. A lossy surface (a frosted one: the law shadows part of the light; a body of base
// colour below 1) shows its loss, printed beside the face.
// Usage: furnace_faces [--numerics=FILE] SCENE [key=value ...]
// Keys: n, K (the cells' bins), hm, q, s (the assembly's lattices), batches, particles (the
// tally: batches and particles a batch), events, steps (the walks' cuts), clear (1: the
// transmitting materials are made lossless: base colour 1 less 1e-9, no volume), top (the
// faces listed).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int k = 1; k < argc; ++k) {
        if (std::strncmp(argv[k], "--", 2) == 0) {
            continue;
        }
        const char* eq = std::strchr(argv[k], '=');
        if (eq) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else {
            positional.push_back(argv[k]);
        }
    }
    if (positional.size() != 1) {
        std::fprintf(stderr, "usage: %s SCENE [key=value ...]\n", argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, int fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atoi(it->second.c_str());
    };
    const int n = key("n", 8), K = key("K", 4), hm = key("hm", 8), q = key("q", 4),
              s = key("s", 8), batches = key("batches", 16), particles = key("particles", 262144),
              events = key("events", 20000), steps = key("steps", 80000),
              clear = key("clear", 1), top = key("top", 8);

    Scene scene = scene_by_name(positional[0], 64, 36);
    if (clear) {
        for (Material& m : scene.materials) {
            if (m.transmission > 0.0) {
                m.rho = {1.0 - 1e-9, 1.0 - 1e-9, 1.0 - 1e-9};
                m.attenuation = {};
            }
        }
    }
    const auto shared = std::make_shared<const Scene>(scene);
    UnifiedScene u = unified_scene(shared, n, K);
    AssembledScene assembled = assemble(u.cells, hm, q, s);
    std::vector<const UnifiedCell*> pointers;
    for (const UnifiedCell& c : u.cells) {
        pointers.push_back(&c);
    }
    const Carrier carrier(pointers);
    std::printf("scene %s: %zu cells, %d entries; counts n %d K %d, tally %d batches x %d "
                "particles, cuts %d events %d steps, clear %d\n",
                scene.name.c_str(), u.cells.size(), assembled.numbering.entry_count, n, K,
                batches, particles, events, steps, clear);

    // The cells that hold a transmitting body (the scenes' closed mesh of a body is the region
    // of the same number): the faces held are theirs, which lie wholly inside the furnace.
    std::vector<char> holds_glass(u.cells.size(), 0);
    for (const Triangle& t : scene.triangles) {
        if (scene.materials[static_cast<std::size_t>(t.material)].transmission > 0.0 &&
            t.mesh >= 0 && static_cast<std::size_t>(t.mesh) < holds_glass.size()) {
            holds_glass[static_cast<std::size_t>(t.mesh)] = 1;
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
                "lost %.3g\n",
                std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count(),
                mean3(tally.ledger.emitted), mean3(tally.ledger.sink),
                mean3(tally.ledger.absorbed), mean3(tally.ledger.cut),
                mean3(tally.ledger.lost));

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
            const Real flux = mean3(tally.block_before.mean[b] + tally.block_after.mean[b]);
            const Real err = mean3(tally.block_before.error[b] + tally.block_after.error[b]);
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
    std::printf("largest by z (cell, face, side: flux / measure - 1, error, z):\n");
    for (int k = 0; k < std::min<int>(top, static_cast<int>(rows.size())); ++k) {
        const Row& r = rows[static_cast<std::size_t>(k)];
        std::printf("  (%d, %d) %s: %+.4f, error %.4f, z %+.1f\n", faces[r.face].cell,
                    faces[r.face].face, r.in ? "in " : "out", r.deviation,
                    r.error / faces[r.face].measure, r.z);
    }
    return 0;
}
