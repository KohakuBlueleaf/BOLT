// The loop of docs/implementation.md 6.3 on a hand-written arrangement (handmade/
// arrangements.hpp): refine the faces' grids by the light the cells send (the rule 6.3, the
// scatter of the lamp side's estimate taken out), then read the last round's field with the
// read (the calls of render_unified) and hold the picture against the rays-only truth by
// blocks; with `tally` the solved field against the particles' flux by piece and by tile.
// Usage: refine_unified [--numerics=FILE] ARRANGEMENT WIDTH HEIGHT e T ROUNDS [key=value ...]
// e: the boundary between field and rays (the read's and the rule's); T: the zone a piece may
// keep, in its own widths (the rule's one knob); ROUNDS: the most rounds that split (0: the
// uniform grid of n, solved and read). Keys (every count is an argument; the value printed in
// the first line of the output where not given): n, K (the cells' bins), hm, q, s (the
// assembly's lattices), lines, d (the lamp side's lines, in all, and its direction side),
// lp, ld, pe (the framework's builder: positions, directions, events), events, steps (the
// walks' cuts), g, gd (the read's lattices), samples, truth (samples of the rays-only
// truth), tally (particles a batch; 0: no tally), batches, tiles (tiles a face's side for
// the tally's blocks), read (0: no picture). Writes out/NAME_refine_<tag>.{npy,ppm,numerics}
// and ..._error.npy; the truth is kept in out/NAME_refine_truth_<truth>_<WxH>.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/refine/loop.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/io/npy.hpp"

using namespace bolt;

namespace {

    Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    }

    std::string number(Real x) {
        char buffer[32];
        std::snprintf(buffer, sizeof buffer, "%g", x);
        return buffer;
    }

    Real mean3(const Colour& c) { return (c.x + c.y + c.z) / 3.0; }

    Real centile(std::vector<Real> v, Real f) {
        if (v.empty()) {
            return 0.0;
        }
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, static_cast<std::size_t>(f * static_cast<Real>(v.size())))];
    }

    // By cell (the order given), the medians and 90th centiles over its lit pieces of what
    // the rule reads and of the direction term: r with and without the scatter taken out,
    // the scatter's share of D_pos, D_dir of the out-entries and of the in-entries, each
    // over the light the piece sends or receives (the three channels summed).
    void print_light(const Refinement& ref) {
        const Interface& itf = ref.scene.faces;
        const FieldSolution& s = ref.solution;
        struct Per {
            std::vector<Real> r, raw, share, dir_out, dir_in, pos_in;
        };
        std::vector<Per> per(ref.scene.cell_of_face_cell.size());
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            if (ref.r[p] < 0.0) {
                continue;
            }
            const int pi = static_cast<int>(p);
            Real lo = 0.0, li = 0.0, dd_out = 0.0, dd_in = 0.0, dp = 0.0, ds = 0.0, dp_in = 0.0;
            for (int k = 0; k < itf.squares_of(itf.pieces[p].cell); ++k) {
                const int eo = itf.entry(pi, SIDE_OUT, k), ei = itf.entry(pi, SIDE_IN, k);
                const std::size_t o = static_cast<std::size_t>(eo), i = static_cast<std::size_t>(ei);
                lo += 3.0 * mean3(s.u[o]) / itf.measure(eo);
                li += 3.0 * mean3(s.xu[i]) / itf.measure(ei);
                dd_out += 3.0 * mean3(s.d_dir[o]);
                dd_in += 3.0 * mean3(s.d_dir[i]);
                dp += 3.0 * mean3(s.d_pos[o]);
                dp_in += 3.0 * mean3(s.d_pos[i]);
                ds += 3.0 * mean3(ref.scatter.d_pos[o]);
            }
            Per& q = per[static_cast<std::size_t>(itf.pieces[p].cell)];
            q.r.push_back(ref.r[p]);
            q.raw.push_back(ref.r_raw[p]);
            q.share.push_back(dp > 0.0 ? std::min(ds / dp, Real(9.99)) : 0.0);
            q.dir_out.push_back(lo > 0.0 ? dd_out / lo : 0.0);
            q.dir_in.push_back(li > 0.0 ? dd_in / li : 0.0);
            q.pos_in.push_back(li > 0.0 ? dp_in / li : 0.0);
        }
        std::printf("  the light by cell (lit pieces; median / 90th): r net, r raw, "
                    "D_scatter / D_pos (out), D_dir / L (out), D_dir / L (in), D_pos / L (in)\n");
        for (std::size_t c = 0; c < per.size(); ++c) {
            const Per& q = per[c];
            if (q.r.empty()) {
                continue;
            }
            std::printf("    cell %2d %5zu pieces: r %.3f / %.3f, raw %.3f / %.3f, scatter "
                        "share %.2f / %.2f, D_dir out %.3f / %.3f, D_dir in %.3f / %.3f, "
                        "D_pos in %.3f / %.3f\n",
                        ref.scene.cell_of_face_cell[c], q.r.size(), centile(q.r, 0.5),
                        centile(q.r, 0.9), centile(q.raw, 0.5), centile(q.raw, 0.9),
                        centile(q.share, 0.5), centile(q.share, 0.9), centile(q.dir_out, 0.5),
                        centile(q.dir_out, 0.9), centile(q.dir_in, 0.5), centile(q.dir_in, 0.9),
                        centile(q.pos_in, 0.5), centile(q.pos_in, 0.9));
        }
    }

    // The levels of the final leaves: how many pieces lie in leaves of each level.
    void print_levels(const Interface& itf) {
        std::map<int, int> leaves_at;
        for (const PositionPiece& p : itf.pieces) {
            leaves_at[p.leaf.level] += 1;
        }
        std::printf("  pieces by leaf level:");
        for (const auto& [level, count] : leaves_at) {
            std::printf(" %d:%d", level, count);
        }
        std::printf("\n");
    }

    // The solved field against the particles' flux after the first meeting of a surface,
    // by the blocks given; a block is compared where the tally holds at least 5 of its
    // standard errors, the error being the tally's and the lamp side's own scatter (du
    // summed over the block: one draw of it).
    struct Dev {
        int compared = 0, sparse = 0, beyond3 = 0;
        Real worst = 0.0, sum_f = 0.0, sum_t = 0.0, rel = 0.0, z_sq = 0.0, z_sum = 0.0;
        void add(Real f, Real t, Real err, Real scatter) {
            const Real e = std::sqrt(err * err + scatter * scatter);
            if (!(e > 0.0 && t >= 5.0 * err)) {
                sparse += 1;
                return;
            }
            const Real z = (f - t) / e;
            compared += 1;
            beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
            worst = std::max(worst, std::fabs(z));
            sum_f += f;
            sum_t += t;
            rel += std::fabs(f - t) / t;
            z_sq += z * z;
            z_sum += z;
        }
        void print(const char* name) const {
            const Real n = std::max(1, compared);
            std::printf("    %-24s compared %5d (sparse %4d) beyond 3: %4d worst %6.2f mean z "
                        "%+.2f rms z %5.2f | mean |field - tally| / tally %.4f, sum field / "
                        "sum tally %.4f\n",
                        name, compared, sparse, beyond3, worst, z_sum / n, std::sqrt(z_sq / n),
                        rel / n, sum_t > 0.0 ? sum_f / sum_t : 0.0);
        }
    };

    void against_tally(const Refinement& ref, const Carrier& carrier, long particles,
                       int batches, int tiles, int max_events, int max_steps) {
        const Interface& itf = ref.scene.faces;
        // Blocks: a piece's out-entries, a piece's in-entries, and a face's tile (tiles x
        // tiles over the face, by the piece's centroid) out-entries and in-entries.
        std::vector<std::vector<int>> blocks;
        std::vector<int> kind;  // 0 piece out, 1 piece in, 2 tile out, 3 tile in
        std::map<std::array<int, 4>, std::pair<std::vector<int>, std::vector<int>>> tile_of;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const PositionPiece& pc = itf.pieces[p];
            std::vector<int> out, in;
            for (int k = 0; k < itf.squares_of(pc.cell); ++k) {
                out.push_back(itf.entry(static_cast<int>(p), SIDE_OUT, k));
                in.push_back(itf.entry(static_cast<int>(p), SIDE_IN, k));
            }
            Vec2 c{0.0, 0.0};
            Real a = 0.0;
            for (const Polygon& poly : pc.polygons) {
                const Real pa = area(poly);
                Vec2 m{0.0, 0.0};
                for (const Vec2& v : poly) {
                    m = m + (1.0 / static_cast<Real>(poly.size())) * v;
                }
                c = c + pa * m;
                a += pa;
            }
            c = (1.0 / a) * c;
            const int tu = std::clamp(static_cast<int>(c.x * tiles), 0, tiles - 1);
            const int tv = std::clamp(static_cast<int>(c.y * tiles), 0, tiles - 1);
            auto& t = tile_of[{pc.cell, pc.face, tu, tv}];
            t.first.insert(t.first.end(), out.begin(), out.end());
            t.second.insert(t.second.end(), in.begin(), in.end());
            blocks.push_back(std::move(out));
            kind.push_back(0);
            blocks.push_back(std::move(in));
            kind.push_back(1);
        }
        for (const auto& [key, t] : tile_of) {
            blocks.push_back(t.first);
            kind.push_back(2);
            blocks.push_back(t.second);
            kind.push_back(3);
        }
        TallyCounts tc;
        tc.batches = batches;
        tc.particles = particles;
        tc.max_events = max_events;
        tc.max_steps = max_steps;
        tc.stream = 21;
        const auto t0 = std::chrono::steady_clock::now();
        const ParticleTally t = particle_tally(carrier, ref.scene, tc, blocks);
        std::printf("  the solved field against the particles (%d batches of %ld, %.1f s), "
                    "%zu blocks\n", batches, particles, seconds_since(t0), blocks.size());
        Dev dev[4];
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            const std::vector<Colour>& field = kind[b] % 2 == 0 ? ref.solution.u : ref.solution.xu;
            const std::vector<Colour>& noise = kind[b] % 2 == 0 ? ref.scatter.u : ref.scatter.xu;
            Colour f{}, d{};
            for (const int e : blocks[b]) {
                f = f + field[static_cast<std::size_t>(e)];
                d = d + noise[static_cast<std::size_t>(e)];
            }
            dev[kind[b]].add(mean3(f), mean3(t.block_after.mean[b]),
                             mean3(t.block_after.error[b]), mean3(d));
        }
        dev[0].print("pieces, u at out-entries");
        dev[1].print("pieces, xu at in-entries");
        dev[2].print("tiles, u at out-entries");
        dev[3].print("tiles, xu at in-entries");
    }

    std::vector<Real> read_or_make_truth(const std::string& base, const Carrier& carrier,
                                         const CarryCamera& camera, int samples,
                                         const WalkOptions& walk, std::vector<Real>& error) {
        const std::string npy = base + ".npy", err = base + "_error.npy";
        if (std::filesystem::exists(npy) && std::filesystem::exists(err)) {
            error = read_npy_f8(err);
            return read_npy_f8(npy);
        }
        const CarryPicture truth = carry_render(carrier, camera, samples, walk);
        const std::vector<std::size_t> shape{static_cast<std::size_t>(camera.height),
                                             static_cast<std::size_t>(camera.width), 3};
        write_picture(base, camera.width, camera.height, truth.mean);
        write_npy(err, truth.error, shape);
        error = truth.error;
        return truth.mean;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int k = 1; k < argc; ++k) {
        const char* eq = std::strchr(argv[k], '=');
        if (eq) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else {
            positional.push_back(argv[k]);
        }
    }
    if (positional.size() != 6) {
        std::fprintf(stderr,
                     "usage: %s ARRANGEMENT WIDTH HEIGHT e T ROUNDS [key=value ...]\n", argv[0]);
        return 2;
    }
    const std::string name = positional[0];
    const int width = std::atoi(positional[1].c_str());
    const int height = std::atoi(positional[2].c_str());
    const Real e = static_cast<Real>(std::atof(positional[3].c_str()));
    const Real T = static_cast<Real>(std::atof(positional[4].c_str()));
    const int rounds = std::atoi(positional[5].c_str());
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const int g = static_cast<int>(key("g", 4)), gd = static_cast<int>(key("gd", g));
    const int samples = static_cast<int>(key("samples", 16));
    const int truth_samples = static_cast<int>(key("truth", 4 * samples));
    const int events = static_cast<int>(key("events", 128)), steps = static_cast<int>(key("steps", 512));
    const long tally = key("tally", 0);
    const int batches = static_cast<int>(key("batches", 32)), tiles = static_cast<int>(key("tiles", 4));
    ArrangementCounts counts;
    counts.n = static_cast<int>(key("n", 6));
    counts.K = static_cast<int>(key("K", 4));
    counts.passage = {static_cast<int>(key("lp", 2)), static_cast<int>(key("ld", 2)),
                      static_cast<int>(key("pe", 4)), 1};
    RefineCounts rc;
    rc.handover_m = static_cast<int>(key("hm", 8));
    rc.table_q = static_cast<int>(key("q", 4));
    rc.table_s = static_cast<int>(key("s", 8));
    rc.passage = counts.passage;
    rc.lamp.lines = key("lines", 1L << 20);
    rc.lamp.direction_side = static_cast<int>(key("d", 16));
    rc.lamp.max_events = events;
    rc.lamp.max_steps = steps;
    rc.lamp.stream = 7;
    rc.solve.max_rounds = 2000;
    rc.e = e;
    rc.T = T;
    rc.rounds = rounds;
    std::printf("counts: e %s, T %s, rounds %d, n %d, K %d, assembly m %d q %d s %d, lamp lines "
                "%ld d %d, builder lp %d ld %d pe %d, cuts %d events %d steps, read g %d gd %d "
                "samples %d, truth samples %d\n",
                number(e).c_str(), number(T).c_str(), rounds, counts.n, counts.K, rc.handover_m,
                rc.table_q, rc.table_s, rc.lamp.lines, rc.lamp.direction_side,
                counts.passage.l_p, counts.passage.l_d, counts.passage.max_events, events,
                steps, g, gd, samples, truth_samples);

    Arrangement arrangement = make_arrangement(name, width, height, counts);
    std::vector<UnifiedCell> cells;
    for (HandmadeCell& h : arrangement.cells) {
        cells.push_back(std::move(h.cell));
    }
    const auto t0 = std::chrono::steady_clock::now();
    const Refinement ref = refine(cells, rc, [](const RefineRound& r) {
        std::printf("  round %d: %zu pieces, %d entries; split %d leaves (%d at an edge), found "
                    "at an edge %d, held %d, waiting %d; leaves settled %d, above tau %d, pieces held by direction %d | "
                    "cells changed %d / unchanged %d; builder: %ld built, %ld cached, %ld "
                    "expressed, %ld lines (%d of its cells unchanged); lamp %ld lines, %ld "
                    "answers; solve u %d rounds (%ld T, %ld corrections), du %d rounds (%ld T, "
                    "%ld corrections), T touches %.3g values, coarse set-up %.3g, a correction "
                    "%.3g; s: assemble %.1f, operators %.1f, lamp %.1f, solves %.1f, "
                    "differences %.1f, rule %.2f\n",
                    r.round, r.pieces, r.entries, r.split, r.edge_split, r.edges_found,
                    r.edge_held, r.edge_waiting, r.leaves_settled, r.leaves_above,
                    r.pieces_held_by_direction,
                    r.cells_changed, r.cells_unchanged, r.builds, r.cache_hits, r.expressed,
                    r.builder_lines, r.builder_cells_unchanged, r.lamp_lines, r.lamp_steps,
                    r.rounds_u, r.applications_u, r.corrections_u, r.rounds_du,
                    r.applications_du, r.corrections_du, r.t_count, r.coarse_build,
                    r.coarse_correction, r.s_assemble, r.s_operators, r.s_lamp, r.s_solve,
                    r.s_differences, r.s_rule);
        std::fflush(stdout);
    });
    std::printf("the loop: %zu rounds, %zu leaves split (%zu found at an edge), %s; %.1f s; "
                "last: %zu pieces, %d entries\n",
                ref.rounds.size(), ref.splits.size(), ref.edges.size(),
                ref.ended ? "ended by itself" : "cut by its rounds", seconds_since(t0),
                ref.scene.faces.pieces.size(), ref.scene.faces.entry_count());
    print_levels(ref.scene.faces);
    print_light(ref);

    std::vector<const UnifiedCell*> pointers;
    for (const UnifiedCell& c : cells) {
        pointers.push_back(&c);
    }
    const Carrier carrier(pointers);
    if (tally > 0) {
        against_tally(ref, carrier, tally, batches, tiles, events, steps);
    }
    if (key("read", 1) == 0) {
        return 0;
    }

    ReadInputs inputs;
    inputs.scene = &ref.scene;
    inputs.solution = &ref.solution;
    ReadOptions options;
    options.e = e;
    options.g = g;
    options.g_direct = gd;
    options.max_events = events;
    options.max_steps = steps;
    options.stream = 11;
    const auto t1 = std::chrono::steady_clock::now();
    const Reader reader(carrier, inputs, options);
    const ReadPicture picture = read_render(reader, arrangement.camera, samples);
    std::printf("read %s %dx%d, %d spp: %.1f s; camera events %ld, lines %ld, line events %ld, "
                "reads %ld (refused %ld), connections %ld (blocked %ld)\n",
                name.c_str(), width, height, samples, seconds_since(t1),
                picture.stats.camera_events, picture.stats.lattice_lines,
                picture.stats.reader_events, picture.stats.reads, picture.stats.refused,
                picture.stats.connections, picture.stats.blocked);

    WalkOptions walk;
    walk.max_events = events;
    walk.max_steps = steps;
    walk.stream = 7;
    const std::string truth_base = std::string(BOLT_OUT_DIR) + "/" + name + "_refine_truth_" +
                                   std::to_string(truth_samples) + "_" + std::to_string(width) +
                                   "x" + std::to_string(height);
    std::vector<Real> truth_error;
    const std::vector<Real> truth_mean = read_or_make_truth(
        truth_base, carrier, arrangement.camera, truth_samples, walk, truth_error);
    const std::string tag = "n" + std::to_string(counts.n) + "_e" + number(e) + "_T" +
                            number(T) + "_r" + std::to_string(rounds) + "_g" +
                            std::to_string(g) + "_" + std::to_string(samples);
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + name + "_refine_" + tag;
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height),
                                         static_cast<std::size_t>(width), 3};
    write_picture(base, width, height, picture.mean);
    write_npy(base + "_error.npy", picture.error, shape);
    const PictureComparison c = compare_pictures({width, height, picture.mean, picture.error},
                                                 {width, height, truth_mean, truth_error}, 8);
    std::printf("against the truth: mean deviation %+.3e (%+.2f standard errors, %+.3f %% of "
                "the mean %.5f); blocks of 8 x 8 beyond 3 standard errors: %d of %d (%.2f %%; "
                "noise gives 0.27 %%), worst %.2f; answers a pixel sample %.1f -> %s\n",
                c.deviation, c.z, 100.0 * c.relative, c.truth_mean, c.beyond3, c.blocks,
                100.0 * c.beyond3 / c.blocks, c.worst,
                static_cast<Real>(picture.stats.steps) /
                    (static_cast<Real>(width) * height * samples),
                base.c_str());
    return 0;
}
