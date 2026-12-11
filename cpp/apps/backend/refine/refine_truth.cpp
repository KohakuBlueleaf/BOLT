// The refinement loop against the particles, on the faces, with no read-out and no picture
// (docs/implementation.md 6.3, 8, 9): the loop of backend/refine on a scene (the frame, the
// scatter of the lamp end's estimate, the rule, the splits) and then the solved field of the
// last round held against the lamp particles on THAT refined assembly, by face and by piece:
// u at the out-entries and xu at the in-entries against the tally's mixed flux. Printed: each
// round (what the rule saw and split, the frame's cost), where the loop cut (by face), the
// table of the faces beyond 3 errors, the flux-weighted systematic deviation w by face and by
// piece, and the cost table of the last round's frame.
// Usage: refine_truth [--numerics=FILE] SCENE e T ROUNDS [key=value ...]
//   SCENE: a name of scene/scenes.hpp or of the kit (the triangle kind), or with
//   arrangement=1 a hand-written arrangement. ROUNDS 0: the uniform grid of n, solved and held.
// Keys (every count is an argument; the first line prints them): n, K (the cells' bins), hm,
// q, s (the assembly's lattices), lp, ld (the builder's), events, steps (the walks' cuts; 0 the
// scene's), lamp, lampd (the lamp end's lines and direction side), batches, particles (the
// tally), solve (the solve's most rounds), stream, minhits, top (faces listed), faces=1 (every
// face's row).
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

#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/refine/loop.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    Real seconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real>(Clock::now() - t0).count();
    }

    Real mean3(Colour c) { return (c.x + c.y + c.z) / 3.0; }

    bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    Scene load_scene(const std::string& name) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, 16, 16) : scene_by_name(name, 16, 16);
    }

    // The statistics of one level of one comparison: items the tally holds, the flux-weighted
    // systematic deviation w (the relative deviation of the model from the tally less the
    // tally's own error, in rms, weighted by the tally's flux), the mean error, the rms of z.
    struct Stat {
        int n = 0, sparse = 0, beyond3 = 0;
        Real wsq = 0.0, werrsq = 0.0, flux = 0.0, zsq = 0.0, err = 0.0, model = 0.0;
        void add(Real m, Real t, Real e) {
            if (!(e > 0.0 && t > 0.0)) {
                sparse += 1;
                return;
            }
            const Real d = (m - t) / t, r = e / t, z = (m - t) / e;
            n += 1;
            wsq += t * d * d;
            werrsq += t * r * r;
            flux += t;
            zsq += z * z;
            beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
            err += r;
            model += m;
        }
        Real w() const {
            return flux > 0.0 ? std::sqrt(std::max<Real>(0.0, (wsq - werrsq) / flux)) : 0.0;
        }
        Real mean_err() const { return n ? err / n : 0.0; }
        Real rms_z() const { return n ? std::sqrt(zsq / n) : 0.0; }
        Real ratio() const { return flux > 0.0 ? model / flux : 0.0; }
    };

    struct FaceItem {
        Real t = 0.0, m = 0.0, e = 0.0, scatter = 0.0;
    };

    // A piece held, with where it is: its cell, face, leaf level, the centroid of its polygons
    // in the face's (s, t), and the model, the tally and the tally's error.
    struct PieceItem {
        int cell = 0, face = 0, level = 0, piece = 0;
        Real s = 0.0, t = 0.0, area = 0.0, m = 0.0, tally = 0.0, e = 0.0;
    };

    // One side of the comparison: out (u against the tally's out-flux) or in (xu against
    // the in-flux), faces and pieces.
    struct Side {
        Stat pieces, faces;
        std::map<std::pair<int, int>, FaceItem> face;
        // By face: the share of the pieces' squared systematic deviation, weighted by flux.
        std::map<std::pair<int, int>, Real> wd2;
        std::map<std::pair<int, int>, int> held;
        std::vector<PieceItem> items;
    };

    void print_side(const char* name, const Side& s, int top, bool all_faces) {
        std::printf("  %-26s faces %3d: w %.4f err %.4f z %5.2f >3 %3d ratio %.4f | pieces %6d "
                    "(sparse %6d): w %.4f err %.4f z %5.2f >3 %5d ratio %.4f\n",
                    name, s.faces.n, s.faces.w(), s.faces.mean_err(), s.faces.rms_z(),
                    s.faces.beyond3, s.faces.ratio(), s.pieces.n, s.pieces.sparse, s.pieces.w(),
                    s.pieces.mean_err(), s.pieces.rms_z(), s.pieces.beyond3, s.pieces.ratio());
        std::vector<std::pair<Real, std::pair<int, int>>> by_z;
        Real all_flux = 0.0;
        for (const auto& kv : s.face) {
            by_z.push_back({std::fabs(kv.second.m - kv.second.t) / kv.second.e, kv.first});
            all_flux += kv.second.t;
        }
        std::sort(by_z.rbegin(), by_z.rend());
        std::printf("    faces by deviation in errors (cell, face: relative deviation, in the tally's "
                    "errors, the lamp end's own scatter relative to the tally, share of the "
                    "flux):");
        for (std::size_t i = 0; i < by_z.size() &&
                                (all_faces || (static_cast<int>(i) < top + 4 && by_z[i].first > 3.0));
             ++i) {
            const FaceItem& f = s.face.at(by_z[i].second);
            std::printf(" (%d,%d: %+.4f, %+.1f, lamp scatter %.4f, %.3f)", by_z[i].second.first,
                        by_z[i].second.second, (f.m - f.t) / f.t, (f.m - f.t) / f.e,
                        f.scatter / f.t, f.t / all_flux);
        }
        std::printf("\n");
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
    if (positional.size() != 4) {
        std::fprintf(stderr, "usage: %s SCENE e T ROUNDS [key=value ...]\n", argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const std::string name = positional[0];
    const Real e = static_cast<Real>(std::atof(positional[1].c_str()));
    const Real T = static_cast<Real>(std::atof(positional[2].c_str()));
    const int rounds = std::atoi(positional[3].c_str());
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)), q = static_cast<int>(key("q", 4)),
              s = static_cast<int>(key("s", 8));
    const int lp = static_cast<int>(key("lp", 3)), ld = static_cast<int>(key("ld", 6));
    const long lamp_lines = key("lamp", 1 << 22);
    const int lamp_d = static_cast<int>(key("lampd", 16));
    const int batches = static_cast<int>(key("batches", 32));
    const long particles = key("particles", 1 << 18);
    const std::uint64_t stream = static_cast<std::uint64_t>(key("stream", 11));
    const Real min_hits = static_cast<Real>(key("minhits", 30));
    const int top = static_cast<int>(key("top", 4));
    int events = static_cast<int>(key("events", 0)), steps = static_cast<int>(key("steps", 0));

    std::vector<UnifiedCell> cells;
    if (key("arrangement", 0) != 0) {
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {lp, ld, 4, stream};
        counts.handover_m = hm;
        counts.table_q = q;
        counts.table_s = s;
        Arrangement a = make_arrangement(name, 8, 8, counts);
        for (HandmadeCell& h : a.cells) {
            cells.push_back(std::move(h.cell));
        }
        events = events > 0 ? events : 64;
    } else {
        const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(load_scene(name));
        events = events > 0 ? events : walk_cut(largest_albedo(*scene));
        UnifiedScene unified = unified_scene(scene, n, K);
        cells = std::move(unified.cells);
    }
    steps = steps > 0 ? steps : 4 * events;
    std::printf("refine_truth %s: e %.3g, T %.3g, rounds %d; n %d, K %d, assembly m %d q %d s %d, "
                "builder lp %d ld %d, cuts %d events %d steps, lamp %ld lines d %d, tally %d "
                "batches x %ld particles, stream %llu, minhits %.0f; %zu cells\n",
                name.c_str(), e, T, rounds, n, K, hm, q, s, lp, ld, events, steps, lamp_lines,
                lamp_d, batches, particles, static_cast<unsigned long long>(stream), min_hits,
                cells.size());

    RefineCounts rc;
    rc.frame.handover_m = hm;
    rc.frame.table_q = q;
    rc.frame.table_s = s;
    rc.frame.builder.l_p = lp;
    rc.frame.builder.l_d = ld;
    rc.frame.builder.max_events = events;
    rc.frame.builder.stream = stream;
    rc.frame.solve.max_rounds = static_cast<int>(key("solve", 2000));
    rc.lamp.lines = lamp_lines;
    rc.lamp.direction_side = lamp_d;
    rc.lamp.max_events = events;
    rc.lamp.max_steps = steps;
    rc.lamp.channel_length = 4;
    rc.lamp.stream = stream;
    rc.e = e;
    rc.T = T;
    rc.rounds = rounds;

    const auto t0 = Clock::now();
    Real total_lines = 0.0, total_segments = 0.0, total_madds = 0.0, total_builder_lines = 0.0,
         total_assembly = 0.0;
    const Refinement ref = refine(cells, rc, [&](const RefineRound& r) {
        Real lines = 0.0, segments = 0.0, madds = 0.0, blines = 0.0, assembly = 0.0;
        for (const StageCost& c : r.costs) {
            if (c.name == "assembly") {
                assembly += c.seconds;
            }
            if (c.name == "builder") {
                blines += static_cast<Real>(c.lines);
            }
            lines += static_cast<Real>(c.lines);
            segments += static_cast<Real>(c.segments);
            madds += c.multiply_adds;
        }
        total_lines += lines;
        total_segments += segments;
        total_madds += madds;
        total_builder_lines += blines;
        total_assembly += assembly;
        std::printf("  round %d: %zu pieces, %d entries; split %d leaves (%d at an edge), found at "
                    "an edge %d, held %d, waiting %d; leaves settled %d, above tau %d, pieces held "
                    "by direction %d | lines %.3g (builder %.3g), segments %.3g, multiply-adds "
                    "%.3g; %.1f s (assembly %.1f)\n",
                    r.round, r.pieces, r.entries, r.split, r.edge_split, r.edges_found,
                    r.edge_held, r.edge_waiting, r.leaves_settled, r.leaves_above,
                    r.pieces_held_by_direction, lines, blines, segments, madds, r.seconds,
                    assembly);
        std::fflush(stdout);
    });
    std::printf("the loop: %zu rounds, %zu leaves split (%zu found at an edge), %s; %.1f s; last: "
                "%zu pieces, %d entries; over all rounds: lines %.4g (builder %.4g), segments %.4g, "
                "multiply-adds %.4g\n",
                ref.rounds.size(), ref.splits.size(), ref.edges.size(),
                ref.ended ? "ended by itself" : "cut by its rounds", seconds_since(t0),
                ref.frame.scene().faces.pieces.size(), ref.frame.scene().faces.entry_count(),
                total_lines, total_builder_lines, total_segments, total_madds);

    const AssembledScene& scene = ref.frame.scene();
    const Interface& itf = scene.faces;

    // WHERE the loop cut: by face, the rounds' views and the final pieces by level.
    {
        std::map<std::pair<int, int>, std::map<int, int>> levels;
        for (const PositionPiece& p : itf.pieces) {
            levels[{scene.cell_of_face_cell[static_cast<std::size_t>(p.cell)], p.face}]
                  [p.leaf.level] += 1;
        }
        std::map<std::pair<int, int>, int> split_total;
        std::map<std::pair<int, int>, std::vector<int>> squares;
        for (const RefineRound& r : ref.rounds) {
            for (const FaceRound& f : r.faces) {
                split_total[{f.cell, f.face}] += f.split;
                std::vector<int>& sq = squares[{f.cell, f.face}];
                sq.resize(f.squares_above.size(), 0);
                for (std::size_t k = 0; k < f.squares_above.size(); ++k) {
                    sq[k] += f.squares_above[k];
                }
            }
        }
        std::printf("WHERE THE LOOP CUT (cell, face: leaves split over the rounds; round 0: pieces, "
                    "lit, above tau, held by direction, median r, largest r, median d; final pieces "
                    "by leaf level; the direction squares that held the largest D_pos of the pieces "
                    "above tau, summed over the rounds, k = column + K row)\n");
        for (const FaceRound& f : ref.rounds.front().faces) {
            const std::pair<int, int> id{f.cell, f.face};
            if (key("faces", 0) == 0 && split_total[id] == 0 && f.above == 0 && f.held == 0) {
                continue;
            }
            std::printf("  (%d,%d): split %d; round 0: %d pieces, %d lit, %d above, %d held, r %.3f / "
                        "%.3f, d %.3f; levels:", f.cell, f.face, split_total[id], f.pieces, f.lit,
                        f.above, f.held, f.r_median, f.r_max, f.d_median);
            for (const auto& [level, count] : levels[id]) {
                std::printf(" %d:%d", level, count);
            }
            std::printf("; squares:");
            for (std::size_t k = 0; k < squares[id].size(); ++k) {
                if (squares[id][k] > 0) {
                    std::printf(" %zu:%d", k, squares[id][k]);
                }
            }
            std::printf("\n");
        }
    }

    // The tally on the refined assembly, by face and by piece.
    struct Block {
        bool out;
        bool piece;
        int cell, face;
        std::vector<int> entries;
        // The direction square of a block of one square of a face (-1: not such a block).
        int square = -1;
    };
    std::vector<Block> blocks;
    std::vector<std::size_t> piece_of_block;
    std::map<std::pair<int, int>, std::pair<std::vector<int>, std::vector<int>>> face_entries;
    for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
        const PositionPiece& pc = itf.pieces[p];
        const int cell = scene.cell_of_face_cell[static_cast<std::size_t>(pc.cell)];
        Block po{true, true, cell, pc.face, {}}, pi{false, true, cell, pc.face, {}};
        for (int k = 0; k < itf.squares_of(pc.cell); ++k) {
            po.entries.push_back(itf.entry(static_cast<int>(p), SIDE_OUT, k));
            pi.entries.push_back(itf.entry(static_cast<int>(p), SIDE_IN, k));
        }
        auto& f = face_entries[{cell, pc.face}];
        f.first.insert(f.first.end(), po.entries.begin(), po.entries.end());
        f.second.insert(f.second.end(), pi.entries.begin(), pi.entries.end());
        blocks.push_back(std::move(po));
        piece_of_block.push_back(p);
        blocks.push_back(std::move(pi));
        piece_of_block.push_back(p);
    }
    for (auto& [id, f] : face_entries) {
        blocks.push_back({true, false, id.first, id.second, std::move(f.first)});
        piece_of_block.push_back(0);
        blocks.push_back({false, false, id.first, id.second, std::move(f.second)});
        piece_of_block.push_back(0);
    }
    // squares=CELL:FACE: the blocks of each direction square of that face, in and out.
    int sq_cell = -1, sq_face = -1;
    if (keys.count("squares")) {
        std::sscanf(keys.at("squares").c_str(), "%d:%d", &sq_cell, &sq_face);
        const auto fe = face_entries.find({sq_cell, sq_face});
        (void)fe;
    }
    if (sq_cell >= 0) {
        for (const bool is_out : {true, false}) {
            std::map<int, std::vector<int>> by_square;
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                const PositionPiece& pc = itf.pieces[p];
                if (scene.cell_of_face_cell[static_cast<std::size_t>(pc.cell)] != sq_cell ||
                    pc.face != sq_face) {
                    continue;
                }
                for (int k = 0; k < itf.squares_of(pc.cell); ++k) {
                    by_square[k].push_back(
                        itf.entry(static_cast<int>(p), is_out ? SIDE_OUT : SIDE_IN, k));
                }
            }
            for (auto& [k, entries] : by_square) {
                Block b{is_out, false, sq_cell, sq_face, std::move(entries), k};
                blocks.push_back(std::move(b));
                piece_of_block.push_back(0);
            }
        }
    }
    std::vector<std::vector<int>> lists;
    for (const Block& b : blocks) {
        lists.push_back(b.entries);
    }
    TallyCounts tc;
    tc.batches = batches;
    tc.particles = particles;
    tc.max_events = events;
    tc.max_steps = steps;
    tc.stream = stream + 1000;
    const auto t1 = Clock::now();
    const ParticleTally tally = particle_tally(ref.frame.carrier(), scene, tc, lists);
    std::printf("tally: %d batches x %ld particles, %.1f s\n", batches, particles,
                seconds_since(t1));
    const LampLedger& lamp_ledger = ref.frame.products.get<LampLedger>(product::LAMP_LEDGER);
    const Real hit_scale = static_cast<Real>(batches) * static_cast<Real>(particles) /
                           std::max<Real>(1e-300, mean3(lamp_ledger.emitted));
    const FieldSolution& sol = ref.frame.solution();
    Side out, in;
    struct SquareRow {
        bool out;
        int square;
        Real m, t, e;
    };
    std::vector<SquareRow> square_rows;
    for (std::size_t j = 0; j < blocks.size(); ++j) {
        const Block& b = blocks[j];
        Real model = 0.0;
        for (const int en : b.entries) {
            model += mean3(b.out ? sol.u[static_cast<std::size_t>(en)]
                                 : sol.xu[static_cast<std::size_t>(en)]);
        }
        // Held where the model reaches enough particles (the choice carries none of the
        // tally's noise).
        if (!(model * hit_scale >= min_hits)) {
            continue;
        }
        const Real t = mean3(tally.block_after.mean[j]), err = mean3(tally.block_after.error[j]);
        Side& side = b.out ? out : in;
        if (b.square >= 0) {
            square_rows.push_back({b.out, b.square, model, t, err});
            continue;
        }
        if (b.piece) {
            side.pieces.add(model, t, err);
            if (err > 0.0 && t > 0.0) {
                const PositionPiece& pc = itf.pieces[piece_of_block[j]];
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
                c = (1.0 / std::max<Real>(a, 1e-300)) * c;
                side.items.push_back({b.cell, b.face, pc.leaf.level,
                                      static_cast<int>(piece_of_block[j]), c.x, c.y, pc.area,
                                      model, t, err});
            }
        } else {
            side.faces.add(model, t, err);
            if (err > 0.0 && t > 0.0) {
                // The lamp end's own scatter on the block: du summed over it (one draw).
                Real noise = 0.0;
                for (const int en : b.entries) {
                    noise += mean3((b.out ? ref.scatter().u : ref.scatter().xu)
                                       [static_cast<std::size_t>(en)]);
                }
                side.face[{b.cell, b.face}] = {t, model, err, noise};
            }
        }
    }
    std::printf("\nTHE SOLVED FIELD AGAINST THE TALLY ON THE REFINED ASSEMBLY (w: flux-weighted "
                "systematic deviation, the tally's error taken off; err: the tally's mean error; "
                "ratio: model total over tally total; items held: the model reaches at least "
                "%.0f particles)\n", min_hits);
    print_side("u, out-flux", out, top, key("faces", 0) != 0);
    print_side("xu, in-flux", in, top, key("faces", 0) != 0);
    if (sq_cell >= 0) {
        std::printf("  the direction squares of face (%d,%d), K = %d (k = column + K row; the "
                    "squares are the face's own, in the concentric map: the rim of the disc is "
                    "the grazing directions): model, tally, relative deviation, in errors, share "
                    "of the face's flux\n", sq_cell, sq_face, K);
        for (const bool is_out : {true, false}) {
            Real flux = 0.0;
            for (const SquareRow& r : square_rows) {
                flux += r.out == is_out ? r.t : 0.0;
            }
            std::printf("   %s:", is_out ? "u (out)" : "xu (in)");
            for (const SquareRow& r : square_rows) {
                if (r.out == is_out) {
                    std::printf(" k%d %+.3f %+.1f %.3f |", r.square, (r.m - r.t) / r.t,
                                (r.m - r.t) / r.e, r.t / flux);
                }
            }
            std::printf("\n");
        }
    }
    // The pieces with the largest deviation in errors (worst=N), with where they are.
    if (key("worst", 0) > 0) {
        for (const Side* side : {&out, &in}) {
            std::vector<PieceItem> v = side->items;
            std::sort(v.begin(), v.end(), [](const PieceItem& a, const PieceItem& b) {
                return std::fabs(a.m - a.tally) / a.e > std::fabs(b.m - b.tally) / b.e;
            });
            std::printf("  the %ld pieces of the largest deviation in errors, %s (cell, face, "
                        "level, centroid s t, area, relative deviation, in errors, tally share "
                        "of the side):\n", key("worst", 0), side == &out ? "u" : "xu");
            Real flux = 0.0;
            for (const PieceItem& it : side->items) {
                flux += it.tally;
            }
            for (std::size_t i = 0; i < v.size() && static_cast<long>(i) < key("worst", 0); ++i) {
                const PieceItem& it = v[i];
                std::printf("    (%d,%d) L%d (%.3f, %.3f) area %.3g: %+.4f %+.1f  %.5f\n", it.cell,
                            it.face, it.level, it.s, it.t, it.area, (it.m - it.tally) / it.tally,
                            (it.m - it.tally) / it.e, it.tally / flux);
            }
        }
    }
    std::printf("\nTHE LAST ROUND'S FRAME\n");
    print_cost_table(stdout, ref.frame);
    return 0;
}
