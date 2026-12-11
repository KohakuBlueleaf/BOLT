// The solve against lamp particles on a scene, with no read-out (docs/implementation.md 6,
// 8, 9): nothing is judged through a picture. The frame runs without a read (assembly,
// binding, the lamp end, the loop, the differences); the particle tally follows the same
// cells by rays alone; ONE TABLE of rows, each independent of the others:
//   (a) THE LAMP END: S against the tally's first exit (the first exit from the cell of a
//       particle's first field-law line);
//   (b) EACH CELL'S OPERATOR ALONE: the tally's own mixed in-flux of a cell put through
//       that cell's bound field part, plus the tally's own first exit of that cell, against
//       the tally's mixed out-flux of that cell (no solve, no other cell);
//   (c) THE TRANSPORT ALONE: the tally's mixed out-flux put through the hand-over and the
//       empty space's table against the tally's mixed in-flux;
//   (d) THE WHOLE SOLVE: u at the out-entries and xu at the in-entries against the tally's
//       mixed flux;
//   (e) the ledgers: the lamp end's, the solve's, the tally's.
// Every row by face, by piece and by entry: the flux-weighted systematic deviation (the
// relative deviation of the model from the tally less the tally's own error, in rms, each
// item weighted by its flux), the tally's mean error beside it, the rms of z, and the
// faces that carry most of the squared deviation. The items held are those the field says
// the particles reach often enough (the model's own value times the particles per unit
// power at least `minhits`: the choice carries none of the tally's noise).
//
// Usage: solve_truth [--numerics=FILE] SCENE [key=value ...]
//   SCENE: a name in extra_scenes() of solve_truth_scenes.hpp (a kind's own scenes: one entry
//   a scene), else a name of scene/scenes.hpp or of the kit (the triangle kind), or with
//   arrangement=1 a hand-written arrangement (frontend/handmade/arrangements).
// Keys (every count is an argument; the first line prints them): n, K (the cells' bins), hm,
// q, s (the assembly's lattices), lp, ld (the builder's), events, steps (the walks' cuts; 0
// the scene's), lamp, lampd (the lamp end's lines and direction side), batches, particles
// (the tally: batches and particles a batch), rounds (the solve's most), stream, minhits,
// top (faces listed), cells=1 (the table by cell for rows b and c), field_sources=1 (the
// lamp end carries the sources that have both forms by their field form: no line is made
// for them, the tally still draws their particles from the ray form; default 0: rays).
// bylines=none|all|c1,c2,..
// (the cells whose unmixed light goes by lines: the tally's classes FIELD and RAY follow the
// choice; row (b) then holds G of kept_relation in place of those cells' KEPT blocks; the
// solve itself runs in the bins until the loop's half of the relation is on main: row (d) is
// printed for bylines=none only).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "solve_truth_scenes.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    Real seconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real>(Clock::now() - t0).count();
    }

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() &&
               s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    Scene load_scene(const std::string& name, int width, int height) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, width, height)
                      : scene_by_name(name, width, height);
    }

    // The blocks of entries the tally sums per batch: what a row's levels are made of.
    struct EntryBlock {
        // 0 a face's out-entries, 1 a face's in-entries, 2 a piece's out-entries, 3 a
        // piece's in-entries, 4 a cell's out-entries, 5 a cell's in-entries.
        int kind = 0;
        int cell = 0, face = -1;
        std::vector<int> entries;
    };

    std::vector<EntryBlock> make_blocks(const AssembledScene& scene,
                                   const std::vector<UnifiedCell>& cells) {
        std::vector<EntryBlock> blocks;
        const EntryNumbering& num = scene.numbering;
        for (std::size_t c = 0; c < cells.size(); ++c) {
            if (!cells[c].geometry.has_region()) {
                continue;
            }
            const CellEntries& e = scene.cell_entries[c];
            EntryBlock cell_out{4, static_cast<int>(c), -1, {}}, cell_in{5, static_cast<int>(c), -1, {}};
            for (std::size_t f = 0; f < cells[c].geometry.faces.size(); ++f) {
                EntryBlock fo{0, static_cast<int>(c), static_cast<int>(f), {}},
                    fi{1, static_cast<int>(c), static_cast<int>(f), {}};
                for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                    if (e.pieces[p].face != static_cast<int>(f)) {
                        continue;
                    }
                    EntryBlock po{2, static_cast<int>(c), static_cast<int>(f), {}},
                        pi{3, static_cast<int>(c), static_cast<int>(f), {}};
                    for (int k = 0; k < e.out_group[p].count; ++k) {
                        po.entries.push_back(
                            num.out_global[c][static_cast<std::size_t>(e.out_group[p].first + k)]);
                    }
                    for (int k = 0; k < e.in_group[p].count; ++k) {
                        pi.entries.push_back(
                            num.in_global[c][static_cast<std::size_t>(e.in_group[p].first + k)]);
                    }
                    fo.entries.insert(fo.entries.end(), po.entries.begin(), po.entries.end());
                    fi.entries.insert(fi.entries.end(), pi.entries.begin(), pi.entries.end());
                    blocks.push_back(std::move(po));
                    blocks.push_back(std::move(pi));
                }
                cell_out.entries.insert(cell_out.entries.end(), fo.entries.begin(),
                                        fo.entries.end());
                cell_in.entries.insert(cell_in.entries.end(), fi.entries.begin(),
                                       fi.entries.end());
                blocks.push_back(std::move(fo));
                blocks.push_back(std::move(fi));
            }
            blocks.push_back(std::move(cell_out));
            blocks.push_back(std::move(cell_in));
        }
        return blocks;
    }

    // The statistics of one level of one row.
    struct Stat {
        int n = 0, sparse = 0, beyond3 = 0;
        Real sq = 0.0, errsq = 0.0, wsq = 0.0, werrsq = 0.0, flux = 0.0, zsq = 0.0, err = 0.0,
             model = 0.0;
        // `mvar`: the variance of the model itself (the lamp end's lattice has a scatter:
        // measured by a second run with another stream), taken off with the tally's.
        void add(Real m, Real t, Real e, Real mvar) {
            if (!(e > 0.0 && t > 0.0)) {
                sparse += 1;
                return;
            }
            const Real total_e = std::sqrt(e * e + mvar);
            const Real d = (m - t) / t, r = total_e / t, z = (m - t) / total_e;
            n += 1;
            sq += d * d;
            errsq += r * r;
            wsq += t * d * d;
            werrsq += t * r * r;
            flux += t;
            zsq += z * z;
            beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
            err += r;
            model += m;
        }
        Real wsys() const {
            return flux > 0.0 ? std::sqrt(std::max<Real>(0.0, (wsq - werrsq) / flux)) : 0.0;
        }
        Real mean_err() const { return n ? err / n : 0.0; }
        Real rmsz() const { return n ? std::sqrt(zsq / n) : 0.0; }
        Real ratio() const { return flux > 0.0 ? model / flux : 0.0; }
        // The flux-weighted rms of the relative deviation as it is, the tally's error not
        // taken off (for a row whose model is made of the tally's own numbers, the error
        // taken off is the larger of the two noises).
        Real raw() const { return flux > 0.0 ? std::sqrt(wsq / flux) : 0.0; }
    };

    struct Row {
        std::string name;
        // The levels: faces, pieces, entries, cells.
        Stat level[4];
        // By (cell, face) at the piece level: the share of the squared deviation, and its
        // flux.
        std::map<std::pair<int, int>, Real> face_wd2;
        std::map<std::pair<int, int>, Real> face_flux;
        std::map<std::pair<int, int>, int> face_pieces;
        // By (cell, face) at the face level: the tally's flux, the model's, and the error.
        struct FaceItem {
            Real t = 0.0, m = 0.0, e = 0.0;
        };
        std::map<std::pair<int, int>, FaceItem> faces;
        // By cell: the tally's flux and the model's, over the block of the cell.
        std::map<int, std::pair<Real, Real>> cell_flux;
    };

    // One side of a row: the model by entry, the tally's mean and error by entry, the
    // selecting value by entry, and the blocks' tally values.
    struct Side {
        const std::vector<Real>* model = nullptr;
        const std::vector<Real>* t_mean = nullptr;
        const std::vector<Real>* t_err = nullptr;
        const std::vector<Real>* select = nullptr;
        // The same model made with another stream of the lamp end (null: the model has no
        // scatter of its own): half the square of the difference is its variance.
        const std::vector<Real>* model2 = nullptr;
        // The tally's block mean and error (by block index of the list).
        const std::vector<Real>* b_mean = nullptr;
        const std::vector<Real>* b_err = nullptr;
        bool out = true;
    };

    void accumulate(Row* row, const Side& s, const AssembledScene& scene,
                    const std::vector<EntryBlock>& blocks, Real min_hits, Real hit_scale) {
        const EntryNumbering& num = scene.numbering;
        // entries
        for (int e = 0; e < num.entry_count; ++e) {
            const bool is_out = num.side_of[static_cast<std::size_t>(e)] == SIDE_OUT;
            if (is_out != s.out) {
                continue;
            }
            const std::size_t u = static_cast<std::size_t>(e);
            if (!((*s.select)[u] * hit_scale >= min_hits)) {
                continue;
            }
            Real mvar = 0.0;
            if (s.model2) {
                const Real dm = (*s.model)[u] - (*s.model2)[u];
                mvar = 0.5 * dm * dm;
            }
            row->level[2].add((*s.model)[u], (*s.t_mean)[u], (*s.t_err)[u], mvar);
        }
        // blocks
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            const EntryBlock& b = blocks[j];
            const bool is_out = b.kind % 2 == 0;
            if (is_out != s.out) {
                continue;
            }
            Real model = 0.0, sel = 0.0, model2 = 0.0;
            for (const int e : b.entries) {
                model += (*s.model)[static_cast<std::size_t>(e)];
                sel += (*s.select)[static_cast<std::size_t>(e)];
                if (s.model2) {
                    model2 += (*s.model2)[static_cast<std::size_t>(e)];
                }
            }
            const Real mvar = s.model2 ? 0.5 * (model - model2) * (model - model2) : 0.0;
            const Real t = (*s.b_mean)[j], err = (*s.b_err)[j];
            const int level = b.kind < 2 ? 0 : b.kind < 4 ? 1 : 3;
            if (!(sel * hit_scale >= min_hits)) {
                continue;
            }
            row->level[level].add(model, t, err, mvar);
            if (level == 3) {
                row->cell_flux[b.cell] = {t, model};
            }
            if (level == 0 && err > 0.0 && t > 0.0) {
                row->faces[{b.cell, b.face}] = {t, model, err};
            }
            if (level == 1 && err > 0.0 && t > 0.0) {
                const Real d = (model - t) / t, r = err / t;
                row->face_wd2[{b.cell, b.face}] += t * (d * d - r * r - mvar / (t * t));
                row->face_flux[{b.cell, b.face}] += t;
                row->face_pieces[{b.cell, b.face}] += 1;
            }
        }
    }

    void print_row(const Row& r, int top) {
        const char* names[3] = {"faces", "pieces", "entries"};
        const int order[3] = {0, 1, 2};
        std::printf("  %-34s", r.name.c_str());
        for (int k = 0; k < 3; ++k) {
            const Stat& s = r.level[order[k]];
            std::printf(" | %s %5d: w%.4f (raw %.4f) err %.4f z %5.2f >3 %4d ratio %.4f", names[k],
                        s.n, s.wsys(), s.raw(), s.mean_err(), s.rmsz(), s.beyond3, s.ratio());
        }
        std::printf("\n");
        Real total = 0.0;
        for (const auto& kv : r.face_wd2) {
            total += std::max<Real>(0.0, kv.second);
        }
        std::vector<std::pair<Real, std::pair<int, int>>> order2;
        for (const auto& kv : r.face_wd2) {
            order2.push_back({kv.second, kv.first});
        }
        std::sort(order2.rbegin(), order2.rend());
        // The faces themselves, the largest deviations in units of the tally's error.
        {
            std::vector<std::pair<Real, std::pair<int, int>>> by_z;
            Real all_flux = 0.0;
            for (const auto& kv : r.faces) {
                const Real total_e = std::sqrt(kv.second.e * kv.second.e);
                by_z.push_back({std::fabs(kv.second.m - kv.second.t) / total_e, kv.first});
                all_flux += kv.second.t;
            }
            std::sort(by_z.rbegin(), by_z.rend());
            if (!by_z.empty() && by_z[0].first > 3.0) {
                std::printf("    faces beyond 3 errors (cell, face: deviation of the model, in errors; share of "
                            "the flux):");
                for (int i = 0; i < top + 4 && i < static_cast<int>(by_z.size()) &&
                                by_z[static_cast<std::size_t>(i)].first > 3.0;
                     ++i) {
                    const auto key = by_z[static_cast<std::size_t>(i)].second;
                    const Row::FaceItem& f = r.faces.at(key);
                    std::printf(" (%d,%d: %+.4f, %+.1f, %.3f)", key.first, key.second,
                                (f.m - f.t) / f.t, (f.m - f.t) / f.e, f.t / all_flux);
                }
                std::printf("\n");
            }
        }
        if (total > 0.0) {
            std::printf("    carried by (cell, face; share of the squared deviation, share of the flux, "
                        "pieces):");
            Real all_flux = 0.0;
            for (const auto& kv : r.face_flux) {
                all_flux += kv.second;
            }
            for (int i = 0; i < top && i < static_cast<int>(order2.size()); ++i) {
                const auto key = order2[static_cast<std::size_t>(i)].second;
                std::printf(" (%d,%d: %.2f, %.3f, %d)", key.first, key.second,
                            std::max<Real>(0.0, order2[static_cast<std::size_t>(i)].first) / total,
                            r.face_flux.at(key) / all_flux, r.face_pieces.at(key));
            }
            std::printf("\n");
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int k = 1; k < argc; ++k) {
        const char* eq = std::strchr(argv[k], '=');
        if (eq && std::strncmp(argv[k], "--", 2) != 0) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else if (std::strncmp(argv[k], "--", 2) != 0) {
            positional.push_back(argv[k]);
        }
    }
    if (positional.size() != 1) {
        std::fprintf(stderr, "usage: %s SCENE [key=value ...]\n", argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const std::string name = positional[0];
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)), q = static_cast<int>(key("q", 4)),
              s = static_cast<int>(key("s", 8));
    const int lp = static_cast<int>(key("lp", 3)), ld = static_cast<int>(key("ld", 6));
    const long lamp_lines = key("lamp", 1 << 22);
    const int lamp_d = static_cast<int>(key("lampd", 16));
    const int batches = static_cast<int>(key("batches", 32));
    const long particles = key("particles", 1 << 16);
    const int rounds = static_cast<int>(key("rounds", 2000));
    const std::uint64_t stream = static_cast<std::uint64_t>(key("stream", 11));
    const Real min_hits = static_cast<Real>(key("minhits", 30));
    const int top = static_cast<int>(key("top", 4));
    const bool arrangement = key("arrangement", 0) != 0;

    auto t0 = Clock::now();
    std::vector<UnifiedCell> cells;
    int events = static_cast<int>(key("events", 0));
    int steps = static_cast<int>(key("steps", 0));
    std::size_t regions = 0;
    solve_truth::SceneCounts sc;
    sc.n = n;
    sc.K = K;
    sc.lp = lp;
    sc.ld = ld;
    sc.hm = hm;
    sc.q = q;
    sc.s = s;
    sc.events = events;
    sc.steps = steps;
    sc.stream = stream;
    bool made = false;
    for (const auto& [extra_name, maker] : solve_truth::extra_scenes()) {
        if (extra_name == name) {
            solve_truth::MadeScene m = maker(sc);
            cells = std::move(m.cells);
            regions = m.regions > 0 ? m.regions : cells.size();
            events = events > 0 ? events : (m.events > 0 ? m.events : 64);
            steps = steps > 0 ? steps : 4 * events;
            std::printf("scene %s (a kind's own): %zu cells%s%s\n", name.c_str(), cells.size(),
                        m.note.empty() ? "" : ", ", m.note.c_str());
            made = true;
            break;
        }
    }
    if (!made && arrangement) {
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
        regions = cells.size();
        events = events > 0 ? events : 64;
        steps = steps > 0 ? steps : 4 * events;
    } else if (!made) {
        const std::shared_ptr<const Scene> scene =
            std::make_shared<const Scene>(load_scene(name, 16, 16));
        events = events > 0 ? events : walk_cut(largest_albedo(*scene));
        steps = steps > 0 ? steps : 4 * events;
        UnifiedScene unified = unified_scene(scene, n, K);
        cells = std::move(unified.cells);
        regions = scene->regions.size();
        std::printf("scene %s: %zu regions, %zu triangles, %zu materials\n", name.c_str(),
                    scene->regions.size(), scene->triangles.size(), scene->materials.size());
    }
    std::printf("counts: n %d, K %d, assembly m %d q %d s %d, builder lp %d ld %d, cuts %d events %d "
                "steps, lamp %ld lines d %d, tally %d batches x %ld particles, solve %d rounds, "
                "stream %llu, minhits %.0f\n",
                n, K, hm, q, s, lp, ld, events, steps, lamp_lines, lamp_d, batches, particles,
                rounds, static_cast<unsigned long long>(stream), min_hits);
    std::printf("front end: %zu cells (%zu regions), %.1f s\n", cells.size(), regions,
                seconds_since(t0));

    // The frame without a read.
    LampCounts lamp;
    lamp.lines = lamp_lines;
    lamp.direction_side = lamp_d;
    lamp.max_events = events;
    lamp.max_steps = steps;
    lamp.channel_length = 4;
    lamp.field_sources = key("field_sources", 0) != 0;
    lamp.stream = stream;
    FrameCounts fc;
    fc.handover_m = hm;
    fc.table_q = q;
    fc.table_s = s;
    fc.builder.l_p = lp;
    fc.builder.l_d = ld;
    fc.builder.max_events = events;
    fc.builder.stream = stream;
    fc.solve.max_rounds = rounds;
    FrameResult frame = run_frame(std::move(cells), fc, standard_stages(lamp));
    print_cost_table(stdout, frame);

    const std::vector<UnifiedCell>& bound = frame.cells();
    const AssembledScene& scene = frame.scene();
    const Operators& ops = frame.operators();
    const Carrier& carrier = frame.carrier();
    const FieldSolution& sol = frame.solution();
    const std::vector<Colour>& S = frame.products.get<std::vector<Colour>>(product::S);
    const LampLedger& lamp_ledger = frame.products.get<LampLedger>(product::LAMP_LEDGER);
    const EntryNumbering& num = scene.numbering;
    const std::size_t entries = static_cast<std::size_t>(num.entry_count);
    std::printf("assembled: %d entries, %d unknowns, %zu pieces\n", num.entry_count,
                num.unknown_count, scene.faces.pieces.size());

    // The lamp end and the solve again with another stream: the scatter of the model itself.
    LampCounts lamp2 = lamp;
    lamp2.stream = stream + 77;
    const LampSide side2 = lamp_side(carrier, scene, lamp2);
    const FieldSolution sol2 = solve(bound, ops, scene, side2.S, side2.laid_in, fc.solve);

    // The cells whose unmixed light goes by lines (the tally's state classes and row (b)).
    std::vector<char> chosen(bound.size(), 0);
    bool any_chosen = false;
    {
        const auto it = keys.find("bylines");
        const std::string what = it == keys.end() ? "none" : it->second;
        if (what == "all") {
            for (std::size_t c = 0; c < bound.size(); ++c) {
                chosen[c] = bound[c].geometry.has_region() && bound[c].rays.present() ? 1 : 0;
            }
        } else if (what != "none") {
            std::size_t pos = 0;
            while (pos < what.size()) {
                const std::size_t comma = what.find(',', pos);
                const std::size_t c = static_cast<std::size_t>(
                    std::atol(what.substr(pos, comma == std::string::npos ? std::string::npos
                                                                          : comma - pos).c_str()));
                if (c < chosen.size()) {
                    chosen[c] = 1;
                }
                pos = comma == std::string::npos ? what.size() : comma + 1;
            }
        }
        for (const char c : chosen) {
            any_chosen = any_chosen || c;
        }
        std::printf("cells whose unmixed light goes by lines (bylines=%s):", what.c_str());
        for (std::size_t c = 0; c < chosen.size(); ++c) {
            if (chosen[c]) {
                std::printf(" %zu", c);
            }
        }
        std::printf("%s\n", any_chosen ? "" : " none");
    }

    // The tally, with the blocks.
    t0 = Clock::now();
    const std::vector<EntryBlock> blocks = make_blocks(scene, bound);
    std::vector<std::vector<int>> lists;
    for (const EntryBlock& b : blocks) {
        lists.push_back(b.entries);
    }
    TallyCounts tc;
    tc.batches = batches;
    tc.particles = particles;
    tc.max_events = events;
    tc.max_steps = steps;
    tc.stream = stream + 1000;
    if (any_chosen) {
        tc.by_lines = chosen;
    }
    const ParticleTally tally = particle_tally(carrier, scene, tc, lists);
    std::printf("tally: %d batches x %ld particles, %.1f s\n", batches, particles,
                seconds_since(t0));
    const Real power = mean3(lamp_ledger.emitted);
    const Real hit_scale = static_cast<Real>(batches) * static_cast<Real>(particles) /
                           std::max<Real>(1e-300, power);

    // Entry vectors (the channels' mean: the three channels are the same particles).
    std::vector<Real> after(entries), after_err(entries), first(entries), first_err(entries),
        u(entries), xu(entries), s_vec(entries), u2(entries), xu2(entries), s2_vec(entries);
    for (std::size_t e = 0; e < entries; ++e) {
        after[e] = mean3(tally.field.mean[e]);
        after_err[e] = mean3(tally.field.error[e]);
        first[e] = mean3(tally.first_exit.mean[e]);
        first_err[e] = mean3(tally.first_exit.error[e]);
        u[e] = mean3(sol.u[e]);
        xu[e] = mean3(sol.xu[e]);
        s_vec[e] = mean3(S[e]);
        u2[e] = mean3(sol2.u[e]);
        xu2[e] = mean3(sol2.xu[e]);
        s2_vec[e] = mean3(side2.S[e]);
    }
    std::vector<Real> b_after(blocks.size()), b_after_err(blocks.size()), b_first(blocks.size()),
        b_first_err(blocks.size());
    for (std::size_t j = 0; j < blocks.size(); ++j) {
        b_after[j] = mean3(tally.block_field.mean[j]);
        b_after_err[j] = mean3(tally.block_field.error[j]);
        b_first[j] = mean3(tally.block_first_exit.mean[j]);
        b_first_err[j] = mean3(tally.block_first_exit.error[j]);
    }

    // (b) each cell's operator alone: F of the tally's in-flux plus the tally's first exit.
    std::vector<Colour> x_in(static_cast<std::size_t>(num.unknown_count), Colour{});
    for (std::size_t e = 0; e < entries; ++e) {
        if (num.side_of[e] == SIDE_IN) {
            x_in[e] = tally.field.mean[e];
        }
    }
    std::vector<Colour> f_of_in = apply(ops, scene, x_in), f_of_in2;
    EntryRelation G;
    KeptLedger g_ledger;
    if (any_chosen) {
        // The chosen cells' unmixed light by lines: F without their KEPT blocks, and G.
        const EntryRelation K = relation_from_kept_blocks(ops, scene, chosen);
        std::vector<Colour> kx(static_cast<std::size_t>(num.unknown_count), Colour{});
        apply_relation(K, x_in, kx);
        t0 = Clock::now();
        KeptCounts kc;
        kc.l_p = lp;
        kc.l_d = ld;
        kc.max_events = events;
        kc.max_steps = steps;
        kc.stream = stream + 2000;
        G = kept_relation(carrier, scene, chosen, kc, &g_ledger);
        std::printf("relation G: %ld lines, %ld answers, %zu values, %.1f s\n", g_ledger.lines,
                    g_ledger.answers, G.row_out.size(), seconds_since(t0));
        std::vector<Colour> gx(static_cast<std::size_t>(num.unknown_count), Colour{});
        apply_relation(G, x_in, gx);
        // The same with another stream of the lines: the relation's own scatter.
        KeptCounts kc2 = kc;
        kc2.stream = stream + 3000;
        const EntryRelation G2 = kept_relation(carrier, scene, chosen, kc2, nullptr);
        std::vector<Colour> gx2(static_cast<std::size_t>(num.unknown_count), Colour{});
        apply_relation(G2, x_in, gx2);
        f_of_in2 = f_of_in;
        for (std::size_t e = 0; e < f_of_in.size(); ++e) {
            f_of_in2[e] = f_of_in[e] - kx[e] + gx2[e];
            f_of_in[e] = f_of_in[e] - kx[e] + gx[e];
        }
    }
    std::vector<Real> cell_pred(entries, 0.0), cell_pred2(entries, 0.0);
    for (std::size_t e = 0; e < entries; ++e) {
        if (num.side_of[e] == SIDE_OUT) {
            cell_pred[e] = mean3(f_of_in[e]) + first[e];
            cell_pred2[e] = (f_of_in2.empty() ? mean3(f_of_in[e]) : mean3(f_of_in2[e])) + first[e];
        }
    }
    // (c) the transport alone: the hand-over and the table on the tally's out-flux.
    std::vector<Real> transport(entries, 0.0);
    {
        const Triplets& H = scene.handover;
        const Triplets& G = scene.table.G;
        for (std::size_t i = 0; i < H.vals.size(); ++i) {
            transport[static_cast<std::size_t>(H.rows[i])] +=
                H.vals[i] * after[static_cast<std::size_t>(H.cols[i])];
        }
        for (std::size_t i = 0; i < G.vals.size(); ++i) {
            transport[static_cast<std::size_t>(G.rows[i])] +=
                G.vals[i] * after[static_cast<std::size_t>(G.cols[i])];
        }
    }

    Row ra, rb, rc, rd_out, rd_in;
    ra.name = "(a) lamp end: S, first exit";
    rb.name = "(b) cell operators alone";
    rc.name = "(c) transport alone";
    rd_out.name = "(d) solve: u, out-flux";
    rd_in.name = "(d) solve: xu, in-flux";
    accumulate(&ra, {&s_vec, &first, &first_err, &s_vec, &s2_vec, &b_first, &b_first_err, true}, scene,
               blocks, min_hits, hit_scale);
    accumulate(&rb, {&cell_pred, &after, &after_err, &u, any_chosen ? &cell_pred2 : nullptr, &b_after, &b_after_err, true}, scene,
               blocks, min_hits, hit_scale);
    accumulate(&rc, {&transport, &after, &after_err, &xu, nullptr, &b_after, &b_after_err, false}, scene,
               blocks, min_hits, hit_scale);
    if (!any_chosen) {
        accumulate(&rd_out, {&u, &after, &after_err, &u, &u2, &b_after, &b_after_err, true}, scene,
                   blocks, min_hits, hit_scale);
        accumulate(&rd_in, {&xu, &after, &after_err, &xu, &xu2, &b_after, &b_after_err, false}, scene,
                   blocks, min_hits, hit_scale);
    }
    // (b) and (c) need the model of the blocks as the sums of the entries' models: the
    // accumulate above sums `model` over the block; the (b) model is by out-entry, the (c)
    // model by in-entry.
    std::printf("\nTHE TABLE (flux-weighted systematic deviation w of the model from the tally, the "
                "tally's mean error err, rms z, items beyond 3, model total over tally total; "
                "items held: the model's value reaches at least %.0f particles)\n", min_hits);
    for (const Row* r : {&ra, &rb, &rc, &rd_out, &rd_in}) {
        if (any_chosen && (r == &rd_out || r == &rd_in)) {
            continue;
        }
        print_row(*r, top);
    }
    if (any_chosen) {
        std::printf("  (d) solve: not run with the relation: the loop's half is not on main (the solve above is "
                    "in bins; (b) holds F without the chosen cells' KEPT blocks, plus G)\n");
    } else {
        // With no cell chosen FIELD is the tally's `after` and RAY its `before`.
        Real worst = 0.0;
        for (std::size_t e = 0; e < entries; ++e) {
            for (int ch = 0; ch < 3; ++ch) {
                worst = std::max({worst, std::fabs(tally.field.mean[e][ch] - tally.after.mean[e][ch]),
                                  std::fabs(tally.ray.mean[e][ch] - tally.before.mean[e][ch])});
            }
        }
        std::printf("  classes: with no cell chosen FIELD is `after` and RAY is `before`: the largest difference %.3e\n",
                    worst);
    }

    // The cells: row (b) and (d) by cell (the tally's out-flux, the model's, the share).
    if (key("cells", 1) != 0) {
        std::printf("\nBY CELL (tally's out-flux, share of the total; (b) the operator alone's, (d) the "
                    "solve's: relative deviation)\n");
        Real total = 0.0;
        for (const auto& kv : rb.cell_flux) {
            total += kv.second.first;
        }
        for (const auto& kv : rb.cell_flux) {
            const int c = kv.first;
            const auto d = rd_out.cell_flux.find(c);
            std::printf("  cell %3d: out %.5g (%.3f)  (b) %+.4f  (d) %+.4f\n", c, kv.second.first,
                        kv.second.first / total, kv.second.second / kv.second.first - 1.0,
                        d != rd_out.cell_flux.end() && d->second.first > 0.0
                            ? d->second.second / d->second.first - 1.0
                            : 0.0);
        }
    }

    // (e) the ledgers.
    const auto p = [](const char* what, Colour c) { std::printf(" %s %.5g", what, mean3(c)); };
    std::printf("\n(e) LEDGERS (the channels' mean)\n  lamp end: lines %ld, events %ld, passes %ld; "
                "emitted %.6g =", lamp_ledger.lines, lamp_ledger.events, lamp_ledger.passes,
                mean3(lamp_ledger.emitted));
    p("sink", lamp_ledger.sink);
    p("+ absorbed", lamp_ledger.absorbed);
    p("+ cut", lamp_ledger.cut);
    p("+ lost", lamp_ledger.lost);
    p("+ S rows", lamp_ledger.s_rows);
    p("+ S exits", lamp_ledger.s_exits);
    p("+ S field", lamp_ledger.s_field);
    p("+ laid_in", lamp_ledger.laid_in);
    const FieldLedger& fl = sol.ledger;
    std::printf("\n  solve: %d rounds, %ld applications of T; put in %.6g =", sol.rounds,
                sol.t_applications, mean3(fl.S) + mean3(fl.laid_in));
    p("absorbed", fl.absorbed);
    p("+ cut", fl.cut);
    p("+ lost in cells", fl.lost_in_cell);
    p("+ taken", fl.taken);
    p("+ sink", fl.sink);
    p("+ lost in transport", fl.lost_in_transport);
    p("+ residual", fl.residual);
    const LampLedger& tl = tally.ledger;
    std::printf("\n  tally: particles %ld, events %ld; emitted %.6g =", tl.lines, tl.events,
                mean3(tl.emitted));
    p("sink", tl.sink);
    p("+ absorbed", tl.absorbed);
    p("+ cut", tl.cut);
    p("+ lost", tl.lost);
    p("+ held at in-entries of cells with no ray part", tl.laid_in);
    if (any_chosen) {
        Real kept = 0.0, landed = 0.0, lost = 0.0, dropped = 0.0, n_in = 0.0;
        for (std::size_t e = 0; e < entries; ++e) {
            if (g_ledger.emitted[e].x > 0.0) {
                n_in += 1.0;
                kept += mean3(g_ledger.kept[e]);
                landed += mean3(g_ledger.landed[e]);
                dropped += mean3(g_ledger.dropped[e]);
                lost += mean3(G.lost[e]);
            }
        }
        std::printf("\n  relation G: per unit flux of an in-entry of a chosen cell (mean over %.0f): kept %.5f = landed "
                    "%.5f + lost %.5f; dropped (field-law lines, taken in the cell) %.5f",
                    n_in, kept / n_in, landed / n_in, lost / n_in, dropped / n_in);
    }
    std::printf("\n  the sources' power %.6g (lamp end emitted), the tally's per batch %.6g\n", power,
                mean3(tl.emitted) / batches);
    return 0;
}
