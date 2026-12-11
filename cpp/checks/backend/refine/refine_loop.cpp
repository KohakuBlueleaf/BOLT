// The loop of docs/implementation.md 6.3 (backend/refine) on the room arrangement:
//   (a) the scatter against an independent truth: the lamp side's half difference dS has
//       the size of the mean's own error, measured against the particles' first exit (the
//       tally's own variance taken out);
//   (b) no leaf split (T huge) is the unrefined chain to the bit: S, u, D_pos, D_dir;
//   (c) the loop twice gives the same splits to the byte; it splits, and every split is
//       a current leaf (the assembly accepts the splits);
//   (d) the solve's ledger and the lamp sides' ledgers close on the refined assembly;
//   (e) the edge rule's levels: when the loop ends by itself, no leaf above its tau that is
//       at an edge or descends from one stays below its face's deepest settled level.
// Usage: check_refine_loop [LINES [PARTICLES BATCHES]]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <array>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <omp.h>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/refine/loop.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Real mean3(const Colour& c) { return (c.x + c.y + c.z) / 3.0; }

    bool same(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].z != b[i].z) {
                return false;
            }
        }
        return true;
    }

    bool same(const std::vector<LeafSplit>& a, const std::vector<LeafSplit>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].cell != b[i].cell || a[i].face != b[i].face || a[i].iu != b[i].iu ||
                a[i].iv != b[i].iv || !(a[i].leaf == b[i].leaf)) {
                return false;
            }
        }
        return true;
    }

    // The counts of the check: the room at n, K 2, a lamp side of `lines` lines.
    ArrangementCounts arrangement_counts(int n) {
        ArrangementCounts c;
        c.n = n;
        c.K = 2;
        c.passage = {2, 2, 4, 1};
        return c;
    }

    RefineCounts refine_counts(long lines, Real T, int rounds) {
        RefineCounts r;
        r.handover_m = 4;
        r.table_q = 2;
        r.table_s = 2;
        r.passage = arrangement_counts(3).passage;
        r.lamp.lines = lines;
        r.lamp.direction_side = 8;
        r.lamp.max_events = 64;
        r.lamp.max_steps = 4096;
        r.lamp.stream = 7;
        r.solve.max_rounds = 2000;
        r.e = 0.3;
        r.T = T;
        r.rounds = rounds;
        return r;
    }

    std::vector<UnifiedCell> room_cells(int n) {
        Arrangement a = make_arrangement("room", 16, 9, arrangement_counts(n));
        std::vector<UnifiedCell> cells;
        for (HandmadeCell& h : a.cells) {
            cells.push_back(std::move(h.cell));
        }
        return cells;
    }

    std::vector<const UnifiedCell*> pointers(const std::vector<UnifiedCell>& cells) {
        std::vector<const UnifiedCell*> p;
        for (const UnifiedCell& c : cells) {
            p.push_back(&c);
        }
        return p;
    }

    // (a) dS against the particles' first exit.
    void scatter_against_tally(long lines, long particles, int batches) {
        std::printf("(a) the scatter dS against the particles' first exit (%ld lines, %d "
                    "batches of %ld)\n", lines, batches, particles);
        std::vector<UnifiedCell> cells = room_cells(3);
        RefineCounts rc = refine_counts(lines, 1e6, 0);
        rc.lamp.direction_side = 4;
        const Refinement ref = refine(cells, rc);
        const Carrier carrier(pointers(cells));
        const Interface& itf = ref.scene.faces;
        std::vector<std::vector<int>> blocks;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            std::vector<int> out;
            for (int k = 0; k < itf.squares_of(itf.pieces[p].cell); ++k) {
                out.push_back(itf.entry(static_cast<int>(p), SIDE_OUT, k));
            }
            blocks.push_back(std::move(out));
        }
        TallyCounts tc;
        tc.batches = batches;
        tc.particles = particles;
        tc.max_events = 64;
        tc.max_steps = 4096;
        tc.stream = 11;
        const ParticleTally t = particle_tally(carrier, ref.scene, tc, blocks);
        // Over the blocks the tally holds well (value at least ten of its errors): dS's
        // relative size R (the rms of dS / tally over them) is the scatter of S, so
        // z = (S - tally) / sqrt(error^2 + (R tally)^2) has an rms of 1 when dS is S's own
        // scatter (and 0.5 or 2 when dS is half or twice of it).
        struct Item {
            Real s = 0.0, d = 0.0, t = 0.0, err = 0.0;
        };
        std::vector<Item> items;
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            Colour s{}, d{};
            for (const int e : blocks[b]) {
                s = s + ref.lamp.mean.S[static_cast<std::size_t>(e)];
                d = d + ref.lamp.dS[static_cast<std::size_t>(e)];
            }
            const Real tv = mean3(t.block_first_exit.mean[b]);
            const Real te = mean3(t.block_first_exit.error[b]);
            if (tv > 0.0 && tv >= 10.0 * te) {
                items.push_back({mean3(s), mean3(d), tv, te});
            }
        }
        Real r2 = 0.0;
        for (const Item& it : items) {
            r2 += (it.d / it.t) * (it.d / it.t);
        }
        const Real R = std::sqrt(r2 / static_cast<Real>(items.size()));
        Real z2 = 0.0, zsum = 0.0, worst = 0.0;
        for (const Item& it : items) {
            const Real z = (it.s - it.t) / std::sqrt(it.err * it.err + R * R * it.t * it.t);
            z2 += z * z;
            zsum += z;
            worst = std::max(worst, std::fabs(z));
        }
        const Real rms = std::sqrt(z2 / static_cast<Real>(items.size()));
        std::printf("    %zu blocks: dS is %.3f of the tally in rms; z = (S - tally) / (tally "
                    "error and that scatter): rms %.2f, mean %+.2f, worst %.2f\n",
                    items.size(), R, rms, zsum / static_cast<Real>(items.size()), worst);
        expect(items.size() >= 30 && rms > 0.7 && rms < 1.4 && worst < 5.0,
               "dS has the size of S's own error against the particles (rms z near 1)");
    }

    void bits_without_split(long lines) {
        std::printf("(b) no leaf split is the unrefined chain, to the bit\n");
        std::vector<UnifiedCell> a = room_cells(3), b = room_cells(3);
        const RefineCounts rc = refine_counts(lines, 1e6, 3);
        const Refinement ref = refine(a, rc);
        AssembledScene scene = assemble(b, rc.handover_m, rc.table_q, rc.table_s);
        const Operators ops = prepare_operators(b, scene, rc.passage);
        const Carrier carrier(pointers(b));
        const ScatterLamp lamp = lamp_with_scatter(carrier, scene, rc.lamp);
        FieldSolution s = solve(b, ops, scene, lamp.mean.S, lamp.mean.laid_in, rc.solve);
        make_differences(scene, ops, s);
        expect(ref.splits.empty() && ref.ended && ref.rounds.size() == 1,
               "T huge: the rule asks for nothing in round 0");
        expect(same(ref.lamp.mean.S, lamp.mean.S) && same(ref.lamp.dS, lamp.dS),
               "S and dS equal to the bit");
        expect(same(ref.solution.u, s.u) && same(ref.solution.xu, s.xu),
               "u and xu equal to the bit");
        expect(same(ref.solution.d_pos, s.d_pos) && same(ref.solution.d_dir, s.d_dir),
               "D_pos and D_dir equal to the bit");
    }

    void loop_twice(long lines) {
        std::printf("(c) the loop twice, (d) the ledgers on the refined assembly\n");
        std::vector<UnifiedCell> a = room_cells(3), b = room_cells(3);
        const RefineCounts rc = refine_counts(lines, 0.5, 3);
        const Refinement x = refine(a, rc), y = refine(b, rc);
        std::printf("    %zu rounds, %zu leaves split (%zu at an edge), %zu pieces, %d entries\n",
                    x.rounds.size(), x.splits.size(), x.edges.size(),
                    x.scene.faces.pieces.size(), x.scene.faces.entry_count());
        expect(!x.splits.empty(), "the loop splits at T 0.5");
        expect(same(x.splits, y.splits) && same(x.solution.u, y.solution.u) &&
                   same(x.scatter.u, y.scatter.u),
               "two loops: the same splits, u and du to the bit");
        const FieldLedger& l = x.solution.ledger;
        Real worst = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::fabs(l.residual[ch]) /
                                        (l.S[ch] + l.laid_in[ch]));
        }
        Real lamp = 0.0;
        for (const LampLedger& g : x.lamp.ledgers) {
            for (int ch = 0; ch < 3; ++ch) {
                lamp = std::max(lamp, std::fabs(g.emitted[ch] - g.out()[ch]) / g.emitted[ch]);
            }
        }
        std::printf("    solve ledger residual %.2e of the put in; lamp ledgers %.2e\n", worst,
                    lamp);
        expect(worst <= numerics().check_field_ledger, "the solve's ledger closes");
        expect(lamp <= numerics().check_lamp_ledger, "both lamp sides' ledgers close");
    }

    // The edge rule at the end of a loop that ended by itself: no leaf above its tau that
    // is at an edge or descends from one stays below its face's deepest settled level.
    void edge_levels(long lines) {
        std::printf("(e) the edge rule's levels when the loop ends\n");
        std::vector<UnifiedCell> cells = room_cells(3);
        const RefineCounts rc = refine_counts(lines, 1.0, 12);
        const Refinement ref = refine(cells, rc);
        const Interface& itf = ref.scene.faces;
        const RuleLight light{&ref.solution.u, &ref.solution.d_pos, &ref.solution.d_dir,
                              &ref.scatter.d_pos};
        const PieceLight pl = piece_light(itf, light);
        using Key = std::array<int, 7>;
        auto key = [](const PositionPiece& p) {
            return Key{p.cell, p.face, p.iu, p.iv, p.leaf.level, p.leaf.x, p.leaf.y};
        };
        std::map<Key, bool> settled, above;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            if (pl.r[p] < 0.0 || !(rc.e - pl.d[p] > 0.0)) {
                continue;
            }
            const Real tau = TAU_FACTOR * rc.T * rc.T * (rc.e - pl.d[p]);
            const Key k = key(itf.pieces[p]);
            auto [it, fresh] = settled.try_emplace(k, true);
            it->second = it->second && pl.r[p] <= tau;
            above[k] = above[k] || pl.r[p] > tau;
        }
        std::map<std::pair<int, int>, int> deepest;
        for (const auto& [k, ok] : settled) {
            if (ok) {
                auto [it, fresh] = deepest.try_emplace({k[0], k[1]}, k[4]);
                it->second = std::max(it->second, k[4]);
            }
        }
        std::set<Key> edges;
        for (const LeafSplit& l : ref.edges) {
            edges.insert({l.cell, l.face, l.iu, l.iv, l.leaf.level, l.leaf.x, l.leaf.y});
        }
        int held = 0, waiting = 0, below = 0;
        for (const auto& [k, ab] : above) {
            if (!ab) {
                continue;
            }
            bool capped = false;
            for (Key up = k; up[4] >= 0 && !capped; --up[4], up[5] /= 2, up[6] /= 2) {
                capped = edges.count(up) > 0;
            }
            if (!capped) {
                continue;
            }
            const auto d = deepest.find({k[0], k[1]});
            if (d == deepest.end()) {
                waiting += 1;
            } else if (k[4] >= d->second) {
                held += 1;
            } else {
                below += 1;
            }
        }
        std::printf("    %zu rounds, %zu leaves split, %zu found at an edge; leaves above tau at "
                    "an edge: %d at or past their face's settled level, %d on a face with none, "
                    "%d below it; the loop %s\n",
                    ref.rounds.size(), ref.splits.size(), ref.edges.size(), held, waiting,
                    below, ref.ended ? "ended by itself" : "was cut by its rounds");
        expect(ref.ended, "the loop ends by itself on the room at T 1 within 12 rounds");
        expect(below == 0, "no edge leaf above tau stays below its face's settled level");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const long lines = argc > 1 ? std::atol(argv[1]) : 1L << 18;
    const long particles = argc > 2 ? std::atol(argv[2]) : 1L << 16;
    const int batches = argc > 3 ? std::atoi(argv[3]) : 32;
    omp_set_num_threads(8);
    scatter_against_tally(1L << 13, particles, batches);
    bits_without_split(lines);
    loop_twice(lines);
    edge_levels(lines);
    std::printf("%s\n", bad == 0 ? "all ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
