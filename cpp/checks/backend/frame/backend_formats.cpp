// Check (docs/implementation.md 5.1 the storage formats, 6.4): the solve uses the block
// formats. The room and the mirror wall run through the frame with the cells' IN -> OUT
// blocks held SPARSE, DENSE and LOW_RANK at tolerance 1e-1, 1e-2, 1e-3 (the same
// right-hand side: the lamp end does not read the operators' tables).
//  - DENSE against SPARSE: u equal to rounding, the same rounds.
//  - LOW_RANK: the summed difference of u against SPARSE falls with the tolerance; the
//    rounds; every column's sum equal to the SPARSE one's, per channel, to rounding (the
//    truncation creates and loses no light), and the ledger closes to the convergence in
//    every mode, as for SPARSE and DENSE.
//  - The cost of the loop in each mode side by side, as cost_of counts it: stored values and
//    multiply-adds of F, and of a round of T.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/backend/frame/frame.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    struct Mode {
        std::string name;
        StorageMode storage;
    };

    // The column sums of every in-entry (all cells, in the global order of in-entries).
    std::vector<Colour> column_sums(const FrameResult& r) {
        std::vector<Colour> sums;
        const EntryNumbering& num = r.scene().numbering;
        for (std::size_t c = 0; c < r.cells().size(); ++c) {
            if (!r.operators().parts[c]) {
                continue;
            }
            const SparseBlock t = summed_table(*r.operators().parts[c]);
            std::vector<Colour> local(num.in_global[c].size());
            for (std::size_t k = 0; k < t.vals.size(); ++k) {
                local[static_cast<std::size_t>(t.cols[k])] =
                    local[static_cast<std::size_t>(t.cols[k])] + t.vals[k];
            }
            sums.insert(sums.end(), local.begin(), local.end());
        }
        return sums;
    }

    Real relative_difference(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        Real worst = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            Real diff = 0.0, total = 0.0;
            for (std::size_t k = 0; k < a.size(); ++k) {
                diff += std::fabs(a[k][ch] - b[k][ch]);
                total += std::fabs(a[k][ch]);
            }
            worst = std::max(worst, total > 0.0 ? diff / total : Real(0));
        }
        return worst;
    }

    void check_scene(const std::string& name, int n, int K, bool truncation_matters) {
        std::printf("%s (n %d, K %d)\n", name.c_str(), n, K);
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {3, 3, 64, 1};
        counts.handover_m = 8;
        counts.table_s = 4;
        LampCounts lamp;
        lamp.lines = 300000;
        lamp.direction_side = 8;
        lamp.max_events = 64;
        lamp.max_steps = 4096;
        lamp.stream = 5;
        const std::vector<Mode> modes = {
            {"SPARSE", {BlockFormat::SPARSE, 0.0}},
            {"DENSE", {BlockFormat::DENSE, 0.0}},
            {"LOW_RANK 1e-1", {BlockFormat::LOW_RANK, 0.1}},
            {"LOW_RANK 1e-2", {BlockFormat::LOW_RANK, 0.01}},
            {"LOW_RANK 1e-3", {BlockFormat::LOW_RANK, 0.001}},
            {"DENSE, block as SPARSE", {BlockFormat::DENSE, 0.0}}};
        std::vector<FrameResult> runs;
        for (const Mode& m : modes) {
            Arrangement a = make_arrangement(name, 8, 8, counts);
            std::vector<UnifiedCell> cells;
            for (HandmadeCell& h : a.cells) {
                cells.push_back(std::move(h.cell));
            }
            FrameCounts f;
            f.handover_m = counts.handover_m;
            f.table_s = counts.table_s;
            f.builder = counts.passage;
            f.storage = m.storage;
            f.solve.max_rounds = 400;
            if (runs.size() == 5) {
                // The coarse level of the SPARSE run, so that the rounds compare: the
                // block size is chosen by the count of one application of T, which a
                // mode changes.
                f.solve.coarse_block = runs[0].solution().coarse_block;
            }
            runs.push_back(run_frame(std::move(cells), f, standard_stages(lamp)));
        }
        const FrameResult& sparse = runs[0];
        const std::vector<Colour> sparse_sums = column_sums(sparse);
        Real sparse_total = 0.0;
        for (const Colour& c : sparse_sums) {
            sparse_total += mean3(c);
        }
        const auto taken_in_all = [](const FrameResult& r) {
            const FieldLedger& l = r.solution().ledger;
            return mean3(l.absorbed + l.cut + l.lost_in_cell + l.taken);
        };
        std::printf("  %-14s %7s %7s %12s %12s %12s %12s %9s %10s %9s %10s\n", "mode", "rounds",
                    "stored F", "mult-adds F", "mult-adds T", "stored loop", "|u - sparse|",
                    "col sums", "max dcol", "taken", "ledger res.");
        std::vector<Real> diffs;
        for (std::size_t i = 0; i < runs.size(); ++i) {
            const FrameResult& r = runs[i];
            const std::vector<Colour> sums = column_sums(r);
            Real total = 0.0, over = 0.0;
            for (std::size_t k = 0; k < sums.size(); ++k) {
                total += mean3(sums[k]);
                // The largest difference of a column's sum from the SPARSE one's.
                over = std::max({over, std::fabs(sums[k].x - sparse_sums[k].x),
                                 std::fabs(sums[k].y - sparse_sums[k].y),
                                 std::fabs(sums[k].z - sparse_sums[k].z)});
            }
            const FieldSolution& s = r.solution();
            // The loop applies the blocks that stay and G (the chosen cells' KEPT blocks are not applied).
            const EntryRelation& rel = r.products.get<EntryRelation>(product::KEPT_RELATION);
            const Real diff = relative_difference(sparse.solution().u, s.u);
            diffs.push_back(diff);
            const FieldLedger& l = s.ledger;
            const Real residual = mean3(l.residual) / mean3(l.S + l.laid_in);
            const StageCost* loop = nullptr;
            for (const StageCost& c : r.costs) {
                if (c.name == "loop") {
                    loop = &c;
                }
            }
            std::printf("  %-14s %7d %7ld %12ld %12ld %12ld %12.2e %+9.2e %10.2e %9.5f %10.2e\n",
                        modes[i].name.c_str(), s.rounds, stored_count(r.operators()),
                        apply_count(r.operators(), &rel), s.t_count, loop->stored_values, diff,
                        (total - sparse_total) / sparse_total, over, taken_in_all(r), residual);
            expect(std::fabs(residual) <= numerics().check_field_ledger,
                   modes[i].name + ": the ledger of the field closes to the convergence");
            expect(over <= numerics().check_operator_columns,
                   modes[i].name + ": every column's sum is the SPARSE one's to rounding (largest difference " +
                       std::to_string(over) + ")");
            expect(loop->multiply_adds_per_round == s.t_count &&
                       s.t_count >= static_cast<Real>(apply_count(r.operators(), &rel)),
                   modes[i].name + ": the loop row's multiply-adds a round are the operators' count by cost_of");
        }
        expect(runs[5].solution().rounds == sparse.solution().rounds &&
                   diffs[5] <= numerics().check_two_level,
               "DENSE equals SPARSE (the same coarse level): the same rounds and u to rounding");
        std::printf("  the block size of the coarse level by the counts: SPARSE %d (%d unknowns), DENSE %d "
                    "(%d), LOW_RANK 1e-1 %d (%d)\n", sparse.solution().coarse_block,
                    sparse.solution().coarse_unknowns, runs[1].solution().coarse_block,
                    runs[1].solution().coarse_unknowns, runs[2].solution().coarse_block,
                    runs[2].solution().coarse_unknowns);
        if (truncation_matters) {
            // The last two tolerances may leave the same error vs SPARSE, even
            // when that error is not tiny. Compare the solutions themselves.
            const Real change = relative_difference(runs[3].solution().u, runs[4].solution().u);
            std::printf("  LOW_RANK relative differences %.17g %.17g %.17g; last solution change %.17g\n",
                        diffs[2], diffs[3], diffs[4], change);
            expect(diffs[2] > 1e-9 && diffs[3] < diffs[2] &&
                       (diffs[4] <= diffs[3] || change <= numerics().check_same_values),
                   "LOW_RANK: the difference of u from SPARSE falls with the tolerance (1e-1, 1e-2, 1e-3; at rounding it cannot fall further)");
        } else {
            expect(diffs[2] <= numerics().check_two_level,
                   "LOW_RANK: the truncation does not reach u here (the blocks that carry light are rank 1 or a permutation)");
        }
        expect(stored_count(runs[1].operators()) >= stored_count(sparse.operators()),
               "DENSE stores at least what SPARSE stores");
        std::printf("  stored F: dense / sparse %.1f, low rank 1e-1 / sparse %.2f, 1e-2 %.2f, 1e-3 "
                    "%.2f; multiply-adds F: dense / sparse %.1f, low rank 1e-1 / sparse %.2f\n",
                    Real(stored_count(runs[1].operators())) / stored_count(sparse.operators()),
                    Real(stored_count(runs[2].operators())) / stored_count(sparse.operators()),
                    Real(stored_count(runs[3].operators())) / stored_count(sparse.operators()),
                    Real(stored_count(runs[4].operators())) / stored_count(sparse.operators()),
                    Real(apply_count(runs[1].operators())) / apply_count(sparse.operators()),
                    Real(apply_count(runs[2].operators())) / apply_count(sparse.operators()));
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check_scene("room", 4, 4, false);
    // LOW_RANK truncates grouped transport too, even for permutation cells.
    check_scene("mirror_wall", 4, 4, true);
    check_scene("room_fog", 4, 4, true);
    check_scene("room_glossy", 4, 4, true);
    std::printf("backend_formats: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
