// Check (docs/implementation.md 6.4): the cells' operators on the assembly's entries.
// (a) The room with every slab RAYS_ONLY (the framework's builder through the ray part):
//     assembled, its operators prepared, and applied: for every cell a weighted input on
//     its in-entries gives an output whose sum is the input less the builder's own
//     losses (energy, to rounding), the output lies on the cell's own out-entries and
//     nowhere else, and single columns (one in-entry of a sample of pieces) do the same.
//     An exact identity: it says the application and the builder's bookkeeping agree.
// (b) A hand-written box with private unknowns (in -> a -> b -> out, b -> b): the
//     application against the formulas of the toy operator written apart from the
//     blocks (IN, OUT and PRIVATE sets mapped to the scene's unknowns), as a SPARSE form
//     and as an APPLY form, the two equal.
// (c) The formats: the toy operator held DENSE and LOW_RANK (the stored operator the mode
//     converts to; the toy's table of a piece is rank 1, exact at tolerance 1e-3) applies
//     as the SPARSE one does, to rounding, and the counts of the operator are those of cost_of; a converted block
//     is passed over when the mask leaves its format out; a block from OUT is refused at
//     prepare; a cell with a region and no operator source is refused.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "fieldsolve_cells.hpp"

using namespace bolt;
using namespace bolt::fieldsolve_cells;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Real worst_channel(Colour a, Colour b, Colour scale) {
        Real w = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            w = std::max(w, std::fabs(a[ch] - b[ch]) / scale[ch]);
        }
        return w;
    }

    Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    }

    // (a)
    void check_room() {
        std::printf("(a) the room, every slab RAYS_ONLY, by the framework's builder\n");
        ArrangementCounts counts;
        counts.n = 4;
        counts.K = 2;
        counts.passage = {2, 2, 8, 1};
        const Arrangement arrangement = make_arrangement("room_rays_only", 8, 8, counts);
        std::vector<UnifiedCell> cells;
        for (const HandmadeCell& h : arrangement.cells) {
            cells.push_back(h.cell);
        }
        const auto t0 = std::chrono::steady_clock::now();
        AssembledScene scene = assemble(cells, 4, 4, 4);
        const Real t_assemble = seconds_since(t0);
        FieldBuildCounts build;
        build.l_p = 3;
        build.l_d = 3;
        build.max_events = 64;
        build.stream = 5;
        const auto t1 = std::chrono::steady_clock::now();
        const Operators ops = prepare_operators(cells, scene, build);
        const Real t_prepare = seconds_since(t1);
        const EntryNumbering& num = scene.numbering;
        std::printf("  cells %zu, entries %d, unknowns %d; builds %ld, cache hits %ld, lines "
                    "%ld, expressed %ld; values in F %ld; assemble %.2f s, prepare %.2f s\n",
                    cells.size(), num.entry_count, num.unknown_count, ops.builds,
                    ops.cache_hits, ops.lines, ops.expressed, apply_count(ops), t_assemble,
                    t_prepare);
        expect(num.unknown_count == num.entry_count && ops.expressed == 0 &&
                   ops.builds + ops.cache_hits == static_cast<long>(cells.size()),
               "every cell's part is the builder's, one build or one cache hit each");

        const Real bar = numerics().check_operator_columns;
        Real worst_sum = 0.0, worst_unit = 0.0, off_cell = 0.0;
        long units = 0;
        for (std::size_t u = 0; u < cells.size(); ++u) {
            const FieldLosses& L = *ops.losses[u];
            const std::vector<int>& in = num.in_global[u];
            const std::vector<int>& out = num.out_global[u];
            // A weighted input on the cell's in-entries.
            std::vector<Colour> x(static_cast<std::size_t>(num.unknown_count));
            Colour input{}, expected{};
            for (std::size_t i = 0; i < in.size(); ++i) {
                const Real w = 1.0 + static_cast<Real>((i * 7919) % 13) / 13.0;
                const Colour wc{w, 0.5 * w + 0.25, 2.0 - 0.5 * w};
                x[static_cast<std::size_t>(in[i])] = wc;
                input = input + wc;
                const Colour kept = Colour{1.0, 1.0, 1.0} - L.absorbed[i] - L.cut[i] -
                                    L.lost[i];
                expected = expected + kept * wc;
            }
            const std::vector<Colour> y = apply(ops, scene, x);
            Colour got{};
            std::vector<char> own(y.size(), 0);
            for (const int o : out) {
                got = got + y[static_cast<std::size_t>(o)];
                own[static_cast<std::size_t>(o)] = 1;
            }
            worst_sum = std::max(worst_sum, worst_channel(got, expected, input));
            for (std::size_t k = 0; k < y.size(); ++k) {
                if (!own[k]) {
                    off_cell = std::max(off_cell, std::fabs(y[k].x) + std::fabs(y[k].y) +
                                                      std::fabs(y[k].z));
                }
            }
            // Single columns: the first in-entry of every third piece.
            const CellEntries& e = scene.cell_entries[u];
            for (std::size_t p = 0; p < e.pieces.size(); p += 3) {
                const int i = e.in_group[p].first;
                std::vector<Colour> one(static_cast<std::size_t>(num.unknown_count));
                one[static_cast<std::size_t>(in[static_cast<std::size_t>(i)])] = {1.0, 1.0, 1.0};
                const std::vector<Colour> col = apply(ops, scene, one);
                Colour sum{};
                for (const int o : out) {
                    sum = sum + col[static_cast<std::size_t>(o)];
                }
                const Colour kept = Colour{1.0, 1.0, 1.0} -
                                    L.absorbed[static_cast<std::size_t>(i)] -
                                    L.cut[static_cast<std::size_t>(i)] -
                                    L.lost[static_cast<std::size_t>(i)];
                worst_unit = std::max(worst_unit, worst_channel(sum, kept, {1.0, 1.0, 1.0}));
                ++units;
            }
        }
        std::printf("  weighted sums: worst relative gap %.2e; %ld single columns: worst gap "
                    "%.2e; the largest output off the cell's own out-entries %.2e\n",
                    worst_sum, units, worst_unit, off_cell);
        expect(worst_sum <= bar, "the weighted output sums to the input less the builder's losses");
        expect(worst_unit <= bar, "single columns sum to 1 less the builder's losses");
        expect(off_cell == 0.0, "a cell writes only its own out-entries");
    }

    // (b)
    void check_private() {
        std::printf("(b) a box with private unknowns, SPARSE and APPLY forms\n");
        const int n = 2, K = 2;
        std::vector<Colour> results[2];
        for (const bool as_apply : {false, true}) {
            std::vector<UnifiedCell> cells;
            cells.push_back(box_cell({1.0, 0.5, 0.75}, n, K, {0.0, 0.0, 0.0},
                                     [as_apply](const CellEntries& e) {
                                         return toy_part(e, 2, as_apply);
                                     }));
            AssembledScene scene = assemble(cells, 4, 4, 4);
            const Operators ops = prepare_operators(cells, scene, FieldBuildCounts{});
            const EntryNumbering& num = scene.numbering;
            const CellEntries& e = scene.cell_entries[0];
            std::vector<Colour> x(static_cast<std::size_t>(num.unknown_count));
            std::vector<Colour> x_in(static_cast<std::size_t>(e.in_count())), x_a(3), x_b(2);
            for (int i = 0; i < e.in_count(); ++i) {
                x_in[static_cast<std::size_t>(i)] = {1.0 + 0.01 * i, 2.0 - 0.02 * i, 0.5 + 0.1 * (i % 5)};
                x[static_cast<std::size_t>(num.in_global[0][static_cast<std::size_t>(i)])] =
                    x_in[static_cast<std::size_t>(i)];
            }
            for (int j = 0; j < 3; ++j) {
                x_a[static_cast<std::size_t>(j)] = {0.3 + j, 0.2 * j, 1.0};
                x[static_cast<std::size_t>(num.private_first[0][0] + j)] =
                    x_a[static_cast<std::size_t>(j)];
            }
            for (int j = 0; j < 2; ++j) {
                x_b[static_cast<std::size_t>(j)] = {0.7 - 0.3 * j, 1.5, 0.1 + j};
                x[static_cast<std::size_t>(num.private_first[0][1] + j)] =
                    x_b[static_cast<std::size_t>(j)];
            }
            const std::vector<Colour> y = apply(ops, scene, x);
            const ToyOutput want = toy_expected(e, K, x_in, x_a, x_b);
            Real worst = 0.0, scale = 0.0;
            for (int o = 0; o < e.out_count(); ++o) {
                const Colour g = y[static_cast<std::size_t>(num.out_global[0][static_cast<std::size_t>(o)])];
                worst = std::max(worst, worst_channel(g, want.out[static_cast<std::size_t>(o)], {1.0, 1.0, 1.0}));
                scale = std::max(scale, g.x);
            }
            for (int j = 0; j < 3; ++j) {
                worst = std::max(worst, worst_channel(y[static_cast<std::size_t>(num.private_first[0][0] + j)],
                                                      want.a[static_cast<std::size_t>(j)], {1.0, 1.0, 1.0}));
            }
            for (int j = 0; j < 2; ++j) {
                worst = std::max(worst, worst_channel(y[static_cast<std::size_t>(num.private_first[0][1] + j)],
                                                      want.b[static_cast<std::size_t>(j)], {1.0, 1.0, 1.0}));
            }
            // The in-entries stay zero.
            Real in_part = 0.0;
            for (const int g : num.in_global[0]) {
                in_part = std::max(in_part, std::fabs(y[static_cast<std::size_t>(g)].x));
            }
            std::printf("  %s: unknowns %d (entries %d), worst |y - formulas| %.2e (largest "
                        "output %.3f), y on in-entries %.1e\n",
                        as_apply ? "APPLY " : "SPARSE", num.unknown_count, num.entry_count,
                        worst, scale, in_part);
            expect(num.unknown_count == num.entry_count + 5 && worst <= numerics().check_operator_columns &&
                       in_part == 0.0 && scale > 0.0,
                   std::string(as_apply ? "APPLY" : "SPARSE") + " form equals the toy operator's formulas");
            results[as_apply ? 1 : 0] = y;
        }
        bool same = results[0].size() == results[1].size();
        Real worst = 0.0;
        for (std::size_t k = 0; same && k < results[0].size(); ++k) {
            worst = std::max(worst, std::fabs(results[0][k].x - results[1][k].x) +
                                        std::fabs(results[0][k].y - results[1][k].y) +
                                        std::fabs(results[0][k].z - results[1][k].z));
        }
        expect(same && worst == 0.0, "the APPLY form equals the SPARSE form bit for bit");
    }

    // (c)
    void check_formats() {
        std::printf("(c) formats and refusals\n");
        const int n = 2, K = 2;
        const auto cell_with = [&](SetId from, SetId to) {
            return box_cell({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0},
                            [=](const CellEntries& e) {
                                FieldPart part;
                                part.sets = {{"a", 3, 1}, {"b", 2, 1}};
                                part.blocks.push_back(make_block(
                                    {SetKind::IN, 0}, {SetKind::OUT, 0},
                                    toy_in_out(e, K), e.in_count(), false));
                                // The private sets' blocks (never converted).
                                std::vector<Triplet> via_b;
                                for (int o = 0; o < e.out_group[0].count; ++o) {
                                    via_b.push_back({e.out_group[0].first + o, 0,
                                                     Colour{0.1, 0.1, 0.1}});
                                }
                                part.blocks.push_back(make_block({SetKind::PRIVATE, 1},
                                                                 {SetKind::OUT, 0}, via_b, 2,
                                                                 false));
                                if (from.kind != SetKind::IN || to.kind != SetKind::OUT) {
                                    Block b;
                                    b.from = from;
                                    b.to = to;
                                    b.payload = SparseBlock{};
                                    part.blocks.push_back(b);
                                }
                                return part;
                            });
        };
        // The toy operator's IN -> OUT block in each mode, applied: the same output.
        {
            std::vector<Colour> reference;
            long reference_stored = 0;
            for (const StorageMode mode :
                 {StorageMode{BlockFormat::SPARSE, 0.0}, StorageMode{BlockFormat::DENSE, 0.0},
                  StorageMode{BlockFormat::LOW_RANK, 1e-3}}) {
                std::vector<UnifiedCell> cells{cell_with({SetKind::IN, 0}, {SetKind::OUT, 0})};
                AssembledScene scene = assemble(cells, 4, 4, 4);
                const Operators ops = prepare_operators(cells, scene, FieldBuildCounts{}, mode);
                std::vector<Colour> x(static_cast<std::size_t>(scene.numbering.unknown_count));
                for (std::size_t k = 0; k < x.size(); ++k) {
                    x[k] = {1.0 + 0.01 * static_cast<Real>(k % 7), 2.0, 0.5 + 0.1 * static_cast<Real>(k % 5)};
                }
                const std::vector<Colour> y = apply(ops, scene, x);
                const char* name = mode.format == BlockFormat::SPARSE ? "SPARSE"
                                   : mode.format == BlockFormat::DENSE ? "DENSE" : "LOW_RANK";
                const BlockCost cost = cost_of(*ops.parts[0]);
                std::printf("  %s: stored %ld, multiply-adds %ld (operators: %ld and %ld)\n", name,
                            cost.stored, cost.multiply_adds, stored_count(ops), apply_count(ops));
                bool cost_ok = apply_count(ops) == cost.multiply_adds && stored_count(ops) == cost.stored;
                if (mode.format == BlockFormat::SPARSE) {
                    reference = y;
                    reference_stored = cost.stored;
                    expect(ops.parts[0]->blocks[0].format() == BlockFormat::SPARSE && cost_ok,
                           "SPARSE mode keeps the cell's part and counts it by cost_of");
                    continue;
                }
                Real worst = 0.0, scale = 0.0;
                for (std::size_t k = 0; k < y.size(); ++k) {
                    worst = std::max({worst, std::fabs(y[k].x - reference[k].x),
                                      std::fabs(y[k].y - reference[k].y),
                                      std::fabs(y[k].z - reference[k].z)});
                    scale = std::max(scale, y[k].x);
                }
                expect(ops.parts[0]->blocks[0].format() == mode.format && cost_ok &&
                           (mode.format == BlockFormat::DENSE || cost.stored < reference_stored) &&
                           worst <= numerics().check_operator_columns * scale,
                       std::string(name) + " mode: the toy operator applies as the SPARSE one, to rounding "
                           "(worst difference " + std::to_string(worst) + ", stored " +
                           std::to_string(cost.stored) + " against " + std::to_string(reference_stored) + ")");
                // The mask: the converted block is passed over by a SPARSE-only application.
                const std::vector<Colour> sparse_only = apply(ops, scene, x, FORMAT_SPARSE);
                Real taken = 0.0;
                for (const int g : scene.numbering.out_global[0]) {
                    taken += std::fabs(sparse_only[static_cast<std::size_t>(g)].x);
                }
                expect(taken > 0.0, std::string(name) +
                                        ": a SPARSE-only application leaves the converted block out "
                                        "(the private sets' block still reaches the out-entries)");
            }
        }
        // A block that goes from OUT is refused at prepare, in words.
        {
            std::vector<UnifiedCell> cells{
                cell_with({SetKind::OUT, 0}, {SetKind::OUT, 0})};
            AssembledScene scene = assemble(cells, 4, 4, 4);
            std::string said;
            try {
                prepare_operators(cells, scene, FieldBuildCounts{});
            } catch (const std::invalid_argument& error) {
                said = error.what();
            }
            expect(!said.empty(), "a block from OUT is refused at prepare: " + said);
        }
        // A region with neither `express` nor a ray part is refused.
        {
            std::vector<UnifiedCell> cells{box_cell({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0}, nullptr)};
            AssembledScene scene = assemble(cells, 4, 4, 4);
            std::string said;
            try {
                prepare_operators(cells, scene, FieldBuildCounts{});
            } catch (const std::invalid_argument& error) {
                said = error.what();
            }
            expect(!said.empty(), "a region with no source of an operator is refused: " + said);
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    check_room();
    check_private();
    check_formats();
    std::printf("fieldsolve_operators: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
