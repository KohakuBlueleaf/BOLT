#include "bolt/backend/frame/correction.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>

#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    FieldSolution corrected_solution(const std::vector<UnifiedCell>& cells, const Operators& ops,
                                     const AssembledScene& scene, const std::vector<Colour>& S,
                                     const std::vector<Colour>& laid_in, const SolveOptions& options,
                                     const EntryRelation* relation, FieldSolution first, int order,
                                     StageCost* cost) {
        const auto t0 = std::chrono::steady_clock::now();
        const EntryNumbering& num = scene.numbering;
        FieldSolution solution = std::move(first);
        // The structurally dark unknowns are the first solve's (the correction's sources are numerical
        // and would light everything they reach), except where the correction itself lays light: an
        // unknown it lays light on is lit (its light is not dropped).
        const std::vector<char> dark = solution.dark;
        OpCount multiply_adds = 0, rounds = 0;
        long values = 0;
        // What the corrections lay in all, summed over the targets (a channel mean; printed). The
        // correction moves light between targets, so the sum is zero WHERE the table's first moments of
        // all the targets of a column add to zero; the moments of the sink, of the lost share and of
        // the lines the landing rule continues are laid nowhere, so where a column has those the sum is
        // minus their part: light the correction made or took, booked as FieldLedger::correction.
        Real laid_sum = 0.0, laid_abs = 0.0;
        for (int k = 0; k < order; ++k) {
            std::vector<Colour> source = S;
            std::vector<Colour> laid = laid_in;
            values = 0;
            // The empty space's table at second order (section 4): from the solved out-flux the flux
            // its first moments move between the in-entries, laid on them as an extra source. The
            // empty space's cell has no entries of its own and a callback sees only a cell's own
            // vectors, so this is the table's (the assembled scene's), not a cell's product.
            if (!scene.table.M.empty() &&
                solution.u.size() >= static_cast<std::size_t>(scene.faces.entry_count())) {
                const std::size_t ne = static_cast<std::size_t>(scene.faces.entry_count());
                std::vector<std::array<Real, 3>> flux(ne);
                for (std::size_t e = 0; e < ne; ++e) {
                    flux[e] = {solution.u[e].x, solution.u[e].y, solution.u[e].z};
                }
                const std::vector<std::array<Real, 3>> c =
                    second_order_correction(scene.faces, scene.table, flux, &dark);
                for (std::size_t e = 0; e < ne; ++e) {
                    laid[e] = laid[e] + Colour{c[e][0], c[e][1], c[e][2]};
                }
                values += static_cast<long>(scene.table.M.size());
            }
            for (std::size_t c = 0; c < cells.size() && c < solution.products.size(); ++c) {
                const auto& products = solution.products[c];
                const auto priv = products.find(product::CORRECTION_PRIVATE);
                if (priv != products.end() && c < num.private_first.size() &&
                    !num.private_first[c].empty()) {
                    // The product is by the cell's first private set: never past the unknowns.
                    for (std::size_t l = 0; l < priv->second.size() &&
                                            static_cast<std::size_t>(num.private_first[c][0]) + l < source.size();
                         ++l) {
                        source[static_cast<std::size_t>(num.private_first[c][0]) + l] =
                            source[static_cast<std::size_t>(num.private_first[c][0]) + l] + priv->second[l];
                    }
                    values += static_cast<long>(priv->second.size());
                }
                const auto out = products.find(product::CORRECTION_OUT);
                if (out != products.end() && c < num.out_global.size()) {
                    for (std::size_t o = 0; o < out->second.size() && o < num.out_global[c].size(); ++o) {
                        const std::size_t g = static_cast<std::size_t>(num.out_global[c][o]);
                        source[g] = source[g] + out->second[o];
                    }
                    values += static_cast<long>(out->second.size());
                }
            }
            if (values == 0) {
                break;  // no cell gives a correction: the field is what it was
            }
            std::vector<char> dark_k = dark;
            const auto mean_of = [](const Colour& c) { return (c.x + c.y + c.z) / 3.0; };
            for (std::size_t g = 0; g < source.size() && g < dark_k.size(); ++g) {
                const Real extra = mean_of(source[g] - S[g]) + (g < laid.size() ? mean_of(laid[g] - laid_in[g]) : 0.0);
                laid_sum += extra;
                laid_abs += std::abs(extra);
                if (source[g].x != S[g].x || source[g].y != S[g].y || source[g].z != S[g].z ||
                    (g < laid.size() && (laid[g].x != laid_in[g].x || laid[g].y != laid_in[g].y ||
                                         laid[g].z != laid_in[g].z))) {
                    dark_k[g] = 0;
                }
            }
            // The corrected solve starts from the solution it corrects.
            const std::vector<Colour> start = solution.u;
            SolveOptions with_dark = options;
            with_dark.dark = &dark_k;
            with_dark.initial = &start;
            // What this correction laid, a channel each (the ledger books it as its own line).
            Colour laid_colour{};
            for (std::size_t g = 0; g < source.size(); ++g) {
                laid_colour = laid_colour + (source[g] - S[g]);
                if (g < laid.size()) {
                    laid_colour = laid_colour + (laid[g] - laid_in[g]);
                }
            }
            with_dark.correction = laid_colour;
            // The callbacks read the right-hand side of the sources without the correction.
            with_dark.uncorrected_S = &S;
            with_dark.uncorrected_laid_in = &laid_in;
            solution = solve(cells, ops, scene, source, laid, with_dark, relation);
            multiply_adds += solution.blocks_multiply_adds * solution.rounds;
            rounds += solution.rounds;
        }
        cost->name = "correction";
        cost->when = When::AFTER_LOOP;
        cost->entries = scene.numbering.entry_count;
        cost->rounds = rounds;
        cost->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        cost->matrices = {{"the same solve with the correction as its source (a solve each)",
                           solution.blocks_multiply_adds, rounds, 0}};
        cost->stored = {{"correction sources (private unknowns and out-entries)", values}};
        char note[200];
        std::snprintf(note, sizeof note, "%d corrections, %ld rounds in all; last solve %d rounds", order,
                      static_cast<long>(rounds), solution.rounds);
        cost->note = note;
        {
            char sums[320];
            std::snprintf(sums, sizeof sums, "; the corrections laid %.3e in all (sum over the targets; %.3e in absolute value): zero but for the moments of the sink, the lost share and the continued lines, which are laid nowhere",
                          static_cast<double>(laid_sum), static_cast<double>(laid_abs));
            cost->note += sums;
        }
        (void)multiply_adds;
        return solution;
    }

}  // namespace bolt
