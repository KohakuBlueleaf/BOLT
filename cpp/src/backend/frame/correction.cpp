#include "bolt/backend/frame/correction.hpp"

#include <chrono>
#include <cstdio>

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
        OpCount multiply_adds = 0, rounds = 0;
        long values = 0;
        for (int k = 0; k < order; ++k) {
            std::vector<Colour> source = S;
            values = 0;
            for (std::size_t c = 0; c < cells.size() && c < solution.products.size(); ++c) {
                const auto& products = solution.products[c];
                const auto priv = products.find(product::CORRECTION_PRIVATE);
                if (priv != products.end() && c < num.private_first.size() &&
                    !num.private_first[c].empty()) {
                    for (std::size_t l = 0; l < priv->second.size(); ++l) {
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
            solution = solve(cells, ops, scene, source, laid_in, options, relation);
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
        (void)multiply_adds;
        return solution;
    }

}  // namespace bolt
