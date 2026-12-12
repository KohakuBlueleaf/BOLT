#include "bolt/backend/lamp/particle_tally.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include "bolt/core/keyed.hpp"
#include "follow.hpp"

namespace bolt {

    namespace {

        // The mean and the standard error of the mean of `batches` values from their sum
        // and sum of squares.
        void finish(const std::vector<Colour>& sum, const std::vector<Colour>& square,
                    int batches, TallyFlux* out) {
            const Real B = static_cast<Real>(batches);
            out->mean.assign(sum.size(), Colour{});
            out->error.assign(sum.size(), Colour{});
            for (std::size_t i = 0; i < sum.size(); ++i) {
                Colour mean{}, error{};
                for (int ch = 0; ch < 3; ++ch) {
                    const Real m = sum[i][ch] / B;
                    const Real var =
                        std::max<Real>(0.0, (square[i][ch] - sum[i][ch] * m) / (B - 1.0));
                    (ch == 0 ? mean.x : ch == 1 ? mean.y : mean.z) = m;
                    (ch == 0 ? error.x : ch == 1 ? error.y : error.z) = std::sqrt(var / B);
                }
                out->mean[i] = mean;
                out->error[i] = error;
            }
        }

    }  // namespace

    ParticleTally particle_tally(const Carrier& carrier, const AssembledScene& scene,
                                 const TallyCounts& counts,
                                 const std::vector<std::vector<int>>& blocks,
                                 const Channels* given_channels) {
        if (counts.batches < 2 || counts.particles < 1 || counts.max_events < 1 ||
            counts.max_steps < 1) {
            throw std::invalid_argument(
                "particle tally: batches (2 or more), particles, max_events and max_steps "
                "are counts of 1 or more");
        }
        if (static_cast<std::size_t>(carrier.count()) != scene.cell_entries.size()) {
            throw std::invalid_argument(
                "particle tally: the scene was assembled from another list of cells");
        }
        const std::size_t entries = static_cast<std::size_t>(scene.numbering.entry_count);
        std::unique_ptr<Channels> own_channels;
        if (!given_channels) {
            own_channels = std::make_unique<Channels>(carrier, scene);
        }
        const Channels& channels = given_channels ? *given_channels : *own_channels;
        std::vector<std::unique_ptr<EntryLocator>> locators(
            static_cast<std::size_t>(carrier.count()));
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (cell.geometry.has_region()) {
                locators[static_cast<std::size_t>(c)] = std::make_unique<EntryLocator>(
                    cell.geometry, scene.cell_entries[static_cast<std::size_t>(c)]);
            }
        }
        for (const std::vector<int>& b : blocks) {
            for (const int e : b) {
                if (e < 0 || static_cast<std::size_t>(e) >= entries) {
                    throw std::invalid_argument("particle tally: a block names an entry "
                                                "out of range");
                }
            }
        }
        // The landing rule's lines (only where some in-entry holds fine content).
        std::unique_ptr<Lander> landing;
        if (counts.share == ShareSetting::NEEDED && counts.fine) {
            bool any = false;
            for (const Real f : *counts.fine) {
                any = any || f > 0.0;
            }
            if (any) {
                landing = std::make_unique<Lander>(carrier, scene, channels);
            }
        }
        const std::vector<lamp_detail::SourcePlan> plans =
            lamp_detail::plan_sources(carrier, counts.particles, 0, nullptr);

        // Sums and sums of squares over the batches, added in the batches' order.
        constexpr int channels_count = 12;
        std::vector<Colour> sum[channels_count], square[channels_count];
        for (int k = 0; k < channels_count; ++k) {
            sum[k].assign(entries, Colour{});
            square[k].assign(entries, Colour{});
        }
        // By block: sums and sums of squares of `before`, `after` and `first`.
        std::vector<Colour> block_sum[channels_count], block_square[channels_count];
        for (int k = 0; k < channels_count; ++k) {
            block_sum[k].assign(blocks.size(), Colour{});
            block_square[k].assign(blocks.size(), Colour{});
        }
        ParticleTally out;
        out.batches = counts.batches;
        std::string error;
#pragma omp parallel
        {
            lamp_detail::TallyArrays arrays;
            LampCounts lc;
            lc.lines = counts.particles;
            lc.direction_side = 0;
            lc.max_events = counts.max_events;
            lc.max_steps = counts.max_steps;
#pragma omp for ordered schedule(dynamic, 1)
            for (int batch = 0; batch < counts.batches; ++batch) {
                arrays.before.assign(entries, Colour{});
                arrays.after.assign(entries, Colour{});
                arrays.first.assign(entries, Colour{});
                arrays.physical.assign(entries, Colour{});
                arrays.world = arrays.miss = arrays.unmapped = Colour{};
                arrays.field.assign(entries, Colour{});
                arrays.ray.assign(entries, Colour{});
                arrays.ff.assign(entries, Colour{});
                arrays.fr.assign(entries, Colour{});
                arrays.rf.assign(entries, Colour{});
                arrays.rr.assign(entries, Colour{});
                arrays.unsplit.assign(entries, Colour{});
                lc.stream = mix64(counts.stream ^ (0x9e3779b97f4a7c15ULL *
                                                   static_cast<std::uint64_t>(batch + 1)));
                lamp_detail::Follower follower(carrier, scene, locators, channels, lc, &arrays);
                follower.set_chosen(counts.by_lines.empty() ? nullptr : &counts.by_lines);
                // Standalone tallies have no builder table. A null table asks
                // the follower for the setting's no-beam share, not a row lookup.
                follower.set_labels(counts.share,
                                    counts.cell_share.r.empty() ? nullptr : &counts.cell_share,
                                    &counts.lamp_share);
                follower.set_landing(landing.get(), counts.fine);
                follower.set_source_carriers(&counts.source_carriers);
                try {
                    for (const lamp_detail::SourcePlan& plan : plans) {
                        for (long k = 0; k < plan.of; ++k) {
                            const Line line = lamp_detail::source_line(
                                carrier.cell(plan.cell), plan, k, 0, lc.stream);
                            follower.follow(
                                plan.cell, line,
                                mix64(mix64(lc.stream ^ static_cast<std::uint64_t>(plan.cell)) ^
                                      static_cast<std::uint64_t>(k)));
                        }
                    }
                } catch (const std::exception& e) {
#pragma omp critical(particle_tally_error)
                    if (error.empty()) {
                        error = e.what();
                    }
                }
#pragma omp ordered
                {
                    std::vector<Colour> total(entries);
                    for (std::size_t i = 0; i < entries; ++i) {
                        total[i] = arrays.before[i] + arrays.after[i];
                    }
                    const std::vector<Colour>* b[channels_count] = {&arrays.before, &arrays.after,
                                                        &arrays.first, &arrays.field,
                                                        &arrays.ray, &total, &arrays.ff,
                                                        &arrays.fr, &arrays.rf, &arrays.rr,
                                                        &arrays.unsplit, &arrays.physical};
                    out.world = out.world + arrays.world;
                    out.miss = out.miss + arrays.miss;
                    out.unmapped = out.unmapped + arrays.unmapped;
                    for (int k = 0; k < channels_count; ++k) {
                        for (std::size_t i = 0; i < entries; ++i) {
                            const Colour v = (*b[k])[i];
                            sum[k][i] = sum[k][i] + v;
                            square[k][i] = square[k][i] + v * v;
                        }
                    }
                    for (int k = 0; k < channels_count; ++k) {
                        for (std::size_t j = 0; j < blocks.size(); ++j) {
                            Colour v{};
                            for (const int e : blocks[j]) {
                                v = v + (*b[k])[static_cast<std::size_t>(e)];
                            }
                            block_sum[k][j] = block_sum[k][j] + v;
                            block_square[k][j] = block_square[k][j] + v * v;
                        }
                    }
                    out.ledger.add(follower.take_ledger());
                }
            }
        }
        if (!error.empty()) {
            throw std::invalid_argument(error);
        }
        finish(sum[0], square[0], counts.batches, &out.before);
        finish(sum[1], square[1], counts.batches, &out.after);
        finish(sum[2], square[2], counts.batches, &out.first_exit);
        finish(sum[3], square[3], counts.batches, &out.field);
        finish(sum[4], square[4], counts.batches, &out.ray);
        finish(sum[5], square[5], counts.batches, &out.total);
        finish(sum[6], square[6], counts.batches, &out.ff);
        finish(sum[7], square[7], counts.batches, &out.fr);
        finish(sum[8], square[8], counts.batches, &out.rf);
        finish(sum[9], square[9], counts.batches, &out.rr);
        finish(sum[10], square[10], counts.batches, &out.unsplit);
        finish(sum[11], square[11], counts.batches, &out.physical);
        finish(block_sum[11], block_square[11], counts.batches, &out.block_physical);
        finish(block_sum[6], block_square[6], counts.batches, &out.block_ff);
        finish(block_sum[7], block_square[7], counts.batches, &out.block_fr);
        finish(block_sum[8], block_square[8], counts.batches, &out.block_rf);
        finish(block_sum[9], block_square[9], counts.batches, &out.block_rr);
        finish(block_sum[10], block_square[10], counts.batches, &out.block_unsplit);
        finish(block_sum[0], block_square[0], counts.batches, &out.block_before);
        finish(block_sum[1], block_square[1], counts.batches, &out.block_after);
        finish(block_sum[2], block_square[2], counts.batches, &out.block_first_exit);
        finish(block_sum[3], block_square[3], counts.batches, &out.block_field);
        finish(block_sum[4], block_square[4], counts.batches, &out.block_ray);
        finish(block_sum[5], block_square[5], counts.batches, &out.block_total);
        return out;
    }

}  // namespace bolt
