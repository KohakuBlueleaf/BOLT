#include "bolt/backend/lamp/lamp_side.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

#include "bolt/core/keyed.hpp"
#include "follow.hpp"

namespace bolt {

    void LampLedger::add(const LampLedger& o) {
        emitted = emitted + o.emitted;
        sink = sink + o.sink;
        absorbed = absorbed + o.absorbed;
        cut = cut + o.cut;
        lost = lost + o.lost;
        s_field = s_field + o.s_field;
        s_rows = s_rows + o.s_rows;
        s_exits = s_exits + o.s_exits;
        laid_in = laid_in + o.laid_in;
        lines += o.lines;
        events += o.events;
        steps += o.steps;
        passes += o.passes;
        cut_by_weight += o.cut_by_weight;
        cut_by_count += o.cut_by_count;
    }

    std::vector<SourceCarrier> source_carriers(const Carrier& carrier, bool field_for_both) {
        std::vector<SourceCarrier> out(static_cast<std::size_t>(carrier.count()),
                                       SourceCarrier::NONE);
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            const bool field = lamp_detail::field_form(cell);
            const bool rays = static_cast<bool>(cell.source.emit) ||
                              static_cast<bool>(cell.source.toward);
            SourceCarrier& k = out[static_cast<std::size_t>(c)];
            if (field && (!rays || field_for_both)) {
                k = SourceCarrier::FIELD;
            } else if (rays) {
                k = SourceCarrier::RAYS;
            }
        }
        return out;
    }

    namespace {

        // The unknown of the assembly's numbering that a vector of a source's field form
        // names; the entries of the cell's own numbering of its IN, OUT or private set.
        std::size_t field_unknown(const AssembledScene& scene, int cell, const SetId& set,
                                  int index) {
            const EntryNumbering& n = scene.numbering;
            int g = -1;
            if (set.kind == SetKind::IN) {
                g = n.in_global.at(static_cast<std::size_t>(cell))
                        .at(static_cast<std::size_t>(index));
            } else if (set.kind == SetKind::OUT) {
                g = n.out_global.at(static_cast<std::size_t>(cell))
                        .at(static_cast<std::size_t>(index));
            } else if (set.kind == SetKind::PRIVATE) {
                if (static_cast<std::size_t>(cell) >= n.private_first.size() ||
                    static_cast<std::size_t>(set.index) >=
                        n.private_first[static_cast<std::size_t>(cell)].size()) {
                    throw std::invalid_argument(
                        "lamp side: a source vector on a private set the scene has not "
                        "numbered (number_private_unknowns)");
                }
                g = n.private_first[static_cast<std::size_t>(cell)]
                                   [static_cast<std::size_t>(set.index)] +
                    index;
            } else {
                throw std::invalid_argument(
                    "lamp side: a source vector is on in-entries, out-entries or a "
                    "private set");
            }
            if (g < 0 || g >= n.unknown_count) {
                throw std::out_of_range("lamp side: a source vector out of range");
            }
            return static_cast<std::size_t>(g);
        }

    }  // namespace

    LampSide lamp_side(const Carrier& carrier, const AssembledScene& scene,
                       const LampCounts& counts) {
        if (counts.lines < 1 || counts.direction_side < 1 || counts.max_events < 1 ||
            counts.max_steps < 1 || counts.channel_length < 0) {
            throw std::invalid_argument(
                "lamp side: lines, direction_side, max_events and max_steps are counts "
                "of 1 or more, channel_length of 0 or more");
        }
        if (static_cast<std::size_t>(carrier.count()) != scene.cell_entries.size()) {
            throw std::invalid_argument(
                "lamp side: the scene was assembled from another list of cells");
        }
        const std::size_t unknowns = static_cast<std::size_t>(scene.numbering.unknown_count);
        LampSide out;
        const std::vector<SourceCarrier> carriers =
            source_carriers(carrier, counts.field_sources);
        out.carriers = carriers;
        out.S.assign(unknowns, Colour{});
        out.laid_in.assign(unknowns, Colour{});

        // A source in the FIELD carrier: its field form is its light, added at once, in the
        // cells' order; its lines are not drawn.
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (carriers[static_cast<std::size_t>(c)] != SourceCarrier::FIELD) {
                continue;
            }
            for (const SourceVector& v : cell.source.field) {
                for (std::size_t i = 0; i < v.values.size(); ++i) {
                    const std::size_t g =
                        field_unknown(scene, c, v.set, static_cast<int>(i));
                    if (v.set.kind == SetKind::IN) {
                        out.laid_in[g] = out.laid_in[g] + v.values[i];
                        out.ledger.laid_in = out.ledger.laid_in + v.values[i];
                    } else {
                        out.S[g] = out.S[g] + v.values[i];
                        out.ledger.s_field = out.ledger.s_field + v.values[i];
                    }
                    out.ledger.emitted = out.ledger.emitted + v.values[i];
                }
            }
        }

        std::vector<std::unique_ptr<EntryLocator>> locators(
            static_cast<std::size_t>(carrier.count()));
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (cell.geometry.has_region()) {
                locators[static_cast<std::size_t>(c)] = std::make_unique<EntryLocator>(
                    cell.geometry, scene.cell_entries[static_cast<std::size_t>(c)]);
            }
        }

        const std::vector<lamp_detail::SourcePlan> plans =
            lamp_detail::plan_sources(carrier, counts.lines, counts.direction_side, &carriers);
        long total = 0;
        for (const lamp_detail::SourcePlan& p : plans) {
            total += p.of;
        }
        const long blocks = (total + lamp_detail::BLOCK_LINES - 1) / lamp_detail::BLOCK_LINES;

        lamp_detail::ChannelMap channel_map;
        Colour landed{};
        std::string error;
#pragma omp parallel
        {
            lamp_detail::Follower follower(carrier, scene, locators, counts);
#pragma omp for ordered schedule(dynamic, 1)
            for (long block = 0; block < blocks; ++block) {
                try {
                    const long end = std::min(total, (block + 1) * lamp_detail::BLOCK_LINES);
                    std::size_t s = 0;
                    for (long g = block * lamp_detail::BLOCK_LINES; g < end; ++g) {
                        while (g >= plans[s].first + plans[s].of) {
                            ++s;
                        }
                        const lamp_detail::SourcePlan& plan = plans[s];
                        const long k = g - plan.first;
                        const Line line = lamp_detail::source_line(
                            carrier.cell(plan.cell), plan, k, counts.direction_side,
                            counts.stream);
                        follower.follow(plan.cell, line,
                                        mix64(mix64(counts.stream ^ static_cast<std::uint64_t>(
                                                                         plan.cell)) ^
                                              static_cast<std::uint64_t>(k)));
                    }
                } catch (const std::exception& e) {
#pragma omp critical(lamp_side_error)
                    if (error.empty()) {
                        error = e.what();
                    }
                }
#pragma omp ordered
                follower.merge_into(&out, &channel_map, &landed);
            }
        }
        if (!error.empty()) {
            throw std::invalid_argument(error);
        }
        // The channels: sequences in the order of their cells, landings by sequence and
        // in-entry (the map's order).
        out.channels.landed = landed;
        for (const auto& [sequence, entries] : channel_map) {
            const int index = static_cast<int>(out.channels.sequences.size());
            out.channels.sequences.push_back(sequence);
            for (const auto& [entry, power] : entries) {
                out.channels.landings.push_back({index, entry, power});
            }
        }
        return out;
    }

    ChannelSummary summarize(const LampChannels& channels) {
        ChannelSummary s;
        s.sequences = static_cast<int>(channels.sequences.size());
        s.power.assign(channels.sequences.size(), 0.0);
        s.entries.assign(channels.sequences.size(), 0);
        for (const LampChannels::Landing& l : channels.landings) {
            const std::size_t k = static_cast<std::size_t>(l.sequence);
            s.power[k] += (l.power.x + l.power.y + l.power.z) / 3.0;
            s.entries[k] += 1;
            s.total += (l.power.x + l.power.y + l.power.z) / 3.0;
        }
        s.landed = (channels.landed.x + channels.landed.y + channels.landed.z) / 3.0;
        s.share = s.landed > 0.0 ? s.total / s.landed : 0.0;
        return s;
    }

}  // namespace bolt
