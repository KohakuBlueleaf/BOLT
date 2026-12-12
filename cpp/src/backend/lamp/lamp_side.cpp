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
        entered = entered + o.entered;
        lines += o.lines;
        events += o.events;
        steps += o.steps;
        passes += o.passes;
        cut_by_weight += o.cut_by_weight;
        cut_by_count += o.cut_by_count;
        drawn += o.drawn;
        line_draws += o.line_draws;
        pencil_points += o.pencil_points;
        pencil_fallbacks += o.pencil_fallbacks;
        channel.add(o.channel);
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
                       const LampCounts& counts, const std::vector<LampPencil>& pencils,
                       const Channels* given_channels, const std::vector<Real>* receiver,
                       const std::vector<Real>* fine) {
        if (counts.lines < 1 || counts.direction_side < 1 || counts.max_events < 1 ||
            counts.max_steps < 1 || counts.sequence_length < 0) {
            throw std::invalid_argument(
                "lamp side: lines, direction_side, max_events and max_steps are counts "
                "of 1 or more, sequence_length of 0 or more");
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
        out.crossings.assign(unknowns, Colour{});
        out.shares.setting = counts.share;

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

        // The pencils whose lattice replaces the lines of their cells, and their maps (one
        // made once, here: its own parallelism is the map's).
        const bool use_pencils = counts.pencil_first != PencilFirst::OFF && !pencils.empty();
        std::vector<char> covered(static_cast<std::size_t>(carrier.count()), 0);
        struct Lattice {
            int cell = 0;
            const PencilDescription* description = nullptr;
            const PencilMap* map = nullptr;
            // The first line index among all the lines, and the lines (lattice points) of
            // each view.
            long first = 0;
            std::vector<long> view_first;
            long points = 0;
        };
        std::vector<Lattice> lattices;
        if (use_pencils) {
            for (std::size_t q = 0; q < pencils.size(); ++q) {
                const LampPencil& lp = pencils[q];
                if (lp.cell < 0 || lp.cell >= carrier.count() ||
                    carriers[static_cast<std::size_t>(lp.cell)] != SourceCarrier::RAYS) {
                    throw std::invalid_argument(
                        "lamp side: a pencil names a cell whose source is not in the RAYS "
                        "carrier");
                }
                covered[static_cast<std::size_t>(lp.cell)] = 1;
                out.light_maps.push_back({lp.cell, q,
                                          make_map(carrier, make_pencil(lp.pencil),
                                                   counts.pencil_first == PencilFirst::RASTER
                                                       ? PencilMode::RASTER
                                                       : PencilMode::LINES,
                                                   &out.map_counts)});
            }
        }
        const std::vector<lamp_detail::SourcePlan> plans = lamp_detail::plan_sources(
            carrier, counts.lines, counts.direction_side, &carriers,
            use_pencils ? &covered : nullptr);
        long total = 0;
        for (const lamp_detail::SourcePlan& p : plans) {
            total += p.of;
        }
        const long ordinary = total;
        for (std::size_t q = 0; q < out.light_maps.size(); ++q) {
            Lattice l;
            l.cell = out.light_maps[q].cell;
            l.description = &pencils[out.light_maps[q].pencil].pencil;
            l.map = &out.light_maps[q].map;
            l.first = total;
            for (const PencilView& v : l.map->pencil.views) {
                l.view_first.push_back(l.points);
                l.points += static_cast<long>(v.width) * v.height;
            }
            total += l.points;
            lattices.push_back(std::move(l));
        }
        const long blocks = (total + lamp_detail::BLOCK_LINES - 1) / lamp_detail::BLOCK_LINES;

        lamp_detail::SequenceMap sequence_map;
        Colour landed{};
        std::string error;
        // The lines that leave a cell after a field-law event, stopped there (stage 0: the
        // sources' own lines), in the lines' order.
        std::vector<lamp_detail::ExitRecord> records;
#pragma omp parallel
        {
            lamp_detail::Follower follower(carrier, scene, locators, channels, counts);
            std::vector<lamp_detail::ExitRecord> block_records;
            follower.record_exits(&block_records);
#pragma omp for ordered schedule(dynamic, 1)
            for (long block = 0; block < blocks; ++block) {
                try {
                    const long end = std::min(total, (block + 1) * lamp_detail::BLOCK_LINES);
                    std::size_t s = 0, q = 0;
                    for (long g = block * lamp_detail::BLOCK_LINES; g < end; ++g) {
                        if (g >= ordinary) {
                            // A lattice point of a pencil: its first segment is the map's.
                            while (g >= lattices[q].first + lattices[q].points) {
                                ++q;
                            }
                            const Lattice& l = lattices[q];
                            const long k = g - l.first;
                            std::size_t view = l.view_first.size() - 1;
                            while (l.view_first[view] > k) {
                                --view;
                            }
                            const PencilView& v = l.map->pencil.views[view];
                            const long local = k - l.view_first[view];
                            const int i = static_cast<int>(local % v.width),
                                      j = static_cast<int>(local / v.width);
                            const PencilHit& hit = l.map->at(view, i, j);
                            int hit_cell = hit.kind == PencilHit::Kind::NONE ? -1 : hit.cell;
                            if (hit_cell >= 0 &&
                                !carrier.cell(hit_cell).geometry.has_region()) {
                                hit_cell = -1;
                            }
                            follower.follow_hit(
                                l.cell, pencil_point_power(*l.description, v, i, j),
                                v.start(i, j), v.direction(i, j), hit_cell,
                                mix64(mix64(counts.stream ^ static_cast<std::uint64_t>(l.cell)) ^
                                      static_cast<std::uint64_t>(k)));
                            continue;
                        }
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
                {
                    follower.merge_into(&out, &sequence_map, &landed);
                    for (lamp_detail::ExitRecord& r : block_records) {
                        records.push_back(std::move(r));
                    }
                    block_records.clear();
                }
            }
        }
        if (!error.empty()) {
            throw std::invalid_argument(error);
        }
        // The stages (6.6): every stopped line is shared by ray_share, the beam one source's
        // lines of the stage in an out-entry: (1 - r) w is laid on the out-entry (S), r w goes
        // on as the line to its next exit after a field-law event, the next stage.
        const std::vector<std::unique_ptr<SubCells>> sub =
            counts.share == ShareSetting::NEEDED ? lamp_detail::make_sub_cells(carrier, scene)
                                                   : std::vector<std::unique_ptr<SubCells>>{};
        // The landing rule (5.2): where an exit line lands one step on, and the fine content there.
        std::unique_ptr<Lander> landing;
        if (counts.share == ShareSetting::NEEDED && fine) {
            bool any = false;
            for (const Real f : *fine) {
                any = any || f > 0.0;
            }
            if (any) {
                landing = std::make_unique<Lander>(carrier, scene, channels);
            }
        }
        for (int stage = 0; !records.empty(); ++stage) {
            std::vector<int> key(records.size());
            for (std::size_t i = 0; i < records.size(); ++i) {
                key[i] = records[i].p.source;
            }
            std::vector<Real> r =
                lamp_detail::stage_shares(records, key, counts.share, sub, receiver, &out.shares.r, stage);
            if (landing) {
                // The line goes on whole by the fine content of the in-entry it lands on:
                // r_line = f + (1 - f) r.
                const long records_n = static_cast<long>(records.size());
#pragma omp parallel for schedule(static)
                for (long i = 0; i < records_n; ++i) {
                    const lamp_detail::ExitRecord& x = records[static_cast<std::size_t>(i)];
                    const int in = landing->in_entry(x.p.cell, x.face, x.st, x.p.point, x.p.direction, x.p.key);
                    if (in >= 0) {
                        const Real f = (*fine)[static_cast<std::size_t>(in)];
                        r[static_cast<std::size_t>(i)] = f + (1.0 - f) * r[static_cast<std::size_t>(i)];
                    }
                }
            }
            for (std::size_t i = 0; i < records.size(); ++i) {
                const Colour field = (1.0 - r[i]) * records[i].p.weight;
                const std::size_t g = static_cast<std::size_t>(records[i].out);
                out.S[g] = out.S[g] + field;
                out.ledger.s_exits = out.ledger.s_exits + field;
            }
            std::vector<lamp_detail::ExitRecord> next;
            const long n = static_cast<long>(records.size());
            const long record_blocks = (n + lamp_detail::BLOCK_LINES - 1) / lamp_detail::BLOCK_LINES;
#pragma omp parallel
            {
                lamp_detail::Follower follower(carrier, scene, locators, channels, counts);
                std::vector<lamp_detail::ExitRecord> block_records;
                follower.record_exits(&block_records);
#pragma omp for ordered schedule(dynamic, 1)
                for (long block = 0; block < record_blocks; ++block) {
                    try {
                        const long end = std::min(n, (block + 1) * lamp_detail::BLOCK_LINES);
                        for (long i = block * lamp_detail::BLOCK_LINES; i < end; ++i) {
                            follower.follow_exit(records[static_cast<std::size_t>(i)],
                                                 r[static_cast<std::size_t>(i)] *
                                                     records[static_cast<std::size_t>(i)].p.weight);
                        }
                    } catch (const std::exception& e) {
#pragma omp critical(lamp_side_error)
                        if (error.empty()) {
                            error = e.what();
                        }
                    }
#pragma omp ordered
                    {
                        follower.merge_into(&out, &sequence_map, &landed);
                        for (lamp_detail::ExitRecord& x : block_records) {
                            next.push_back(std::move(x));
                        }
                        block_records.clear();
                    }
                }
            }
            if (!error.empty()) {
                throw std::invalid_argument(error);
            }
            records = std::move(next);
        }
        // The sequences: in the order of their cells, landings by sequence and
        // in-entry (the map's order).
        out.sequences.landed = landed;
        for (const auto& [sequence, entries] : sequence_map) {
            const int index = static_cast<int>(out.sequences.sequences.size());
            out.sequences.sequences.push_back(sequence);
            for (const auto& [entry, power] : entries) {
                out.sequences.landings.push_back({index, entry, power});
            }
        }
        return out;
    }

    SequenceSummary summarize(const LampSequences& sequences) {
        SequenceSummary s;
        s.sequences = static_cast<int>(sequences.sequences.size());
        s.power.assign(sequences.sequences.size(), 0.0);
        s.entries.assign(sequences.sequences.size(), 0);
        for (const LampSequences::Landing& l : sequences.landings) {
            const std::size_t k = static_cast<std::size_t>(l.sequence);
            s.power[k] += (l.power.x + l.power.y + l.power.z) / 3.0;
            s.entries[k] += 1;
            s.total += (l.power.x + l.power.y + l.power.z) / 3.0;
        }
        s.landed = (sequences.landed.x + sequences.landed.y + sequences.landed.z) / 3.0;
        s.share = s.landed > 0.0 ? s.total / s.landed : 0.0;
        return s;
    }

}  // namespace bolt
