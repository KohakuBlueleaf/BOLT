#include "bolt/backend/lamp/lamp_side.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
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

    void LampLedger::add_work(const LampLedger& o) {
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

    int declared_lines_a_entry(const Carrier& carrier, const AssembledScene& scene,
                               const std::vector<std::shared_ptr<const BuiltFieldPart>>& built) {
        double lines = 0.0, columns = 0.0;
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (!cell.geometry.has_region()) {
                continue;
            }
            const std::size_t k = static_cast<std::size_t>(c);
            if (k < built.size() && built[k]) {
                lines += static_cast<double>(built[k]->total_rays);
                columns += static_cast<double>(built[k]->rays.size());
            } else if (cell.declaration.costs.lines_a_entry > 0 && k < scene.cell_entries.size()) {
                const double in = static_cast<double>(scene.cell_entries[k].in_count());
                lines += static_cast<double>(cell.declaration.costs.lines_a_entry) * in;
                columns += in;
            }
        }
        return columns > 0.0 ? std::max(1, static_cast<int>(std::lround(lines / columns))) : 1;
    }

    std::vector<SourceCarrier> source_carriers(const Carrier& carrier, int mode) {
        std::vector<SourceCarrier> out(static_cast<std::size_t>(carrier.count()),
                                       SourceCarrier::NONE);
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            const bool field = lamp_detail::field_form(cell);
            const bool rays = static_cast<bool>(cell.source.emit) ||
                              static_cast<bool>(cell.source.toward);
            SourceCarrier& k = out[static_cast<std::size_t>(c)];
            const bool asks_field = cell.declaration.source == SourceAsks::FIELD;
            const bool take_field =
                mode == SOURCES_FIELD ? field
                : mode == SOURCES_RAYS ? field && !rays
                                       : field && (!rays || asks_field);
            if (take_field) {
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


        // The sky's field form (Source::sky, docs/implementation.md 4.1, 6.6): the flux a sky of
        // radiance L sends into the in-entry i of an exposed side, the integral over its piece and
        // its square of L V_inf cos, V_inf the line from the point against the direction reaching
        // infinity. The empty space's table holds it: the lines of the out-entry rev(i) (the same
        // piece, the reversed square) that leave to infinity are its `sink`, so the flux is
        // L(q) nu(i) sink(rev(i)), with L(q) the sky's mean over the directions of the square the
        // line leaves along (a lattice of SKY_LATTICE x SKY_LATTICE midpoints of the square, the
        // concentric map being uniform in the square). It is laid on the in-entry, as the light of
        // a field-carried source that enters a cell by a face is; no line is drawn.
        constexpr int SKY_LATTICE = 8;

        void lay_sky(const UnifiedCell& cell, const AssembledScene& scene, LampSide* out) {
            const Interface& itf = scene.faces;
            const Real weight = 1.0 / static_cast<Real>(SKY_LATTICE * SKY_LATTICE);
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                const PositionPiece& piece = itf.pieces[p];
                if (itf.parts[static_cast<std::size_t>(piece.part)].shared) {
                    continue;
                }
                const int K = itf.K_of(piece.cell);
                const Frame frame = itf.regions[static_cast<std::size_t>(piece.cell)].frame(piece.face);
                for (int q = 0; q < K * K; ++q) {
                    const int rev = reversed_square(q, K);
                    const int in = itf.entry(static_cast<int>(p), SIDE_IN, q);
                    const Real share =
                        scene.table.sink[static_cast<std::size_t>(itf.entry(static_cast<int>(p), SIDE_OUT, rev))];
                    if (!(share > 0.0)) {
                        continue;
                    }
                    Colour mean{};
                    for (int j = 0; j < SKY_LATTICE; ++j) {
                        for (int i = 0; i < SKY_LATTICE; ++i) {
                            const Vec2 u{Real((rev % K + (i + 0.5) / SKY_LATTICE) / K),
                                         Real((rev / K + (j + 0.5) / SKY_LATTICE) / K)};
                            mean = mean + cell.source.sky(face_square_direction(frame, u, true));
                        }
                    }
                    const Colour flux = (itf.measure(in) * share * weight) * mean;
                    const std::size_t g = static_cast<std::size_t>(in);
                    out->laid_in[g] = out->laid_in[g] + flux;
                    out->ledger.laid_in = out->ledger.laid_in + flux;
                    out->ledger.emitted = out->ledger.emitted + flux;
                }
            }
        }

        // What a pencil's lattice must resolve (6.6, 7.2): the map answers lit or shadow for a
        // lattice cell, so a cell about the size of the pieces the pencil lights leaves the
        // answer unsure only where a silhouette crosses it. Scale free: the cell's area across
        // the lines is the median area of the exposed pieces (the receivers' bins, from the
        // interface), so a PARALLEL pencil over the disc of the scene's sphere needs
        // pi R^2 / A points, a point's sphere 4 pi R^2 / A, a cone its solid angle's share of
        // that (R the scene's half extent), and never fewer than pencil_lattice_side_min^2 points or
        // more than pencil_lattice_side_max^2.
        

        struct PieceScale {
            Real area = 0.0, radius = 0.0;
        };

        PieceScale piece_scale(const AssembledScene& scene) {
            const Interface& itf = scene.faces;
            std::vector<Real> areas;
            Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
            for (const PositionPiece& p : itf.pieces) {
                if (!itf.parts[static_cast<std::size_t>(p.part)].shared && p.area > 0.0) {
                    areas.push_back(p.area);
                }
            }
            for (const Region& r : itf.regions) {
                for (int f = 0; f < r.face_count(); ++f) {
                    for (const Vec3 v : r.polygon(f)) {
                        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
                        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
                    }
                }
            }
            PieceScale out;
            if (!areas.empty()) {
                std::nth_element(areas.begin(), areas.begin() + static_cast<long>(areas.size() / 2),
                                 areas.end());
                out.area = areas[areas.size() / 2];
                out.radius = 0.5 * length(hi - lo);
            }
            return out;
        }

        Real pencil_points_to_resolve(const SourcePencil& sp, const PieceScale& scale) {
            const Real floor_points = numerics().pencil_lattice_side_min * numerics().pencil_lattice_side_min;
            if (!(scale.area > 0.0)) {
                return floor_points;
            }
            const Real r2 = scale.radius * scale.radius;
            Real points = floor_points;
            if (sp.shape == SourcePencil::Shape::PARALLEL) {
                points = PI * sp.radius * sp.radius / scale.area;
            } else if (sp.shape == SourcePencil::Shape::SPHERE) {
                points = 4.0 * PI * r2 / scale.area;
            } else if (sp.shape == SourcePencil::Shape::HEMISPHERE) {
                // The cube's six views hold the whole sphere; half of it is dark.
                points = 4.0 * PI * r2 / scale.area;
            } else {
                points = 2.0 * PI * (1.0 - std::cos(sp.cone_angle)) * r2 / scale.area;
            }
            return std::min(std::max(points, floor_points),
                            numerics().pencil_lattice_side_max * numerics().pencil_lattice_side_max);
        }

        Real channel_mean(Colour c) {
            return (c.x + c.y + c.z) / 3.0;
        }

        // What a lamp end of `n` lines says of the rule's numbers: E_eff of its S, f_S, f_stay.
        // E_eff is (sum S)^2 / sum S^2 less the diagonal of the lines' own weights, which
        // lines of equal weight put into sum S^2: 1 / E_eff = sum S^2 / (sum S)^2 - 1 / (n f_S).
        // False when the lamp end holds nothing to measure, or when it is too small to resolve
        // the entries (E_eff not below the unknowns).
        struct RuleNumbers {
            bool nothing = false, resolved = false;
            Real entries = 0.0, power = 0.0, stay = 0.0;
        };

        RuleNumbers rule_numbers(const LampSide& side, long n) {
            RuleNumbers r;
            const Real emitted = channel_mean(side.ledger.emitted);
            Real sum = 0.0, square = 0.0;
            for (const Colour& c : side.S) {
                const Real v = channel_mean(c);
                sum += v;
                square += v * v;
            }
            if (!(emitted > 0.0) || !(sum > 0.0)) {
                r.nothing = true;
                return r;
            }
            r.power = sum / emitted;
            r.stay = 1.0 - channel_mean(side.ledger.sink) / emitted;
            const Real inverse = square / (sum * sum) - 1.0 / (static_cast<Real>(n) * r.power);
            if (!(r.stay > 0.0)) {
                r.nothing = true;
                return r;
            }
            if (inverse > 0.0 && 1.0 / inverse < static_cast<Real>(side.S.size())) {
                r.entries = 1.0 / inverse;
                r.resolved = true;
            }
            return r;
        }

        // The lamp end with the count the rule gives (counts.lines 0): pilots of doubling size
        // measure E_eff, f_S and f_stay; the lamp end of N = lines_a_entry E_eff / (f_S
        // f_stay) lines is made when no pilot has that many; the work of the pilots is added to
        // the ledger's counts (pilot_lines).
        LampSide lamp_side_by_rule(const Carrier& carrier, const AssembledScene& scene,
                                   const LampCounts& counts, const std::vector<LampPencil>& pencils,
                                   const Channels* channels, const std::vector<Real>* receiver,
                                   const std::vector<Real>* fine) {
            // The channels once for every lamp end of the rule.
            std::unique_ptr<Channels> own_channels;
            if (!channels) {
                own_channels = std::make_unique<Channels>(carrier, scene);
                channels = own_channels.get();
            }
            LampCounts c = counts;
            long n = static_cast<long>(counts.lines_a_entry) * counts.direction_side *
                     counts.direction_side;
            LampLedger work;
            PencilCounts work_maps;
            long pilots = 0;
            for (;;) {
                c.lines = n;
                // A pilot is few lines: its lattice's first meetings are made by lines (a
                // triangle map is not made for a pilot: it costs the same whatever the lattice).
                c.pencil_first = counts.pencil_first == PencilFirst::RASTER ? PencilFirst::LINES
                                                                            : counts.pencil_first;
                LampSide side = lamp_side(carrier, scene, c, pencils, channels, receiver, fine);
                const RuleNumbers r = rule_numbers(side, n);
                // A pilot's maps are by lines; the side returned has its maps by raster when the run
                // asks for raster (nothing is traced twice that the raster gives).
                const auto by_raster = [&](LampSide& made) {
                    if (counts.pencil_first == PencilFirst::RASTER &&
                        c.pencil_first != PencilFirst::RASTER) {
                        work.add_work(made.ledger);
                        work_maps.add(made.map_counts);
                        c.pencil_first = PencilFirst::RASTER;
                        made = lamp_side(carrier, scene, c, pencils, channels);
                    }
                };
                const auto finish = [&](LampSide& made, long asked) {
                    made.ledger.add_work(work);
                    made.map_counts.add(work_maps);
                    made.ledger.pilot_lines = pilots;
                    made.ledger.asked_lines = asked;
                    made.ledger.effective_entries = r.entries;
                    made.ledger.power_share = r.power;
                    made.ledger.stay_share = r.stay;
                };
                if (r.nothing) {
                    by_raster(side);
                    finish(side, n);
                    return side;
                }
                if (r.resolved) {
                    const Real want = static_cast<Real>(counts.lines_a_entry) * r.entries /
                                      (r.power * r.stay);
                    if (static_cast<Real>(n) >= want) {
                        by_raster(side);
                        finish(side, n);
                        return side;
                    }
                    if (static_cast<Real>(n) >= counts.pilot_fraction * want) {
                        work.add_work(side.ledger);
                        work_maps.add(side.map_counts);
                        pilots += side.ledger.lines;
                        c.lines = static_cast<long>(std::ceil(want));
                        c.pencil_first = counts.pencil_first;
                        LampSide made = lamp_side(carrier, scene, c, pencils, channels, receiver, fine);
                        finish(made, c.lines);
                        return made;
                    }
                }
                work.add_work(side.ledger);
                work_maps.add(side.map_counts);
                pilots += side.ledger.lines;
                n *= 2;
            }
        }

    }  // namespace

    LampSide lamp_side(const Carrier& carrier, const AssembledScene& scene,
                       const LampCounts& counts, const std::vector<LampPencil>& pencils,
                       const Channels* given_channels, const std::vector<Real>* receiver,
                       const std::vector<Real>* fine) {
        if (counts.lines == 0 && counts.lines_a_entry >= 1 && counts.direction_side >= 1) {
            return lamp_side_by_rule(carrier, scene, counts, pencils, given_channels, receiver, fine);
        }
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
            if (cell.source.sky) {
                lay_sky(cell, scene, &out);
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
        // The pencils are those given and the cells' own declared ones (a source's
        // `pencils`): a declared pencil takes its lattice from the count (about the lines its
        // share of the power has: a lattice of `size` per view), and its cell draws lines
        // only for the part of its source that is no pencil's.
        std::vector<LampPencil> all_pencils = pencils;
        const PieceScale pieces = piece_scale(scene);
        std::vector<char> covered(static_cast<std::size_t>(carrier.count()), 0);
        std::vector<char> rest_only(static_cast<std::size_t>(carrier.count()), 0);
        if (counts.pencil_first != PencilFirst::OFF) {
            for (const LampPencil& lp : pencils) {
                if (lp.cell >= 0 && lp.cell < carrier.count()) {
                    covered[static_cast<std::size_t>(lp.cell)] = 1;
                }
            }
            Real all_power = 0.0;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (cell.source.emit && carriers[static_cast<std::size_t>(c)] == SourceCarrier::RAYS) {
                    const Colour w = cell.source.bounds.power;
                    all_power += w.x + w.y + w.z;
                }
            }
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (covered[static_cast<std::size_t>(c)] || cell.source.pencils.empty() ||
                    !cell.source.emit || carriers[static_cast<std::size_t>(c)] != SourceCarrier::RAYS) {
                    continue;
                }
                rest_only[static_cast<std::size_t>(c)] = 1;
                for (const SourcePencil& sp : cell.source.pencils) {
                    const Real power = sp.power.x + sp.power.y + sp.power.z;
                    if (!(power > 0.0) || !(all_power > 0.0)) {
                        continue;
                    }
                    LampPencil lp;
                    lp.cell = c;
                    // The pencil is in the cell's frame (5.1); the lamp end's maps are the world's.
                    SourcePencil world = sp;
                    world.origin = cell.placement.to_world(sp.origin);
                    world.centre = cell.placement.to_world(sp.centre);
                    world.axis = cell.placement.to_world_direction(sp.axis);
                    lp.pencil = describe_pencil(
                        world, pencil_size(sp, std::max(static_cast<Real>(counts.lines) * power / all_power,
                                                        pencil_points_to_resolve(sp, pieces))));
                    all_pencils.push_back(std::move(lp));
                }
            }
        }
        const bool use_pencils = counts.pencil_first != PencilFirst::OFF && !all_pencils.empty();
        struct Lattice {
            int cell = 0;
            const PencilDescription* description = nullptr;
            const PencilMap* map = nullptr;
            // The first line index among all the lines, and the lines (lattice points) of
            // each view.
            long first = 0;
            std::vector<long> view_first;
            long points = 0;
            // The factor that makes the lattice's powers sum to the declared power.
            Colour scale{1.0, 1.0, 1.0};
        };
        std::vector<Lattice> lattices;
        if (use_pencils) {
            for (std::size_t q = 0; q < all_pencils.size(); ++q) {
                const LampPencil& lp = all_pencils[q];
                if (lp.cell < 0 || lp.cell >= carrier.count() ||
                    carriers[static_cast<std::size_t>(lp.cell)] != SourceCarrier::RAYS) {
                    throw std::invalid_argument(
                        "lamp side: a pencil names a cell whose source is not in the RAYS "
                        "carrier");
                }
                out.light_maps.push_back({lp.cell, q,
                                          make_map(carrier, make_pencil(lp.pencil),
                                                   counts.pencil_first == PencilFirst::RASTER
                                                       ? PencilMode::RASTER
                                                       : PencilMode::LINES,
                                                   &out.map_counts, true)});
            }
        }
        const std::vector<lamp_detail::SourcePlan> plans = lamp_detail::plan_sources(
            carrier, counts.lines, counts.direction_side, &carriers,
            use_pencils ? &covered : nullptr, use_pencils ? &rest_only : nullptr);
        long total = 0;
        for (const lamp_detail::SourcePlan& p : plans) {
            total += p.of;
        }
        const long ordinary = total;
        for (std::size_t q = 0; q < out.light_maps.size(); ++q) {
            Lattice l;
            l.cell = out.light_maps[q].cell;
            l.description = &all_pencils[out.light_maps[q].pencil].pencil;
            l.map = &out.light_maps[q].map;
            l.first = total;
            l.scale = pencil_power_scale(*l.description, l.map->pencil);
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
                            const Colour raw = pencil_point_power(*l.description, v, i, j);
                            const Colour power{raw.x * l.scale.x, raw.y * l.scale.y, raw.z * l.scale.z};
                            if (!(power.x > 0.0 || power.y > 0.0 || power.z > 0.0)) {
                                // A lattice point that carries no light is no line.
                                continue;
                            }
                            const PencilHit& hit = l.map->at(view, i, j);
                            int hit_cell = hit.kind == PencilHit::Kind::NONE ? -1 : hit.cell;
                            if (hit_cell >= 0 &&
                                !carrier.cell(hit_cell).geometry.has_region()) {
                                hit_cell = -1;
                            }
                            const Real limit = follower.follow_hit(
                                l.cell, power, v.start(i, j), v.direction(i, j), hit_cell,
                                mix64(mix64(counts.stream ^ static_cast<std::uint64_t>(l.cell)) ^
                                      static_cast<std::uint64_t>(k)));
                            if (limit >= 0.0 && view < l.map->crossing_first.size()) {
                                // The faces the line crossed before it met what it met.
                                const std::vector<int>& first = l.map->crossing_first[view];
                                const std::vector<PencilCrossing>& list = l.map->crossing_list[view];
                                const std::size_t point = static_cast<std::size_t>(local);
                                follower.cross_first(list.data() + first[point],
                                                     list.data() + first[point + 1], hit_cell,
                                                     limit, v.direction(i, j), power);
                            }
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
