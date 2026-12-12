#include "bolt/backend/lamp/kept_relation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/unified/locate.hpp"
#include "bolt/core/numerics.hpp"
#include "follow.hpp"

namespace bolt {

    namespace {

        constexpr std::uint64_t KEPT_STREAM = 5ULL << 60;
        constexpr std::uint64_t PURPOSE_POSITION_U = 11, PURPOSE_POSITION_V = 12;
        constexpr std::uint64_t PURPOSE_SQUARE_U = 13, PURPOSE_SQUARE_V = 14;

        // The builder's own measure of an entry's lines (unified/build_field.cpp: its pieces
        // are private there, this is the same rule): a piece's position is cut into strata
        // (piece_strata below: a count of the entry, not of its polygons), each a share of the piece's area; each
        // stratum has l_d x l_d lines, one in each sub-square of the entry's square, each
        // with its own position in its stratum and direction in its sub-square.
        struct Stratum {
            Vec2 a, b, c;
            int x = 0, y = 0, k = 1;
            Real weight = 0.0;
            // A stratum of equal area cut along a piece's fan (k = 0): its number among
            // the `of` strata of the piece.
            int s = 0, of = 0;
        };

        // One fan triangle of a piece, with the area before it along the fan.
        struct FanTriangle {
            Vec2 a, b, c;
            Real before = 0.0, area = 0.0;
        };

        Vec2 triangle_map(Vec2 a, Vec2 b, Vec2 c, Real u, Real v) {
            const Real su = std::sqrt(u);
            return (1.0 - su) * a + (su * (1.0 - v)) * b + (su * v) * c;
        }

        Real grid_cell_area(const FaceGeometry& g) {
            Vec2 lo, hi;
            bounds(g.polygon, lo, hi);
            return (hi.x - lo.x) / g.grid.nu * ((hi.y - lo.y) / g.grid.nv) * g.scale();
        }

        // The strata of a piece's positions. The lines of an in-entry are a count of the
        // entry, not of its polygons: a piece of exactly two fan triangles of equal area
        // (a plain rectangle) has the two triangles, triangle t cut into k_t x k_t
        // sub-cells, k_t = max(1, round(l_p sqrt(A_t / A_cell))), each a stratum of weight
        // A_t / k_t^2. Any other piece has the number of strata that a plain rectangle of
        // its area has, N = 2 max(1, round(l_p sqrt(A / (2 A_cell))))^2, each of the area
        // A / N: the cumulative area along the piece's fan triangles, in their order, cut
        // into N equal intervals (a stratum may lie across several triangles; `fan` is
        // filled for stratum_point). A line takes its position by jittering inside its
        // stratum with numbers of its own: no two lines share a position.
        std::vector<Stratum> piece_strata(const FaceGeometry& g, const EntryPiece& pc,
                                          int l_p, std::vector<FanTriangle>& fan) {
            const Real cell = grid_cell_area(g);
            fan.clear();
            Real total = 0.0;
            for (const Polygon& poly : pc.polygons) {
                for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                    const Vec2 a = poly[0], b = poly[i], c = poly[i + 1];
                    const Real area_t = 0.5 * std::abs(cross(b - a, c - a)) * g.scale();
                    if (area_t == 0.0) {
                        continue;
                    }
                    fan.push_back({a, b, c, total, area_t});
                    total += area_t;
                }
            }
            std::vector<Stratum> out;
            if (fan.size() == 2 &&
                std::abs(fan[0].area - fan[1].area) <=
                    numerics().piece_polygon_sliver * total) {
                for (const FanTriangle& f : fan) {
                    const int k = std::max(1, static_cast<int>(std::lround(
                                                  l_p * std::sqrt(f.area / cell))));
                    const Real w = f.area / (static_cast<Real>(k) * k);
                    for (int y = 0; y < k; ++y) {
                        for (int x = 0; x < k; ++x) {
                            out.push_back({f.a, f.b, f.c, x, y, k, w, 0, 0});
                        }
                    }
                }
                return out;
            }
            if (fan.empty()) {
                return out;
            }
            const int k = std::max(1, static_cast<int>(std::lround(
                                          l_p * std::sqrt(total / (2.0 * cell)))));
            const int n = 2 * k * k;
            for (int s = 0; s < n; ++s) {
                out.push_back({{}, {}, {}, 0, 0, 0, total / n, s, n});
            }
            return out;
        }

        // The point of a stratum jittered by the line's own numbers.
        Vec2 stratum_point(const Stratum& t, const std::vector<FanTriangle>& fan,
                           std::uint64_t stream, std::uint64_t ray) {
            const Real ju = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_U);
            const Real jv = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_V);
            if (t.k > 0) {
                return triangle_map(t.a, t.b, t.c, (t.x + ju) / t.k, (t.y + jv) / t.k);
            }
            // The area along the fan drawn uniformly inside the stratum's interval; in
            // its triangle the fraction f of the triangle's area (the apex strip) and
            // r = sqrt(v) along the strip: uniform over the stratum.
            const Real total = fan.back().before + fan.back().area;
            const Real at = (t.s + ju) * (total / t.of);
            std::size_t i = 0;
            while (i + 1 < fan.size() && at >= fan[i + 1].before) {
                ++i;
            }
            const FanTriangle& f = fan[i];
            const Real fraction = std::min<Real>(1.0, std::max<Real>(0.0, (at - f.before) / f.area));
            const Vec2 far = f.b + fraction * (f.c - f.b);
            return f.a + std::sqrt(jv) * (far - f.a);
        }

    }  // namespace

    EntryRelation kept_relation(const Carrier& carrier, const AssembledScene& scene,
                                const std::vector<char>& by_lines, const KeptCounts& counts,
                                KeptLedger* ledger, const Channels* given_channels) {
        if (counts.l_p < 1 || counts.l_d < 1 || counts.max_events < 1 || counts.max_steps < 1) {
            throw std::invalid_argument(
                "kept relation: l_p, l_d, max_events and max_steps are counts of 1 or more");
        }
        if (static_cast<std::size_t>(carrier.count()) != scene.cell_entries.size() ||
            by_lines.size() != scene.cell_entries.size()) {
            throw std::invalid_argument(
                "kept relation: the cells chosen and the scene are of another list of cells");
        }
        const EntryNumbering& num = scene.numbering;
        const int entries = num.entry_count;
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
            if (by_lines[static_cast<std::size_t>(c)] &&
                (!cell.geometry.has_region() || !cell.rays.present())) {
                throw std::invalid_argument(
                    "kept relation: a cell chosen has no region or no ray part");
            }
        }
        // The chosen in-entries, as (cell, local in-entry): the unit of parallel work.
        struct Work {
            int cell, local;
        };
        std::vector<Work> work;
        for (int c = 0; c < carrier.count(); ++c) {
            if (!by_lines[static_cast<std::size_t>(c)]) {
                continue;
            }
            for (int e = 0; e < scene.cell_entries[static_cast<std::size_t>(c)].in_count(); ++e) {
                work.push_back({c, e});
            }
        }

        LampCounts lc;
        lc.lines = 1;
        lc.direction_side = 1;
        lc.max_events = counts.max_events;
        lc.max_steps = counts.max_steps;
        lc.sequence_length = 0;
        lc.stream = counts.stream;

        const std::size_t n_entries = static_cast<std::size_t>(entries);
        std::vector<std::vector<std::pair<int, Colour>>> rows(n_entries);
        std::vector<Colour> kept(n_entries), lost(n_entries);
        KeptLedger local;
        local.emitted.assign(n_entries, Colour{});
        local.dropped = local.absorbed = local.cut = local.sink = local.lost = local.landed =
            local.laid_in = local.kept = local.emitted;
        long lines_total = 0, answers_total = 0, events_total = 0, passes_total = 0,
             draws_total = 0;
        ChannelCounts channel_total;
        std::string error;
#pragma omp parallel reduction(+ : lines_total, answers_total, events_total, passes_total, draws_total)
        {
            ChannelCounts channel_here;
            lamp_detail::Follower follower(carrier, scene, locators, channels, lc);
            follower.enable_kept(counts.cut_at_exit);
#pragma omp for schedule(dynamic, 1)
            for (long w = 0; w < static_cast<long>(work.size()); ++w) {
                try {
                    const int c = work[static_cast<std::size_t>(w)].cell;
                    const int local_in = work[static_cast<std::size_t>(w)].local;
                    const UnifiedCell& cell = carrier.cell(c);
                    const CellEntries& e = scene.cell_entries[static_cast<std::size_t>(c)];
                    const int K = cell.geometry.K;
                    const int ge = num.in_global[static_cast<std::size_t>(c)]
                                                [static_cast<std::size_t>(local_in)];
                    const EntryRef ref = e.in_ref[static_cast<std::size_t>(local_in)];
                    const EntryPiece& pc = e.pieces[static_cast<std::size_t>(ref.piece)];
                    const FaceGeometry& face =
                        cell.geometry.faces[static_cast<std::size_t>(pc.face)];
                    const Frame frame = face.frame();
                    std::vector<FanTriangle> fan;
                    const std::vector<Stratum> strata = piece_strata(face, pc, counts.l_p, fan);
                    Real total = 0.0;
                    for (const Stratum& s : strata) {
                        total += s.weight;
                    }
                    const std::uint64_t stream = mix64(mix64(KEPT_STREAM ^ counts.stream) ^
                                                       static_cast<std::uint64_t>(ge));
                    const int k = ref.square;
                    std::uint64_t ray = 0;
                    for (const Stratum& s : strata) {
                        const Real each = s.weight / (total * counts.l_d * counts.l_d);
                        for (int b = 0; b < counts.l_d; ++b) {
                            for (int a = 0; a < counts.l_d; ++a, ++ray) {
                                const Vec2 sq{
                                    (k % K + (a + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_U)) /
                                                 counts.l_d) /
                                        K,
                                    (k / K + (b + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_V)) /
                                                 counts.l_d) /
                                        K};
                                follower.follow_enter(c, pc.face, stratum_point(s, fan, stream, ray),
                                                      face_square_direction(frame, sq, false),
                                                      {each, each, each}, mix64(stream ^ ray));
                            }
                        }
                    }
                    const std::size_t g = static_cast<std::size_t>(ge);
                    follower.take_row(&rows[g]);
                    const LampLedger l = follower.take_ledger();
                    kept[g] = follower.take_kept_exit();
                    local.emitted[g] = l.emitted;
                    local.dropped[g] = follower.take_dropped();
                    local.absorbed[g] = l.absorbed;
                    local.cut[g] = l.cut;
                    local.sink[g] = l.sink;
                    local.lost[g] = l.lost;
                    local.laid_in[g] = l.laid_in;
                    local.landed[g] = l.s_exits + l.s_rows;
                    local.kept[g] = kept[g];
                    Colour landed{};
                    for (const auto& [out, v] : rows[g]) {
                        landed = landed + v;
                    }
                    lost[g] = kept[g] - landed;
                    lines_total += l.lines;
                    answers_total += l.steps;
                    events_total += l.events;
                    passes_total += l.passes;
                    draws_total += l.line_draws;
                    channel_here.add(l.channel);
                } catch (const std::exception& ex) {
#pragma omp critical(kept_relation_error)
                    if (error.empty()) {
                        error = ex.what();
                    }
                }
            }
#pragma omp critical(kept_relation_channels)
            channel_total.add(channel_here);
        }
        if (!error.empty()) {
            throw std::invalid_argument(error);
        }
        std::vector<RelationValue> values;
        for (std::size_t g = 0; g < n_entries; ++g) {
            for (const auto& [out, v] : rows[g]) {
                values.push_back({static_cast<int>(g), out, v});
            }
        }
        RelationMaking made;
        made.lines = lines_total;
        made.segments = answers_total;
        made.answers = answers_total;
        local.lines = lines_total;
        local.answers = answers_total;
        local.events = events_total;
        local.passes = passes_total;
        local.line_draws = draws_total;
        local.in_entries = static_cast<long>(work.size());
        local.channel = channel_total;
        if (ledger) {
            *ledger = std::move(local);
        }
        return make_relation(entries, num.unknown_count, values, std::move(kept), std::move(lost),
                             by_lines, made);
    }

    namespace {

        // A row of pairs (entry, weight) with each entry once, in increasing entry.
        void gather(std::vector<std::pair<int, Colour>>& row) {
            std::sort(row.begin(), row.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            std::size_t w = 0;
            for (std::size_t i = 0; i < row.size(); ++i) {
                if (w > 0 && row[w - 1].first == row[i].first) {
                    row[w - 1].second = row[w - 1].second + row[i].second;
                } else {
                    row[w++] = row[i];
                }
            }
            row.resize(w);
        }

    }  // namespace

    EntryRelation exit_relation(const Carrier& carrier, const AssembledScene& scene,
                                const Operators& ops, const std::vector<char>& by_lines,
                                const KeptCounts& counts, KeptLedger* ledger,
                                const Channels* given_channels) {
        if (counts.l_p < 1 || counts.l_d < 1 || counts.max_events < 1 || counts.max_steps < 1) {
            throw std::invalid_argument(
                "exit relation: l_p, l_d, max_events and max_steps are counts of 1 or more");
        }
        if (static_cast<std::size_t>(carrier.count()) != scene.cell_entries.size() ||
            by_lines.size() != scene.cell_entries.size() ||
            ops.built.size() != scene.cell_entries.size()) {
            throw std::invalid_argument(
                "exit relation: the cells chosen, the operators and the scene are of another "
                "list of cells");
        }
        const EntryNumbering& num = scene.numbering;
        const std::size_t n_entries = static_cast<std::size_t>(num.entry_count);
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
            if (by_lines[static_cast<std::size_t>(c)] &&
                (!cell.geometry.has_region() || !cell.rays.present())) {
                throw std::invalid_argument(
                    "exit relation: a cell chosen has no region or no ray part");
            }
        }
        // The origins: the chosen in-entries, as (cell, local in-entry, global in-entry).
        struct Origin {
            int cell, local, global;
        };
        std::vector<Origin> origins;
        for (int c = 0; c < carrier.count(); ++c) {
            if (!by_lines[static_cast<std::size_t>(c)]) {
                continue;
            }
            for (int e = 0; e < scene.cell_entries[static_cast<std::size_t>(c)].in_count(); ++e) {
                origins.push_back({c, e,
                                   num.in_global[static_cast<std::size_t>(c)][static_cast<std::size_t>(e)]});
            }
        }
        const std::size_t n_origins = origins.size();

        LampCounts lc;
        lc.lines = 1;
        lc.direction_side = 1;
        lc.max_events = counts.max_events;
        lc.max_steps = counts.max_steps;
        lc.sequence_length = 0;
        lc.stream = counts.stream;

        // By origin: G's row (the field parts landed), the crossings, the ray part that left
        // the origin's cell, its fate, and the records of the stage now being made.
        std::vector<std::vector<std::pair<int, Colour>>> rows(n_origins), crossings(n_origins);
        std::vector<Colour> kept_of(n_origins), absorbed(n_origins), cut(n_origins),
            sink(n_origins), lost_walk(n_origins), laid(n_origins), dropped(n_origins);
        std::vector<std::vector<lamp_detail::ExitRecord>> records(n_origins);
        long lines_total = 0, answers_total = 0;
        std::string error;
        const auto book = [&](std::size_t w, lamp_detail::Follower& follower) {
            follower.take_row(&rows[w], &crossings[w]);
            const LampLedger l = follower.take_ledger();
            absorbed[w] = absorbed[w] + l.absorbed;
            cut[w] = cut[w] + l.cut;
            sink[w] = sink[w] + l.sink;
            lost_walk[w] = lost_walk[w] + l.lost;
            laid[w] = laid[w] + l.laid_in;
            return l.steps;
        };
        // The origins of each cell: [cell_first[c], cell_first[c + 1]) (the origins are in the
        // cells' order). A cell is processed on its own, through all its stages, so that what is
        // held at once is the stopped lines of one cell and not of the scene.
        std::vector<std::size_t> cell_first(static_cast<std::size_t>(carrier.count()) + 1, 0);
        for (const Origin& o : origins) {
            cell_first[static_cast<std::size_t>(o.cell) + 1] += 1;
        }
        for (std::size_t c = 0; c < static_cast<std::size_t>(carrier.count()); ++c) {
            cell_first[c + 1] += cell_first[c];
        }
        const std::vector<std::unique_ptr<SubCells>> sub =
            counts.share == ShareSetting::NEEDED ? lamp_detail::make_sub_cells(carrier, scene)
                                                   : std::vector<std::unique_ptr<SubCells>>{};
        // One parallel region for the whole relation: each thread makes its follower once (its
        // buffers are three colours an unknown), the cells are taken one after another by all
        // threads, each cell's origins shared among them stage by stage, and the stage's shares are
        // made by one thread between two barriers.
        // The landing rule (5.2): where a stopped line lands one step on, and the fine content there.
        std::unique_ptr<Lander> landing;
        if (counts.share == ShareSetting::NEEDED) {
            bool any = false;
            for (const Real f : ops.fine) {
                any = any || f > 0.0;
            }
            if (any) {
                landing = std::make_unique<Lander>(carrier, scene, channels);
            }
        }
        std::vector<lamp_detail::ExitRecord> all;
        std::vector<std::size_t> first;
        std::vector<Real> r;
        bool stage_empty = false;
        int stage_number = 0;
#pragma omp parallel reduction(+ : lines_total, answers_total)
        {
            lamp_detail::Follower follower(carrier, scene, locators, channels, lc);
            follower.enable_kept(false);
            std::vector<lamp_detail::ExitRecord> local;
            follower.record_exits(&local);
            for (int cell_index = 0; cell_index < carrier.count(); ++cell_index) {
                const std::size_t first_origin = cell_first[static_cast<std::size_t>(cell_index)];
                const std::size_t last_origin = cell_first[static_cast<std::size_t>(cell_index) + 1];
                if (first_origin == last_origin) {
                    continue;
                }
                // Stage 0: the builder's exits (the ray part of each carried on), or the lines of
                // an in-entry of a cell the builder did not make.
#pragma omp for schedule(dynamic, 1)
                for (long wi = static_cast<long>(first_origin); wi < static_cast<long>(last_origin); ++wi) {
                    const std::size_t w = static_cast<std::size_t>(wi);
                    try {
                        const Origin& o = origins[w];
                        const BuiltFieldPart* built = ops.built[static_cast<std::size_t>(o.cell)].get();
                        if (built) {
                            const CellEntries& oe = scene.cell_entries[static_cast<std::size_t>(o.cell)];
                            const int in_face =
                                oe.pieces[static_cast<std::size_t>(oe.in_ref[static_cast<std::size_t>(o.local)].piece)].face;
                            for (int k = built->exit_start[static_cast<std::size_t>(o.local)];
                                 k < built->exit_start[static_cast<std::size_t>(o.local) + 1]; ++k) {
                                const BuiltExit& x = built->exits[static_cast<std::size_t>(k)];
                                Real share = x.field_law
                                                 ? ops.shares.at(o.cell, x.out, in_face)
                                                 : ray_share(counts.share, false, nullptr, 0.0);
                                if (x.field_law && static_cast<std::size_t>(o.cell) < ops.exit_fine.size() &&
                                    !ops.exit_fine[static_cast<std::size_t>(o.cell)].empty()) {
                                    // The landing rule: the line goes on whole by the fine content of
                                    // the in-entry it lands on.
                                    const Real f = ops.exit_fine[static_cast<std::size_t>(o.cell)][static_cast<std::size_t>(k)];
                                    share = f + (1.0 - f) * share;
                                }
                                const Colour ray = share * x.weight;
                                if (!(share > 0.0)) {
                                    continue;
                                }
                                kept_of[w] = kept_of[w] + ray;
                                lines_total += 1;
                                follower.follow_exit(follower.built_exit(o.cell, x, in_face), ray);
                            }
                        } else {
                            // The lines of the builder's measure through the cell, as kept_relation.
                            const UnifiedCell& cell = carrier.cell(o.cell);
                            const CellEntries& e = scene.cell_entries[static_cast<std::size_t>(o.cell)];
                            const int K = cell.geometry.K;
                            const EntryRef ref = e.in_ref[static_cast<std::size_t>(o.local)];
                            const EntryPiece& pc = e.pieces[static_cast<std::size_t>(ref.piece)];
                            const FaceGeometry& face = cell.geometry.faces[static_cast<std::size_t>(pc.face)];
                            const Frame frame = face.frame();
                            std::vector<FanTriangle> fan;
                            const std::vector<Stratum> strata = piece_strata(face, pc, counts.l_p, fan);
                            Real total = 0.0;
                            for (const Stratum& st : strata) {
                                total += st.weight;
                            }
                            const std::uint64_t stream = mix64(mix64(KEPT_STREAM ^ counts.stream) ^
                                                               static_cast<std::uint64_t>(o.global));
                            std::uint64_t ray = 0;
                            for (const Stratum& st : strata) {
                                const Real each = st.weight / (total * counts.l_d * counts.l_d);
                                for (int b = 0; b < counts.l_d; ++b) {
                                    for (int a = 0; a < counts.l_d; ++a, ++ray) {
                                        const Vec2 sq{
                                            (ref.square % K + (a + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_U)) /
                                                                  counts.l_d) /
                                                K,
                                            (ref.square / K + (b + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_V)) /
                                                                  counts.l_d) /
                                                K};
                                        lines_total += 1;
                                        follower.follow_enter(o.cell, pc.face, stratum_point(st, fan, stream, ray),
                                                              face_square_direction(frame, sq, false),
                                                              {each, each, each}, mix64(stream ^ ray));
                                    }
                                }
                            }
                            kept_of[w] = follower.take_kept_exit();
                            dropped[w] = follower.take_dropped();
                        }
                        answers_total += book(w, follower);
                        records[w] = std::move(local);
                        local.clear();
                    } catch (const std::exception& ex) {
#pragma omp critical(exit_relation_error)
                        if (error.empty()) {
                            error = ex.what();
                        }
                    }
                }
                // The stages: every stopped line of the cell is shared by ray_share (the beam: the
                // cell's lines of the stage in an out-entry); the field part lands in G's row of its
                // origin, the ray part goes on.
                for (;;) {
#pragma omp single
                    {
                        stage_number += 1;
                        const bool shared_beams = counts.share == ShareSetting::NEEDED;
                        if (!shared_beams) {
                            // The share is one number: each origin follows its own records, nothing
                            // is gathered.
                            stage_empty = !error.empty();
                            if (!stage_empty) {
                                stage_empty = true;
                                for (std::size_t w = first_origin; w < last_origin && stage_empty; ++w) {
                                    stage_empty = records[w].empty();
                                }
                            }
                        } else {
                            all.clear();
                            first.assign(last_origin - first_origin + 1, 0);
                            for (std::size_t w = first_origin; w < last_origin; ++w) {
                                first[w - first_origin] = all.size();
                                for (lamp_detail::ExitRecord& x : records[w]) {
                                    all.push_back(std::move(x));
                                }
                                std::vector<lamp_detail::ExitRecord>().swap(records[w]);
                            }
                            first[last_origin - first_origin] = all.size();
                            stage_empty = all.empty() || !error.empty();
                            if (!stage_empty) {
                                const std::vector<int> key(all.size(), 0);
                                r = lamp_detail::stage_shares(all, key, counts.share, sub,
                                                              &ops.spread, nullptr, stage_number);
                            }
                        }
                    }
                    if (stage_empty) {
                        break;
                    }
#pragma omp for schedule(dynamic, 1)
                    for (long wi = static_cast<long>(first_origin); wi < static_cast<long>(last_origin); ++wi) {
                        const std::size_t w = static_cast<std::size_t>(wi);
                        const bool shared_beams = counts.share == ShareSetting::NEEDED;
                        std::vector<lamp_detail::ExitRecord> own;
                        if (!shared_beams) {
                            own = std::move(records[w]);
                            records[w].clear();
                        }
                        const std::size_t from = shared_beams ? first[w - first_origin] : 0;
                        const std::size_t to = shared_beams ? first[w - first_origin + 1] : own.size();
                        if (from == to) {
                            continue;
                        }
                        try {
                            const Real constant = ray_share(counts.share, true, nullptr, 0.0);
                            for (std::size_t i = from; i < to; ++i) {
                                const lamp_detail::ExitRecord& rec = shared_beams ? all[i] : own[i];
                                Real share = shared_beams ? r[i] : constant;
                                if (landing) {
                                    const int in = landing->in_entry(rec.p.cell, rec.face, rec.st, rec.p.point,
                                                                     rec.p.direction, rec.p.key);
                                    if (in >= 0) {
                                        const Real f = ops.fine[static_cast<std::size_t>(in)];
                                        share = f + (1.0 - f) * share;
                                    }
                                }
                                const Colour weight = rec.p.weight;
                                if (share < 1.0) {
                                    rows[w].push_back({rec.out, (1.0 - share) * weight});
                                }
                                if (share > 0.0) {
                                    lines_total += 1;
                                    follower.follow_exit(rec, share * weight);
                                }
                            }
                            answers_total += book(w, follower);
                            records[w] = std::move(local);
                            local.clear();
                        } catch (const std::exception& ex) {
#pragma omp critical(exit_relation_error)
                            if (error.empty()) {
                                error = ex.what();
                            }
                        }
                    }
                }
                // The stage counter restarts with the next cell (one thread, between barriers).
#pragma omp single
                stage_number = 0;
            }
        }
        if (!error.empty()) {
            throw std::invalid_argument(error);
        }
        std::vector<RelationValue> values;
        std::vector<Colour> kept(n_entries), lost(n_entries);
        KeptLedger local;
        local.emitted.assign(n_entries, Colour{});
        local.dropped = local.absorbed = local.cut = local.sink = local.lost = local.landed =
            local.laid_in = local.kept = local.emitted;
        EntryRelation made_rel;
        std::vector<int> cross_start(n_entries + 1, 0), cross_entry;
        std::vector<Colour> cross_weight;
        {
            std::vector<std::size_t> order(n_origins);
            for (std::size_t w = 0; w < n_origins; ++w) {
                order[w] = w;
            }
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                return origins[a].global < origins[b].global;
            });
            for (const std::size_t w : order) {
                gather(rows[w]);
                gather(crossings[w]);
            }
            std::size_t next = 0;
            for (std::size_t g = 0; g < n_entries; ++g) {
                cross_start[g] = static_cast<int>(cross_entry.size());
                while (next < order.size() &&
                       static_cast<std::size_t>(origins[order[next]].global) == g) {
                    const std::size_t w = order[next++];
                    Colour landed{};
                    for (const auto& [out, v] : rows[w]) {
                        values.push_back({static_cast<int>(g), out, v});
                        landed = landed + v;
                    }
                    for (const auto& [entry, v] : crossings[w]) {
                        cross_entry.push_back(entry);
                        cross_weight.push_back(v);
                    }
                    kept[g] = kept_of[w];
                    lost[g] = kept_of[w] - landed;
                    local.emitted[g] = kept_of[w] + dropped[w];
                    local.dropped[g] = dropped[w];
                    local.absorbed[g] = absorbed[w];
                    local.cut[g] = cut[w];
                    local.sink[g] = sink[w];
                    local.lost[g] = lost_walk[w];
                    local.laid_in[g] = laid[w];
                    local.landed[g] = landed;
                    local.kept[g] = kept_of[w];
                }
            }
            cross_start[n_entries] = static_cast<int>(cross_entry.size());
        }
        RelationMaking made;
        made.lines = lines_total;
        made.segments = answers_total;
        made.answers = answers_total;
        local.lines = lines_total;
        local.answers = answers_total;
        if (ledger) {
            *ledger = std::move(local);
        }
        EntryRelation relation =
            make_relation(num.entry_count, num.unknown_count, values, std::move(kept),
                          std::move(lost), by_lines, made);
        relation.cross_start = std::move(cross_start);
        relation.cross_entry = std::move(cross_entry);
        relation.cross_weight = std::move(cross_weight);
        return relation;
    }

}  // namespace bolt
