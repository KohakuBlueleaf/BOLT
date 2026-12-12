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
        return make_relation(entries, values, std::move(kept), std::move(lost), by_lines, made);
    }

}  // namespace bolt
