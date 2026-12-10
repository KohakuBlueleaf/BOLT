#include "bolt/field/field_form.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <map>

#include "bolt/cells/guard.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/read/estimator.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace {

        constexpr std::uint64_t FIELD_STREAM = 2ULL << 60;
        // What the jitter's numbers decide (event 0 of a ray; the walk's are events >= 1).
        constexpr std::uint64_t PURPOSE_POSITION_U = 11, PURPOSE_POSITION_V = 12;
        constexpr std::uint64_t PURPOSE_SQUARE_U = 13, PURPOSE_SQUARE_V = 14;

        // Where one walk inside a cell ended, as fractions of what it started with.
        struct Fate {
            std::map<int, Colour> f0, f1;  // by out-entry
            Colour absorbed, cut, lost;
        };

        void add(std::map<int, Colour>& m, int k, Colour c) {
            auto [it, fresh] = m.try_emplace(k, c);
            if (!fresh) {
                it->second = it->second + c;
            }
        }

        // The cell's own walk (C-STOCH) from its first event ev, carrying `share`: at a
        // surface event the weight times rho and a direction by the cell's sample with a
        // number keyed by (stream, ray, event); cut after `cut` events (walk_cut).
        // `first_exit`
        // locates a first exit by its point (a walk that starts on an emitter has no face
        // coordinates of its own); later exits by the cell's face coordinates.
        void walk(const Interface& itf, const Cell& cell, int c, CellEvent ev, Vec3 d,
                  Colour share, std::uint64_t stream, std::uint64_t ray, bool first_exit,
                  int cut, Fate& fate) {
            Colour w = share;
            int events = 0;
            while (true) {
                if (ev.kind == CellEvent::EXIT) {
                    const int out =
                        (first_exit && events == 0)
                            ? find_entry_at(itf, c, ev.exit.face, ev.exit.point, d)
                            : find_entry(itf, c, ev.exit.face, ev.exit.st, d);
                    if (out < 0) {
                        fate.lost = fate.lost + w;
                    } else {
                        add(events == 0 ? fate.f0 : fate.f1, out, w);
                    }
                    return;
                }
                if (ev.kind == CellEvent::ABSORBED) {
                    fate.absorbed = fate.absorbed + w;
                    return;
                }
                const Colour kept = w * ev.surface.rho;
                fate.absorbed = fate.absorbed + (w - kept);
                w = kept;
                ++events;
                if (events == cut) {
                    fate.cut = fate.cut + w;
                    return;
                }
                const std::uint64_t e = static_cast<std::uint64_t>(events);
                d = cell.sample(ev.surface,
                                {keyed_uniform(stream, ray, e, PURPOSE_DIRECTION_U),
                                 keyed_uniform(stream, ray, e, PURPOSE_DIRECTION_V)});
                ev = cell.leave(ev.surface, d);
            }
        }

        void append(ColourTriplets& t, int col, const std::map<int, Colour>& m) {
            for (const auto& [row, v] : m) {
                t.rows.push_back(row);
                t.cols.push_back(col);
                t.vals.push_back(v);
            }
        }

        // The key of a piece's rays: its face, grid indices and rank in its grid cell.
        std::uint64_t piece_stream(const Interface& itf, int piece) {
            const PositionPiece& pc = itf.pieces[static_cast<std::size_t>(piece)];
            const int fi = itf.face_index(pc.cell, pc.face);
            const std::vector<int>& here = itf.grid[static_cast<std::size_t>(fi)]
                                                   [static_cast<std::size_t>(
                                                       pc.iu + itf.face_nu[fi] * pc.iv)];
            const auto rank = std::find(here.begin(), here.end(), piece) - here.begin();
            std::uint64_t h = mix64(FIELD_STREAM ^ static_cast<std::uint64_t>(pc.face));
            h = mix64(h ^ static_cast<std::uint64_t>(pc.iu));
            h = mix64(h ^ static_cast<std::uint64_t>(pc.iv));
            return mix64(h ^ static_cast<std::uint64_t>(rank));
        }

        // The area-preserving map of the unit square onto the triangle (a, b, c).
        Vec2 triangle_map(Vec2 a, Vec2 b, Vec2 c, double u, double v) {
            const double su = std::sqrt(u);
            return (1.0 - su) * a + (su * (1.0 - v)) * b + (su * v) * c;
        }

    }  // namespace

    std::vector<WeightedPoint> piece_positions(const Interface& itf, int piece, int l_p,
                                               std::uint64_t stream) {
        const PositionPiece& pc = itf.pieces[static_cast<std::size_t>(piece)];
        const int fi = itf.face_index(pc.cell, pc.face);
        const PlaneCoords plane = itf.plane(pc.cell, pc.face);
        const double scale = length(cross(plane.eu, plane.ev));
        const double grid_area =
            scale / (static_cast<double>(itf.face_nu[fi]) * itf.face_nv[fi]);
        std::vector<WeightedPoint> out;
        std::uint64_t ray = 0;
        for (const Polygon& poly : pc.polygons) {
            for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                const Vec2 a = poly[0], b = poly[i], c = poly[i + 1];
                const double area_t = 0.5 * std::abs(cross(b - a, c - a)) * scale;
                if (area_t == 0.0) {
                    continue;
                }
                const int k = std::max(
                    1, static_cast<int>(std::lround(l_p * std::sqrt(area_t / grid_area))));
                const double w = area_t / (static_cast<double>(k) * k);
                for (int y = 0; y < k; ++y) {
                    for (int x = 0; x < k; ++x, ++ray) {
                        const double u =
                            (x + keyed_uniform(stream, ray, 0, PURPOSE_POSITION_U)) / k;
                        const double v =
                            (y + keyed_uniform(stream, ray, 0, PURPOSE_POSITION_V)) / k;
                        out.push_back({triangle_map(a, b, c, u, v), w});
                    }
                }
            }
        }
        return out;
    }

    FieldForm field_form(const Interface& itf, const std::vector<std::unique_ptr<Cell>>& cells,
                         int l_p, int l_d) {
        require_smooth_cells(cells, "the field form of a cell with a sharp surface is not built yet");
        // The walk's cut (docs/implementation.md 5) from the cells' largest albedo.
        double rho = 0.0;
        for (const auto& cell : cells) {
            rho = std::max(rho, cell->largest_albedo());
        }
        const int cut = walk_cut(rho);
        FieldForm ff;
        ff.l_p = l_p;
        ff.l_d = l_d;
        const int n_entries = itf.entry_count();
        const int n_pieces = static_cast<int>(itf.pieces.size());
        ff.absorbed.assign(static_cast<std::size_t>(n_entries), {});
        ff.cut.assign(static_cast<std::size_t>(n_entries), {});
        ff.lost.assign(static_cast<std::size_t>(n_entries), {});

        // The operator: one column an in-entry.
        std::vector<Fate> fates(static_cast<std::size_t>(n_entries));
        long rays = 0;
        int fewest = INT_MAX, most = 0;
#pragma omp parallel reduction(+ : rays) reduction(min : fewest) reduction(max : most)
        {
#pragma omp for schedule(dynamic, 1)
            for (int p = 0; p < n_pieces; ++p) {
                const PositionPiece& pc = itf.pieces[static_cast<std::size_t>(p)];
                const Cell& cell = *cells[static_cast<std::size_t>(pc.cell)];
                const Frame frame =
                    itf.regions[static_cast<std::size_t>(pc.cell)].face(pc.face).frame();
                const PlaneCoords plane = itf.plane(pc.cell, pc.face);
                const std::uint64_t base = piece_stream(itf, p);
                const std::vector<WeightedPoint> pts = piece_positions(itf, p, l_p, base);
                double total = 0.0;
                for (const WeightedPoint& wp : pts) {
                    total += wp.weight;
                }
                fewest = std::min(fewest, static_cast<int>(pts.size()));
                most = std::max(most, static_cast<int>(pts.size()));
                // The squares of this cell's own K.
                const int K = itf.K_of(pc.cell), KK = K * K;
                for (int k = 0; k < KK; ++k) {
                    const int e = itf.entry(p, SIDE_IN, k);
                    const std::uint64_t stream = mix64(base ^ static_cast<std::uint64_t>(k));
                    Fate& fate = fates[static_cast<std::size_t>(e)];
                    std::uint64_t ray = 0;
                    for (const WeightedPoint& wp : pts) {
                        const Vec3 q = plane.point(wp.st);
                        const double each = wp.weight / (total * l_d * l_d);
                        const Colour share{each, each, each};
                        for (int b = 0; b < l_d; ++b) {
                            for (int a = 0; a < l_d; ++a, ++ray) {
                                const Vec2 s{
                                    (k % K +
                                     (a + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_U)) /
                                         l_d) /
                                        K,
                                    (k / K +
                                     (b + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_V)) /
                                         l_d) /
                                        K};
                                const Vec3 d = face_square_direction(frame, s, false);
                                walk(itf, cell, pc.cell, cell.enter(pc.face, wp.st, q, d), d,
                                     share, stream, ray, false, cut, fate);
                            }
                        }
                    }
                    rays += static_cast<long>(ray);
                }
            }
            guard::flush();
        }
        ff.rays = rays;
        ff.fewest_points = n_pieces > 0 ? fewest : 0;
        ff.most_points = most;
        for (int p = 0; p < n_pieces; ++p) {
            const int KK = itf.squares_of(itf.pieces[static_cast<std::size_t>(p)].cell);
            for (int k = 0; k < KK; ++k) {
                const int e = itf.entry(p, SIDE_IN, k);
                const Fate& f = fates[static_cast<std::size_t>(e)];
                append(ff.F0, e, f.f0);
                append(ff.F1, e, f.f1);
                ff.absorbed[static_cast<std::size_t>(e)] = f.absorbed;
                ff.cut[static_cast<std::size_t>(e)] = f.cut;
                ff.lost[static_cast<std::size_t>(e)] = f.lost;
            }
        }
        return ff;
    }

    ColumnSums column_sums(const Interface& itf, const FieldForm& ff) {
        const std::size_t n = static_cast<std::size_t>(itf.entry_count());
        std::vector<Colour> sum(n);
        ColumnSums out;
        for (const ColourTriplets* t : {&ff.F0, &ff.F1}) {
            for (std::size_t k = 0; k < t->vals.size(); ++k) {
                const std::size_t c = static_cast<std::size_t>(t->cols[k]);
                sum[c] = sum[c] + t->vals[k];
                out.smallest =
                    std::min({out.smallest, t->vals[k].x, t->vals[k].y, t->vals[k].z});
            }
        }
        for (std::size_t e = 0; e < n; ++e) {
            if (itf.entry_side(static_cast<int>(e)) != SIDE_IN) {
                continue;
            }
            out.columns += 1;
            const Colour total = sum[e] + ff.absorbed[e] + ff.cut[e] + ff.lost[e];
            for (int ch = 0; ch < 3; ++ch) {
                out.worst = std::max(out.worst, std::abs(total[ch] - 1.0));
                out.smallest = std::min(out.smallest, ff.absorbed[e][ch]);
                out.cut = std::max(out.cut, ff.cut[e][ch]);
                out.lost = std::max(out.lost, ff.lost[e][ch]);
            }
        }
        return out;
    }

}  // namespace bolt
