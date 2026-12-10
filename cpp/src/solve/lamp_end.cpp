#include "bolt/solve/lamp_end.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "bolt/cells/guard.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/read/estimator.hpp"
#include "bolt/read/world.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace {

        constexpr std::uint64_t LAMP_STREAM = 6ULL << 60;
        constexpr std::uint64_t PURPOSE_POSITION_U = 11, PURPOSE_POSITION_V = 12;
        constexpr std::uint64_t PURPOSE_SQUARE_U = 13, PURPOSE_SQUARE_V = 14;
        // Chunks of points summed apart and added in their order: the sum does not depend on
        // the number of threads.
        constexpr int CHUNKS = 32;

        // A point of an emitter's lattice: where, in the face's coordinates if the emitter
        // lies in a face, and its weight (an area).
        struct LampPoint {
            Vec3 point;
            Vec2 st;
            double weight = 0.0;
        };

        std::vector<LampPoint> emitter_points(const EmitterPolygon& poly, int lamp_p,
                                              std::uint64_t stream) {
            std::vector<LampPoint> out;
            const std::vector<Vec3>& v = poly.vertices;
            const bool in_face = poly.face >= 0;
            std::uint64_t ray = 0;
            for (std::size_t i = 1; i + 1 < v.size(); ++i) {
                const double area_t = 0.5 * length(cross(v[i] - v[0], v[i + 1] - v[0]));
                if (area_t == 0.0) {
                    continue;
                }
                const int k = std::max(
                    1, static_cast<int>(std::lround(lamp_p * std::sqrt(area_t / poly.area))));
                const double w = area_t / (static_cast<double>(k) * k);
                for (int y = 0; y < k; ++y) {
                    for (int x = 0; x < k; ++x, ++ray) {
                        const double u =
                            (x + keyed_uniform(stream, ray, 0, PURPOSE_POSITION_U)) / k;
                        const double t =
                            (y + keyed_uniform(stream, ray, 0, PURPOSE_POSITION_V)) / k;
                        // The area-preserving map of the unit square onto (v0, vi, vi+1).
                        const double su = std::sqrt(u);
                        const double a = 1.0 - su, b = su * (1.0 - t), c = su * t;
                        LampPoint p;
                        p.point = a * v[0] + b * v[i] + c * v[i + 1];
                        if (in_face) {
                            p.st = a * poly.st[0] + b * poly.st[i] + c * poly.st[i + 1];
                        }
                        p.weight = w;
                        out.push_back(p);
                    }
                }
            }
            return out;
        }

        struct Tally {
            std::vector<Colour> S;
            Colour sink, absorbed, cut, lost;
        };

        // The rest of a line from its first surface event `ev` in cell c: c's own walk
        // (C-STOCH) until it leaves c (S at that out-entry) or is absorbed.
        void in_first_cell(const Interface& itf, const Cell& cell, int c, SurfaceEvent at,
                           Colour w, std::uint64_t stream, std::uint64_t line, int cut,
                           Tally& t) {
            for (int events = 1;; ++events) {
                const Colour kept = w * at.rho;
                t.absorbed = t.absorbed + (w - kept);
                w = kept;
                if (events == cut) {
                    t.cut = t.cut + w;
                    return;
                }
                const std::uint64_t e = static_cast<std::uint64_t>(events);
                const Vec3 d =
                    cell.sample(at, {keyed_uniform(stream, line, e, PURPOSE_DIRECTION_U),
                                     keyed_uniform(stream, line, e, PURPOSE_DIRECTION_V)});
                const CellEvent ev = cell.leave(at, d);
                if (ev.kind == CellEvent::ABSORBED) {
                    t.absorbed = t.absorbed + w;
                    return;
                }
                if (ev.kind == CellEvent::EXIT) {
                    const int out = find_entry(itf, c, ev.exit.face, ev.exit.st, d);
                    if (out < 0) {
                        t.lost = t.lost + w;
                    } else {
                        t.S[static_cast<std::size_t>(out)] =
                            t.S[static_cast<std::size_t>(out)] + w;
                    }
                    return;
                }
                at = ev.surface;
            }
        }

    }  // namespace

    LampEnd lamp_end(const Scene& scene, const Interface& itf,
                     std::vector<std::unique_ptr<Cell>> world_cells,
                     const std::vector<std::unique_ptr<Cell>>& cells, int lamp_p, int lamp_d) {
        const World world(scene, std::move(world_cells));
        const int cut = walk_cut(largest_albedo(scene));
        const std::size_t n = static_cast<std::size_t>(itf.entry_count());
        LampEnd le;
        le.lamp_p = lamp_p;
        le.lamp_d = lamp_d;
        le.S.assign(n, {});
        // Every emitter's points, in a fixed order.
        struct Item {
            int cell, emitter, piece;
            EmitterPolygon poly;
            LampPoint p;
            std::uint64_t stream, first_line;
        };
        std::vector<Item> items;
        for (std::size_t c = 0; c < cells.size(); ++c) {
            for (int i = 0; i < cells[c]->emitter_count(); ++i) {
                const EmitterPolygon poly = cells[c]->emitter_polygon(i);
                const int piece = cells[c]->emitter_point(i, {0.5, 0.5}).piece;
                const std::uint64_t stream =
                    mix64(LAMP_STREAM ^ static_cast<std::uint64_t>(i));
                le.emitted = le.emitted + (poly.area * PI) * poly.emitted;
                std::uint64_t line = 0;
                for (const LampPoint& p : emitter_points(poly, lamp_p, stream)) {
                    items.push_back({static_cast<int>(c), i, piece, poly, p, stream, line});
                    line += static_cast<std::uint64_t>(lamp_d) * lamp_d;
                }
            }
        }
        std::vector<Tally> chunks(CHUNKS);
        const std::size_t per = (items.size() + CHUNKS - 1) / CHUNKS;
#pragma omp parallel
        {
#pragma omp for schedule(dynamic, 1)
            for (int k = 0; k < CHUNKS; ++k) {
                Tally& t = chunks[static_cast<std::size_t>(k)];
                t.S.assign(n, {});
                const std::size_t lo = per * static_cast<std::size_t>(k);
                const std::size_t hi = std::min(items.size(), lo + per);
                for (std::size_t j = lo; j < hi; ++j) {
                    const Item& it = items[j];
                    const Cell& cell = *cells[static_cast<std::size_t>(it.cell)];
                    SurfaceEvent from;
                    from.point = it.p.point;
                    from.normal = it.poly.normal;
                    from.emitted = it.poly.emitted;
                    from.piece = it.piece;
                    from.st = it.p.st;
                    const PathEvent start{PathEvent::SURFACE, it.cell, from};
                    const Colour w = (it.p.weight * PI / (static_cast<double>(lamp_d) * lamp_d)) *
                                     it.poly.emitted;
                    std::uint64_t line = it.first_line;
                    for (int b = 0; b < lamp_d; ++b) {
                        for (int a = 0; a < lamp_d; ++a, ++line) {
                            const Vec3 d = cell.sample(
                                from,
                                {(a + keyed_uniform(it.stream, line, 0, PURPOSE_SQUARE_U)) /
                                     lamp_d,
                                 (b + keyed_uniform(it.stream, line, 0, PURPOSE_SQUARE_V)) /
                                     lamp_d});
                            const PathEvent first = world.trace_from(start, d);
                            if (first.kind == PathEvent::SINK) {
                                t.sink = t.sink + w;
                            } else if (first.kind == PathEvent::ABSORBED) {
                                t.absorbed = t.absorbed + w;
                            } else {
                                in_first_cell(itf, *cells[static_cast<std::size_t>(first.cell)],
                                              first.cell, first.surface, w, it.stream,
                                              line, cut, t);
                            }
                        }
                    }
                }
            }
            guard::flush();
        }
        for (const Tally& t : chunks) {
            for (std::size_t e = 0; e < n && !t.S.empty(); ++e) {
                le.S[e] = le.S[e] + t.S[e];
            }
            le.sink = le.sink + t.sink;
            le.absorbed = le.absorbed + t.absorbed;
            le.cut = le.cut + t.cut;
            le.lost = le.lost + t.lost;
        }
        le.lines = static_cast<long>(items.size()) * lamp_d * lamp_d;
        return le;
    }

}  // namespace bolt
