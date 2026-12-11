#include "bolt/earlier/solve/lamp_end.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/earlier/read/estimator.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/geometry/region_index.hpp"
#include "bolt/earlier/read/world.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace {

        constexpr std::uint64_t LAMP_STREAM = 6ULL << 60;
        constexpr std::uint64_t ENV_STREAM = 7ULL << 60;
        constexpr std::uint64_t PURPOSE_DISC_U = 15, PURPOSE_DISC_V = 16;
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
            Colour sink, absorbed, cut, lost, entered;
        };

        // The sphere about the regions' corners: its centre and radius.
        void bounding_sphere(const Scene& s, Vec3* centre, double* radius) {
            Vec3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
            std::vector<Vec3> corners;
            for (const Region& r : s.regions) {
                std::vector<Vec3> mine;
                if (r.is_box()) {
                    for (int k = 0; k < 8; ++k) {
                        Vec3 p = r.centre;
                        for (int a = 0; a < 3; ++a) {
                            p = p + (((k >> a) & 1) ? r.half[a] : -r.half[a]) * r.axis[a];
                        }
                        mine.push_back(p);
                    }
                } else {
                    // A general region: its faces' polygons' corners.
                    for (int f = 0; f < r.face_count(); ++f) {
                        for (const Vec3& p : r.polygon(f)) {
                            mine.push_back(p);
                        }
                    }
                }
                for (const Vec3& p : mine) {
                    corners.push_back(p);
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            *centre = 0.5 * (lo + hi);
            *radius = 0.0;
            for (const Vec3& p : corners) {
                *radius = std::max(*radius, length(p - *centre));
            }
        }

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
                     const std::vector<std::unique_ptr<Cell>>& cells, int lamp_p, int lamp_d,
                     int env_p, int env_d) {
        require_smooth_cells(cells, "the field form of a cell with a sharp surface is not built yet");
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
                    const PathEvent start{PathEvent::SURFACE, it.cell, from, {}};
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

        // The environment's lines.
        le.env_p = env_p;
        le.env_d = env_d;
        le.S_env.assign(n, {});
        const Colour env = scene.environment;
        if (env.x <= 0.0 && env.y <= 0.0 && env.z <= 0.0) {
            return le;
        }
        if (env_p <= 0 || env_d <= 0) {
            throw std::invalid_argument("lamp_end: a scene with an environment needs env_p, "
                                        "env_d >= 1");
        }
        Vec3 centre;
        double R = 0.0;
        bounding_sphere(scene, &centre, &R);
        const RegionIndex index(scene.regions);
        const int dirs = env_d * env_d;
        const double count = static_cast<double>(dirs) * env_p * env_p;
        const Colour w = (PI * R * R * 4.0 * PI / count) * env;
        std::vector<Tally> env_chunks(CHUNKS);
        const int per_dir = (dirs + CHUNKS - 1) / CHUNKS;
#pragma omp parallel
        {
#pragma omp for schedule(dynamic, 1)
            for (int k = 0; k < CHUNKS; ++k) {
                Tally& t = env_chunks[static_cast<std::size_t>(k)];
                t.S.assign(n, {});
                for (int j = k * per_dir; j < std::min(dirs, (k + 1) * per_dir); ++j) {
                    const std::uint64_t dj = static_cast<std::uint64_t>(j);
                    const double cz =
                        1.0 - 2.0 * ((j % env_d) +
                                     keyed_uniform(ENV_STREAM, dj, 0, PURPOSE_SQUARE_U)) /
                                  env_d;
                    const double phi =
                        2.0 * PI *
                        ((j / env_d) + keyed_uniform(ENV_STREAM, dj, 0, PURPOSE_SQUARE_V)) /
                        env_d;
                    const double sz = std::sqrt(std::max(0.0, 1.0 - cz * cz));
                    const Vec3 d{sz * std::cos(phi), sz * std::sin(phi), cz};
                    const Vec3 a = std::abs(d.x) < 0.5 ? Vec3{1.0, 0.0, 0.0}
                                                       : Vec3{0.0, 1.0, 0.0};
                    const Vec3 t1 = normalize(a - dot(a, d) * d), t2 = cross(d, t1);
                    for (int b = 0; b < env_p; ++b) {
                        for (int c = 0; c < env_p; ++c) {
                            const std::uint64_t line = dj * static_cast<std::uint64_t>(env_p) *
                                                           static_cast<std::uint64_t>(env_p) +
                                                       static_cast<std::uint64_t>(c + env_p * b);
                            const double rr =
                                R * std::sqrt((c + keyed_uniform(ENV_STREAM, line, 0,
                                                                 PURPOSE_DISC_U)) /
                                              env_p);
                            const double psi =
                                2.0 * PI *
                                (b + keyed_uniform(ENV_STREAM, line, 0, PURPOSE_DISC_V)) /
                                env_p;
                            const Vec3 o = centre - R * d + (rr * std::cos(psi)) * t1 +
                                           (rr * std::sin(psi)) * t2;
                            RegionExit e;
                            if (index.first_entry(o, d, &e) < 0) {
                                continue;
                            }
                            t.entered = t.entered + w;
                            const PathEvent first = world.trace_camera(o, d);
                            if (first.kind == PathEvent::SINK) {
                                t.sink = t.sink + w;
                            } else if (first.kind == PathEvent::ABSORBED) {
                                t.absorbed = t.absorbed + w;
                            } else {
                                in_first_cell(itf, *cells[static_cast<std::size_t>(first.cell)],
                                              first.cell, first.surface, w, ENV_STREAM, line,
                                              cut, t);
                            }
                        }
                    }
                }
            }
            guard::flush();
        }
        for (const Tally& t : env_chunks) {
            for (std::size_t e = 0; e < n; ++e) {
                le.S_env[e] = le.S_env[e] + t.S[e];
                le.S[e] = le.S[e] + t.S[e];
            }
            le.entered = le.entered + t.entered;
            le.env_sink = le.env_sink + t.sink;
            le.absorbed = le.absorbed + t.absorbed;
            le.cut = le.cut + t.cut;
            le.lost = le.lost + t.lost;
        }
        le.env_lines = static_cast<long>(count);
        return le;
    }

}  // namespace bolt
