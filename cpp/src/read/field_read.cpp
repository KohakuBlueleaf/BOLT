#include "bolt/read/field_read.hpp"

#include <cmath>
#include <limits>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/read/estimator.hpp"

namespace bolt {

    namespace {

        constexpr std::uint64_t LATTICE_STREAM = 5ULL << 60;
        constexpr std::uint64_t PURPOSE_LATTICE_U = 21, PURPOSE_LATTICE_V = 22;
        constexpr std::uint64_t PURPOSE_GATHER_U = 23, PURPOSE_GATHER_V = 24;

    }  // namespace

    FieldReader::FieldReader(const Scene& scene, const Interface& itf,
                             std::vector<std::unique_ptr<Cell>> world_cells,
                             std::vector<std::unique_ptr<Cell>> cells, std::vector<Colour> u,
                             std::vector<Colour> xu, std::vector<double> eps_dir,
                             std::vector<double> eps_pos, int g, double e)
        : scene_(scene),
          itf_(itf),
          world_(scene, std::move(world_cells)),
          cells_(std::move(cells)),
          across_(faces_across(scene.regions)),
          u_(std::move(u)),
          xu_(std::move(xu)),
          eps_dir_(std::move(eps_dir)),
          eps_pos_(std::move(eps_pos)),
          g_(g),
          e_(e) {}

    double FieldReader::b_pos(double t) {
        const double t2 = t * t;
        return 1.0 - std::pow(t2 / (t2 + 0.5), 1.5);
    }

    Colour FieldReader::radiance(const std::vector<Colour>& field, int entry) const {
        return (1.0 / itf_.measure(entry)) * field[static_cast<std::size_t>(entry)];
    }

    Colour FieldReader::direct_lattice(const PathEvent& at, std::uint64_t pixel,
                                       FieldReadStats& stats) const {
        Colour E{};
        const std::uint64_t stream = mix64(LATTICE_STREAM ^ pixel);
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            const Cell& cell = *cells_[c];
            for (int i = 0; i < cell.emitter_count(); ++i) {
                for (int b = 0; b < g_; ++b) {
                    for (int a = 0; a < g_; ++a) {
                        const std::uint64_t k =
                            static_cast<std::uint64_t>(a + g_ * (b + g_ * i)) ^ (c << 40);
                        // The lattice carried into the emitter's solid angle at p
                        // (docs/implementation.md 7): a point carries
                        // Le cos (omega / g^2).
                        const double ju =
                            keyed_uniform(stream, k, 0, PURPOSE_LATTICE_U);
                        const double jv =
                            keyed_uniform(stream, k, 0, PURPOSE_LATTICE_V);
                        const Vec2 u{(a + ju) / g_, (b + jv) / g_};
                        const EmitterPoint ep =
                            cell.emitter_seen(i, at.surface.point, u);
                        if (!(ep.solid_angle > 0.0)) {
                            continue;
                        }
                        const Vec3 wn = ep.direction;
                        const double cos_p = dot(at.surface.normal, wn);
                        if (cos_p <= 0.0) {
                            continue;
                        }
                        stats.shadow_rays += 1;
                        const LightPoint lp{static_cast<int>(c), ep.piece,   ep.point,
                                            ep.normal,           ep.emitted, 0.0,
                                            ep.direction};
                        if (world_.is(world_.trace_from(at, wn), lp)) {
                            const double share =
                                ep.solid_angle / (static_cast<double>(g_) * g_);
                            E = E + (cos_p * share) * ep.emitted;
                        }
                    }
                }
            }
        }
        return E;
    }

    Colour FieldReader::direct_one(const PathEvent& at, std::uint64_t stream,
                                   std::uint64_t sample, int event,
                                   FieldReadStats& stats) const {
        const double area = world_.total_light_area();
        if (area <= 0.0) {
            return {};
        }
        const std::uint64_t e = static_cast<std::uint64_t>(event);
        // A point uniform in its emitter's solid angle at p (docs/implementation.md 7).
        const LightPoint lp =
            world_.light(keyed_uniform(stream, sample, e, PURPOSE_EMITTER),
                         {keyed_uniform(stream, sample, e, PURPOSE_EMITTER_U),
                          keyed_uniform(stream, sample, e, PURPOSE_EMITTER_V)},
                         at.surface.point);
        if (!(lp.weight > 0.0)) {
            return {};
        }
        const Vec3 wn = lp.direction;
        const double cos_p = dot(at.surface.normal, wn);
        if (cos_p <= 0.0) {
            return {};
        }
        stats.shadow_rays += 1;
        if (!world_.is(world_.trace_from(at, wn), lp)) {
            return {};
        }
        return (cos_p * lp.weight) * lp.emitted;
    }

    Colour FieldReader::indirect(const PathEvent& from, Vec3 d, std::uint64_t stream,
                                 std::uint64_t sample, FieldReadStats& stats) const {
        Colour L{}, w{1.0, 1.0, 1.0};
        int cell = from.cell, events = 0;
        Vec3 origin = from.surface.point;
        CellEvent ev = cells_[static_cast<std::size_t>(cell)]->leave(from.surface, d);
        stats.segments += 1;
        // Reads the field at an entry where the boundary between field and rays lets it
        // (section 7): b_pos(t) eps_pos + eps_dir <= e, t the last segment over the square
        // root of the entry's piece's area; e = 0 never reads, e = inf reads at once.
        auto may_read = [&](int entry, Vec3 x) {
            if (entry < 0) {
                stats.unreadable += 1;
                return false;
            }
            if (e_ == 0.0) {
                return false;
            }
            if (std::isinf(e_)) {
                return true;
            }
            const PositionPiece& pc =
                itf_.pieces[static_cast<std::size_t>(itf_.entry_piece(entry))];
            const std::size_t i = static_cast<std::size_t>(entry);
            const double t = length(x - origin) / std::sqrt(pc.area);
            if (b_pos(t) * eps_pos_[i] + eps_dir_[i] <= e_) {
                return true;
            }
            if (stats.refused_dir.empty()) {
                stats.refused_dir.assign(scene_.regions.size(), 0);
                stats.refused_pos.assign(scene_.regions.size(), 0);
            }
            (eps_dir_[i] > e_ ? stats.refused_dir : stats.refused_pos)[static_cast<std::size_t>(
                pc.cell)] += 1;
            return false;
        };
        // After a read, where the scene has an environment, the line goes on as a line to
        // its first surface event or to the sink (4.1): the environment's unreflected light
        // is never in the field.
        const Colour env = scene_.environment;
        const bool has_env = env.x > 0.0 || env.y > 0.0 || env.z > 0.0;
        bool tail = false;
        while (true) {
            if (ev.kind == CellEvent::ABSORBED) {
                stats.absorbed += 1;
                return L;
            }
            if (ev.kind == CellEvent::SURFACE && tail) {
                return L;
            }
            if (ev.kind == CellEvent::SURFACE) {
                const PathEvent at{PathEvent::SURFACE, cell, ev.surface};
                ++events;
                stats.events += 1;
                L = L + (1.0 / PI) * (w * ev.surface.rho *
                                      direct_one(at, stream, sample, events, stats));
                w = w * ev.surface.rho;
                // p is the path's event 0: a path has world_.cut() events in all.
                if (events == world_.cut() - 1) {
                    stats.cuts += 1;
                    return L;
                }
                const std::uint64_t k = static_cast<std::uint64_t>(events);
                d = cells_[static_cast<std::size_t>(cell)]->sample(
                    ev.surface, {keyed_uniform(stream, sample, k, PURPOSE_DIRECTION_U),
                                 keyed_uniform(stream, sample, k, PURPOSE_DIRECTION_V)});
                origin = ev.surface.point;
                ev = cells_[static_cast<std::size_t>(cell)]->leave(ev.surface, d);
                stats.segments += 1;
                continue;
            }
            // An exit of `cell`: the light arriving along -d is the cell's in-light there.
            const Vec3 x = ev.exit.point;
            if (!tail) {
                const int in = find_entry(itf_, cell, ev.exit.face, ev.exit.st, -1.0 * d);
                if (may_read(in, x)) {
                    stats.reads += 1;
                    L = L + w * radiance(xu_, in);
                    if (!has_env) {
                        return L;
                    }
                    tail = true;
                }
            }
            if (tail) {
                stats.env_crossings += 1;
            }
            int face = -1, held = 0;
            Vec2 st;
            const int next = region_across(scene_.regions, across_, cell, ev.exit.face, x,
                                           &face, &st, &held);
            if (next >= 0) {
                cell = next;
                ev = cells_[static_cast<std::size_t>(cell)]->enter(face, st, x, d);
                continue;
            }
            // Through the empty space to the first region entered, or the sink.
            double best = std::numeric_limits<double>::infinity();
            int hit = -1;
            RegionExit entry, e;
            for (std::size_t r = 0; r < scene_.regions.size(); ++r) {
                if (region_entry(scene_.regions[r], x, d, e) && e.t < best) {
                    best = e.t;
                    hit = static_cast<int>(r);
                    entry = e;
                }
            }
            if (hit < 0) {
                // A line that goes to the sink brings the environment back along itself.
                stats.sinks += 1;
                return L + w * env;
            }
            const Region& reg = scene_.regions[static_cast<std::size_t>(hit)];
            const Vec3 y = region_world(reg, entry.point);
            // The light arriving along -d is the out-light of the region entered.
            if (!tail) {
                const int out = find_entry(itf_, hit, entry.face, entry.st, -1.0 * d);
                if (may_read(out, y)) {
                    stats.reads += 1;
                    L = L + w * radiance(u_, out);
                    if (!has_env) {
                        return L;
                    }
                    tail = true;
                }
            }
            if (tail) {
                stats.env_crossings += 1;
            }
            cell = hit;
            ev = cells_[static_cast<std::size_t>(cell)]->enter(entry.face, entry.st, y, d);
        }
    }

    Colour FieldReader::pixel(int i, int j, Colour* error, FieldReadStats& stats) const {
        const Camera& cam = scene_.camera;
        const std::uint64_t stream =
            static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(cam.width) +
            static_cast<std::uint64_t>(i);
        const PathEvent p = world_.trace_camera(cam.eye, camera_direction(cam, i, j));
        stats.segments += 1;
        if (error) {
            *error = {};
        }
        if (p.kind == PathEvent::SINK) {
            return scene_.environment;
        }
        if (p.kind != PathEvent::SURFACE) {
            return {};
        }
        const SurfaceEvent& at = p.surface;
        const Colour E_dir = direct_lattice(p, stream, stats);
        Colour sum{}, sq{};
        const Cell& cell = *cells_[static_cast<std::size_t>(p.cell)];
        // The lattice of g x g directions, shifted for this pixel by one keyed offset
        // (section 7): the place where lines change from reading to going on is never the
        // same line for a row of pixels.
        const double ou = keyed_uniform(stream, 0, 0, PURPOSE_GATHER_U);
        const double ov = keyed_uniform(stream, 0, 0, PURPOSE_GATHER_V);
        auto shifted = [&](int a, double o) {
            const double x = (a + 0.5) / g_ + o;
            return x - std::floor(x);
        };
        for (int b = 0; b < g_; ++b) {
            for (int a = 0; a < g_; ++a) {
                const std::uint64_t s = static_cast<std::uint64_t>(a + g_ * b);
                const Vec3 d = cell.sample(at, {shifted(a, ou), shifted(b, ov)});
                const Colour Lin = indirect(p, d, stream, s, stats);
                sum = sum + Lin;
                sq = sq + Lin * Lin;
            }
        }
        const double n = static_cast<double>(g_) * g_;
        const Colour mean = (1.0 / n) * sum;
        // E_ind = pi x the mean radiance over directions uniform in projected solid angle.
        const Colour E_ind = PI * mean;
        if (error && n > 1.0) {
            Colour var = (1.0 / n) * sq - mean * mean;
            var = {std::max(0.0, var.x), std::max(0.0, var.y), std::max(0.0, var.z)};
            const Colour sd{std::sqrt(var.x / (n - 1.0)), std::sqrt(var.y / (n - 1.0)),
                            std::sqrt(var.z / (n - 1.0))};
            *error = at.rho * sd;
        }
        return at.emitted + (1.0 / PI) * (at.rho * (E_dir + E_ind));
    }

    Colour FieldReader::pixel_paths(int i, int j, int samples, FieldReadStats& stats) const {
        const Camera& cam = scene_.camera;
        const std::uint64_t stream =
            static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(cam.width) +
            static_cast<std::uint64_t>(i);
        Colour sum{};
        for (int s = 0; s < samples; ++s) {
            const std::uint64_t k = static_cast<std::uint64_t>(s);
            const PathEvent p = world_.trace_camera(cam.eye, camera_direction(cam, i, j));
            if (p.kind == PathEvent::SINK) {
                sum = sum + scene_.environment;
                continue;
            }
            if (p.kind != PathEvent::SURFACE) {
                continue;
            }
            const SurfaceEvent& at = p.surface;
            const Colour E_dir = direct_one(p, stream, k, 0, stats);
            const Vec3 d = cells_[static_cast<std::size_t>(p.cell)]->sample(
                at, {keyed_uniform(stream, k, 0, PURPOSE_DIRECTION_U),
                     keyed_uniform(stream, k, 0, PURPOSE_DIRECTION_V)});
            const Colour Lin = indirect(p, d, stream, k, stats);
            sum = sum + at.emitted + (1.0 / PI) * (at.rho * E_dir) + at.rho * Lin;
        }
        return (1.0 / samples) * sum;
    }

}  // namespace bolt
