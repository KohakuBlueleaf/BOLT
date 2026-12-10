#include "bolt/read/control.hpp"

#include <limits>
#include <map>

#include "bolt/cells/guard.hpp"
#include "bolt/cells/ownership.hpp"
#include "bolt/cells/primitive.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace {

        // True if the ray may meet the box [lo, hi] (inclusive; the box is a cull
        // only).
        bool may_meet(Vec3 o, Vec3 d, Vec3 lo, Vec3 hi) {
            double t0 = 0.0, t1 = std::numeric_limits<double>::infinity();
            for (int a = 0; a < 3; ++a) {
                if (d[a] == 0.0) {
                    if (o[a] < lo[a] || o[a] > hi[a]) {
                        return false;
                    }
                    continue;
                }
                double ta = (lo[a] - o[a]) / d[a], tb = (hi[a] - o[a]) / d[a];
                if (ta > tb) {
                    std::swap(ta, tb);
                }
                t0 = std::max(t0, ta);
                t1 = std::min(t1, tb);
            }
            return t0 <= t1;
        }

    }  // namespace

    ControlTracer::ControlTracer(const Scene& scene) : scene_(scene) {
        plane_ = plane_groups(scene);
        // A mesh is culled by runs of CHUNK triangles in index order, each in its box.
        constexpr int CHUNK = 64;
        std::map<std::pair<int, int>, int> group_of_run;
        std::map<int, int> seen_of_mesh;
        for (std::size_t i = 0; i < scene.triangles.size(); ++i) {
            const Triangle& t = scene.triangles[i];
            frame_.push_back(triangle_frame(t.p));
            if (t.mesh >= 0) {
                const int run = seen_of_mesh[t.mesh]++ / CHUNK;
                auto [it, fresh] = group_of_run.try_emplace(
                    {t.mesh, run}, static_cast<int>(groups_.size()));
                if (fresh) {
                    groups_.push_back({t.p[0], t.p[0], {}});
                }
                Group& g = groups_[static_cast<std::size_t>(it->second)];
                g.triangles.push_back(static_cast<int>(i));
                for (const Vec3& p : t.p) {
                    g.lo = {std::min(g.lo.x, p.x), std::min(g.lo.y, p.y),
                            std::min(g.lo.z, p.z)};
                    g.hi = {std::max(g.hi.x, p.x), std::max(g.hi.y, p.y),
                            std::max(g.hi.z, p.z)};
                }
            } else {
                loose_.push_back(static_cast<int>(i));
            }
            guard::touch();
            const Colour e =
                scene.materials[static_cast<std::size_t>(t.material)].emitted;
            if (e.x > 0.0 || e.y > 0.0 || e.z > 0.0) {
                lights_.push_back(static_cast<int>(i));
                const double a = triangle_area(t.p);
                cdf_.push_back(cdf_.empty() ? a : cdf_.back() + a);
            }
        }
        cut_ = walk_cut(largest_albedo(scene));
        // The cull boxes widened by 1e-9 of their size: a cull must never decide a hit.
        for (Group& g : groups_) {
            const double pad = 1e-9 * length(g.hi - g.lo);
            g.lo = g.lo - Vec3{pad, pad, pad};
            g.hi = g.hi + Vec3{pad, pad, pad};
        }
    }

    int ControlTracer::nearest(Vec3 o, Vec3 d, int skip, double& t, bool& back) const {
        t = std::numeric_limits<double>::infinity();
        int hit = -1;
        auto test = [&](int i) {
            if (plane_[static_cast<std::size_t>(i)] == skip) {
                return;
            }
            double ti;
            if (ray_triangle(o, d, scene_.triangles[static_cast<std::size_t>(i)].p,
                             ti) &&
                ti < t) {
                t = ti;
                hit = i;
            }
        };
        for (int i : loose_) {
            test(i);
        }
        for (const Group& g : groups_) {
            if (may_meet(o, d, g.lo, g.hi)) {
                for (int i : g.triangles) {
                    test(i);
                }
            }
        }
        if (hit >= 0) {
            back = dot(d, frame_[static_cast<std::size_t>(hit)].m) > 0.0;
        }
        return hit;
    }

    PathEvent ControlTracer::event(int i, Vec3 p, bool back) const {
        PathEvent e;
        const Triangle& t = scene_.triangles[static_cast<std::size_t>(i)];
        if (back && !t.two_sided) {
            e.kind = PathEvent::ABSORBED;
            return e;
        }
        guard::touch();
        const Material& m = scene_.materials[static_cast<std::size_t>(t.material)];
        e.kind = PathEvent::SURFACE;
        e.surface.point = p;
        e.surface.normal = back ? -frame_[static_cast<std::size_t>(i)].m
                                : frame_[static_cast<std::size_t>(i)].m;
        e.surface.rho = m.rho;
        e.surface.emitted = m.emitted;
        e.surface.piece = i;
        e.surface.back = back;
        return e;
    }

    PathEvent ControlTracer::trace_camera(Vec3 o, Vec3 d) const {
        double t;
        bool back = false;
        const int i = nearest(o, d, -1, t, back);
        return i < 0 ? PathEvent{} : event(i, o + t * d, back);
    }

    PathEvent ControlTracer::trace_from(const PathEvent& from, Vec3 d) const {
        double t;
        bool back = false;
        const int skip = plane_[static_cast<std::size_t>(from.surface.piece)];
        const int i = nearest(from.surface.point, d, skip, t, back);
        return i < 0 ? PathEvent{} : event(i, from.surface.point + t * d, back);
    }

    Vec3 ControlTracer::sample(const PathEvent& at, Vec2 u) const {
        return lambert_direction(frame_[static_cast<std::size_t>(at.surface.piece)],
                                 at.surface.back, u);
    }

    LightPoint ControlTracer::light_by_area(double u, Vec2 uv) const {
        const int i = lights_[static_cast<std::size_t>(choose_by_area(cdf_, u))];
        const Triangle& t = scene_.triangles[static_cast<std::size_t>(i)];
        guard::touch();
        return {-1,
                i,
                triangle_point(t.p, uv.x, uv.y),
                frame_[static_cast<std::size_t>(i)].m,
                scene_.materials[static_cast<std::size_t>(t.material)].emitted,
                0.0,
                {}};
    }

    LightPoint ControlTracer::light(double u, Vec2 uv, Vec3 x) const {
        const int c = choose_by_area(cdf_, u);
        const int i = lights_[static_cast<std::size_t>(c)];
        const Triangle& t = scene_.triangles[static_cast<std::size_t>(i)];
        LightPoint lp;
        lp.piece = i;
        lp.normal = frame_[static_cast<std::size_t>(i)].m;
        double omega = 0.0;
        if (!triangle_point_seen(t.p, x, uv, &lp.point, &omega, &lp.direction)) {
            return lp;
        }
        guard::touch();
        lp.emitted = scene_.materials[static_cast<std::size_t>(t.material)].emitted;
        const double chosen = (cdf_[static_cast<std::size_t>(c)] -
                               (c > 0 ? cdf_[static_cast<std::size_t>(c - 1)] : 0.0)) /
                              cdf_.back();
        lp.weight = omega / chosen;
        return lp;
    }

    bool ControlTracer::is(const PathEvent& e, const LightPoint& l) const {
        // The line reached the emitter's plane before anything else (see the cells'
        // reaches_plane_of): the same decision as the traced estimator's.
        return e.kind == PathEvent::SURFACE && !e.surface.back &&
               plane_[static_cast<std::size_t>(e.surface.piece)] ==
                   plane_[static_cast<std::size_t>(l.piece)];
    }

}  // namespace bolt
