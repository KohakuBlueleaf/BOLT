#include "region_emitters.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "surface_event.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/primitive.hpp"

namespace bolt {

    namespace detail {

        namespace {

            Real channel_sum(Colour c) {
                return c.x + c.y + c.z;
            }

        }  // namespace

        EmitterSet::EmitterSet(const Scene& scene, const RegionContent& content) {
            const std::vector<Piece>& pieces = content.pieces();
            Real running = 0.0;
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                const Material& m = scene.materials[static_cast<std::size_t>(pieces[i].material)];
                if (!(channel_sum(m.emitted) > 0.0) ||
                    surface_kind(m) != SurfaceKind::LAMBERT) {
                    continue;
                }
                Emitter e;
                e.piece = static_cast<int>(i);
                if (m.opacity.partial()) {
                    e.cover = [fn = content.cover_function(), pc = pieces[i]](Vec3 p) {
                        return fn(pc, p);
                    };
                }
                e.pc = pieces[i];
                e.radiance = m.emitted;
                e.area = pieces[i].area;
                e.p = pieces[i].p;
                e.normal = pieces[i].frame.m;
                list_.push_back(e);
                running += PI * e.area * channel_sum(e.radiance);
                cumulative_.push_back(running);
                // A two-sided triangle emits from both sides (a surface in a face looks out
                // of its region on one side only: the back belongs to the cell across).
                const bool both = pieces[i].triangle >= 0 &&
                                  scene.triangles[static_cast<std::size_t>(pieces[i].triangle)]
                                      .two_sided &&
                                  pieces[i].face < 0;
                if (both) {
                    Emitter b = e;
                    b.back = true;
                    b.p = {e.pc.p[0], e.pc.p[2], e.pc.p[1]};
                    b.normal = -1.0 * e.pc.frame.m;
                    list_.push_back(b);
                    running += PI * b.area * channel_sum(b.radiance);
                    cumulative_.push_back(running);
                }
            }
            total_ = running;
            for (Real& c : cumulative_) {
                c /= total_;
            }
        }

        int EmitterSet::pick(Real x, Real* within) const {
            const std::size_t i = static_cast<std::size_t>(
                std::min<std::ptrdiff_t>(
                    std::upper_bound(cumulative_.begin(), cumulative_.end(), x) -
                        cumulative_.begin(),
                    static_cast<std::ptrdiff_t>(list_.size()) - 1));
            const Real lo = i == 0 ? Real(0.0) : cumulative_[i - 1];
            *within = (x - lo) / (cumulative_[i] - lo);
            return static_cast<int>(i);
        }

        void EmitterSet::describe(Abilities* abilities) const {
            for (const Emitter& e : list_) {
                AnalyticEmitter a;
                a.vertices.assign(e.p.begin(), e.p.end());
                a.normal = e.normal;
                a.radiance = e.radiance;
                abilities->emitters.push_back(std::move(a));
            }
        }

        Source EmitterSet::source(std::shared_ptr<const EmitterSet> self) const {
            Source s;
            const Real inf = std::numeric_limits<Real>::infinity();
            Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
            Colour power{};
            for (const Emitter& e : list_) {
                for (const Vec3& p : e.p) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
                power = power + (PI * e.area) * e.radiance;
            }
            s.bounds.box_lo = lo;
            s.bounds.box_hi = hi;
            s.bounds.cone_axis = {0.0, 0.0, 1.0};
            s.bounds.cone_cosine = -1.0;
            s.bounds.power = power;
            s.analytic_count = static_cast<int>(list_.size());
            s.emit = [self](int, int of, Vec2 u, Vec2 v) {
                Real within = 0.0;
                const int k = self->pick(u.x, &within);
                const Emitter& e = self->list_[static_cast<std::size_t>(k)];
                const Real share = (k == 0 ? self->cumulative_[0]
                                           : self->cumulative_[static_cast<std::size_t>(k)] -
                                                 self->cumulative_[static_cast<std::size_t>(k) - 1]);
                const Real su = std::sqrt(within), b1 = su * (1.0 - u.y), b2 = su * u.y;
                const Vec3 point = (1.0 - su) * e.pc.p[0] + b1 * e.pc.p[1] + b2 * e.pc.p[2];
                Line l;
                l.carries = Line::Carries::LIGHT;
                l.origin = point;
                l.direction = lambert_direction(e.pc.frame, e.back, v);
                l.weight = (PI * e.area / (static_cast<Real>(of) * share)) * e.radiance;
                if (e.cover) {
                    l.weight = e.cover(point) * l.weight;
                }
                if (e.pc.face >= 0) {
                    l.start = Line::Start::INSIDE;
                    l.face = e.pc.face;
                    l.st = (1.0 - su) * e.pc.st[0] + b1 * e.pc.st[1] + b2 * e.pc.st[2];
                } else {
                    l.start = Line::Start::LEAVE;
                    // The line that would arrive at the side it emits from: along the inward
                    // normal of that side.
                    l.handle = pack_surface(e.pc, e.piece, e.back, point, -1.0 * e.normal);
                }
                return l;
            };
            s.toward = [self](Vec3 x, Vec2 u) {
                Real within = 0.0;
                const int k = self->pick(u.x, &within);
                const Emitter& e = self->list_[static_cast<std::size_t>(k)];
                const Real share = (k == 0 ? self->cumulative_[0]
                                           : self->cumulative_[static_cast<std::size_t>(k)] -
                                                 self->cumulative_[static_cast<std::size_t>(k) - 1]);
                SourceToward t;
                t.reachable = true;
                t.measure = DensityMeasure::SOLID_ANGLE;
                Vec3 point{};
                Real omega = 0.0;
                if (!triangle_point_seen(e.p, x, {within, u.y}, &point, &omega)) {
                    return t;
                }
                t.point = point;
                t.normal = e.normal;
                t.radiance = e.cover ? e.cover(point) * e.radiance : e.radiance;
                t.density = share / omega;
                return t;
            };
            return s;
        }

    }  // namespace detail

}  // namespace bolt
