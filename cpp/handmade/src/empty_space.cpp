#include "bolt/handmade/empty_space.hpp"

#include <cmath>
#include <limits>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // A direction uniform on the unit sphere from the number pair u.
        Vec3 uniform_sphere(Vec2 u) {
            const Real z = 1.0 - 2.0 * u.x,
                       r = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
            const Real phi = 2.0 * PI * u.y;
            return {r * std::cos(phi), r * std::sin(phi), z};
        }

        // Two unit vectors completing m to a frame.
        Frame frame_about(Vec3 m) {
            const Vec3 helper =
                std::abs(m.x) < 0.5 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
            const Vec3 t1 = normalize(cross(helper, m));
            return {t1, cross(m, t1), m};
        }

    }  // namespace

    HandmadeCell empty_space(Vec3 centre, Real radius, std::optional<PointLight> light,
                             std::optional<Colour> environment) {
        HandmadeCell h;
        UnifiedCell& c = h.cell;
        c.geometry.K = 1;
        c.abilities.set(Ability::EMPTY);
        c.declaration.gives = Gives::BOTH;
        c.declaration.content = 0x656d707479ULL;
        const Real area = 4.0 * PI * radius * radius;
        const Colour no_light{};
        const Colour Le = environment.value_or(no_light);
        const Colour power_env = (PI * area) * Le;
        const Colour power_point = light ? (4.0 * PI) * light->intensity : no_light;
        c.source.bounds.box_lo = centre - Vec3{radius, radius, radius};
        c.source.bounds.box_hi = centre + Vec3{radius, radius, radius};
        c.source.bounds.cone_cosine = -1.0;
        c.source.bounds.power = power_env + power_point;
        // The sink: a line that has left every region finds the environment.
        c.rays.answer = [environment](const Line& line, Receiver&) {
            Answer a;
            a.distance = std::numeric_limits<Real>::infinity();
            if (!environment) {
                a.kind = Answer::Kind::ENDED;
                return a;
            }
            a.kind = Answer::Kind::EMIT;
            a.point = line.origin;
            a.radiance = line.weight * *environment;
            a.cosine = 1.0;
            a.density = 1.0 / (4.0 * PI);
            return a;
        };
        c.rays.transmit = [](const LineSegment&) { return Colour{1.0, 1.0, 1.0}; };
        const int kinds = (light ? 1 : 0) + (environment ? 1 : 0);
        c.source.emit = [=](int k, int of, Vec2 u, Vec2 v) {
            Line l;
            l.start = Line::Start::INSIDE;
            l.carries = Line::Carries::LIGHT;
            const int of_point = light ? (environment ? of / 2 : of) : 0;
            if (light && k < of_point) {
                l.origin = light->position;
                l.direction = uniform_sphere(v);
                l.weight = (1.0 / of_point) * power_point;
            } else {
                const int of_env = of - of_point;
                const Vec3 n = uniform_sphere(u);
                l.origin = centre + radius * n;
                l.direction = square_direction(frame_about(-1.0 * n), v);
                l.weight = (1.0 / of_env) * power_env;
            }
            return l;
        };
        c.source.toward = [=](Vec3 x, Vec2 u) {
            SourceToward t;
            const bool point = light && (!environment || u.x < 0.5);
            const Real probability = 1.0 / kinds;
            if (point) {
                const Vec3 d = light->position - x;
                const Real r2 = dot(d, d);
                t.reachable = false;
                t.point = light->position;
                t.normal = (1.0 / std::sqrt(r2)) * (-1.0 * d);
                t.radiance = (1.0 / r2) * light->intensity;
                t.density = probability;
                t.measure = DensityMeasure::AREA;
            } else if (environment) {
                const Vec2 w{kinds == 2 ? Real((u.x - 0.5) * 2.0) : u.x, u.y};
                const Vec3 d = uniform_sphere(w);
                t.reachable = true;
                t.point = x + (2.0 * radius + length(x - centre)) * d;
                t.normal = -1.0 * d;
                t.radiance = *environment;
                t.density = probability / (4.0 * PI);
                t.measure = DensityMeasure::SOLID_ANGLE;
            }
            return t;
        };
        return h;
    }

}  // namespace bolt
