#include "items.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/core/squares.hpp"

namespace bolt {

    Real spot_attenuation(const SpotSource& spot, Real cosine) {
        const Real inner = std::cos(spot.inner_angle), outer = std::cos(
                spot.outer_angle);
        if (cosine >= inner) {
            return 1.0;
        }
        if (!(cosine > outer)) {
            return 0.0;
        }
        const Real s = (cosine - outer) / (inner - outer);
        return s * s;
    }

    namespace empty_detail {

        namespace {

            Real sum(Colour c) {
                return c.x + c.y + c.z;
            }

            Colour share_of(Colour power) {
                return (1.0 / sum(power)) * power;
            }

            // A direction uniform on the unit sphere from the number pair u.
            Vec3 uniform_sphere(Vec2 u) {
                const Real z = 1.0 - 2.0 * u.x;
                const Real r = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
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

            // The line of a boundary value: light that arrives from the direction
            // `look`
            // (it travels along -look) across the disc of the sphere's radius, at the
            // sphere's tangent plane on that side; the disc point from u by the
            // concentric map, uniform in area. The flux through the disc is
            // L pi R^2 per unit solid angle.
            Line boundary_line(const Sphere& s, Vec3 look, Vec2 u) {
                const Frame f = frame_about(look);
                const Vec2 d = square_to_disc(u);
                Line l;
                l.start = Line::Start::INSIDE;
                l.carries = Line::Carries::LIGHT;
                l.origin = s.centre + s.radius * (look + d.x * f.t1 + d.y * f.t2);
                l.direction = -look;
                return l;
            }

            // A point beyond the sphere from x in the unit direction d: no region is
            // beyond it, whatever x inside the sphere.
            Vec3 beyond(const Sphere& s, Vec3 x, Vec3 d) {
                return x + (2.0 * s.radius + length(x - s.centre)) * d;
            }

            // A source with a place and an intensity in power per steradian: the
            // connection's radiance is the irradiance on a unit surface facing it.
            SourceToward delta_toward(Vec3 position, Vec3 x,
                    Colour irradiance_at_unit) {
                SourceToward t;
                const Vec3 d = position - x;
                const Real r = length(d);
                t.reachable = false;
                t.point = position;
                t.normal = (1.0 / r) * (-1.0 * d);
                t.radiance = irradiance_at_unit;
                t.density = 1.0;
                t.measure = DensityMeasure::AREA;
                return t;
            }

            class Point final : public Item {
            public:
                Point(const PointSource& s) : s_(s) {}
                Colour power() const override { return (4.0 * PI) * s_.intensity; }
                Line emit(Vec2, Vec2 v) const override {
                    Line l;
                    l.start = Line::Start::INSIDE;
                    l.carries = Line::Carries::LIGHT;
                    l.origin = s_.position;
                    l.direction = uniform_sphere(v);
                    l.weight = share_of(power());
                    return l;
                }
                SourceToward toward(Vec3 x, Vec2) const override {
                    const Vec3 d = s_.position - x;
                    return delta_toward(s_.position, x, (1.0 / dot(d, d))
                            * s_.intensity);
                }
                bool pencil(SourcePencil* out) const override {
                    out->shape = SourcePencil::Shape::SPHERE;
                    out->origin = s_.position;
                    out->strength = s_.intensity;
                    out->power = power();
                    return true;
                }

            private:
                PointSource s_;
            };

            class Spot final : public Item {
            public:
                Spot(const SpotSource& s)
                    : s_(s), cos_inner_(std::cos(s.inner_angle)),
                      cos_outer_(std::cos(s.outer_angle)), frame_(frame_about(s.axis)) {
                    // The integral of the law over the sphere: the flat core, and the
                    // ramp (a = s^2, s linear in the cosine, whose mean is 1 / 3).
                    ramp_ = (cos_inner_ - cos_outer_) / 3.0;
                    flat_ = 1.0 - cos_inner_;
                    solid_ = 2.0 * PI * (flat_ + ramp_);
                }
                Colour power() const override { return solid_ * s_.intensity; }
                Line emit(Vec2, Vec2 v) const override {
                    // The cosine by the law's own density: the ramp with the share
                    // ramp / (ramp + flat), by the inversion of its cubic cumulative.
                    const Real p_ramp = ramp_ / (ramp_ + flat_);
                    Real c;
                    if (v.x < p_ramp) {
                        c = cos_outer_ + (cos_inner_ - cos_outer_) *
                                             std::cbrt(v.x / p_ramp);
                    } else {
                        const Real r = (v.x - p_ramp) / (1.0 - p_ramp);
                        c = cos_inner_ + (1.0 - cos_inner_) * r;
                    }
                    const Real sin_t = std::sqrt(std::max<Real>(0.0, 1.0 - c * c));
                    const Real phi = 2.0 * PI * v.y;
                    Line l;
                    l.start = Line::Start::INSIDE;
                    l.carries = Line::Carries::LIGHT;
                    l.origin = s_.position;
                    l.direction = c * frame_.m + (sin_t * std::cos(phi)) * frame_.t1 +
                                  (sin_t * std::sin(phi)) * frame_.t2;
                    l.weight = share_of(power());
                    return l;
                }
                SourceToward toward(Vec3 x, Vec2) const override {
                    const Vec3 d = s_.position - x;
                    const Real r2 = dot(d, d);
                    const Real cosine = dot(s_.axis, (-1.0 / std::sqrt(r2)) * d);
                    return delta_toward(s_.position, x,
                                        (spot_attenuation(s_, cosine) / r2)
                                                * s_.intensity);
                }
                // A cone of half angle below pi / 2 is a pencil; a wider spot is lines.
                bool pencil(SourcePencil* out) const override {
                    if (!(s_.outer_angle > 0.0 && s_.outer_angle < 0.5 * PI)) {
                        return false;
                    }
                    const SpotSource spot = s_;
                    out->shape = SourcePencil::Shape::CONE;
                    out->origin = s_.position;
                    out->axis = s_.axis;
                    out->cone_angle = s_.outer_angle;
                    out->law = [spot](Real cosine) { return spot_attenuation(spot, cosine); };
                    out->strength = s_.intensity;
                    out->power = power();
                    return true;
                }

            private:
                SpotSource s_;
                Real cos_inner_, cos_outer_;
                Frame frame_;
                Real ramp_ = 0.0, flat_ = 0.0, solid_ = 0.0;
            };

            class Directional final : public Item {
            public:
                Directional(const DirectionalSource& s, const Sphere& scene)
                    : s_(s), scene_(scene), frame_(frame_about(-1.0 * s.direction)),
                      cos_half_(std::cos(s.half_angle)),
                      solid_(2.0 * PI * (1.0 - std::cos(s.half_angle))) {}
                Colour power() const override {
                    return (PI * scene_.radius * scene_.radius) * s_.irradiance;
                }
                // A direction of the sky the light comes from: the sun's own (a delta), or
                // uniform in the cap about it from the number pair v (density 1 / Omega).
                Vec3 look(Vec2 v) const {
                    if (!disc()) {
                        return -1.0 * s_.direction;
                    }
                    const Real c = 1.0 - v.x * (1.0 - cos_half_);
                    const Real sin_t = std::sqrt(std::max<Real>(0.0, 1.0 - c * c));
                    const Real phi = 2.0 * PI * v.y;
                    return c * frame_.m + (sin_t * std::cos(phi)) * frame_.t1 +
                           (sin_t * std::sin(phi)) * frame_.t2;
                }
                Line emit(Vec2 u, Vec2 v) const override {
                    Line l = boundary_line(scene_, look(v), u);
                    l.weight = share_of(power());
                    return l;
                }
                SourceToward toward(Vec3 x, Vec2 u) const override {
                    const Vec3 d = look(u);
                    SourceToward t;
                    t.point = beyond(scene_, x, d);
                    t.normal = -1.0 * d;
                    t.density = 1.0;
                    if (disc()) {
                        t.reachable = true;
                        t.radiance = (1.0 / solid_) * s_.irradiance;
                        t.density = 1.0 / solid_;
                    } else {
                        t.reachable = false;
                        t.radiance = s_.irradiance;
                    }
                    t.measure = DensityMeasure::SOLID_ANGLE;
                    return t;
                }
                // A line that leaves the scene along d finds the disc when d lies in its
                // cap.
                Colour seen(Vec3 d) const override {
                    return in_cap(d) ? (1.0 / solid_) * s_.irradiance : Colour{};
                }
                Real density(Vec3 d) const override {
                    return in_cap(d) ? 1.0 / solid_ : 0.0;
                }
                bool at_sink() const override { return disc(); }
                // A delta in direction is one direction, a pencil; a disc is lines.
                bool pencil(SourcePencil* out) const override {
                    if (disc()) {
                        return false;
                    }
                    out->shape = SourcePencil::Shape::PARALLEL;
                    out->axis = s_.direction;
                    out->strength = s_.irradiance;
                    out->centre = scene_.centre;
                    out->radius = scene_.radius;
                    out->power = power();
                    return true;
                }

            private:
                bool disc() const { return s_.half_angle > 0.0; }
                bool in_cap(Vec3 d) const {
                    return disc() && dot(d, frame_.m) >= cos_half_;
                }
                DirectionalSource s_;
                Sphere scene_;
                Frame frame_;
                Real cos_half_, solid_;
            };

            // The sky as a regular lattice of parallel pencils: the sphere of directions cut into
            // d slabs equal in z by 2 d equal azimuths (2 d^2 nodes, each of the solid angle
            // 2 pi / d^2: a lattice uniform in solid angle). A node's pencil runs along the
            // reverse of its central direction (the light travels from the sky), its strength
            // (the irradiance across the lines) the sky's radiance averaged over the node (a 4 x 4
            // lattice of midpoints of the node in (z, azimuth), uniform in solid angle) times the
            // node's solid angle, so the pencils together hold the sky's whole power into the
            // scene: pi R^2 times the integral of the radiance over the sphere.
            // `total` is the exact integral of the radiance over the sphere: the nodes' strengths are
            // scaled, a channel each, so that they hold it exactly (the 4 x 4 samples of a node
            // would otherwise mis-integrate a map whose texels are not aligned with the node).
            template <typename Seen>
            void sky_lattice(const Sphere& scene, int d, Colour total, Seen seen,
                             std::vector<SourcePencil>* out) {
                const std::size_t first = out->size();
                constexpr int SUB = 4;
                const Real omega = 2.0 * PI / static_cast<Real>(d * d);
                for (int i = 0; i < d; ++i) {
                    for (int j = 0; j < 2 * d; ++j) {
                        Colour mean{};
                        for (int b = 0; b < SUB; ++b) {
                            for (int a = 0; a < SUB; ++a) {
                                const Real z = 1.0 - 2.0 * (i + (b + 0.5) / SUB) / d;
                                const Real phi = PI * (j + (a + 0.5) / SUB) / d;
                                const Real r = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
                                mean = mean + seen(Vec3{r * std::cos(phi), r * std::sin(phi), z});
                            }
                        }
                        mean = (1.0 / static_cast<Real>(SUB * SUB)) * mean;
                        const Real zc = 1.0 - 2.0 * (i + 0.5) / d, pc = PI * (j + 0.5) / d;
                        const Real rc = std::sqrt(std::max<Real>(0.0, 1.0 - zc * zc));
                        SourcePencil p;
                        p.shape = SourcePencil::Shape::PARALLEL;
                        p.axis = -1.0 * Vec3{rc * std::cos(pc), rc * std::sin(pc), zc};
                        p.strength = omega * mean;
                        p.centre = scene.centre;
                        p.radius = scene.radius;
                        p.width = std::sqrt(omega);
                        p.power = (PI * scene.radius * scene.radius) * p.strength;
                        out->push_back(std::move(p));
                    }
                }
                Colour held{};
                for (std::size_t k = first; k < out->size(); ++k) {
                    held = held + (*out)[k].strength;
                }
                const auto factor = [](Real exact, Real got) {
                    return exact > 0.0 && got > 0.0 ? exact / got : Real(1.0);
                };
                const Colour scale{factor(total.x, held.x), factor(total.y, held.y),
                                   factor(total.z, held.z)};
                for (std::size_t k = first; k < out->size(); ++k) {
                    SourcePencil& p = (*out)[k];
                    p.strength = {p.strength.x * scale.x, p.strength.y * scale.y, p.strength.z * scale.z};
                    p.power = (PI * scene.radius * scene.radius) * p.strength;
                }
            }

            class Constant final : public Item {
            public:
                Constant(const ConstantEnvironment& s, const Sphere& scene)
                    : s_(s), scene_(scene) {}
                Colour power() const override {
                    return (4.0 * PI * PI * scene_.radius * scene_.radius)
                            * s_.radiance;
                }
                Line emit(Vec2 u, Vec2 v) const override {
                    Line l = boundary_line(scene_, uniform_sphere(v), u);
                    l.weight = share_of(power());
                    return l;
                }
                SourceToward toward(Vec3 x, Vec2 u) const override {
                    const Vec3 d = uniform_sphere(u);
                    SourceToward t;
                    t.reachable = true;
                    t.point = beyond(scene_, x, d);
                    t.normal = -1.0 * d;
                    t.radiance = s_.radiance;
                    t.density = 1.0 / (4.0 * PI);
                    t.measure = DensityMeasure::SOLID_ANGLE;
                    return t;
                }
                Colour seen(Vec3) const override { return s_.radiance; }
                Real density(Vec3) const override { return 1.0 / (4.0 * PI); }
                bool at_sink() const override { return true; }
                bool environment() const override { return true; }
                bool pencils(int sky_d, std::vector<SourcePencil>* out) const override {
                    if (sky_d < 1) {
                        return false;
                    }
                    sky_lattice(scene_, sky_d, (4.0 * PI) * s_.radiance, [this](Vec3 d) { return seen(d); }, out);
                    return true;
                }

            private:
                ConstantEnvironment s_;
                Sphere scene_;
            };

            class Mapped final : public Item {
            public:
                Mapped(const EnvironmentMap& s, const Sphere& scene)
                    : map_(s), scene_(scene) {}
                Colour power() const override {
                    return (PI * scene_.radius * scene_.radius) * map_.integral();
                }
                Line emit(Vec2 u, Vec2 v) const override {
                    const EnvironmentMap::Draw d = map_.draw(v);
                    Line l = boundary_line(scene_, d.direction, u);
                    // The flux through the disc is L(d) pi R^2 per solid angle and d is
                    // drawn with density q: the share is L / (q S), S the integral of L
                    // summed over the channels.
                    const Colour total = map_.integral();
                    l.weight = (1.0 / (d.density * sum(total))) * d.radiance;
                    return l;
                }
                SourceToward toward(Vec3 x, Vec2 u) const override {
                    const EnvironmentMap::Draw d = map_.draw(u);
                    SourceToward t;
                    t.reachable = true;
                    t.point = beyond(scene_, x, d.direction);
                    t.normal = -1.0 * d.direction;
                    t.radiance = d.radiance;
                    t.density = d.density;
                    t.measure = DensityMeasure::SOLID_ANGLE;
                    return t;
                }
                Colour seen(Vec3 d) const override { return map_.radiance(d); }
                Real density(Vec3 d) const override { return map_.density(d); }
                bool at_sink() const override { return true; }
                bool environment() const override { return true; }
                bool pencils(int sky_d, std::vector<SourcePencil>* out) const override {
                    if (sky_d < 1) {
                        return false;
                    }
                    sky_lattice(scene_, sky_d, map_.integral(), [this](Vec3 d) { return seen(d); }, out);
                    return true;
                }

            private:
                EnvironmentMap map_;
                Sphere scene_;
            };

        }  // namespace

        std::unique_ptr<Item> make_item(const PointSource& s, const Sphere&) {
            return std::make_unique<Point>(s);
        }
        std::unique_ptr<Item> make_item(const SpotSource& s, const Sphere&) {
            return std::make_unique<Spot>(s);
        }
        std::unique_ptr<Item> make_item(const DirectionalSource& s,
                const Sphere& scene) {
            return std::make_unique<Directional>(s, scene);
        }
        std::unique_ptr<Item> make_item(const ConstantEnvironment& s,
                const Sphere& scene) {
            return std::make_unique<Constant>(s, scene);
        }
        std::unique_ptr<Item> make_item(const EnvironmentMap& s, const Sphere& scene) {
            return std::make_unique<Mapped>(s, scene);
        }

    }  // namespace empty_detail

}  // namespace bolt
