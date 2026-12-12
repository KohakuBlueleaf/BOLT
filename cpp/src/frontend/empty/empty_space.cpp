#include "bolt/frontend/empty/empty_space.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "items.hpp"

namespace bolt {

    using empty_detail::Item;
    using empty_detail::Sphere;

    struct EmptySpace::State {
        Sphere scene;
        std::vector<std::shared_ptr<const Item>> items;
        int sky_d = 8;
    };

    namespace {

        bool nonnegative(Colour c) {
            return c.x >= 0.0 && c.y >= 0.0 && c.z >= 0.0;
        }

        void require_unit(Vec3 d, const char* what) {
            if (!(std::abs(length(d) - 1.0) <= numerics().region_unit_length)) {
                throw std::invalid_argument(std::string(what) + " is not a unit "
                        "vector");
            }
        }

        Real sum(Colour c) {
            return c.x + c.y + c.z;
        }

    }  // namespace

    EmptySpace::EmptySpace(Vec3 centre, Real radius) : state_(std::make_shared<State>(
            )) {
        if (!(radius > 0.0)) {
            throw std::invalid_argument("empty space: the bounding sphere's radius");
        }
        state_->scene = {centre, radius};
    }

    EmptySpace& EmptySpace::add(const PointSource& s) {
        if (!nonnegative(s.intensity)) {
            throw std::invalid_argument("point source: a negative intensity");
        }
        state_->items.push_back(empty_detail::make_item(s, state_->scene));
        return *this;
    }

    EmptySpace& EmptySpace::add(const SpotSource& s) {
        if (!nonnegative(s.intensity)) {
            throw std::invalid_argument("spot source: a negative intensity");
        }
        require_unit(s.axis, "spot source: the axis");
        if (!(s.inner_angle >= 0.0 && s.inner_angle <= s.outer_angle &&
              s.outer_angle <= PI)) {
            throw std::invalid_argument(
                "spot source: the angles must satisfy 0 <= inner <= outer <= pi");
        }
        state_->items.push_back(empty_detail::make_item(s, state_->scene));
        return *this;
    }

    EmptySpace& EmptySpace::add(const DirectionalSource& s) {
        if (!nonnegative(s.irradiance)) {
            throw std::invalid_argument("directional source: a negative irradiance");
        }
        require_unit(s.direction, "directional source: the direction");
        if (!(s.half_angle >= 0.0 && s.half_angle < 0.5 * PI)) {
            throw std::invalid_argument(
                "directional source: the angular size must lie in [0, pi / 2)");
        }
        state_->items.push_back(empty_detail::make_item(s, state_->scene));
        return *this;
    }

    EmptySpace& EmptySpace::add(const ConstantEnvironment& s) {
        if (!nonnegative(s.radiance)) {
            throw std::invalid_argument("constant environment: a negative radiance");
        }
        state_->items.push_back(empty_detail::make_item(s, state_->scene));
        return *this;
    }

    EmptySpace& EmptySpace::add(const EnvironmentMap& s) {
        state_->items.push_back(empty_detail::make_item(s, state_->scene));
        return *this;
    }

    EmptySpace& EmptySpace::sky_pencils(int d) {
        if (d < 0) {
            throw std::invalid_argument("sky pencils: d must not be negative");
        }
        state_->sky_d = d;
        return *this;
    }

    UnifiedCell EmptySpace::unified() const {
        UnifiedCell c;
        c.geometry.K = 1;
        c.abilities.set(Ability::EMPTY);
        c.declaration.gives = Gives::BOTH;
        c.declaration.content = 0x656d7074795f6b31ULL;
        // The sources that emit anything, in the order they were added.
        std::vector<std::shared_ptr<const Item>> items;
        for (const auto& item : state_->items) {
            if (sum(item->power()) > 0.0) {
                items.push_back(item);
            }
        }
        const Sphere scene = state_->scene;
        std::vector<std::shared_ptr<const Item>> sink;
        Colour power{};
        for (const auto& item : items) {
            power = power + item->power();
            if (item->at_sink()) {
                sink.push_back(item);
            }
        }
        c.source.bounds.box_lo = scene.centre - Vec3{scene.radius, scene.radius,
                scene.radius};
        c.source.bounds.box_hi = scene.centre + Vec3{scene.radius, scene.radius,
                scene.radius};
        c.source.bounds.cone_cosine = -1.0;
        c.source.bounds.power = power;

        // The sink: a line that has left every region finds the environments' radiance
        // along its direction, or ends where there is none.
        const Real choose = items.empty() ? Real(1.0) : Real(1.0) / items.size();
        c.rays.answer = [sink, choose](const Line& line, Receiver&) {
            Answer a;
            a.distance = std::numeric_limits<Real>::infinity();
            if (sink.empty()) {
                a.kind = Answer::Kind::ENDED;
                return a;
            }
            Colour seen{};
            Real density = 0.0;
            for (const auto& item : sink) {
                seen = seen + item->seen(line.direction);
                density += choose * item->density(line.direction);
            }
            a.kind = Answer::Kind::EMIT;
            a.point = line.origin;
            a.radiance = line.weight * seen;
            a.cosine = 1.0;
            a.density = density;
            return a;
        };
        c.rays.transmit = [](const LineSegment&) { return Colour{1.0, 1.0, 1.0}; };

        if (items.empty()) {
            return c;
        }
        // The field form of a space whose every source is an environment: the radiance found
        // along d, which the lamp side lays by the table's sink (Source::sky). A space with
        // another source (a point, a spot, a directional light) has no field form for it, so
        // it keeps the lines of all its sources.
        bool only_environments = true;
        for (const auto& item : items) {
            only_environments = only_environments && item->environment();
        }
        if (only_environments) {
            c.source.sky = [items](Vec3 d) {
                Colour seen{};
                for (const auto& item : items) {
                    seen = seen + item->seen(d);
                }
                return seen;
            };
            c.abilities.set(Ability::SOURCE_FIELD);
        }
        // The lamp side's lines: the source by the place number u.x against the powers'
        // cumulative (so each source gets lines in proportion to its power, stratified
        // with the lattice), u.x then rescaled inside the source's share. Every line
        // carries the same scale, the total power over the count; the source's own
        // share makes the colour. `emit_of(list)` is that for the sources of the list.
        const auto emit_of = [](const std::vector<std::shared_ptr<const Item>>& list) {
            std::vector<Real> cum{0.0};
            for (const auto& item : list) {
                cum.push_back(cum.back() + sum(item->power()));
            }
            const Real all = cum.back();
            for (Real& x : cum) {
                x = all > 0.0 ? x / all : Real(0.0);
            }
            return std::function<Line(int, int, Vec2, Vec2)>(
                [list, cum, all](int, int of, Vec2 u, Vec2 v) {
                    const auto above = std::upper_bound(cum.begin(), cum.end(), u.x);
                    const std::size_t s = std::min<std::size_t>(
                        list.size() - 1,
                        static_cast<std::size_t>(
                            std::max<std::ptrdiff_t>(0, above - cum.begin() - 1)));
                    const Real width = cum[s + 1] - cum[s];
                    const Real rest = width > 0.0
                                          ? std::clamp<Real>((u.x - cum[s]) / width, 0.0, 1.0)
                                          : Real(0.0);
                    Line l = list[s]->emit(Vec2{rest, u.y}, v);
                    l.weight = (all / static_cast<Real>(of)) * l.weight;
                    return l;
                });
        };
        c.source.emit = emit_of(items);
        // The sources whose lines are a pencil, declared; the lines of the others alone.
        std::vector<std::shared_ptr<const Item>> others;
        for (const auto& item : items) {
            if (!item->pencils(state_->sky_d, &c.source.pencils)) {
                others.push_back(item);
            }
        }
        if (!c.source.pencils.empty() && !others.empty()) {
            c.source.emit_rest = emit_of(others);
        }
        for (const auto& item : others) {
            c.source.rest_power = c.source.rest_power + item->power();
        }
        // The connection: one source with equal probability, u.x rescaled inside it.
        const Real m = static_cast<Real>(items.size());
        c.source.toward = [items, m](Vec3 x, Vec2 u) {
            const std::size_t s = std::min<std::size_t>(
                items.size() - 1, static_cast<std::size_t>(std::floor(u.x * m)));
            SourceToward t = items[s]->toward(x, Vec2{Real(u.x * m - static_cast<Real>(
                    s)), u.y});
            t.density = t.density / m;
            return t;
        };
        return c;
    }

}  // namespace bolt
