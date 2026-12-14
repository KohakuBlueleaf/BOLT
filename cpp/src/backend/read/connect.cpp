#include "bolt/backend/read/connect.hpp"

#include <algorithm>
#include <cmath>
#include <bit>
#include <array>

#include "bolt/backend/carry/transmittance.hpp"

namespace bolt {

    namespace {

        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

    }  // namespace

    Connector::Connector(const Carrier& carrier) : carrier_(carrier) {
        // Every source that can be connected to: the solved field holds the light, and a pushed event
        // takes its sources' emission term itself (formulation 9.3.1), whatever carrier the source's
        // light is in.
        for (int c = 0; c < carrier.count(); ++c) {
            if (carrier.cell(c).source.toward) {
                sources_.push_back(c);
            }
        }
    }

    Colour Connector::discrete_slots(int e, const Answer& a, Vec3 xw, std::uint64_t key, std::size_t k, Vec2 u,
                                     ReadStats* stats) const {
        const UnifiedCell& event = carrier_.cell(e);
        const int s = sources_[k];
        const UnifiedCell& source = carrier_.cell(s);
        const SourceToward t = source.source.toward(source.placement.to_local(xw), u);
        // Only the unreachable part of the source measure is missing from the lines.
        // Its radiance already includes falloff; density includes the choice of source.
        if (t.reachable || !(t.density > 0.0) || !(largest(t.radiance) > 0.0)) {
            return {};
        }
        const Vec3 target = source.placement.to_world(t.point);
        if (!(dot(target - xw, target - xw) > 0.0)) {
            return {};
        }
        const Toward to{true, event.placement.to_local(target)};
        Colour sum{};
        // Adjacent slots often leave by the same segment. Only reuse its
        // transmission inside this event, target and key. Keep the slot sum
        // in its original order and count only actual visibility tests.
        const auto same = [](Real x, Real y) {
            using Bits = std::array<unsigned char, sizeof(Real)>;
            return std::bit_cast<Bits>(x) == std::bit_cast<Bits>(y);
        };
        const auto equal = [&](const LineSegment& x, const LineSegment& y) {
            return x.face == y.face && same(x.length, y.length) && same(x.origin.x, y.origin.x) &&
                   same(x.origin.y, y.origin.y) && same(x.origin.z, y.origin.z) &&
                   same(x.direction.x, y.direction.x) && same(x.direction.y, y.direction.y) &&
                   same(x.direction.z, y.direction.z) && same(x.st.x, y.st.x) && same(x.st.y, y.st.y);
        };
        bool have = false;
        LineSegment last{};
        Colour T{};
        for (int i = 0; i < a.lines; ++i) {
            const auto kv = event.rays.line_kernel(a.handle, i, to);
            if (!kv || !(largest(kv->value) > 0.0)) {
                continue;
            }
            if (!have || !equal(last, kv->leaving)) {
                last = kv->leaving;
                have = true;
                ++stats->connections;
                T = segment_transmittance(carrier_, e, last, target, s, key);
                if (!(largest(T) > 0.0)) {
                    ++stats->blocked;
                }
            }
            if (!(largest(T) > 0.0)) {
                continue;
            }
            sum = sum + (Real(1) / t.density) * (kv->value * T * t.radiance);
        }
        return sum;
    }

    Colour Connector::connection(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, std::size_t k,
                                 Vec2 u, ReadStats* stats, bool skip_unreachable) const {
        const UnifiedCell& E = carrier_.cell(e);
        if (!E.rays.kernel) {
            return {};
        }
        const int s = sources_[k];
        const UnifiedCell& S = carrier_.cell(s);
        const SourceToward t = S.source.toward(S.placement.to_local(xw), u);
        if (!(t.density > 0.0) || (skip_unreachable && !t.reachable)) {
            return {};
        }
        const Vec3 pw = S.placement.to_world(t.point);
        const Vec3 nw = S.placement.to_world_direction(t.normal);
        const Vec3 to_light = pw - xw;
        const Real r2 = dot(to_light, to_light);
        if (!(r2 > 0.0)) {
            return {};
        }
        const Vec3 dir = (1.0 / std::sqrt(r2)) * to_light;
        // From the density's measure to what the radiance is counted per. A source that
        // no line reaches (a point light) is a delta: its `radiance` is the irradiance it
        // gives, so there is no cosine and no 1 / r^2 left; a source over a solid angle
        // needs none either.
        Real jacobian = 1.0 / t.density;
        if (t.measure == DensityMeasure::AREA && t.reachable) {
            const Real cosine = -dot(nw, dir);
            if (!(cosine > 0.0)) {
                return {};
            }
            jacobian = cosine / (r2 * t.density);
        }
        const KernelValue kv = E.rays.kernel(a.handle, Toward{true, E.placement.to_local(pw)});
        if (kv.value.x <= 0.0 && kv.value.y <= 0.0 && kv.value.z <= 0.0) {
            return {};
        }
        stats->connections += 1;
        const Colour T = segment_transmittance(carrier_, e, kv.leaving, pw, s, key);
        if (largest(T) <= 0.0) {
            stats->blocked += 1;
            return {};
        }
        return jacobian * (weight * kv.value * T * t.radiance);
    }

}  // namespace bolt
