#include "bolt/backend/read/connect.hpp"

#include <algorithm>
#include <cmath>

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

    Colour Connector::connection(int e, const Answer& a, Vec3 xw, Colour weight,
                                 std::uint64_t key, std::size_t k, Vec2 u,
                                 ReadStats* stats, bool skip_unreachable) const {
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
        const KernelValue kv =
            E.rays.kernel(a.handle, Toward{true, E.placement.to_local(pw)});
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
