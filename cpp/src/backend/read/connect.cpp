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

        // The stride of the rank-one lattice of n points (i / n, (i * stride mod n) / n): n is a power of two, the
        // stride odd (coprime to n), so that the points use each stratum of each axis once. Among the odd strides
        // the lattice is the more even the longer its shortest vector on the torus is; the table is the stride of
        // the largest shortest vector, the smallest of those that tie, for 4, 8, 32 and 128 points (stride 1 ties at
        // 4 points and is not taken: it puts every point on the diagonal). For 16, 64 and 256 it is 3, 27 and 27: 3
        // and 27 are among the best strides at 16 and 64 points, and 27 has 0.955 of the best shortest vector at 256
        // (the best is 71, 119, 137 or 185). The same table serves every program that draws this lattice.
        long long rank_stride(long long n) {
            switch (n) {
                case 4:
                    return 3;
                case 8:
                    return 3;
                case 16:
                    return 3;
                case 32:
                    return 7;
                case 64:
                    return 27;
                case 128:
                    return 23;
                default:
                    return 27;  // 256
            }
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
                   same(x.origin.y, y.origin.y) && same(x.origin.z, y.origin.z) && same(x.direction.x, y.direction.x) &&
                   same(x.direction.y, y.direction.y) && same(x.direction.z, y.direction.z) && same(x.st.x, y.st.x) &&
                   same(x.st.y, y.st.y);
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

    Colour Connector::broad(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, std::size_t k,
                            Vec2 shift, int n_draws, ReadStats* stats) const {
        if (!carrier_.cell(e).rays.kernel) {
            return {};
        }
        const int s = sources_[k];
        const UnifiedCell& S = carrier_.cell(s);
        const Vec3 x = S.placement.to_local(xw);
        // n draws, point i of the rank-one lattice (i, i * stride mod n) of the unit square, each at the middle of its
        // stratum and the whole shifted by `shift` on the torus. The shift is uniform, so each draw is uniform on the
        // source's broad part and the mean is unbiased. The strata are integers, made exactly: the numerator 2i + 1
        // and the denominator 2n are below 2^24, exact in single precision (n is at most 256: 2n = 512), so the
        // division is the only rounding (half an ulp, 3e-8 below 1) and the shift's sum one more, against a stratum
        // 3.9e-3 wide at the most.
        const long long n = n_draws, stride = rank_stride(n);
        const auto place = [n](long long i, Real offset) {
            const Real at = Real(2 * i + 1) / Real(2 * n) + offset;
            return at - std::floor(at);
        };
        const long walks_before = stats->connections, blocked_before = stats->blocked;
        stats->broad_draws += n;
        Colour sum{};
        for (long long i = 0; i < n; ++i) {
            const SourceToward t = S.source.toward_broad(x, Vec2{place(i, shift.x), place((i * stride) % n, shift.y)});
            if (t.density > Real(0)) {
                sum = sum + connect_to(e, a, xw, weight, key, s, t, stats);
            }
        }
        stats->broad_walks += stats->connections - walks_before;
        stats->broad_blocked += stats->blocked - blocked_before;
        return (Real(1) / static_cast<Real>(n)) * sum;
    }

    Colour Connector::connection(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, std::size_t k,
                                 Vec2 u, ReadStats* stats, bool skip_unreachable) const {
        if (!carrier_.cell(e).rays.kernel) {
            return {};
        }
        const int s = sources_[k];
        const UnifiedCell& S = carrier_.cell(s);
        const SourceToward t = S.source.toward(S.placement.to_local(xw), u);
        if (!(t.density > 0.0) || (skip_unreachable && !t.reachable)) {
            return {};
        }
        return connect_to(e, a, xw, weight, key, s, t, stats);
    }

    Colour Connector::connect_to(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, int s,
                                 const SourceToward& t, ReadStats* stats) const {
        const UnifiedCell& E = carrier_.cell(e);
        const UnifiedCell& S = carrier_.cell(s);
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
