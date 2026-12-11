#include "region_medium.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/medium.hpp"

namespace bolt {

    namespace detail {

        namespace {

            // The direction as the octahedral map of the unit sphere, each coordinate on 31
            // bits, both in the first word beneath its top bit (the flag of a scattering).
            constexpr Real SCALE = 2147483647.0;
            constexpr std::uint64_t FLAG = std::uint64_t(1) << 63;
            constexpr std::uint64_t MASK31 = 0x7fffffffULL;

            Real sign_of(Real v) {
                return v >= 0.0 ? 1.0 : -1.0;
            }
            std::uint64_t quantise(Real v) {
                return static_cast<std::uint64_t>(std::llround((v * 0.5 + 0.5) * SCALE));
            }
            Real dequantise(std::uint64_t q) {
                return (static_cast<Real>(q) / SCALE - 0.5) * 2.0;
            }

            std::uint64_t bits(Real r) {
                std::uint64_t w = 0;
                std::memcpy(&w, &r, sizeof(Real));
                return w;
            }

            Vec3 along_of(const Handle& h) {
                Real u = dequantise(h.word[0] & MASK31),
                     v = dequantise((h.word[0] >> 31) & MASK31);
                const Real z = 1.0 - std::abs(u) - std::abs(v);
                if (z < 0.0) {
                    const Real ou = u;
                    u = (1.0 - std::abs(v)) * sign_of(ou);
                    v = (1.0 - std::abs(ou)) * sign_of(v);
                }
                return normalize({u, v, z});
            }

            // The key of the flight: the line's own key and its start and direction, so that
            // lines given one key (a probe's) still draw their own flights.
            std::uint64_t line_key(const Line& line, Vec3 origin) {
                std::uint64_t h = mix64(line.key);
                for (const Real r : {origin.x, origin.y, origin.z, line.direction.x,
                                     line.direction.y, line.direction.z}) {
                    h = mix64(h ^ bits(r));
                }
                return h;
            }

        }  // namespace

        MediumLaw medium_law(const Medium& medium, int K) {
            MediumLaw law;
            law.sigma = medium.extinction;
            law.g = medium.g;
            law.albedo = medium.albedo;
            law.emitted = medium.emitted;
            law.sharp = phase_half_power_solid_angle(medium.g) <
                        2.0 * PI / static_cast<Real>(K) / static_cast<Real>(K);
            return law;
        }

        Handle pack_scatter(Vec3 point, Vec3 along) {
            Handle h;
            const Real l1 = std::abs(along.x) + std::abs(along.y) + std::abs(along.z);
            Real u = along.x / l1, v = along.y / l1;
            if (along.z < 0.0) {
                const Real ou = u;
                u = (1.0 - std::abs(v)) * sign_of(ou);
                v = (1.0 - std::abs(ou)) * sign_of(v);
            }
            h.word[0] = FLAG | (quantise(v) << 31) | quantise(u);
            h.word[1] = bits(point.x);
            h.word[2] = bits(point.y);
            h.word[3] = bits(point.z);
            return h;
        }

        bool is_scatter(const Handle& handle) {
            return (handle.word[0] & FLAG) != 0;
        }

        Vec3 scatter_point(const Handle& h) {
            Vec3 p;
            std::memcpy(&p.x, &h.word[1], sizeof(Real));
            std::memcpy(&p.y, &h.word[2], sizeof(Real));
            std::memcpy(&p.z, &h.word[3], sizeof(Real));
            return p;
        }

        Real flight_of(const MediumLaw& law, const Line& line, Vec3 origin) {
            if (!(law.sigma > 0.0)) {
                return std::numeric_limits<Real>::infinity();
            }
            return flight_distance(keyed_uniform(line_key(line, origin), 0, 0, PURPOSE_FLIGHT),
                                   law.sigma);
        }

        LineDraw scatter_line(const MediumLaw& law, const Handle& h, int i, Vec2 u) {
            const Vec3 along = along_of(h);
            LineDraw d;
            d.origin = scatter_point(h);
            const bool field_law = i == (law.sharp ? 1 : 0);
            if (law.sharp && field_law) {
                d.direction = along;
                d.density = phase(1.0, law.g);
                return d;
            }
            d.direction = phase_direction(along, law.g, u);
            d.weight = law.albedo;
            d.density = phase(dot(d.direction, along), law.g);
            return d;
        }

        KernelValue scatter_kernel(const MediumLaw& law, const RegionContent& content,
                                   const Handle& h, const Toward& to) {
            const Vec3 along = along_of(h), point = scatter_point(h);
            const Vec3 w = to.is_point ? normalize(to.where - point) : to.where;
            const Real p = phase(dot(along, w), law.g);
            KernelValue k;
            k.value = p * law.albedo;
            k.density = p;
            k.leaving.origin = point;
            k.leaving.direction = w;
            if (to.is_point) {
                k.leaving.length = length(to.where - point);
            }
            RayExit exit;
            if (ray_exit(content.geometry(), point, w, exit) &&
                !(k.leaving.length < exit.distance)) {
                k.leaving.face = exit.face;
                k.leaving.st = exit.st;
            }
            return k;
        }

    }  // namespace detail

}  // namespace bolt
