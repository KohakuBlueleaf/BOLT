// The handle of a scattering event (private to frontend/medium): the point of the
// scattering and the direction the line arrived along. The point takes three words as
// Real; the direction takes the fourth, as the octahedral map of the unit sphere with
// each coordinate a signed 32-bit number (a unit vector's error is below 1e-9).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "bolt/unified/ray_part.hpp"

namespace bolt {

    namespace medium_detail {

        struct EventState {
            Vec3 point{};
            Vec3 along{};
        };

        inline std::uint32_t quantise(Real v) {
            constexpr Real SCALE = 2147483647.0;
            const std::int32_t q = static_cast<std::int32_t>(std::llround(v * SCALE));
            return static_cast<std::uint32_t>(q);
        }
        inline Real dequantise(std::uint32_t w) {
            constexpr Real SCALE = 2147483647.0;
            return static_cast<Real>(static_cast<std::int32_t>(w)) / SCALE;
        }
        inline Real sign_of(Real v) {
            return v >= 0.0 ? 1.0 : -1.0;
        }

        inline Handle pack_event(const EventState& e) {
            Handle h;
            const Real p[3] = {e.point.x, e.point.y, e.point.z};
            for (int i = 0; i < 3; ++i) {
                std::memcpy(&h.word[static_cast<std::size_t>(i)], &p[i], sizeof(Real));
            }
            const Vec3 a = e.along;
            const Real l1 = std::abs(a.x) + std::abs(a.y) + std::abs(a.z);
            Real u = a.x / l1, v = a.y / l1;
            if (a.z < 0.0) {
                const Real ou = u;
                u = (1.0 - std::abs(v)) * sign_of(ou);
                v = (1.0 - std::abs(ou)) * sign_of(v);
            }
            h.word[3] = (static_cast<std::uint64_t>(quantise(u)) << 32) |
                        static_cast<std::uint64_t>(quantise(v));
            return h;
        }

        inline EventState unpack_event(const Handle& h) {
            EventState e;
            Real p[3];
            for (int i = 0; i < 3; ++i) {
                std::memcpy(&p[i], &h.word[static_cast<std::size_t>(i)], sizeof(Real));
            }
            e.point = {p[0], p[1], p[2]};
            Real u = dequantise(static_cast<std::uint32_t>(h.word[3] >> 32));
            Real v = dequantise(static_cast<std::uint32_t>(h.word[3]));
            const Real z = 1.0 - std::abs(u) - std::abs(v);
            if (z < 0.0) {
                const Real ou = u;
                u = (1.0 - std::abs(v)) * sign_of(ou);
                v = (1.0 - std::abs(ou)) * sign_of(v);
            }
            e.along = normalize(Vec3{u, v, z});
            return e;
        }

    }  // namespace medium_detail

}  // namespace bolt
