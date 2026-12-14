#pragma once
#include <bit>
#include <map>
#include "bolt/core/keyed.hpp"
#include "bolt/core/colour.hpp"

namespace bolt::angular {
    // Each hit cell has its own random digital shift of a 2D net. Advance
    // only on the next wide law of an outer draw, never on a slot subtree.
    struct Conditional {
        struct State {
            unsigned count = 0;
            std::uint64_t x = 0, y = 0;
        };
        std::map<int, State> states;
        std::uint64_t seed = 0;
        Vec2 sample(int cell) {
            auto& s = states[cell];
            if (s.count == 0) {
                const auto key = mix64(seed ^ static_cast<std::uint64_t>(cell));
                s.x = mix64(key);
                s.y = mix64(key ^ 1);
            } else {
                const int bit = std::countr_zero(s.count);
                s.x ^= std::uint64_t(1) << (63 - bit);
                std::uint64_t dy = std::uint64_t(1) << 63;
                for (int i = 0; i < bit; ++i) {
                    dy ^= dy >> 1;
                }
                s.y ^= dy;
            }
            ++s.count;
            constexpr int bits = std::numeric_limits<Real>::digits;
            constexpr Real scale = Real(1) / static_cast<Real>(std::uint64_t(1) << bits);
            return {static_cast<Real>(s.x >> (64 - bits)) * scale, static_cast<Real>(s.y >> (64 - bits)) * scale};
        }
    };
}  // namespace bolt::angular
