// The remaining cosine disk of a single event. Earlier boxes own overlaps.
#pragma once
#include <array>
#include <vector>
#include <cmath>
#include "bolt/core/squares.hpp"

namespace bolt {
    struct SplitDomain {
        static constexpr int MAX_BOXES = 8;
        struct Patch {
            Vec3 n, u, v;
            Real left = -1, right = 1, height = 1, prefix = 0;
            std::size_t end = 0;
        };
        std::vector<Patch> patches;
        std::vector<std::array<Vec3, 4>> planes;
        Real measure = 0;

        bool contains(Vec3 w, std::size_t first, std::size_t last) const {
            for (auto i = first; i < last; ++i) {
                const auto& p = planes[i];
                if (dot(p[0], w) >= 0 && dot(p[1], w) >= 0 && dot(p[2], w) >= 0 && dot(p[3], w) >= 0) {
                    return true;
                }
            }
            return false;
        }
        // Choose a rectangle proportional to area, then condition on its disjoint part of the disk.
        bool propose(Real a, Real b, Vec3& w) const {
            const Real t = a * patches.back().prefix;
            Real prev = 0;
            std::size_t first = 0;
            for (const auto& p : patches) {
                if (t < p.prefix) {
                    const Real x = p.left + (p.right - p.left) * ((t - prev) / (p.prefix - prev));
                    const Real y = (2 * b - 1) * p.height;
                    const Real z = 1 - x * x - y * y;
                    if (!(z > 0)) {
                        return false;
                    }
                    w = x * p.u + y * p.v + std::sqrt(z) * p.n;
                    return contains(w, first, p.end) && !contains(w, 0, first);
                }
                prev = p.prefix;
                first = p.end;
            }
            return false;
        }
    };
}  // namespace bolt
