// Stratified quadrature of the pushed field law on the cell's own sample square (§7.1.1).
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/colour.hpp"

namespace bolt::angular {
    struct Domain {
        Vec2 centre, width;
        Real score;
        int index;
    };

    // Two pilot samples per tile. Refine half the tiles into three equal strips, keeping the original
    // tile elsewhere. The final draws are independent of the pilot and carry the leaf area, never its score.
    template <class Evaluate> Colour integrate(int g, std::uint64_t key, Evaluate&& evaluate) {
        const int size = g * g;
        const Real h = Real(1) / g;
        std::vector<Domain> domains;
        domains.reserve(size);
        const auto probe = [&](const Domain& d, int slot, bool pilot) {
            const auto id = mix64(key ^ (std::uint64_t(d.index) << 4) ^ std::uint64_t(slot));
            const auto coord = [](Real centre, Real width, Real u) {
                const Real x = centre + (u - Real(0.5)) * width;
                return x == Real(1) ? std::nextafter(Real(1), Real(0)) : x;
            };
            const Vec2 u{coord(d.centre.x, d.width.x, keyed_uniform(id, 0, 0, 1)),
                         coord(d.centre.y, d.width.y, keyed_uniform(id, 0, 0, 2))};
            return evaluate(u, mix64(id), pilot, d.width.x * d.width.y);
        };
        for (int j = 0; j < size; ++j) {
            Domain d{{(j % g + Real(.5)) * h, (j / g + Real(.5)) * h}, {h, h}, 0, j};
            const bool vertical = (mix64(key ^ std::uint64_t(j)) & 1u) != 0;
            Domain left = d, right = d;
            if (vertical) {
                left.width.y = right.width.y = h / 2;
                left.centre.y -= h / 4;
                right.centre.y += h / 4;
            } else {
                left.width.x = right.width.x = h / 2;
                left.centre.x -= h / 4;
                right.centre.x += h / 4;
            }
            const Colour a = probe(left, 0, true);
            const Colour b = probe(right, 1, true);
            d.score = dot(a - b, a - b);
            domains.push_back(d);
        }
        const int split = size / 2;
        std::partial_sort(domains.begin(), domains.begin() + split, domains.end(),
                          [](const Domain& a, const Domain& b) {
                              return a.score == b.score ? a.index < b.index : a.score > b.score;
                          });
        Colour sum{};
        for (int j = 0; j < size; ++j) {
            const Domain& d = domains[j];
            if (j >= split) {
                sum = sum + probe(d, 2, false);
                continue;
            }
            const bool vertical = (mix64(key ^ std::uint64_t(d.index)) & 1u) != 0;
            Colour part{};
            for (int k = -1; k <= 1; ++k) {
                Domain leaf = d;
                if (vertical) {
                    leaf.width.y = h / 3;
                    leaf.centre.y += k * leaf.width.y;
                } else {
                    leaf.width.x = h / 3;
                    leaf.centre.x += k * leaf.width.x;
                }
                part = part + probe(leaf, 4 + k, false);
            }
            sum = sum + part;
        }
        return sum;
    }
}  // namespace bolt::angular
