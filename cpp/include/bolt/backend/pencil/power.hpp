// The power a light's lattice lays on the first piece each line meets (docs/
// implementation.md 7.2: the lamp end's first segment): the sum over the lattice points
// of the power a point carries, by what its line met first.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <utility>

#include "bolt/backend/pencil/visibility_map.hpp"

namespace bolt {

    struct PencilPower {
        // By (cell, key): the power laid on that piece (SURFACE hits).
        std::map<std::pair<int, std::uint64_t>, Real> on_piece;
        // By cell: the power taken by the cells that absorbed it with no key known
        // (ABSORBED), and what turned or hit an emitter; and what met nothing.
        std::map<int, Real> absorbed, other;
        Real escaped = 0.0;
        // The power of all lattice points.
        Real total = 0.0;
        // The power on pieces and the power absorbed, together.
        Real landed() const;
    };

    // The sum over lattice points of `weight(view, i, j)`, by the hit of the map there.
    PencilPower power_by_first_piece(const PencilMap& map,
                                     const std::function<Real(std::size_t view, int i, int j)>& weight);

}  // namespace bolt
