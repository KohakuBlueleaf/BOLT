// The surfaces of the lent triangles (docs/implementation.md 7.2): the adjacency of the
// triangles by the edges they share exactly, and the connected same-facing components a
// pencil sees. Both are found from the triangles' own vertices.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "bolt/core/vec.hpp"

namespace bolt {

    // The neighbour of every edge of every triangle: edge k of triangle t runs from
    // corner k to corner k + 1. A neighbour is the one triangle whose edge has the same
    // two corners (every coordinate equal) in the opposite direction (a consistently
    // wound surface); -1 where no triangle, or more than one, or one that runs the edge
    // the same way, shares it.
    struct Adjacency {
        std::vector<std::array<int, 3>> neighbour;
        // The directed edges looked up (the triangles' edges that are not degenerate)
        // and those that found their neighbour.
        long edges = 0, shared = 0;
    };

    Adjacency build_adjacency(const std::vector<std::array<Vec3, 3>>& triangles);

    // The components of the triangles for a pencil: `facing` is -1 or +1 (the side of
    // the triangle the origin or the direction is on), or 0 for a triangle edge-on to
    // it. Two triangles are joined across a shared edge when they face alike. Returns
    // the number of each triangle's component (the least triangle of it; -1 for facing
    // 0), `count` their number, and in `cut` for each triangle the bits of its edges
    // that are a boundary or a silhouette: no neighbour, or a neighbour that faces the
    // other way (or edge-on), or it is itself edge-on.
    std::vector<int> components(const Adjacency& adjacency,
                                const std::vector<signed char>& facing,
                                std::vector<std::uint8_t>* cut, long* count);

}  // namespace bolt
