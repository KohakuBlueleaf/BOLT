// The identity of the two realisations (docs/implementation.md 7.2, 9): the map by
// raster against the map by lines on the same lattice.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/pencil/visibility_map.hpp"

namespace bolt {

    // The class of a lattice point of the comparison.
    enum class PencilAgreement : std::uint8_t {
        // The same kind, cell and key (where both are known), the distance equal to
        // numerics' pencil_distance_round, the side the same.
        AGREE,
        // The same distance, another piece: the line goes through an edge or a seam
        // shared by two pieces and the two realisations' tie rules gave it to different
        // ones.
        TIED,
        // Different, and a lattice point within one step of the point has another hit
        // in one of the two maps: the line passes within the lattice's spacing of an
        // edge as the lattice sees it.
        BAND,
        // Different with no edge near: a fault.
        UNEXPLAINED,
    };

    struct MapComparison {
        long points = 0, agree = 0, tied = 0, band = 0, unexplained = 0;
        // Agreeing points whose side differs, and the worst relative difference of the
        // distances among them.
        long side_wrong = 0;
        Real worst_distance = 0.0;
        // By view, the class of each lattice point (filled on request).
        std::vector<std::vector<PencilAgreement>> classes;
    };

    // Whether a lattice point within one step of (i, j) of the view holds another piece
    // than (i, j) does in this map: an edge, as the lattice sees it, lies within the
    // spacing of the line.
    bool lattice_edge_near(const PencilMap& map, std::size_t view, int i, int j);

    // The same as the finer lattice `fine` sees it (the same pencil with `factor` times
    // the lattice points along each axis, each lattice cell of `coarse` holding factor
    // x factor of its cells): whether a point of the fine lattice within one coarse
    // step of (i, j) holds another piece than the coarse map does at (i, j). It finds
    // the edges and the slivers that the coarse lattice's own neighbours miss.
    bool finer_edge_near(const PencilMap& coarse, const PencilMap& fine,
                         std::size_t view, int i, int j, int factor);

    // The comparison of `raster` with `lines` (the same pencil; throws
    // std::invalid_argument for two that differ in shape).
    MapComparison compare_maps(const PencilMap& raster, const PencilMap& lines,
                               bool keep_classes);

}  // namespace bolt
