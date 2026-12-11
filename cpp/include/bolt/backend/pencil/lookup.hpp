// The kept map as a look-up (docs/implementation.md 7.2): is a point seen from the
// pencil's origin (or along its direction)? The point is projected into the lattice and
// its distance is compared with the map's at the nearest lattice line, with a tolerance
// that the lattice's spacing and the slope of the surface met give. Where the map
// cannot say, or the segment crosses a cell that does not lend, the general path
// answers.
#pragma once

#include <cstdint>

#include "bolt/backend/pencil/visibility_map.hpp"

namespace bolt {

    // What the look-up of the map says of a point.
    struct LookupResult {
        // The point lies in a view's lattice (its frustum or rectangle, ahead of the
        // origin).
        bool covered = false;
        // The map can say: the nearest lattice line met nothing, or met a surface with
        // a known normal. Else the general path is needed.
        bool decided = false;
        bool visible = false;
        // The view and the nearest lattice point, the point's distance (along the line,
        // or from the lattice's plane) and the map's there, and the bound on how far a
        // point ON the surface met may pass the map's distance (below).
        Real distance = 0.0, map_distance = 0.0;
        std::size_t view = 0;
        int i = 0, j = 0;
        Real tolerance = 0.0;
    };

    // The look-up. The point is projected into the lattice and the lattice line nearest
    // to it is read from the map: it met nothing (the point is seen), or a surface at
    // the distance t with the unit normal n of the side met. Let c = |n . d| be the
    // cosine of the line's incidence on that surface and r the half diagonal of a
    // lattice cell over the length of the line's unnormalised direction (the largest
    // angle between the line to the point and the lattice line). A line within r of the
    // lattice line meets the plane of the surface at a distance of at most t (1 + r) c
    // / (c - r), so the distance of a point ON that surface passes the map's by at most
    //     t r (1 + c) / (c - r)               (PERSPECTIVE)
    //     (half diagonal) sqrt(1 - c^2) / c   (PARALLEL, from the lattice's plane)
    // plus numerics' pencil_distance_round of t: `tolerance`. The point is seen when
    // its distance is at most the map's plus that. Where c <= r (PARALLEL: c = 0) the
    // lattice does not resolve the surface's slope and the look-up does not decide. The
    // look-up errs only (1) where the line to the point and the lattice line pass an
    // edge on different sides, within the lattice's spacing of an edge (the BAND along
    // a shadow edge: its width is the lattice's spacing there), and (2) for a point
    // that lies within `tolerance` behind a surface that shadows it (the surface is
    // thinner than the lattice resolves, or in contact with the one behind it).
    LookupResult lookup(const PencilMap& map, Vec3 point);

    // The point of the pencil's lattice plane (or the origin) the segment from `point`
    // runs to: the origin of a PERSPECTIVE view, the foot of the line through `point`
    // on a PARALLEL view's plane.
    Vec3 pencil_target(const PencilView& view, Vec3 point);

    // Whether the segment from a to b crosses the region of the cell (closed in the
    // region, the segment from its start to its end).
    bool segment_crosses_region(const UnifiedCell& cell, Vec3 a, Vec3 b);

    // The general path: the transmittance of the segment from `point` (a point of cell
    // `cell`) to `target` (a point of cell `target_cell`, -1 the empty space) through
    // the cells it crosses, as a connection from an event takes it (carry/
    // transmittance.hpp): 0 or 1 for opaque content.
    Colour general_transmittance(const Carrier& carrier, int cell, Vec3 point,
                                 Vec3 target, int target_cell, std::uint64_t key);

    // How a point's visibility was answered.
    struct Visible {
        Colour transmittance{};
        // The map's look-up, or the general path (no view holds the point, a cell that
        // does not lend lies across the segment, the look-up could not decide).
        enum class How { LOOKUP, GENERAL } how = How::GENERAL;
        bool covered = false;
    };

    // The visibility of `point`, a point of cell `cell`, from the pencil: by the
    // look-up where it applies, else by the general path.
    Visible visible(const PencilMap& map, const Carrier& carrier, Vec3 point, int cell,
                    std::uint64_t key);

}  // namespace bolt
