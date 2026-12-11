// The kept map as a look-up (docs/implementation.md 7.2): is a point seen from the
// pencil's origin (or along its direction)? The answer has three values: SEEN, HIDDEN
// and UNSURE (the map cannot say), and UNSURE points are RESOLVED by one line of the
// general path, so that the map with its resolve is exact and the lattice's size is
// only a cost.
#pragma once

#include <cstdint>

#include "bolt/backend/pencil/visibility_map.hpp"

namespace bolt {

    enum class Sight : std::uint8_t { SEEN, HIDDEN, UNSURE };

    // Why the map could not say.
    enum class Unsure : std::uint8_t {
        // It could: SEEN or HIDDEN.
        NOT,
        // No view holds the point (outside the frustum or the rectangle, or behind).
        UNCOVERED,
        // The map is one by lines: it knows the lines of the lattice points, not the
        // cells between them.
        NO_CELLS,
        // A cell that holds content and does not lend lies across the segment.
        UNLENT,
        // More planes of lent triangles reach the lattice cell that holds the point
        // than
        // the cell keeps (PENCIL_CELL_PLANES): a surface made of facets finer than the
        // cell, or a corner of many surfaces.
        MANY_PLANES,
        // A plane reaches the cell and the segment from the origin crosses it, but no
        // single triangle of it covers the whole cell: the line to the point may pass
        // beside the triangle (an edge or a gap between triangles).
        PARTIAL,
        // The origin lies in the plane of a triangle that reaches the cell.
        ON_PLANE,
    };
    constexpr int UNSURE_KINDS = 7;

    // What the look-up of the map says of a point.
    struct LookupResult {
        // The point lies in a view's lattice (its frustum or rectangle, ahead of the
        // origin).
        bool covered = false;
        Sight sight = Sight::UNSURE;
        Unsure why = Unsure::UNCOVERED;
        // The view and the lattice point (the cell that holds the point).
        std::size_t view = 0;
        int i = 0, j = 0;
    };

    // The look-up of the point's lattice cell (PencilCell), which holds every plane of
    // lent triangles that any line through it can meet. For each plane: if the point is
    // not behind it (the origin's side holds the point; on the plane counts as in
    // front: the point is on that surface) the segment from the origin to the point
    // does not cross the plane and the plane does not matter; if the point is behind it
    // the segment crosses it, and it is blocked when one triangle of the plane covers
    // the whole cell (every line through the cell crosses it), possibly blocked when
    // none does. HIDDEN: some plane surely blocks. UNSURE: none does, one may. SEEN: no
    // plane is crossed, so no lent triangle stands between. The answers SEEN and HIDDEN
    // are those of the general path (the exactness the check measures); the premise is
    // that a cell of the kind that lends answers a line with the first of its lent
    // triangles it meets.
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

    // The map's answer for a point, with the carrier: the look-up, or UNSURE (UNLENT)
    // when the segment from the point to the origin crosses a cell that holds content
    // and does not lend (the map carries their list; they are tested by their regions).
    LookupResult visible(const PencilMap& map, const Carrier& carrier, Vec3 point);

    // What was asked, answered by the map and resolved by a line (the lines of the
    // resolve are the cost of the look-ups).
    struct PencilLookupCounts {
        long asked = 0, seen = 0, hidden = 0, unsure = 0;
        // The UNSURE points by reason (Unsure; the entry NOT is 0).
        long by_reason[UNSURE_KINDS] = {};
        void add(const PencilLookupCounts& other);
    };

    // The exact visibility of `point`, a point of cell `cell`, from the pencil: the
    // map's answer where it is SEEN or HIDDEN, else one line of the general path.
    struct Visible {
        // 1 or 0 (opaque content), a channel each.
        Colour transmittance{};
        // The map's own answer and, if UNSURE, why.
        Sight sight = Sight::UNSURE;
        Unsure why = Unsure::UNCOVERED;
        // Resolved by a line of the general path (the map was UNSURE).
        bool resolved = false;
        bool covered = false;
    };
    Visible visible_exact(const PencilMap& map, const Carrier& carrier, Vec3 point,
                          int cell, std::uint64_t key, PencilLookupCounts* counts);

}  // namespace bolt
