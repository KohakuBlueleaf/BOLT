// The kept map as a look-up (docs/implementation.md 7.2): is a point seen from the
// pencil's origin (or along its direction)? The answer has three values: SEEN, HIDDEN
// and UNSURE (the map cannot say), and UNSURE points are RESOLVED by one line of the
// general path, so that the map with its resolve is exact and the lattice's size is
// only a cost.
#pragma once

#include <cstdint>
#include <string>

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
        // The point's own surface is cut in the cell by a boundary or a silhouette edge
        // (it does not cover the cell).
        SURFACE_EDGE,
        // The point's own surface is met more than once by the lines through the cell
        // (it folds over itself as seen from the pencil).
        SURFACE_FOLD,
        // Another surface may stand between the origin and the point.
        SURFACE_OTHER,
        // The point's triangle is not known or not among the cell's surfaces.
        NO_OWN,
    };
    constexpr int UNSURE_KINDS = 11;
    const char* unsure_name(Unsure why);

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
        // SEEN: the share of the light that gets through the partly covered surfaces the segment
        // crosses (the product of 1 - cover, 13.5); 1 where there are none.
        Real factor = 1.0;
    };

    // The look-up of the point's lattice cell (PencilCell), which holds every plane and
    // every surface of lent triangles that any line through it can meet.
    //
    // By PLANE: for each plane: if the point is not behind it (the origin's side holds
    // the point; on the plane counts as in front: the point is on that surface) the
    // segment from the origin to the point does not cross the plane and it does not
    // matter; if the point is behind it the segment crosses it, and it is blocked when
    // one triangle of the plane covers the whole cell, possibly blocked when none does.
    //
    // By SURFACE (the point's triangle given by `own`): a surface (connected
    // same-facing component of the lent triangles, cut at boundary and silhouette
    // edges) that no cut edge crosses in the cell covers the whole cell as many times
    // as the lines through it meet it (`sheets`); a connected patch that faces the
    // origin, has no silhouette across the cell and is met once there maps one to one
    // onto the lines through the cell, so the line to a point of it meets it first at
    // that point. The point is SEEN when its own surface is of that kind in the cell
    // and every other surface is wholly beyond it (its nearest bound is not less than
    // the point's distance), HIDDEN when another surface that covers the cell is wholly
    // nearer than the point (its farthest bound is less), UNSURE otherwise.
    //
    // The two rules are each sound: the answer is the first of them that is SEEN or
    // HIDDEN. The premise is that a cell of the kind that lends answers a line with the
    // first of its lent triangles it meets, and that the triangles that share an edge
    // share its two corners exactly.
    LookupResult lookup(const PencilMap& map, Vec3 point,
                        const PencilTriangleId* own = nullptr);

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
    LookupResult visible(const PencilMap& map, const Carrier& carrier, Vec3 point,
                         const PencilTriangleId* own = nullptr);

    // What was asked, answered by the map and resolved by a line (the lines of the
    // resolve are the cost of the look-ups).
    struct PencilLookupCounts {
        long asked = 0, seen = 0, hidden = 0, unsure = 0;
        // The UNSURE points by reason (Unsure; the entry NOT is 0).
        long by_reason[UNSURE_KINDS] = {};
        void add(const PencilLookupCounts& other);
        // The UNSURE points by reason, as "reason N, reason N" (the reasons with none
        // left out).
        std::string reasons() const;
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
    //
    // `triangle_key` is the point's own triangle in `cell` (the cell's key of what the
    // point lies on: the Visibility record's key), if it is known: it lets the look-up
    // identify the point's surface.
    Visible visible_exact(const PencilMap& map, const Carrier& carrier, Vec3 point,
                          int cell, std::uint64_t key, PencilLookupCounts* counts,
                          const std::uint64_t* triangle_key = nullptr);

}  // namespace bolt
