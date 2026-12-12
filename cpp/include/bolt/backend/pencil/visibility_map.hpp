// The visibility map of a pencil (docs/implementation.md 7.2): for every lattice point
// the first thing its line meets: the cell, the cell's key of what was met, the
// distance along the line, the side. One map, two realisations of it with one
// interface:
//   BY LINES   the carrier's walk of each lattice line (carry/carrier.hpp): the general
//              path, every cell;
//   BY RASTER  the triangles that cells with the ability LENDS_TRIANGLES lend, placed
//              by the cell's pose and rasterised into the lattice (edge functions, one
//              tie rule, the distance exact along the line, the nearest kept); the
//              cells that hold content and do not lend are answered by lines for the
//              lattice points whose lines cross their regions and merged by distance.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <functional>
#include <limits>
#include <unordered_map>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/pencil/pencil.hpp"

namespace bolt {

    enum class PencilMode { LINES, RASTER };

    // What a lattice line met first.
    struct PencilHit {
        // NONE: nothing (the line leaves every region). SURFACE: an event of a cell
        // (its key and normal known). ABSORBED: the cell took the line (the back of a
        // one-sided surface, a cell with no ray part): by raster the key and normal are
        // known, by lines not (an ENDED answer carries no record). TURNED: a cell's
        // pass that turns the line (the pencil ends there). EMITTER: an emit answer. UNRESOLVED: the
        // cell ended the line by a work budget (Answer::unresolved: a line trapped in glass), which
        // is neither an absorption nor a loss: `unresolved` holds the weight it still carried and
        // the map counts the line (PencilCounts::unresolved_lines).
        enum class Kind : std::uint8_t { NONE, SURFACE, ABSORBED, TURNED, EMITTER, UNRESOLVED };
        Kind kind = Kind::NONE;
        // UNRESOLVED: the weight the line still carried when the budget ended it, a channel each
        // (for the unit line of a map: what arrived).
        Colour unresolved{};
        // The cell (its number in the carrier) and the cell's key of what was met
        // (Visibility::key); `key_known` says whether the key and the normal are given.
        int cell = -1;
        bool key_known = false;
        std::uint64_t key = 0;
        // The distance along the (unit) line from its start: infinity for NONE.
        Real distance = std::numeric_limits<Real>::infinity();
        // +1 the front side met, -1 the back side; 0 when unknown.
        int side = 0;
        // The unit normal of the side met, in the world (zero when unknown).
        Vec3 normal{};
    };

    // What a map cost, by realisation (docs/implementation.md 7.2 gives the table).
    struct PencilCounts {
        // Lattice points (lines) asked, and those the cell ended by a work budget (UNRESOLVED).
        long lattice_points = 0;
        long traced_points = 0;  // LINES only, so a pilot survives a later switch to raster.
        long unresolved_lines = 0;
        // BY LINES: the answers of cells asked (a segment of a line inside a cell), the
        // stretches through the empty space (a search for the next region), and the
        // entries into cells.
        long answers = 0, empty_stretches = 0, cells_crossed = 0;
        // BY RASTER: the triangles lent and submitted, those set aside (behind the
        // origin, outside the lattice, edge-on), the lattice points tested (inside the
        // bounding boxes of the triangles' projections) and covered (inside a triangle:
        // the sum over triangles).
        long triangles_submitted = 0, triangles_set_aside = 0, points_tested = 0,
             points_covered = 0;
        // BY RASTER: lines tested against non-lending cells (including misses),
        // and the answers actually asked of those cells.
        long merged_lines = 0, merged_answers = 0;
        // BY RASTER, the surfaces: the directed edges of the lent triangles looked up
        // for a neighbour (once a map: the adjacency of the lent cells), those that two
        // triangles share exactly with opposite directions, and the connected
        // same-facing components found (summed over the views: once a view).
        long edges_looked_up = 0, edges_shared = 0, components = 0;
        // The faces' raster (the crossings of the first segment, `crossings` of make_map): the
        // triangles of the faces of the carrying cells submitted, the lattice points tested
        // and covered.
        long face_triangles = 0, face_points_tested = 0, face_points_covered = 0;

        void add(const PencilCounts& other);
    };

    // The planes that the lent triangles overlapping a lattice cell lie in, kept up to
    // this many (a capacity: a cell with more says so and the look-up cannot say).
    constexpr int PENCIL_CELL_PLANES = 8;

    // The surfaces (connected same-facing components) kept for a lattice cell, up to
    // this many.
    constexpr int PENCIL_CELL_GROUPS = 6;

    // A lent triangle: its cell and the cell's key of it.
    struct PencilTriangleId {
        int cell = -1;
        std::uint64_t key = 0;
        bool operator==(const PencilTriangleId& o) const {
            return cell == o.cell && key == o.key;
        }
    };
    struct PencilTriangleIdHash {
        std::size_t operator()(const PencilTriangleId& t) const {
            return static_cast<std::size_t>(
                (static_cast<std::uint64_t>(t.cell) + 1) * 0x9e3779b97f4a7c15ULL ^
                (t.key * 0xbf58476d1ce4e5b9ULL + (t.key >> 29)));
        }
    };

    // What the raster knows of everything that lent triangles put in one lattice CELL
    // (the rectangle of the lattice coordinates (a, b) +- (1 / width, 1 / height) about
    // a lattice point): not only the line of its centre but every line that passes
    // through it. The planes of the lent triangles that overlap it (coplanar to
    // rounding, either way up), each with whether ONE triangle of it has the four
    // corners of the cell inside (then every line through the cell crosses that
    // triangle). The look-up's three-valued answer rests on it.
    struct PencilCell {
        struct Plane {
            // The unit normal n and the offset d of the plane: n . x = d.
            Vec3 normal{};
            Real offset = 0.0;
            bool covered = false;
            // The plane's triangles are partly covered: by the constant coverage `cover`, or by a
            // coverage that varies (a map cannot say; a line does).
            Real cover = 1.0;
            bool varies = false;
        };
        // Some plane of the cell is partly covered: the surfaces' rule (which takes every lent
        // triangle for an opaque blocker) is not applied.
        bool partial = false;
        std::uint8_t count = 0;
        // More planes overlap the cell than it keeps.
        bool overflow = false;
        Plane plane[PENCIL_CELL_PLANES];

        // One SURFACE that reaches the cell: the triangles of one connected component
        // (joined across the edges two lent triangles share exactly, cut at a boundary
        // edge and at a silhouette edge, an edge whose two triangles face the origin
        // differently), seen from the pencil.
        struct Group {
            // The component's number in PencilMap::component (the first triangle's).
            int component = -1;
            // An edge of the component that is a boundary or a silhouette crosses the
            // cell (a bound that never misses): the surface does not cover it.
            bool open = false;
            // The lines through the cell meet the surface this many times (the centre's
            // line: 0, 1, or 2 for two or more): with no such edge across the cell, the
            // surface covers it that many times over.
            std::uint8_t sheets = 0;
            // Bounds on the distance along the lines through the cell at which they
            // meet the planes of its triangles (never narrower than the truth).
            Real nearest = std::numeric_limits<Real>::infinity();
            Real farthest = 0.0;
        };
        std::uint8_t groups = 0;
        // More surfaces reach the cell than it keeps.
        bool group_overflow = false;
        Group group[PENCIL_CELL_GROUPS];
    };

    // The cell records of one view, in BANDS of PENCIL_BAND_ROWS lattice rows each made when a
    // triangle reaches it (the band's own thread makes it, so the records are first touched in
    // parallel); a band no triangle reaches has none and its cells are the empty record. A map
    // by lines has none (`PencilMap::cells` is empty).
    constexpr int PENCIL_BAND_ROWS = 16;
    struct PencilCells {
        int width = 0, height = 0;
        std::vector<std::shared_ptr<PencilCell[]>> band;

        void init(int w, int h) {
            width = w;
            height = h;
            band.assign(static_cast<std::size_t>((h + PENCIL_BAND_ROWS - 1) / PENCIL_BAND_ROWS), nullptr);
        }
        // Makes the records of band `b` (empty records: the cell's own initial values).
        void allocate(int b) {
            const int rows = std::min(PENCIL_BAND_ROWS, height - b * PENCIL_BAND_ROWS);
            band[static_cast<std::size_t>(b)] = std::shared_ptr<PencilCell[]>(
                new PencilCell[static_cast<std::size_t>(rows) * static_cast<std::size_t>(width)]);
        }
        PencilCell& make(int i, int j) {
            return band[static_cast<std::size_t>(j / PENCIL_BAND_ROWS)]
                       [static_cast<std::size_t>(j % PENCIL_BAND_ROWS) * static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(i)];
        }
        const PencilCell& at(int i, int j) const {
            static const PencilCell none;
            const std::shared_ptr<PencilCell[]>& b = band[static_cast<std::size_t>(j / PENCIL_BAND_ROWS)];
            return b ? b[static_cast<std::size_t>(j % PENCIL_BAND_ROWS) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(i)]
                     : none;
        }
    };

    // A face of a region that a lattice line crosses before it meets what it meets: the cell,
    // the face, whether the line enters the cell by it, the face coordinates of the crossing
    // and its distance along the line from the line's start.
    struct PencilCrossing {
        int cell = -1, face = -1;
        bool entering = false;
        Vec2 st{};
        Real distance = 0.0;
    };

    struct PencilMap {
        Pencil pencil;
        PencilMode mode = PencilMode::LINES;
        // By view, the hit of lattice point (i, j) at j * width + i.
        std::vector<std::vector<PencilHit>> hits;
        // By view, the cell of lattice point (i, j) at j * width + i: made by the
        // raster only (empty for a map by lines, which knows only the lines of the
        // lattice points).
        std::vector<PencilCells> cells;
        // By view, by lent triangle (in the order of the carrier's cells and their
        // lent triangles), the number of its component: the same-facing surface it is
        // part of (see PencilCell::Group); -1 for a triangle edge-on to the origin.
        std::vector<std::vector<int>> component;
        // The number of a lent triangle in that order.
        // Shared by the maps made with one PencilWork (it is the carrier's, not the pencil's).
        std::shared_ptr<const std::unordered_map<PencilTriangleId, int, PencilTriangleIdHash>> triangle_index;
        int triangle_of(int cell, std::uint64_t key) const {
            if (!triangle_index) {
                return -1;
            }
            const auto it = triangle_index->find({cell, key});
            return it == triangle_index->end() ? -1 : it->second;
        }
        // By view, when the map was made with `crossings`: the faces of the cells that carry
        // light (a ray part that is not the field's table) that the lattice lines cross, by
        // lattice point as a list (`crossing_first[view][p]` to `[p + 1]` of
        // `crossing_list[view]`, in the order of distance); by lines the faces the walk entered
        // and left up to the first meeting (the entry into the cell met included), by raster
        // every face a line crosses (the lines' own meeting decides which count).
        std::vector<std::vector<int>> crossing_first;
        std::vector<std::vector<PencilCrossing>> crossing_list;
        // By view (PERSPECTIVE): the cell that holds the origin strictly, or -1.
        std::vector<int> origin_cell;
        // The cells that hold content and do not lend (a segment through one of them is
        // answered by the general path).
        std::vector<int> unlent_cells;

        const PencilHit& at(std::size_t view, int i, int j) const {
            const PencilView& v = pencil.views[view];
            return hits[view][static_cast<std::size_t>(j) *
                                  static_cast<std::size_t>(v.width) +
                              static_cast<std::size_t>(i)];
        }
    };

    // The map of a pencil through the cells of `carrier`, by the mode asked; the counts
    // are added to *counts (may be null).
    // `lamp_end`: the map for the lamp end, whose lines are resumed where they meet. Then the
    // faces the lines cross before their first meeting are also made (the crossing lists above),
    // by the realisation's own means (the walk's record; the faces' raster), and a cell that is
    // a MEETING AT ITS FACE (meets_at_face) is met where the line enters its region: the hit is
    // TURNED at that distance, the line is resumed there and the cell answers it itself (its
    // pass, its weight, its crossings). Both realisations do the same.
    // `clip` (by raster only): a half space. The lent triangles that have no corner strictly
    // on the side `normal` looks to of the plane through `point` are left out (the real
    // geometry on the far side of a mirror, which an image pencil's lines do not meet): an IMAGE
    // pencil's lines are meant beyond the mirror's plane.
    struct PencilClip {
        Vec3 point{}, normal{};
    };
    //
    // `work`: what a map by raster makes of the carrier alone and not of the pencil (the lent
    // triangles in the world, their adjacency, the index of the triangles, the cells answered by
    // lines) is made once for a PencilWork and given to every map made with it that asks the same
    // way (the lamp end's or not, no clip); null: made for the map alone. A work belongs to one
    // carrier that does not change while it is used.
    class PencilWork {
    public:
        PencilWork();
        ~PencilWork();
        PencilWork(const PencilWork&) = delete;
        PencilWork& operator=(const PencilWork&) = delete;
        struct Impl;
        std::unique_ptr<Impl> impl;
    };
    PencilMap make_map(const Carrier& carrier, const Pencil& pencil, PencilMode mode,
                       PencilCounts* counts, bool lamp_end = false, const PencilClip* clip = nullptr,
                       PencilWork* work = nullptr);

    // Whether the first meetings of two lattice cells of one view are NOT one continuous
    // surface: one meets nothing and the other something; or both meet a surface and the meeting
    // of either lies off the plane of the other's (its point and unit normal) by more than the
    // lattice cell's own size at that distance (across the lines for a PARALLEL view, in angle for
    // a PERSPECTIVE one); where a normal is not known, another cell met. A shadow's edge on a
    // surface, a silhouette and a crease are such changes, whichever cell they belong to.
    bool surface_changes(const PencilView& v, const PencilHit& a, int ax, int ay, const PencilHit& b,
                         int bx, int by);

    // The first meeting of one world line (start o, unit direction d) by lines: the
    // carrier's walk through the cells, from the cell `start_cell` that holds o (-1:
    // the empty space) to the first event, end, turn or emitter. `key` keys the choice
    // at a point shared by cells.
    // `crossings`, when given, gets the faces the walk entered and left on the way.
    PencilHit meet_by_lines(const Carrier& carrier, Vec3 o, Vec3 d, int start_cell,
                            std::uint64_t key, PencilCounts* counts,
                            std::vector<PencilCrossing>* crossings = nullptr,
                            bool faces_meet = false);

    // The meeting of the line with ONE cell alone: the cell's answer to the line from
    // where the line enters its region (or from o when o lies in it), the distance
    // measured from o; NONE when the line does not meet the cell's region or passes
    // through it. `inside` says that o lies in the cell's region.
    // `key` keys the cell's answer (the line's own key, so the answer is the one the walk's would
    // be); `counts` may be null.
    PencilHit meet_in_cell(const Carrier& carrier, int cell, Vec3 o, Vec3 d,
                           bool inside, PencilCounts* counts, bool faces_meet = false,
                           std::uint64_t key = 0);

    // Whether a cell lends its triangles (the raster takes them) and whether it holds
    // content that has to be answered by lines (a region and no loan).
    bool lends_triangles(const UnifiedCell& cell);
    bool holds_unlent_content(const UnifiedCell& cell);

    // Whether the cell is a meeting at its face for a map made for the lamp end: it has a
    // region and is not empty, and it does not both lend its triangles and pass unchanged
    // what it does not meet (Ability::PASSES_UNCHANGED).
    bool meets_at_face(const UnifiedCell& cell);

}  // namespace bolt
