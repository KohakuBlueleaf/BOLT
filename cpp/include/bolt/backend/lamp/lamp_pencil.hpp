// A source whose lines are a PENCIL (docs/implementation.md 6.6, 7.2): one origin (a point
// or a spot) or one direction (a directional light), its lines laid on a regular lattice. The
// lamp end need not walk such a source's first segment line by line: the visibility map of
// the pencil gives, for every lattice point at once, what its line meets first.
//
// THE UNIFIED SOURCE DOES NOT YET SAY THAT ITS LINES ARE A PENCIL. What the type lacks is a
// declaration of that (a declared short cut, with an ability flag: the source's own list of
// pencils, each its origin or direction, the cone, the angular law, the strength, and the
// scene's sphere for a parallel one, and which of the cell's lines they replace). Until it has
// one the description is GIVEN to the lamp end, behind this one struct: what a source would
// declare, in the back end's own words (an origin or a direction, a cone, a law), with no kind
// in it.
#pragma once

#include <functional>
#include <vector>

#include "bolt/backend/pencil/pencil.hpp"
#include "bolt/core/colour.hpp"
#include "bolt/unified/source.hpp"

namespace bolt {

    // How the lamp end takes the first segment of a pencil source's lines.
    //   OFF     the cell's own lines (`source.emit`), walked as ever;
    //   LINES   the pencil's lattice, its first meetings by the map made BY LINES (the
    //           carrier's walk of each lattice line: the general path);
    //   RASTER  the same lattice, its first meetings by the map made BY RASTER (the cells
    //           that lend their triangles, the others answered by lines and merged).
    enum class PencilFirst { OFF, LINES, RASTER };

    struct PencilDescription {
        // SPHERE: lines from `origin` in every direction (the six faces of a cube); CONE: lines
        // from `origin` within `cone_angle` (radians, below pi / 2) of `axis`; PARALLEL: lines
        // along `axis` from the disc of the scene's sphere (`centre`, `radius`) across it.
        enum class Shape { SPHERE, CONE, PARALLEL, HEMISPHERE } shape = Shape::SPHERE;
        Vec3 origin{};
        Vec3 axis{};
        Real cone_angle = 0.0;
        // The angular law a(cosine of the angle to `axis`) of a CONE (empty: 1).
        std::function<Real(Real)> law;
        // The radiant intensity (power per steradian: SPHERE, CONE) or the irradiance on a surface
        // across the lines (PARALLEL), a channel each.
        Colour strength{};
        // PARALLEL: the sphere that holds every region.
        Vec3 centre{};
        Real radius = 0.0;
        // The side of the lattice (a view is size x size).
        int size = 0;
        // The power the pencil declares it stands for, a channel each (0: not declared). The
        // lattice's points carry it exactly: their powers are scaled by declared / sum, so a coarse
        // lattice never mis-integrates the law.
        Colour power{};
        // The offset of the lattice, as fractions in [-1, 1) of half a cell along each coordinate
        // (keyed by the pencil: 0 means none), and whether the lattice has the border row and
        // column (PencilView::border). A HEMISPHERE is one whole face and four half faces.
        Real shift_a = 0.0, shift_b = 0.0;
        bool border = false;
    };

    // The cell whose source the pencil is (its lines are drawn by that cell otherwise).
    struct LampPencil {
        int cell = -1;
        PencilDescription pencil;
        // The place of the pencil in its cell's declared `source.pencils` (the lamp end takes the
        // declared pencils itself); the largest value for a pencil given from outside.
        std::size_t source_pencil = static_cast<std::size_t>(-1);
    };

    // The description of a source's declared pencil on a lattice of `size`, and the side
    // that gives it about `points` lattice points with power (a cube's six views; a parallel
    // pencil's lattice holds the disc in a square, pi / 4 of it carries light).
    PencilDescription describe_pencil(const SourcePencil& source, int size);
    int pencil_size(const SourcePencil& source, Real points);

    // The factor, a channel each, by which the points' powers (pencil_point_power) of `pencil`
    // are scaled so that they sum to the declared power: declared / sum where both are positive,
    // 1 where the pencil declares no power on that channel or its lattice holds none.
    Colour pencil_power_scale(const PencilDescription& description, const Pencil& pencil);

    // The pencil of a description, and the power one lattice point carries: its solid angle (or its
    // area) times the strength and the law (a PARALLEL point carries the exact area of its lattice
    // cell inside the disc, so the lattice's power is the disc's to rounding, and none outside).
    // Throws std::invalid_argument for a size below 1 or a cone that is not below pi / 2.
    Pencil make_pencil(const PencilDescription& description);
    Colour pencil_point_power(const PencilDescription& description, const PencilView& view,
                              int i, int j);

}  // namespace bolt
