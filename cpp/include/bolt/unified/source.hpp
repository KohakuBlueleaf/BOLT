// The source of a unified cell (docs/implementation.md 5.1): its emitters' light, in
// both forms. Emission is only here and in the answers' EMIT; no operator creates
// light.
#pragma once

#include <functional>
#include <vector>

#include "bolt/unified/ray_part.hpp"

namespace bolt {

    // The measure of a density: per area of the source's surface, or per solid angle at
    // the point it is seen from.
    enum class DensityMeasure { AREA, SOLID_ANGLE };

    // Field part: a right-hand-side vector on one set of the cell, of one arrival
    // class.
    struct SourceVector {
        SetId set;
        // The class by which the light arrives (the solve groups the vectors by it).
        int arrival_class = 0;
        // One colour a unknown of the set.
        std::vector<Colour> values;
    };

    // The source toward a point x: where it is drawn, its radiance, the density of the
    // draw and its measure.
    struct SourceToward {
        // True when a line can reach the source's point (a source with extent: a lamp,
        // even where it radiates nothing, a point behind its face, which gets radiance
        // 0); false only for a source with no extent that no line can meet (a point
        // light, later a directional one); the rest is then the connection's.
        bool reachable = false;
        Vec3 point{}, normal{};
        Colour radiance{};
        Real density = 0.0;
        DensityMeasure measure = DensityMeasure::AREA;
    };

    // What bounds the source, for choosing among sources.
    struct SourceBounds {
        // A box of the cell's frame holding every emitter.
        Vec3 box_lo{}, box_hi{};
        // The emitters' normals lie within the angle of this cosine about cone_axis
        // (-1: any).
        Vec3 cone_axis{};
        Real cone_cosine = -1.0;
        // The power emitted, a channel each.
        Colour power{};
    };

    struct Source {
        // Field part: the vectors.
        std::vector<SourceVector> field;
        // Ray part: the k-th of `of` lines of a lattice, u the number pair that places
        // it on the emitters and v the pair that gives its direction; the line starts
        // inside, its weight is the power it stands for (the `of` lines carry the
        // cell's emitted power).
        std::function<Line(int k, int of, Vec2 u, Vec2 v)> emit;
        // Ray part: the source toward the point x, u the number pair that places the
        // draw.
        std::function<SourceToward(Vec3 x, Vec2 u)> toward;
        // The bounds.
        SourceBounds bounds;
        // The number of emitters that have an analytic description (the ability's
        // data).
        int analytic_count = 0;

        // A cell with no source is legal.
        bool present() const { return !field.empty() || emit || toward; }
    };

}  // namespace bolt
