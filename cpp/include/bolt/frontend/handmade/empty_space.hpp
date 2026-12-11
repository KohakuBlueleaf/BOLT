// The empty space as a unified cell (docs/implementation.md 4, 4.1, 5.1): the cell that
// owns no region. Its operator is geometry alone (the table of section 4, the
// assembly's), its sources have no geometry: an optional point light and an optional
// constant environment.
#pragma once

#include <optional>

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // A point light: its place (in the cell's frame, the world's when the placement is
    // the identity) and its intensity in power per steradian, a channel each.
    struct PointLight {
        Vec3 position;
        Colour intensity;
    };

    // The empty space with a bounding sphere of the scene (centre, radius) and its
    // sources.
    //
    // The type holds "no region" as a CellGeometry with no face (has_region() is
    // false): no pieces, no entries, no field part; the ability EMPTY says the operator
    // is the table of section 4. The ray part is called only for a line that has left
    // every region of the scene (the line is at the sink: start INSIDE, `origin` and
    // `direction`): the answer is an EMIT of the environment's radiance times the
    // line's weight at distance infinity (point = the line's origin, cosine 1, density
    // 1 / (4 pi): the density in solid angle with which the environment draws a
    // direction), or ENDED when there is no environment.
    //
    // The source: the point light's lines go in every direction (weight: its power over
    // the lines), the environment's enter the bounding sphere (a point uniform on the
    // sphere, a direction with density cos / pi about the inward normal, weight:
    // radiance x pi x area over the lines). With both, emit(k, of, ...) gives the point
    // light the first of / 2 lines and the environment the rest. toward(x, u) chooses
    // the point light if u.x < 1/2 (when both exist, else the one there), with its
    // density multiplied by the probability of choosing it; the point light is reported
    // unreachable by a line (reachable = false), its `radiance` the irradiance it gives
    // a unit surface facing x (intensity / distance^2), its `point` its place, density
    // = the probability, measure AREA (a delta: a point has no area); the environment
    // is reachable, its `point` a point beyond the sphere in the drawn direction
    // (uniform on the sphere of directions), radiance L, density 1 / (4 pi) times the
    // probability, measure SOLID_ANGLE.
    HandmadeCell empty_space(Vec3 centre, Real radius, std::optional<PointLight> light,
                             std::optional<Colour> environment);

}  // namespace bolt
