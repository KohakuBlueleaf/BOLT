// A scene's empty space (docs/implementation.md 1.3, 5.3): the cell whose sources are the
// scene's lamps without geometry and its sky, one source each, in the order point lights,
// spot lights, directional lights, then the sky map or the constant environment.
#pragma once

#include "bolt/frontend/empty/empty_space.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // The empty space of `scene`, with the bounding sphere (centre, radius) that holds every
    // region. validate_lamps runs first (it throws std::invalid_argument naming the lamp it
    // refuses). A point light is a PointSource, a spot light a SpotSource (the same glTF
    // law), a directional light a DirectionalSource (its half angle the source's), the sky
    // map an EnvironmentMap of the same table, the constant environment a
    // ConstantEnvironment. Every lamp of the scene is read: nothing is dropped.
    //
    // `sky_d` is the lattice of the environment's parallel pencils (EmptySpace::sky_pencils).
    //
    // `sources_as_rays` is the comparison setting (EmptySpace::sources_as_rays).
    UnifiedCell scene_empty_space(const Scene& scene, Vec3 centre, Real radius, int sky_d = 8,
                                  bool sources_as_rays = false);

}  // namespace bolt
