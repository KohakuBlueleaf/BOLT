#include "bolt/frontend/empty/scene_sources.hpp"

#include <utility>

#include "bolt/scene/lamp_rules.hpp"

namespace bolt {

    UnifiedCell scene_empty_space(const Scene& scene, Vec3 centre, Real radius, int sky_d,
                                  bool sources_as_rays) {
        validate_lamps(scene);
        EmptySpace space(centre, radius);
        space.sky_pencils(sky_d);
        space.sources_as_rays(sources_as_rays);
        for (const PointLamp& l : scene.points) {
            space.add(PointSource{l.position, l.intensity});
        }
        for (const SpotLamp& l : scene.spots) {
            space.add(SpotSource{l.position, l.axis, l.inner_angle, l.outer_angle, l.intensity});
        }
        for (const DirectionalLamp& l : scene.directionals) {
            space.add(DirectionalSource{l.direction, l.irradiance, l.half_angle});
        }
        if (!scene.sky.empty()) {
            space.add(EnvironmentMap(scene.sky.width, scene.sky.height, scene.sky.rgb));
        } else if (scene.environment.x > 0.0 || scene.environment.y > 0.0 ||
                   scene.environment.z > 0.0) {
            space.add(ConstantEnvironment{scene.environment});
        }
        return space.unified();
    }

}  // namespace bolt
