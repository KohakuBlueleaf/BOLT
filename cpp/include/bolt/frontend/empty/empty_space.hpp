// The empty space as a unified cell, with its sources (docs/implementation.md 4, 4.1,
// 5.3).
// The cell owns no region: its operator is geometry alone (the assembly's table), so it
// has
// the ability EMPTY, no face and no entries. It holds the sink and the sources that
// have no
// geometry of their own, each in its ray form (emit, toward, the sink's EMIT; no source
// has
// a field form, except the environments: when every source is an environment the cell also
// declares `source.sky`, whose field form is the table's sink). Everything is given in the cell's frame, the world's (identity
// placement),
// with the scene's bounding sphere (centre, radius) that holds every region. What each
// source does for the lamp side and the read, and whether a line can reach it, is the
// table of 5.3.
#pragma once

#include <memory>
#include <vector>

#include "bolt/frontend/empty/environment_map.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // Power per steradian, a channel each, radiated from a place in every direction.
    struct PointSource {
        Vec3 position;
        Colour intensity;
    };

    // A point source with intensity I a(cos t), t the angle to `axis` (a unit vector,
    // the
    // way the light points). The law is that of glTF's punctual spot: a(c) = s(c)^2
    // with
    // s = clamp((c - cos outer) / (cos inner - cos outer), 0, 1) (s = 1 for c at least
    // cos inner when the two are equal). 0 <= inner <= outer <= pi, radians.
    struct SpotSource {
        Vec3 position;
        Vec3 axis;
        Real inner_angle = 0.0, outer_angle = 0.0;
        Colour intensity;
    };

    // The irradiance on a surface perpendicular to the light, light travelling along
    // `direction` (a unit vector). `half_angle` 0 (radians) is a delta in direction; above
    // 0, below pi / 2, it is a disc: the uniform radiance E / Omega over the cap of that
    // half angle about -direction, Omega = 2 pi (1 - cos half_angle), so that the
    // irradiance on a perpendicular surface is still E. A disc is a source that a line
    // that leaves the scene can find (its cap), a delta is not.
    struct DirectionalSource {
        Vec3 direction;
        Colour irradiance;
        Real half_angle = 0.0;
    };

    // Radiance L reaching the scene from every direction.
    struct ConstantEnvironment {
        Colour radiance;
    };

    // The spot's angular law a(cosine).
    Real spot_attenuation(const SpotSource& spot, Real cosine);

    class EmptySpace {
    public:
        // The scene's bounding sphere: every region lies inside it.
        EmptySpace(Vec3 centre, Real radius);

        // Adds a source (throws std::invalid_argument for a negative power, a direction
        // that is not a unit vector or angles out of order).
        EmptySpace& add(const PointSource& source);
        EmptySpace& add(const SpotSource& source);
        EmptySpace& add(const DirectionalSource& source);
        EmptySpace& add(const ConstantEnvironment& source);
        EmptySpace& add(const EnvironmentMap& source);

        // The lattice of the environments' parallel pencils: 2 d^2 directions over the sphere,
        // equal in solid angle, each one pencil of the lamp end's raster (default 8: 128
        // pencils); 0: the environments' lines. Set before unified().
        EmptySpace& sky_pencils(int d);

        // The COMPARISON setting: every source is declared in its ray form alone (the environment
        // too: its lattice of parallel pencils is the lamp end's, none in the field). By default the
        // environments are the cell's FIELD part (the sky, laid by the lamp side as the right-hand
        // side) and the other sources (point, spot, directional) its ray part, the pencils of the
        // environments being the read's (`SourcePencil::in_field`). `emit`, `toward` and
        // `bounds.power` hold every source (the tally's truth and the comparison); the ray part alone
        // is `emit_rays` / `rays_power` / `emit_rest` / `toward_rays`, and the lamp end draws only that.
        // Set before unified().
        EmptySpace& sources_as_rays(bool rays);

        // The unified cell: no region, ability EMPTY, the sources' forms, the sink.
        UnifiedCell unified() const;

    private:
        struct State;
        std::shared_ptr<State> state_;
    };

}  // namespace bolt
