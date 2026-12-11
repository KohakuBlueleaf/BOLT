// The lamps a scene has with no geometry of their own, and its sky (docs/implementation.md
// 1.3): data only. Each is the front end's description of a source of the empty space
// (5.3): a point, a spot, a directional lamp, and an environment map. Colour is three
// independent channels; every quantity is radiometric in the scene's units (a length is a
// length of the scene, the power of a lamp is in the units of its channel).
#pragma once

#include <vector>

#include "bolt/core/colour.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    // Power per steradian, radiated from a place in every direction: it lays the irradiance
    // I / r^2 on a surface at distance r that faces it (the cosine of the event is the
    // surface's); its power is 4 pi I.
    struct PointLamp {
        Vec3 position;
        Colour intensity;
    };

    // A point light of intensity I a(cos t), t the angle to `axis` (a unit vector, the way
    // the light points), with glTF's law a(c) = s^2, s = clamp((c - cos outer) / (cos inner
    // - cos outer), 0, 1) (s = 1 for c at least cos inner when the two are equal);
    // 0 <= inner <= outer <= pi, radians. Its power is I 2 pi ((1 - cos inner) + (cos inner -
    // cos outer) / 3).
    struct SpotLamp {
        Vec3 position;
        Vec3 axis;
        Real inner_angle = 0.0, outer_angle = 0.0;
        Colour intensity;
    };

    // Light travelling along `direction` (a unit vector) that lays the irradiance E on a
    // surface perpendicular to it (a sun). `half_angle` 0 is a delta in direction; above 0
    // (radians, below pi / 2) it is a disc: a uniform radiance E / Omega over the cap of
    // half angle `half_angle` about -direction, Omega = 2 pi (1 - cos half_angle), so that
    // the irradiance on a perpendicular surface is still E. The power through a disc of
    // radius R across it is E pi R^2.
    struct DirectionalLamp {
        Vec3 direction;
        Colour irradiance;
        Real half_angle = 0.0;
    };

    // The sky: the radiance that reaches the scene from every direction as a table by
    // direction, held as it is given (one radiance a pixel, constant over the pixel's solid
    // angle): `width` x `height` pixels of linear rgb, 3 reals a pixel, rows from the top;
    // row j holds the polar angles from +y, pi j / height to pi (j + 1) / height; column i
    // the azimuths of atan2(z, x) taken in [0, 2 pi), 2 pi i / width to 2 pi (i + 1) /
    // width. The value of a pixel is the radiance seen looking ALONG a direction of the
    // pixel (a line that leaves the scene along d finds sky(d)). Empty (width 0) when the
    // scene has none.
    struct SkyMap {
        int width = 0, height = 0;
        std::vector<Real> rgb;
        bool empty() const { return width == 0; }
    };

}  // namespace bolt
