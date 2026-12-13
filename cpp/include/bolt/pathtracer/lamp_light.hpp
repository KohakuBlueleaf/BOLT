// The lamps a scene has with no geometry and its sky map (docs/implementation.md 1.3) as the
// path tracer reads them: a connection from a point to each (next-event estimation), what a
// line that leaves the scene finds of each, and the directions their particles are born with.
// Written from 1.3's radiometry alone: no cell.
#pragma once

#include <limits>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // A connection from a point x to a lamp: the unit direction toward the light, the distance
    // to it (infinite for a directional lamp and the sky), `value` what multiplies the event's
    // f cos (a point or a spot lamp: I a / r^2; a directional lamp of half angle 0: E; the disc
    // and the sky: the radiance over the draw's density) and `pdf` the draw's density in solid
    // angle (0 for a delta).
    struct LampDraw {
        Vec3 direction;
        Real distance = std::numeric_limits<Real>::infinity();
        Colour value;
        Real pdf = 0.0;
    };

    class LampLight {
    public:
        explicit LampLight(const Scene& scene);

        // The lamps, in the order: the point lamps, the spots, the directional lamps, the sky
        // map (the constant environment is not one of them: a line finds it, 4.1).
        // The cumulative weights of the sky's pixels (the channels' sum times the solid angle).
        const std::vector<Real>& sky_cdf() const { return sky_cdf_; }
        int count() const { return points_ + spots_ + directionals_ + (sky_ ? 1 : 0); }
        // True for a lamp no line meets: a point, a spot, a directional lamp of half angle 0.
        bool delta(int l) const;
        // The connection from x: the point and the spot as they are; the disc by a direction
        // uniform in its cap (u); the sky by a pixel drawn in proportion to the channels' sum
        // of its radiance times its solid angle and a direction uniform in the pixel's solid
        // angle.
        LampDraw toward(int l, Vec3 x, Vec2 u) const;
        // The density with which `toward` draws the direction d (0 for a delta).
        Real pdf(int l, Vec3 d) const;
        // The radiance of lamp l a line that leaves the scene along d finds (0 for a delta).
        Colour radiance(int l, Vec3 d) const;

        // The lamps inside the scene, whose particles are born at their place: the point lamps,
        // then the spots. Their power as the tracer's source table counts it (the channels' sum
        // of the flux over pi: 4 I for a point, 2 ((1 - cos i) + (cos i - cos o) / 3) I for a
        // spot), their place, their colour (the intensity) and a particle's direction (the
        // point's uniform on the sphere; the spot's by the density of its own law in the cone).
        int inner_count() const { return points_ + spots_; }
        Real inner_power(int k) const;
        Vec3 inner_position(int k) const;
        Colour inner_colour(int k) const;
        Vec3 inner_direction(int k, Vec2 u) const;

        // The lamps beyond the scene, whose particles enter across a disc that covers it: the
        // directional lamps, then the sky map. Their power through a unit of the disc's area
        // (the channels' sum: E for a directional lamp, the integral of the map over the
        // sphere), and a particle's direction of travel with its colour (E; the radiance of the
        // pixel drawn: a particle's flux is its source's share in that colour).
        int outer_count() const { return directionals_ + (sky_ ? 1 : 0); }
        Real outer_power(int k) const;
        Vec3 outer_direction(int k, Vec2 u, Colour* colour) const;

    private:
        // The pixel of the sky a direction looks at.
        int sky_pixel(Vec3 d) const;
        // A direction uniform in the solid angle of the pixel drawn by u, and the pixel.
        Vec3 sky_draw(Vec2 u, int* pixel) const;
        Colour sky_colour(int pixel) const;

        const Scene& scene_;
        int points_ = 0, spots_ = 0, directionals_ = 0;
        bool sky_ = false;
        // The sky's pixels: the cumulative weights (the channels' sum times the solid angle).
        std::vector<Real> sky_cdf_;
    };

}  // namespace bolt
