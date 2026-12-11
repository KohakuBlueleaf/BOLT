#include "bolt/backend/lamp/lamp_pencil.hpp"

#include <cmath>
#include <stdexcept>

#include "bolt/core/squares.hpp"

namespace bolt {

    Pencil make_pencil(const PencilDescription& d) {
        if (d.size < 1) {
            throw std::invalid_argument("pencil: the lattice size is 1 or more");
        }
        switch (d.shape) {
            case PencilDescription::Shape::SPHERE:
                return cube_pencil(d.origin, d.size);
            case PencilDescription::Shape::CONE:
                if (!(d.cone_angle > 0.0 && d.cone_angle < 0.5 * PI)) {
                    throw std::invalid_argument("pencil: a cone's angle is below pi / 2");
                }
                return spot_pencil(d.origin, d.axis, d.cone_angle, d.size);
            case PencilDescription::Shape::PARALLEL:
                if (!(d.radius > 0.0)) {
                    throw std::invalid_argument("pencil: a parallel pencil needs the sphere");
                }
                return directional_pencil(d.axis, d.centre, d.radius, d.size);
        }
        return {};
    }

    Colour pencil_point_power(const PencilDescription& d, const PencilView& view, int i,
                              int j) {
        Real scale = view.measure(i, j);
        if (d.shape == PencilDescription::Shape::PARALLEL) {
            // The lines of the disc of the scene's sphere carry the light; the rest of the
            // square misses the scene.
            const Vec3 across = view.start(i, j) - d.centre;
            const Vec3 off = across - dot(across, d.axis) * d.axis;
            if (dot(off, off) > d.radius * d.radius) {
                return Colour{};
            }
        } else if (d.law) {
            scale *= d.law(dot(view.direction(i, j), d.axis));
        }
        return scale * d.strength;
    }

}  // namespace bolt
