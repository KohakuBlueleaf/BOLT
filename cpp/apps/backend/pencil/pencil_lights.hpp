// The three lights whose pencils the programs show: a point light, a spot and a
// directional light, placed in a scene from the command line
// (light=point|spot|directional, pos=x,y,z, outer=degrees; the defaults come from the
// scene).
#pragma once

#include <algorithm>
#include <cmath>
#include <string>

#include "bolt/backend/pencil/pencil.hpp"
#include "bolt/core/squares.hpp"
#include "common/pencil_scenes.hpp"
#include "pencil_common.hpp"

namespace bolt {

    struct PencilLight {
        enum class Kind { POINT, SPOT, DIRECTIONAL } kind = Kind::POINT;
        // POINT, SPOT: the place. DIRECTIONAL: unused.
        Vec3 position{};
        // SPOT: the way it points. DIRECTIONAL: the way the light travels.
        Vec3 axis{};
        // SPOT: the angles (radians) of glTF's law a(c) = s^2.
        Real inner = 0.0, outer = 0.0;
        // The scene's bounding sphere.
        Vec3 centre{};
        Real radius = 0.0;

        const char* name() const {
            return kind == Kind::POINT  ? "point"
                   : kind == Kind::SPOT ? "spot"
                                        : "directional";
        }

        // A light from the command line in the scene: pos= (else just in front of the
        // brightest emitter), light=, outer= (degrees, 40), dir= (the way a spot points
        // and a directional light travels).
        static PencilLight make(const PencilScene& s, const PencilArgs& args) {
            PencilLight l;
            const std::string kind = args.text("light", "point");
            l.kind = kind == "spot"          ? Kind::SPOT
                     : kind == "directional" ? Kind::DIRECTIONAL
                                             : Kind::POINT;
            l.centre = s.centre;
            l.radius = s.radius;
            if (!args.point("pos", &l.position)) {
                l.position = default_light_position(s);
            }
            // The way it points: toward the scene's centre (a slant downward when the
            // light is at the centre), or dir=x,y,z.
            const Vec3 toward = s.centre - l.position;
            l.axis = length(toward) > 0.0 ? normalize(toward)
                                          : normalize(Vec3{0.3, -1.0, 0.2});
            Vec3 given;
            if (args.point("dir", &given)) {
                l.axis = normalize(given);
            }
            l.outer = args.real("outer", 40.0) * PI / 180.0;
            l.inner = 0.7 * l.outer;
            return l;
        }

        Pencil pencil(int size) const {
            switch (kind) {
                case Kind::POINT:
                    return cube_pencil(position, size);
                case Kind::SPOT:
                    return spot_pencil(position, axis, outer, size);
                case Kind::DIRECTIONAL:
                    break;
            }
            return directional_pencil(axis, centre, radius, size);
        }

        // The angular law toward the unit direction d (1 for the others).
        Real law(Vec3 d) const {
            if (kind != Kind::SPOT) {
                return 1.0;
            }
            const Real c = dot(d, axis), co = std::cos(outer), ci = std::cos(inner);
            const Real s = ci > co
                               ? std::clamp((c - co) / (ci - co), Real(0.0), Real(1.0))
                               : (c >= ci ? 1.0 : 0.0);
            return s * s;
        }

        // Whether the light reaches the point at all (the spot's cone).
        bool reaches(Vec3 point) const {
            return kind != Kind::SPOT || law(normalize(point - position)) > 0.0;
        }

        // The point the segment from `point` to the light runs to, and the cell holding
        // it.
        Vec3 target(Vec3 point) const {
            if (kind == Kind::DIRECTIONAL) {
                return point - dot(point - (centre - radius * axis), axis) * axis;
            }
            return position;
        }
    };

}  // namespace bolt
