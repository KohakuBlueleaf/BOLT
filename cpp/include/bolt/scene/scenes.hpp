// The scenes of docs/implementation.md section 10, built in code. Every surface lies in
// a region (A3); the camera is a pinhole of width x height pixels.
#pragma once

#include <string>

#include "bolt/scene/types.hpp"

namespace bolt {

    // Scene 1: a closed room of six slab regions, each wall's inner surface lying in
    // its slab's inner face, and an emitting panel lying in the ceiling slab's inner
    // face.
    Scene scene_room(int width, int height);

    // Scene 2: scene 1 and a box standing on the floor in a tight region (a sealed
    // contact with the floor slab's top face).
    Scene scene_box(int width, int height);

    // Scene 3: scene 1 and a sphere (a closed mesh of 36,480 triangles) resting on the
    // floor in a tight box region.
    Scene scene_sphere(int width, int height);

    // Scene 4: two rooms, the wall between them cut into three regions around a door;
    // the panel is in the first room, the camera in the second.
    Scene scene_two_rooms(int width, int height);

    // Scene 5: scene 1 and a long wall whose region is cut in two (its surfaces are
    // clipped content of both), and a box whose region is turned by 30 degrees about
    // the vertical.
    Scene scene_wall_box(int width, int height);

    // The furnace: scene 1's room with no panel, every surface emitting le and of
    // albedo rho.
    Scene scene_furnace(int width, int height, Colour le, Colour rho);

    // The scene by its name: room, box, sphere, two_rooms, wall_box, furnace (le 1, rho
    // 0.5). An unknown name throws std::invalid_argument.
    Scene scene_by_name(const std::string& name, int width, int height);

    // The scene moved as a whole: every point p goes to R (scale p) + shift, with R the
    // rotation by angle_degrees about the unit axis; regions and the camera move with
    // it.
    Scene transform_scene(const Scene& scene, double scale, Vec3 axis,
                          double angle_degrees, Vec3 shift);

    // A pinhole camera at eye looking at target, with horizontal field of view
    // fov_x_degrees, the image's up as near to the world's +y as the view allows.
    Camera look_at(Vec3 eye, Vec3 target, double fov_x_degrees, int width, int height);

}  // namespace bolt
