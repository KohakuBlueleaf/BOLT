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

    // The second set (docs/implementation.md 10): rooms of slab regions, every object a
    // tight region of its own, every lamp a rectangle lying in the ceiling's inner
    // face.

    // A lamp as large as most of the ceiling over a box and a ball: very soft light.
    Scene scene_big_lamp(int width, int height);

    // A very small, very bright lamp over a box and a ball: hard shadows.
    Scene scene_small_lamp(int width, int height);

    // Two small lamps on opposite sides of the ceiling and a slim pillar between them.
    Scene scene_two_lamps(int width, int height);

    // Three staggered boxes like steps, each on the one below, and a slab lying on the
    // top one and overhanging it.
    Scene scene_steps(int width, int height);

    // A wall across the room in two parts with a floor-to-ceiling slit between them; a
    // long narrow lamp in the room behind it.
    Scene scene_slit(int width, int height);

    // Three rooms in a row, two walls with a doorway each (three parts a wall); the
    // lamp in the far room.
    Scene scene_three_rooms(int width, int height);

    // A room with a red and a green side wall, a tall box and a short box, one lamp.
    Scene scene_two_boxes(int width, int height);

    // An open-fronted box of five slabs standing on the floor, a ball resting inside it
    // on its bottom; the lamp above the box.
    Scene scene_enclosure(int width, int height);

    // The room of scene box with no lamp: the box's five visible faces emit (Le 2), a
    // lamp standing on a surface.
    Scene scene_emitting_box(int width, int height);

    // The room of scene box without its ceiling (no ceiling slab) and without a lamp,
    // open to a constant environment of radiance 1.
    Scene scene_open_sky(int width, int height);

    // Regions that are not boxes (docs/implementation.md 1.1).

    // Scene sphere with the ball's region a box with its eight corners cut, each as
    // close as leaves the ball inside (14 faces).
    Scene scene_sphere_tight(int width, int height);

    // Scene 1's room and an octagonal pillar (a closed mesh) in an octagonal-prism
    // region standing on the floor slab; the pillar's surfaces lie in its region's
    // faces.
    Scene scene_prism(int width, int height);

    // Scene 1's room and a wedge standing on the floor: a diffuse surface lies in its
    // slanted face (a face on no axis), others in its back and its two ends.
    Scene scene_ramp(int width, int height);

    // Sharp surfaces (docs/implementation.md 11).

    // Scene 1's room with a mirror lying in the back wall's face.
    Scene scene_mirror_wall(int width, int height);

    // Scene 1's room with a mirror box (a closed mesh, its own region) standing on the
    // floor beside a diffuse box.
    Scene scene_mirror_box(int width, int height);

    // A room with a small bright lamp and a thin tilted plate in its own prism region,
    // its top a mirror turned to throw the lamp's light onto the floor (a caustic with
    // a hard outline), and a second mirror lying in the left wall's face, in which it
    // is seen.
    Scene scene_mirror_tilt(int width, int height);

    // mirror_tilt with a lamp of half side 0.6 (of the same power): the caustic's
    // outline soft, wide enough that 256 samples a pixel resolve it.
    Scene scene_mirror_tilt_wide(int width, int height);

    // A medium (docs/implementation.md 13).

    // Scene 1's room and a block of fog standing on the floor under the lamp, its own
    // region (extinction 1.2, albedo 0.8, g 0.3).
    Scene scene_fog(int width, int height);

    // Rough surfaces (docs/implementation.md 13.1).

    // A room with two rows of five balls by roughness 0.05, 0.15, 0.3, 0.5 and 0.8: metal
    // (white) in front, plastic (red) behind, under a ceiling panel and a small bright
    // lamp.
    Scene scene_rough_row(int width, int height);

    // The fault page's glossy case: a gold ball (metal, roughness 0.2) under a ceiling
    // lamp, its highlight, beside a mirror ball and a diffuse ball (the scene kit's
    // blog_spheres without its glass ball).
    Scene scene_glossy_gold(int width, int height);

    // The furnace room (every surface emits 1, none reflects) with a rough ball on its
    // floor: a point of the ball shows the law's directional albedo.
    Scene scene_rough_furnace(int width, int height);

    // The smooth dielectric (docs/implementation.md 13.2).

    // A glass ball under a small ceiling lamp (the bright spot on the floor below it,
    // seen with the lamp's light bent through it), a red ball and a blue one beside it.
    Scene scene_glass_ball(int width, int height);

    // glass_ball with a lamp wide enough that the estimator resolves the bright spot.
    Scene scene_glass_caustic(int width, int height);

    // A slab of tinted glass (Beer-Lambert) standing before a red box and a green ball.
    Scene scene_glass_slab(int width, int height);

    // The furnace room with a clear glass ball, and the same with a slab of attenuating
    // glass: every pixel of either shows the value 13.2 gives.
    Scene scene_glass_furnace(int width, int height);
    Scene scene_glass_slab_furnace(int width, int height);

    // The frosted dielectric (docs/implementation.md 13.3).

    // Three frosted glass balls (roughness 0.1, 0.3, 0.6) before a red box and a green
    // ball, under a ceiling panel.
    Scene scene_frosted_row(int width, int height);

    // glass_slab's room with a frosted slab (roughness 0.25, tinted a little).
    Scene scene_frosted_slab(int width, int height);
    // frosted_slab as variants that say what they hold: with no attenuation, with the smooth dielectric of the same
    // body and attenuation, and with the slab 3 cm inside its region (no face of the region a face of the slab). The
    // kind's regression scenes for a transmitting body that fills its cell and has a volume.
    Scene scene_frosted_slab_clear(int width, int height);
    Scene scene_frosted_slab_smooth(int width, int height);
    Scene scene_frosted_slab_inset(int width, int height);
    // frosted_slab with roughness 0.05 (a lobe narrower than a direction square: every line of the response a first
    // ray).
    Scene scene_frosted_slab_narrow(int width, int height);

    // The furnace room with a frosted ball of base colour 0.9.
    Scene scene_frosted_furnace(int width, int height);

    // A lit room (a wide panel lamp) with a ball of the given material in the air (its region,
    // "ball", touches no surface), n_lat x n_lon facets: the particles' laws are held one at
    // a time on it.
    Scene scene_law_ball(int width, int height, const Material& ball, int n_lat = 16, int n_lon = 32);

    // The fault page's second group (docs/implementation.md 10.1): glint_ball (a rough metal
    // ball lit by a small lamp over a diffuse floor), mirror_patch (a mirror throwing a
    // sharp patch of light onto a diffuse wall), colour_balls_wall (coloured diffuse balls
    // close to a wall).
    Scene scene_glint_ball(int width, int height);
    Scene scene_mirror_patch(int width, int height);
    Scene scene_colour_balls_wall(int width, int height);

    // Shading normals (docs/implementation.md 13.4).

    // A coarse smooth-shaded Lambert ball, a smooth-shaded cylinder and a smooth-shaded
    // rough ball in a lit room.
    // With `smooth` false the same meshes keep their flat normals (the picture beside it).
    Scene scene_shading_normals(int width, int height, bool smooth = true);

    // The furnace room (every surface emits 1, none reflects) and a ball of n_lat x n_lon
    // facets on its floor, with vertex normals if `smooth`: a Lambert one of albedo 0.6, a
    // mirror of weight 0.8 or a clear glass (index 1.5, base colour 0.9).
    enum class FurnaceBall { LAMBERT, MIRROR, GLASS };
    Scene scene_shaded_furnace(int width, int height, FurnaceBall kind, int n_lat, int n_lon, bool smooth);

    // Scenes of many cells: the room of scene box and its lamp, and K x K boxes
    // standing on its floor in a regular lattice, gaps of half a box's side between
    // them; each box a closed mesh in its own tight region, its height (a half to twice
    // the side) and one of three albedos by numbers keyed by its index. K a power of
    // two up to 16; by name grid_K.
    Scene scene_grid(int k, int width, int height);

    // The furnace: scene 1's room with no panel, every surface emitting le and of
    // albedo rho.
    Scene scene_furnace(int width, int height, Colour le, Colour rho);

    // The scene by its name: room, box, sphere, two_rooms, wall_box, big_lamp,
    // small_lamp, two_lamps, steps, slit, three_rooms, two_boxes, enclosure,
    // emitting_box, open_sky, sphere_tight, prism, ramp, mirror_wall, mirror_box,
    // mirror_tilt, mirror_tilt_wide, fog, rough_row, glossy_gold, rough_furnace,
    // glint_ball, mirror_patch, colour_balls_wall, glass_ball, glass_caustic, glass_slab,
    // glass_furnace, glass_slab_furnace, frosted_row, frosted_slab, frosted_furnace,
    // shading_normals, shading_normals_flat, grid_K (K =
    // 1, 2, 4, 8, 16), furnace (le 1, rho
    // 0.5). An unknown name throws std::invalid_argument.
    Scene scene_by_name(const std::string& name, int width, int height);

    // The names scene_by_name knows itself (grid_K and furnace written as such); the kit's and the toy
    // scenes' are listed by their own headers.
    std::vector<std::string> scene_names();

    // The walk's cut (docs/implementation.md 5): the least N with rho_max^N <= weight
    // (numerics' walk_cut_weight unless given), for the largest albedo rho_max (1 when
    // rho_max is 0). Throws std::invalid_argument for rho_max outside [0, 1): the walk
    // would never be cut.
    int walk_cut(Real rho_max);
    int walk_cut(Real rho_max, Real weight);

    // The cut of a chain of sharp events (docs/implementation.md 11): walk_cut with
    // numerics' sharp_chain_cut_weight.
    int sharp_chain_cut(Real k_max);

    // The largest albedo, a channel's, of the scene's surfaces and of its media that
    // can scatter (extinction above 0).
    Real largest_albedo(const Scene& scene);

    // The scene moved as a whole: every point p goes to R (scale p) + shift, with R the
    // rotation by angle_degrees about the unit axis; regions and the camera move with
    // it.
    Scene transform_scene(const Scene& scene, Real scale, Vec3 axis, Real angle_degrees, Vec3 shift);

    // A pinhole camera at eye looking at target, with horizontal field of view
    // fov_x_degrees, the image's up as near to the world's +y as the view allows.
    Camera look_at(Vec3 eye, Vec3 target, Real fov_x_degrees, int width, int height);

}  // namespace bolt
