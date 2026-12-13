// The parts the scenes of the scene kit are built from (private to the scene module): the room of the
// research scenes, the stage of the feature scenes, the lamp, the balls and the colours, and the builders that
// names.cpp calls by name.
#pragma once

#include "bolt/scene/kit_scenes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include "bolt/core/squares.hpp"
#include "bolt/scene/gltf.hpp"
#include "bolt/scene/scenes.hpp"
#include "kit.hpp"
#include "complex/kit_complex.hpp"
#include "kit_gltf.hpp"

namespace bolt {

    namespace kit_scene_detail {

        using namespace kit_detail;

        // The colours of a room's six walls.
        struct RoomColours {
            Rgb left, right, back, front, floor, ceiling;
        };

        // The room of interior [x0, x1] x [0, height] x [z0, z1], each wall a slab of
        // thickness t outside it; the front wall (at z1) is left out when `front` is
        // false.
        void room(Kit& k, Real x0, Real x1, Real height, Real z0, Real z1, const RoomColours& c, bool front = true,
                  Real t = 0.1);

        // A rectangle facing down 2 mm under the ceiling at y, centre (cx, cz), half
        // sides hx, hz, of radiance `radiance` (white), in a cell 2 cm deep touching the
        // ceiling.
        void ceiling_lamp(Kit& k, const std::string& name, Real cx, Real cz, Real y, Real hx, Real hz, Real radiance);

        void block(Kit& k, const std::string& name, Vec3 lo, Vec3 hi, Rgb colour, Real margin = MARGIN);

        void ball(Kit& k, const std::string& name, Vec3 c, Real r, int material);

        // The stage of the feature scenes: interior x in [-1.5, 1.5], z from -1.5 (the
        // back wall) to the open front at 1.5, height 2.5; the floor slab reaches z = 2.2.
        // The floor's material is `floor` where given (a textured floor takes the
        // coordinates 1 a metre).
        void stage(Kit& k, bool walls, bool light, int floor = -1);

        void stage_camera(Kit& k, int w, int h);

        constexpr Real SLOT_X[3] = {-0.85, 0.0, 0.85};

        constexpr Real SLOT_Z = -0.3;

        // The diffuse trio of the stage: a box, a ball, a drum in the three slots; `ball_edges` are bounds of the
        // ball's region the scene writes itself (a face it shares with another region).
        void trio(Kit& k, std::initializer_list<Edge> ball_edges = {});

        Scene mat_diffuse(int w, int h);

        // The stage with the kit's four base-colour textures (their colours and scales as
        // the kit gives them; the noise and the wood are this repository's own patterns,
        // not the kit's): a checker floor, a striped box, a noise ball, a wood drum.
        Scene tex_base(int w, int h);

        // Three plastic balls (a dielectric under a glossy layer, base colour .8 .12 .08)
        // of roughness .05, .3, .7.
        Scene mat_plastic(int w, int h);

        // The scenes of the formula kind's certificate of a diffuse surface point: one holding no certificate (a
        // textured box, a coated ball, a pane of glass, the panel), a thin two-sided diffuse sheet, a wall whose base
        // colour has a zero channel, two close drums with a thin wall in one cell.
        Scene cert_mixed(int w, int h);
        Scene cert_sheet(int w, int h);
        Scene cert_zero(int w, int h);
        Scene cert_close(int w, int h);

        // Gold, copper and steel balls of roughness .02, .2, .5.
        Scene mat_metal(int w, int h);

        // A row of nine metal balls (base colour .9, roughness .1 to .5) under a small
        // bright lamp beside the stage's panel.
        Scene mat_rough_row(int w, int h);

        // Eighteen chess-pawn-like pieces (a surface of revolution of 13 profile points,
        // 96 segments): rows 0 and 2 light plastic (.8 .75 .6, roughness .35), row 1 dark
        // (.08 .06 .05, roughness .2). cell_instances_unique is the same surfaces (the kit's
        // two scenes differ in how the host shares one operator, not in what is seen).
        Scene cell_instances(const std::string& name, int w, int h);

        // Five gold balls (base colour 1 .766 .336) of roughness .05, .2, .4, .7, 1.
        Scene blog_phen_metal(int w, int h);

        // The mixed material room: a table, a glossy red ball (plastic .7 .05 .04, roughness
        // .3), a glowing cube turned 20 degrees (emission 10 x (1 .6 .3)) in one cell, and a
        // brushed metal plate (.91 .92 .92, roughness .15) leaning on the back wall.
        Scene blog_phen_mixed(int w, int h);

        // Five metal balls (base colour .9) of roughness .16, .11, .045, .025, .012 in a
        // room of slate side walls, a teal back wall, an orange front wall.
        Scene blog_ladder(int w, int h);

        // The dark stage (no ceiling panel) with the diffuse trio, lit by an area lamp: a
        // rectangle 0.7 x 0.7 at y = 2.3 facing down, radiance 10 x (1 .95 .88), in a thin
        // cell of its own.
        Scene light_rect(int w, int h);

        // Glass of the kit: a ball (96 x 192 facets) of clear glass, index 1.5.
        // A box of glass standing on the stage's floor at the middle slot; `lift` above it
        // (a gap), `plate` the wide plate. Its region is the box grown by 2 cm but at the
        // bottom.
        Scene glass_block(const std::string& name, bool plate, Real lift, int w, int h);

        // Two contents touching in a plane, each its own box region (no margin): `which`
        // 0 a glass block on a glass slab, 1 two glass blocks side by side, 2 a glass block
        // beside a white box.
        Scene glass_contents(const std::string& name, int which, int w, int h);

        // A glass block on a thin mirror cell (rho .95): the mirror lies in the cell's top
        // face, the block's bottom is in that plane.
        Scene gs_mirror_cell(int w, int h);

        // A thin glass wall (6 cm) standing on the floor along the view.
        Scene gs_glass_wall(int w, int h);

        // A glass ball of radius .3 resting on the floor, seen from close by.
        Scene gs_ball_near(int w, int h);

        // A plate of glass of index 1 (invisible, to the 1 % of a base colour of .99) on the
        // floor, or `lift` above it: the stage's picture.
        Scene contact_plate(const std::string& name, Real lift, int w, int h);

        // Solid glass in front of a striped board: a ball, a block and a ball tinted by an
        // attenuation colour (.3 .75 .5) over 0.3.
        Scene mat_glass_solid(int w, int h);

        // A room with a mirror ball, a glass ball, a glossy gold ball and a blue diffuse ball.
        Scene blog_spheres(int w, int h);

        // The five-ball toy scene of the phenomena strip in one cell: diffuse blue and
        // yellow, a mirror (rho .5), a glass ball, a glossy metal ball (.5, roughness .2).
        Scene blog_phen_spheres(int w, int h);

        // The stage lit by lamps with no geometry (docs/implementation.md 1.3), none of them a
        // surface: the dark stage and the trio under a point light, a spot, a sun through a
        // window, a sky map.
        Scene point_room(int w, int h);

        // A spot at the ceiling pointing straight down: intensity 12 x (1 .95 .88), full
        // inside 0.25 rad, falling to nothing at 0.6.
        Scene spot_room(int w, int h);

        // The point light's stage with a box of fog on the floor under it (optical thickness 1
        // across it, albedo .9): the light's lines cross a medium before they meet a surface.
        Scene point_fog(int w, int h);

        // A room (the stage's walls) whose left wall is cut into slabs around a window
        // (z in (-0.6, 0.6), y in (0.8, 1.9)), the sun outside travelling in +x, down and
        // a little back: irradiance 3 x (1 .95 .88), an angular half size of 0.02 rad.
        Scene sun_room(int w, int h);

        // The floor and the trio under a sky map of 64 x 32 pixels: a blue zenith fading to
        // a pale horizon, a brown ground below it, and a sun glow (radiance 6 5 3.5 within
        // 0.18 rad of the direction (-.5, .55, -.65)).
        Scene sky_room(int w, int h);

        // A card of half width and height standing at `at`, two triangles looking along +z,
        // with the texture coordinates (0, 1), (1, 1), (1, 0), (0, 0): the image's top at the
        // top edge.
        void card(KitGltf& g, Real half_width, Real height, int material, Vec3 at);

        // A leaf card of alphaMode MASK (cutoff .5; the base colour factor .99 as in tex_base): a 0.6 x 0.6 m card
        // standing in front of a ball, its texture an ellipse of leaf green with a vein, alpha 255 inside and 0
        // outside.
        Scene opacity_leaf(int w, int h);

        // A blended pane (alphaMode BLEND, base colour .3 .5 .9, alpha .4) standing in front
        // of the diffuse trio.
        Scene opacity_pane(int w, int h);

        // Two coated balls: a red Lambert base under a coat of factor 1 and roughness .1; a
        // blue base under a coat whose factor is a checker texture (its red channel 0 or 255
        // in 4 x 8 patches) of roughness .05.
        Scene coat_ball(int w, int h);

        // Two plates of the same normal map (a texture of 4 x 4 tiles with bevelled edges,
        // scale 1), the left with the file's TANGENT, the right without it (its frame derived
        // from the texture coordinates by whoever applies the map).
        Scene normal_plate(int w, int h);

        // The cell contract's toy room (1.5 x 1.0 x 1.5 m): an open grey box (floating), a mirror
        // panel (rho .9), a glass ball, a water basin of five boards, an area lamp of radiance 12,
        // a fog cell (optical thickness 1 across, albedo .9, isotropic) that holds a diffuse cube. The
        // water is a closed body of glass of index 1.33 between the boards with a wavy top (a smooth
        // height mesh).
        Scene blog_contract_room(int w, int h);

        // The exact-contact scenes: a closed room of 1 m with one ceiling lamp panel and one pair of
        // contents that touch (gap 0) or stand `gap` apart: (kind 0) a glass block (index 1.5) on
        // a diffuse pedestal, (kind 1) an emitting slab under a diffuse board, (kind 2) a card with
        // an opacity mask (a lattice of round holes) in front of the back wall.
        Scene touching(int kind, Real gap, int w, int h);

        Scene contact_stage(int w, int h);

        // A block on a block, and a third touching the lower one's side: regions that
        // are the boxes themselves and share parts of faces.
        Scene cell_contact(int w, int h);

        // A block turned by 30 degrees about the vertical standing on the floor (its
        // region an oriented box), and a ball.
        Scene cell_turned(int w, int h);

        // A box of fog standing on the floor (optical thickness 1 across it, albedo .9,
        // isotropic), an orange block behind it, a white ball beside.
        Scene cell_medium(int w, int h);

        // The same box of fog with a glass ball inside it, the orange block behind it, a white ball beside.
        Scene glass_ball_in_fog(int w, int h);

        // A box and a ball, the ball in one of the two poses of its move: `lift` above
        // the floor (0: standing on it), at slot 1 (pose a) or slot 2 moved 0.4 forward
        // (pose b).
        Scene cell_motion(const std::string& name, Real lift, bool moved, int w, int h);

        // The floor alone and the trio under a constant environment.
        Scene env_constant(int w, int h);

        Scene blog_mirror(int w, int h);

        Scene blog_bleed(int w, int h);

        Scene blog_nextroom(int w, int h);

        // The operator-swap room (2 x 1.5 x 1.5 m): an open grey box of five boards and
        // a mirror panel in the middle of the room, a lamp of radiance 10.
        Scene blog_swap_room(int w, int h);

        // The read-out comparison's room (4 x 2 x 4 m, walls 5 cm): a box, a floating
        // plate and a 2 cm leg.
        Scene blog_readout_room(int w, int h);

    }  // namespace kit_scene_detail

}  // namespace bolt
