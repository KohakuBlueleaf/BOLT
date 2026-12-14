# Scenes

`read_scene` and the other programs that take a `SCENE` find it by name with one function
(`load_scene`, `cpp/include/bolt/scene/named_scenes.hpp`): the toy scenes, then the scene kit (and a path
ending `.gltf` or `.glb`), then the scenes of `scenes.hpp`. An unknown name throws and the message lists
the known names; `known_scene_names()` returns them.

## The named scenes

Three families of names are built in code, with one line each in `../cpp/README.md` ("The scenes", from the
code's own comments):

- the scenes of `cpp/include/bolt/scene/scenes.hpp` (section 10 of `implementation.md`; built in `cpp/src/scene/rooms/`, a
  family a file, found by name in `scene_registry.cpp`): `room`, `box`,
  `sphere`, the lamp, mirror, glass and rough-surface scenes, `grid_K`, `furnace`;
- the scene kit (`cpp/src/scene/kit/`: `material_scenes.cpp`, `cell_scenes.cpp`, `glass_contact_scenes.cpp`,
  `lamp_scenes.cpp`, `blog_scenes.cpp`, and in `complex/` `kit_reading_room.cpp`, `kit_arcade.cpp`, `kit_workshop.cpp`; the names are
  in `names.cpp`): the stage with its diffuse trio, the
  materials, the cell scenes, the touching contents, the lamps without geometry, and `reading_room`, `arcade`,
  `workshop`;
- the toy scenes (below).

Four scenes hold the surfaces that the formula kind's certificate of a diffuse surface point (key `certify`,
`cells.md`) accounts for, one class each: `cert_mixed` (no certificate anywhere but the walls: a textured box, a coated
ball, a pane of glass and the stage's ceiling panel), `cert_sheet` (a thin two-sided diffuse sheet in a cell of its own),
`cert_zero` (a wall with a zero reflectance channel) and `cert_close` (two drums 2 cm apart and a thin wall, in one cell).

The eighteen pictures of the gallery (`results.md`) are these scenes; the names that begin `blog_` are those the
articles use. The dining room is a glTF file that is not in this repository: a scene of one's own in the same form works
the same way (see "glTF" below), and its two pictures are two cameras on one file.

| picture | what it is |
| --- | --- |
| `blog_mirror` | a room with a lamp, a mirror ball and a cube |
| `blog_spheres` | a room with a mirror ball, a glass ball, a glossy gold ball and a blue diffuse ball |
| `blog_bleed` | a room with coloured walls and a lamp, a white box and a white ball |
| `two_boxes` | a room with a red and a green side wall, a tall box and a short box, one lamp |
| `two_lamps` | two small lamps on opposite sides of the ceiling and a slim pillar between them |
| `steps` | three staggered boxes like steps, and a slab lying on the top one and overhanging it |
| `enclosure` | an open-fronted box of five slabs standing on the floor, a ball resting inside it, the lamp above |
| `big_lamp` | a lamp as large as most of the ceiling over a box and a ball: very soft light |
| `small_lamp` | a very small, very bright lamp over a box and a ball: hard shadows |
| `blog_ladder` | five metal balls of decreasing roughness in a room of slate side walls, a teal back wall and an orange front wall |
| `dining_overview`, `dining_close` | a dining room (glTF) from two cameras |
| `slit` | a wall across the room in two parts with a floor-to-ceiling slit between them, a long narrow lamp behind it |
| `three_rooms` | three rooms in a row, a doorway in each of the two walls, the lamp in the far room |
| `blog_nextroom` | two rooms in a row, the wall across them with a doorway, a lamp in the far room, a crate and two balls |
| `workshop` | a shell, a bench with tools, a pegboard cut out by the alpha of its texture, a wall shelf with jars and a glowing strip, crates, two stools, a pendant shade with a spot and a skylight lamp |
| `arcade` | a ground, a roof, a back wall and a closed end, columns and arches (one operator each, placed many times), a low sun from the open side and a sky map |
| `reading_room` | a shell with a window and a doorway in a partition, a dining table and chairs, the sun through the window and a sky map |

A scene comes with its regions: cutting a found scene into cells is not part of the algorithm
(`implementation.md` 1.2).

## The toy scenes

(`cpp/src/scene/toy/`: the scenes by family, `expected.cpp` the closed forms, `measured.cpp` the measure, `registry.cpp` the names.)

`cpp/include/bolt/scene/toy_scenes.hpp`: hand-made scenes of a few surfaces whose right answer is known in
closed form. Each is run like any other scene (by `read_scene` and `read_bench`; no check program) and
carries its closed form: the expected values are written where the scene is made and printed by the bench
(`toy_expected(name)`).

| scene | what it isolates | closed form |
| --- | --- | --- |
| `toy_uniform` | the furnace: a closed box whose walls emit and reflect | one radiance everywhere, `e / (1 - rho)` |
| `toy_ramp` | a texture read at the right place | a linear ramp, `L(x) = 0.99 x E / pi` under a sun straight down |
| `toy_narrow_beam` | a beam narrower than a bin, laid across the seams of the floor's bins | flux `I Omega` (`Omega = 2 pi (1 - cos alpha)`), reflected flux `rho I Omega`, centroid at the middle, mean squared distance to the axis `d^2 (1 - cos alpha) / cos alpha` |
| `toy_identity_10` | an interface of two empty cells is the identity | after ten cells the same flux, centroid and mean squared distance as the beam had |
| `toy_corner_layers` | what a gather sees at a right-angle corner, and whether it sees a layer behind the wall | first bounce `rho_F L_B F(s)`, `L_B = rho_B E / pi`, `F(s) = [atan(W/s) - (s/q) atan(W/q)] / pi`, `q = sqrt(s^2 + H^2)`; the floor's radiance lies between the first bounce and the first bounce over `1 - rho_B rho_F / 4` |
| `toy_two_sheets` | direct light through two partly covered sheets | the direct coefficient is the product of the uncovered shares; the direct irradiance is that times the unobstructed lamp's |
| `toy_two_sheets_mirror` | the same through a mirror: the lamp's image seen through both sheets twice | `rho_m c^2 L A cos(t_P) cos(t_L) / r^2` (`c` the coefficient) |
| `toy_occluders_none`, `_slits`, `_overlap`, `_small_lamp` | the lit part of an area lamp seen through plates | the irradiance fraction: the lamp's area weighted by `h^2 / (h^2 + d^2)^2` over the lit part, over the same over the whole lamp (midpoint quadrature) |
| `toy_fog_slab`, `toy_fog_sheet` | a medium that only absorbs between a camera and an emitting wall, with a closed glass slab or a thin glass sheet in the path | straight transmission `exp(-sigma (D - L))` with the slab, `exp(-sigma D)` with the sheet |
| `toy_black_channel` | no channel is read as known where an albedo is zero | the wall's radiance is exactly `(0, 0.6, 0.6)`, the patch's exactly `0.5` in each channel |

Beside them, for the cell-free path tracer, `furnace_crossings_<variant>_<05|08>` is a closed room whose every surface
reflects 0.5 or 0.8 and emits the same radiance, so that every camera line reads `e / (1 - rho)` whatever stands inside
that loses nothing (`toy_furnace_crossings`, `toy_scenes.hpp`; its property program is `furnace_crossings`, in
`../cpp/README.md`). The variants are `empty`; `plate_mask` (a thin perforated two-sided plate in the plane of the back wall) and
`plate_blend` (the same with half coverage); `sheet_blend` (a sheet of half coverage free in the room); and glass
blocks (a lossless glass box): `glass_floor` (one on the floor), `glass_wall` (one against the side wall), `glass_air` (one
free in the room), `glass_two_air` (two free), `glass_floor_air` (one on the floor and one free), `glass_wall_air` (one
against the wall and one free), `glass_blocks` (one on the floor and one against the wall) and `glass_ball` (a ball with
smooth normals).

## How two regions share a face

A face that two regions share is one number, written by one expression on both sides (the rule at the head of
`cpp/src/scene/kit/kit.hpp`). A region's bound is the number a scene wrote (the `lo` and `hi` of a solid or a slab,
the `c - r` and `c + r` of a ball), not a corner read back from a mesh; an object's margin is added to it once;
where two regions are meant to touch, the scene writes the shared coordinate once, as a variable, and gives it to
both. The scenes of `scenes.hpp` write each region by `box_region(lo, hi)` and share their coordinates by the same
numbers; the kit's rows of balls, the shelves of the reading room, the armchair and its side table, and the fog's
plane in `point_fog` use the edge variables of the kit.

## glTF

`cpp/include/bolt/scene/gltf.hpp`: a scene is read from a glTF 2.0 file (`.gltf` with its buffers, or `.glb`)
and its **regions file** (the same path with the extension `.regions`), because glTF has no word for regions;
the regions file may also give a camera and material overrides. What the file gives is read as follows.

Read: surfaces and the node tree's transforms, the camera, the materials' base colour, metallic, roughness,
emission, alpha mode and cutoff, base colour texture (`texCoord` 0, no transform), normal texture and its
scale, `KHR_materials_clearcoat`, `KHR_materials_transmission`, `_ior` and `_volume`, vertex normals, and
tangents. Images are decoded by the repository's own decoders (PNG, and baseline sequential JPEG).

Refused at load, naming it: sparse accessors, morph targets, vertex colours (`COLOR_0`), skins, a primitive
without positions, a textured material on a primitive without `TEXCOORD_0`, an extension the file requires and
the code does not read, a file with no regions file. What is read and not used is named in the load report.

Where a glTF file has no camera, `cam=ex,ey,ez,tx,ty,tz,fov[,v]` gives one (the field of view in degrees,
horizontal, or vertical with `v`).
