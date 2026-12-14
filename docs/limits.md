# Limits

What is not built, what is refused by name, and what is known not to work as it should. The aim of the first version
is a clear, workable rendering and its mathematical meaning, not the lowest error: this page says plainly where the
pictures and the code fall short of it. Each item is a plain statement of what is so; the numbers are from the runs
named with them.

## Not built

Each of these is a refusal the code makes where it is met.

- **Materials.** A transmitting surface that is neither the smooth nor the frosted dielectric is refused
  (`cpp/src/frontend/triangles/surface_event.cpp`); a clear coat over a mirror or over a dielectric is refused (the
  same file). The reference path tracer refuses the frosted dielectric.
- **Media.** A medium that emits is refused by the formula kind (`formula_cell.cpp`: "the medium emits"); the
  line-built kind has it. The reference path tracer's light particles do not start in an emitting medium.
- **Content shared between cells.** Stored sides inside a cell and their look-up, and instances sharing one operator
  beyond what the builder's cache shares by the equal numbers of the cell in its own frame; each would enter as one
  kind of cell or one module behind the contract, with its own identity.
- **Cutting found scenes.** A scene comes with its regions; cutting a found scene into cells is not part of the
  algorithm.
- **A parallel source's lines.** The aim: the flux that every receiving face bin gets from a parallel source
  approaches the integral of the bin's projected measure, independent of any common rotation of the source's lattice.
  The first version only turns the lattice's two axes by a fixed irrational slope (`transport_binding.md`), which
  decorrelates a finite lattice from aligned thin strips and guarantees neither isotropy nor cover. The two forms that
  do not rest on an angle are not built: the beam cut against each bin's first visible support and shared by the
  measure of the intersection; and, where no geometry is lent, a uniformly random phase and azimuth per beam, which
  is invariant under rotation in distribution.

## Refused at load

- **glTF.** Sparse accessors, morph targets, vertex colours, skins, a required extension that is not read, a textured
  material on a primitive without texture coordinates, a file with no regions file. See `scenes.md`.
- **A surface the regions do not enclose.** A surface that lies in a region's face and looks into the region with no
  region across it has no owner, and the scene is refused at load ("owned by no cell: a surface in the empty space, or
  lying in a region's face and looking into the region with no region across"). The regions of a scene must enclose its
  content; the dining room's glTF file, with the regions file it had, is refused this way (triangle 4 of the scene).
- **Surfaces given twice, regions that overlap.** Two surfaces in one plane that face the same way and overlap, and
  two regions that overlap in a volume, are refused by the ownership check (`cpp/src/frontend/triangles/ownership.cpp`).

## What is known not to work as it should

- **Glass.** The chain of events inside a glass body has no weight to derive its cut from: a reflection beyond the
  critical angle carries 1, and a line trapped in glass ends by a named work budget with its weight booked as
  unresolved (`implementation.md` 13.2, "The budget of a trapped line"). The camera's walk and the read thin sharp
  branches of low weight with compensation (a survivor carries 1/p): the rule is in `transport_binding.md`, "Direction
  continuity and sampled branches"; it is a compensation relative to the finite, cut walk, not a claim of zero
  truncation bias. A proof that a closed class of events cannot reach its exit, or a periodic sum over it, is not
  built. In the pictures, the plate of glass lying on a floor (`gs_plate` at 240 x 135, `read_scene` at its defaults)
  shows a dense grain on the plate's top where the glass touches the surface under it.
- **The shared reflectance tables.** The metallic-roughness law's budgets are read from tables shared by all
  materials, with nodes at `cos = (i/47)^2` and `roughness = (j/47)^2`, interpolated. Against a fine quadrature of the
  law's own integral (`breport=1 bfine=512` on `coat_ball`, `mat_metal`, `blog_phen_metal`, `mat_plastic`) a lobe's
  budget differs by up to 2.5e-3 absolute (a ratio of up to 1.0031). This is a stated limit of the first version; it is
  not refined.
- **Under a coat.** The base's budgets under a clear coat are capped where the tables' interpolation passes the law's
  bound: the interpolation put the sum of the coat's lobe and the base's budgets above 1 by up to 4e-5 where the base
  albedo is 1 (a white metal under a full coat at a grazing arrival), so the base's budgets are scaled to the room the
  coat leaves (`cpp/src/material/gltf.cpp`, in the code's own comment). It is the one place a budget is the table's
  estimate capped, not the integral.
- **The diffuse-point certificate.** The certificate that an event is a plain diffuse surface point
  (`DIFFUSE_SURFACE_POINT`, key `certify`) is given only where the law's normal is the side's: a smooth-shaded
  (interpolated-normal) surface gets none, and neither does a mirror, a glossy or metallic or glass surface, a coat, a
  partial coverage, an emitter, a texture, a normal map or the back of a one-sided surface
  (`cpp/src/frontend/formula/formula_certificate.hpp`, the reasons listed there). The scenes `cert_mixed`, `cert_sheet`,
  `cert_zero` and `cert_close` hold one class each.
- **Pictures against the reference** (`read_scene` at its defaults at 480 x 270 against the path-traced reference at
  960 x 540; the run of tag main-664). Mean against the reference, block error: `reading_room` 1.110, 13 %; `slit` 1.088,
  10 %; `blog_phen_mixed` 0.940, 7 %; `frosted_row` 1.004, 7 %; `workshop` 0.980, 6 %; `arcade` 0.980, 5 %; `blog_spheres`
  0.973, 3 %; `blog_ladder` 0.979, 3 %; the scenes of simple diffuse content (`room`, `steps`, `two_boxes`, `two_lamps`,
  `big_lamp`, `small_lamp`, `enclosure`) are within 0.4 % in the mean and 1 % in block error. `slit` and `reading_room` are
  about 10 % too bright with either gather of the read: the cause is not in the gather and is not located.
- **The solved light against particles** (`solve_truth`, the total flux leaving the cells' faces, the model over light
  particles; tag main-664). Within 1 % in the scenes tried except: `arcade` 0.973; `toy_two_sheets` 0.970 and
  `toy_two_sheets_mirror` 0.965; `toy_occluders_small_lamp` 0.984; `mat_glass_solid` 0.988.
- **The toy scenes against their closed forms** (tag main-664). `toy_two_sheets_mirror` (the lamp's image seen through
  two sheets twice): the default read gives 0.204 for the coefficient whose closed form is 0.1485 (`push=0`: 0.175): the
  few lines that meet the mirrored lamp make one run's value unsteady, and it is not a converged value.
- **Sources as rays.** `sources=rays` (the comparison setting, every source carried as rays) does not finish on
  `big_lamp` within 2400 s (main-651), and on `slit` it ends out of memory at the lamp end under a 25 GB limit.
- **Single precision.** Single precision is the type of use: a program runs in it with no option and no numerics file, and the
  thresholds that guard rounding are formulas of the type's epsilon (`cpp/src/core/numerics.cpp`; `configs/numerics_fp32.txt`
  is them as a file). They are not tuned for a scene: a scene whose cutting or ownership check is refused at single precision
  is reported as refused, and nothing moves to double precision by itself (double precision is the research type, built only
  with `-DBOLT_RESEARCH_FP64=ON` and run with `--dtype=fp64`). The plane-grouping tolerances (two surfaces in one plane) the tolerance of a surface lying in a region's face and the tolerances of a polygon's vertices (merged, on a line) are the rounding bounds of the quantities they test
  (`cpp/src/core/numerics.cpp`); the other thresholds that guard rounding are a stated convention (the square root of epsilon for
  the tolerances of geometric tests), supported only by the scenes that run with them: the scenes `two_lamps`, `two_boxes`, `blog_spheres`, `slit`, `blog_bleed`
  and `blog_nextroom` run to the end with them at 160 x 90 (tag main-664, 240 x 135, with the example file of that tag, the
  same values: the seven scenes tried render, `room` in 4 s, `cell_instances` in 182 s; the mean agrees with double precision within 0.4 % in the scenes compared
  (`cell_turned` -0.2 %, `cell_instances` -0.3 %), except `blog_bleed`, 2 % darker than in double precision; the cause is not
  located).
- **Reproducibility.** The programs are not bit-reproducible from run to run: parallel sums are added in the threads'
  order, so two runs of one program differ by about 1e-16 relative in a picture (the mean of `room` at 96 x 54 differs in
  its last digits). A comparison is within that, never bit for bit.

## The read-out

The read of the first version is a baseline that looks acceptable, not the read with the lowest error; its research
continues apart from the first version.

- **The default.** At a camera's event the field part is gathered along `g x g` directions of a rank-1 lattice that is
  shifted for each event (`gather=rank g=8 reps=1`, 64 directions): no direction is the same for two pixels, so the set of
  directions leaves no outline in the picture. Nothing is filtered across pixels.
- **What it leaves.** Grain, pixel by pixel, with no low-frequency pattern under it. At a low resolution it shows as single
  bright pixels on textured walls (`workshop` at 480 x 270). `g=16` lowers it at four times the read's line segments
  (`workshop` at 480 x 270: 293 segments a pixel with `g=8`, 1165 with `g=16`); of the scenes tried only `blog_mirror`'s
  block error moves with it (1.9 % to 1.4 %).
- **The earlier default** (`gather=raster reps=4`, one fixed lattice of directions for the frame) is kept for comparison.
  It shows the outline of its directions: slanted polygons of light and dark across the walls of `workshop`, arcs on the
  back wall of `blog_bleed`, rectangles inside the box of `enclosure`. On the same build the mean is the same and the
  block error is higher than the default's in each of the six scenes compared (`enclosure` 1.9 % against 0.5 %,
  `contact_plate` 1.9 % against 0.5 %, `blog_bleed` 2.8 % against 1.8 %, `blog_mirror` 2.4 % against 1.9 %).
- **Its cost.** At 1920 x 1080 the default read traces about 190 to 300 line segments a pixel in the simple scenes
  (`workshop` 294, `arcade` 647), beside the frame's own segments, which do not depend on the picture's size
  (`workshop`: 78 million, 37.5 a pixel at that size). The reference path tracer has no roulette: it cuts a walk at the
  N-th event, N the least with (largest albedo)^N <= 1e-9, and takes the direct light at every vertex; it traces 220 to
  350 segments a pixel a sample in the four scenes counted (`workshop` 288, `blog_mirror` 348). One sample of it is
  therefore not the cost of a path of one or two bounces.
- **What it does not repair.** The scenes that are too bright or too dark in the mean (above) are so with either gather.
  The grain where glass touches a surface, and the unsteady value where few lines meet a small mirrored lamp, remain.

## The implementation

- **CPU only, but for one optional module.** The C++ has no GPU code except the OptiX realisation of the reference path
  tracer (`cpp/src/pathtracer/optix`, `BOLT_WITH_OPTIX`, off by default); the renderer for GPUs is a separate repository.
- **The OptiX realisation.** It refuses a medium, a transmitting surface other than the smooth dielectric, and more than 8
  lamps without geometry. Its rate on one RTX 3090 (segments a second, 960 x 540) is 1.4e9 to 1.7e9 in the scenes of the
  lean variant (no law, no sharp events, no coverage), 1.0e9 to 1.3e9 with plane-mates, 4.9e8 to 5.0e8 with the law
  (`blog_bleed`), 3.7e8 to 4.6e8 with sharp events (`blog_spheres`, `blog_mirror`) and 1.9e8 in `workshop`,
  `reading_room` and `arcade` (the table is in `cpp/README.md`). Two ways to raise the rate of the general body are known
  and not taken: lines of different length brought together by a continuation queue (a body that follows each line in a
  loop of its own ran 1.1 to 3 times slower on the scenes with glass, mirrors and coverage, because the lanes of a warp wait
  for the longest line), and the path state of the one-segment body held as scalars instead of structs (the body spends
  about 180 local-memory thread operations a ray on it in `blog_spheres`).
- **Speed.** Every stage has one realisation, the plainest that is exact or converges to the exact value; speed is
  whatever that costs. The first version is judged by its pictures and counts (`results.md`), not by time. A
  `read_scene room 160 90` takes about 40 seconds in double precision on 8 cores; the larger scenes take many minutes.
- **The repository's own rules, and where the code departs from them.** Every real is a `Real`, and every threshold
  that exists because of rounding is a named member of the numerics table (`../CLAUDE.md`). `double` is still written in
  the printing of counts and in a few sums (`cpp/src/frontend/triangles/surface_reference.cpp`,
  `cpp/src/backend/empty/second_order.cpp`, the statistics programs through `cpp/apps/common/accum.hpp`), and some
  small thresholds are written as literals in the code instead of as named members. They are known and listed for
  repair.

## Directions

The directions that follow are the ones the list above names: the missing materials and media, the glass cut, sharing
operators between cells, the numerics table's remaining literals, the choice and the text of the read-out, the two
speed-ups of the OptiX realisation's general body, and the GPU renderer built on this algorithm.
