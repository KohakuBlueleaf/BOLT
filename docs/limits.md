# Limits

What is not built, what is refused by name, and what is known not to work as it should, as the program stands at tag
`main-764` (its default path is bit-identical to `main-763`'s, which made the pictures). The aim of the first version is a
clear, workable rendering and its mathematical meaning, not the lowest error: this page says plainly where the pictures
and the code fall short of it. Each item is a plain statement of what is so; a number is from the run named with it, and
a number marked "from a record" was measured at the tag named and not run again.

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
  content.
- **Surfaces given twice, regions that overlap.** Two surfaces in one plane that face the same way and overlap, and
  two regions that overlap in a volume, are refused by the ownership check (`cpp/src/frontend/triangles/ownership.cpp`).

## What is known not to work as it should

- **Pictures against the reference.** The table of `results.md` (the eighteen at 1920 x 1080 against 4096 samples of
  path tracing, tag `main-763`) is the account. The pictures are within a few percent of the reference in the mean and
  within 0.3 % to 1.5 % in the error of 8 x 8 blocks in the scenes of diffuse content. They are visibly off in three:
  the slit is 4.7 % too bright (block error 5.2 %), the four spheres are 3.2 % too dark and the row of mirror balls
  2.1 % too dark; the arcade (3.9 %), the four spheres (3.4 %) and the row of mirror balls (2.6 %) have the largest
  block errors after the slit. At native pixels the rest is grain: the penumbra of an area lamp's shadow is speckle with
  a harder edge where the reference is smooth. The slit's and the spheres' mean deviation is the same with either
  gather of the read; the cause is not in the gather and is not located.
- **Glass.** The chain of events inside a glass body has no weight to derive its cut from: a reflection beyond the
  critical angle carries 1, and a line trapped in glass ends by a named work budget with its weight booked as
  unresolved (`implementation.md` 13.2, "The budget of a trapped line"). The camera's walk and the read thin sharp
  branches of low weight with compensation (a survivor carries 1/p): the rule is in `transport_binding.md`, "Direction
  continuity and sampled branches"; it is a compensation relative to the finite, cut walk, not a claim of zero
  truncation bias. A proof that a closed class of events cannot reach its exit, or a periodic sum over it, is not
  built. In the pictures, the plate of glass lying on a floor (`gs_plate` at 240 x 135, `read_scene` at its defaults)
  shows a dense grain on the plate's top where the glass touches the surface under it (seen in the run of this page).
- **The shared reflectance tables.** The metallic-roughness law's budgets are read from tables shared by all
  materials, with nodes at `cos = (i/47)^2` and `roughness = (j/47)^2`, interpolated. Against a fine quadrature of the law's own integral (`breport=1 bfine=512` on `coat_ball`, `mat_metal`, `blog_phen_metal`, `mat_plastic`, run for this page) a lobe's budget differs by up to 2.1e-3 absolute (a ratio of 0.9997 to 1.0026). This is a stated limit of the first version; it is not refined.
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
  `cert_zero` and `cert_close` hold one class each. The ability `DIFFUSE_SUPPORT`, which the optional angular read uses,
  is given the same way: untextured uniform opaque diffuse surfaces only.
- **The solved light against particles** (`solve_truth`, the total flux leaving the cells' faces, the model over light
  particles; run at tag `main-763` for this page). Within 1.1 % in the scenes run for this page (`two_boxes` 1.0001, `slit` 1.0011, `blog_bleed` 0.9896) except `toy_two_sheets` 0.971, `toy_two_sheets_mirror` 0.963, `toy_occluders_small_lamp` 0.984 and `mat_glass_solid` 0.989 (the ratio over the faces' out-flux, the row `TOTAL, field + rays`). `arcade` was 0.973 (from a record, tag `main-664`; too long to run again here). The ratio is 1 in the total and not in how it is divided: for `slit` the flux-weighted deviation over the faces is 3.1 % while the total agrees to 0.1 %.
- **The toy scenes against their closed forms** (`results.md`). Every row is within 3.8 % of its closed form (the largest, `toy_occluders_overlap`) and the corner's floor lies between its first bounce and its all-bounces bound in every row, except `toy_two_sheets_mirror` (the lamp's image seen through two sheets twice): the default read gives 0.2037 for the coefficient whose closed form is 0.1486 (37 % high). The few lines that meet the mirrored lamp make one run's value unsteady, and it is not a converged value.
- **Sources as rays.** `sources=rays` (the comparison setting, every source carried as rays) does not finish on
  `big_lamp` within 2400 s (from a record, tag `main-651`), and on `slit` it ends out of memory at the lamp end under a
  25 GB limit (from a record).
- **Single precision.** Single precision is the type of use: a program runs in it with no option and no numerics file, and the
  thresholds that guard rounding are formulas of the type's epsilon (`cpp/src/core/numerics.cpp`; `configs/numerics_fp32.txt`
  is them as a file). They are not tuned for a scene: a scene whose cutting or ownership check is refused at single precision
  is reported as refused, and nothing moves to double precision by itself (double precision is the research type, built only
  with `-DBOLT_RESEARCH_FP64=ON` and run with `--dtype=fp64`). The plane-grouping tolerances (two surfaces in one plane), the tolerance of a surface lying in a region's face and the tolerances of a polygon's vertices (merged, on a line) are the rounding bounds of the quantities they test;
  the other thresholds that guard rounding are a stated convention (the square root of epsilon for the tolerances of
  geometric tests), supported only by the scenes that run with them. Run for this page at 160 x 90 (tag `main-764`): single and double precision agree in the mean to 0.1 % on `blog_bleed` (0.04631 against 0.04636) and on `two_lamps` (0.11492 in both); the eighteen pictures of the gallery are the evidence that the scenes of the gallery run to the end in single precision.
- **Reproducibility.** The programs are not bit-reproducible from run to run: parallel sums are added in the threads'
  order. Two runs of `room` at 96 x 54 in single precision differ in the mean over the pixels by 3e-8 relative and in a pixel by at most 3e-7; 65 % of the values are equal. A comparison is within that, never bit for bit.

## The read-out

The read of the first version is a baseline that looks acceptable, not the read with the lowest error; its research
continues apart from the first version. The program has two reads, two branches of one derivation of equal standing; their
maturity is stated apart.

- **The default: the rank gather.** At a camera's event the field part is gathered along `g x g` directions of a rank-1
  lattice that is shifted for each event (`gather=rank g=8 reps=1`, 64 directions): no direction is the same for two pixels,
  so the set of directions leaves no outline in the picture. Nothing is filtered across pixels.
- **The finite angular domain: optional, experimental** (`gather=angular push=2 g=4 leaves=1024`, with `certify=1`). It
  divides the same integral by visible support. Its quadrature is finite only where the support is certified opaque diffuse
  (`DIFFUSE_SUPPORT`); where it is not, the whole general integral is taken. It is not claimed for every picture: its effect
  on special geometry is under review and it is not the default (`implementation.md` 7.1.1). It runs on `small_lamp` at 160 x 90.
- **What the rank gather leaves.** Grain, pixel by pixel, with no low-frequency pattern under it. `g=16` lowers the block error of `blog_mirror` at 480 x 270 from 1.7 % to 1.2 % at 894 line segments a pixel against 236, 3.8 times the read's segments; only that scene was tried at `g=16` for this page.
- **The earlier gather** (`gather=raster reps=4`, one fixed lattice of directions for the frame) is kept for comparison.
  On the same build the mean is the same and the block error is higher than the default's in each of the three scenes compared at 480 x 270 (`enclosure` 1.7 % against 0.3 %, `blog_bleed` 2.9 % against 1.9 %, `blog_mirror` 3.9 % against 1.7 %). It shows the outline of its directions: in `enclosure`, shapes of light and dark in the box and over the wall behind it (seen in the run of this page); and, from a record (tag `main-664`), slanted polygons across the walls of `workshop` and arcs on the back wall of `blog_bleed`.
- **Its cost.** The table of `results.md` has it: the rank gather traces about 190 to 220 line segments a pixel in the
  simple scenes (`two_boxes` 193.5, `small_lamp` 197.1), 486 in `workshop`, 1026 in `arcade`, 957 in `blog_spheres` and 2768 in
  `blog_ladder`, at 1920 x 1080, beside the frame's own segments, which do not depend on the picture's size (`workshop`: 71
  million, 34 a pixel at that size). The reference path tracer has the roulette from the third event; it traces 2 to 14
  segments a pixel a sample in these scenes (`workshop` 9.1, `blog_mirror` 10.0). The first version therefore traces many
  times the segments of path tracing at one sample, and is not held to be cheaper.
- **What it does not repair.** The scenes that are too bright or too dark in the mean (above) are so with either gather.
  The grain where glass touches a surface, and the unsteady value where few lines meet a small mirrored lamp, remain.

## The implementation

- **CPU only, but for one optional module.** The C++ has no GPU code except the OptiX realisation of the reference path
  tracer (`cpp/src/pathtracer/optix`, `BOLT_WITH_OPTIX`, off by default); the renderer for GPUs is a separate repository.
- **The OptiX realisation.** It refuses a medium, a transmitting surface other than the smooth dielectric, and more than 8
  lamps without geometry. Its rate on one RTX 3090 (segments a second, 960 x 540; from a record, not run for this page) is
  1.4e9 to 1.7e9 in the scenes of the lean variant (no law, no sharp events, no coverage), 1.0e9 to 1.3e9 with plane-mates,
  4.9e8 to 5.0e8 with the law (`blog_bleed`), 3.7e8 to 4.6e8 with sharp events (`blog_spheres`, `blog_mirror`) and 1.9e8 in
  `workshop`, `reading_room` and `arcade` (the table is in `cpp/README.md`). Two ways to raise the rate of the general body are
  known and not taken: lines of different length brought together by a continuation queue (a body that follows each line in a
  loop of its own ran 1.1 to 3 times slower on the scenes with glass, mirrors and coverage, because the lanes of a warp wait
  for the longest line), and the path state of the one-segment body held as scalars instead of structs (the body spends
  about 180 local-memory thread operations a ray on it in `blog_spheres`).
- **Speed.** Every stage has one realisation, the plainest that is exact or converges to the exact value; speed is
  whatever that costs. The first version is judged by its pictures and counts (`results.md`), not by time. `read_scene room 160 90`
  takes about 15 seconds on 16 cores in single precision; the pictures of the gallery take from 8 seconds to 12 minutes on 86
  threads, almost all of it the frame for the larger scenes (`workshop`: 400 s of 506).
- **The repository's own rules, and where the code departs from them.** Every real is a `Real`, and every threshold
  that exists because of rounding is a named member of the numerics table (`../CLAUDE.md`). `double` is still written in the
  printing of counts and times (casts for `printf`, `std::chrono::duration<double>`), in the cost bookkeeping
  (`cpp/src/backend/lamp/lamp_side.cpp`, `cpp/src/backend/frame/`) and in a few sums
  (`cpp/src/backend/frame/correction.cpp`, `cpp/src/backend/read/lights.cpp`, `cpp/src/backend/empty/second_order.cpp`, the
  statistics programs through `cpp/apps/common/accum.hpp`), and some thresholds are written as literals (for example in
  `cpp/src/backend/read/reader.cpp`, `cpp/src/backend/lamp/lamp_side.cpp`, `cpp/src/frontend/triangles/ownership.cpp`) or as
  constants of a module (`cpp/include/bolt/frontend/formula/formula_constants.hpp`) instead of as named members of the
  numerics table. They are known and left for repair.

## Directions

The directions that follow are the ones the list above names: the missing materials and media, the glass cut, sharing
operators between cells, the numerics table's remaining literals, the choice and the text of the read-out (the angular
read's review above all), the two speed-ups of the OptiX realisation's general body, and the GPU renderer built on this
algorithm.
