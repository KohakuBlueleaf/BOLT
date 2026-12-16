# Limits

What is not built, what is refused by name, and what is known not to work as it should, as the program of this release
stands. The aim of the first version is a
clear, workable rendering and its mathematical meaning: this page says plainly where the pictures
and the code fall short of it. Each item is a plain statement of what is so; a number is from the run named with it, and
a number marked "from a record" was measured on an earlier version of the program and not run again.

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
  path tracing) is the account. Three are visibly off in the mean: the slit is 4.5 % too bright, the four spheres are 3.1 % too dark, and the
  row of mirror balls is 2.2 % too dark; the three rooms are 2.4 % too dark. The slit, the four spheres and the row of
  mirror balls also have the largest block errors. At native pixels the rest is grain: the penumbra of an area lamp's shadow is
  speckle with a harder edge where the reference is smooth. The slit is as bright with Ray and with Field, so its cause is in
  the field; it is not located.
- **Glass.** The chain of events inside a glass body has no weight to derive its cut from: a reflection beyond the
  critical angle carries 1, and a line trapped in glass ends by a named work budget with its weight booked as
  unresolved (`implementation.md` 13.2, "The budget of a trapped line"). The camera's walk and the read thin sharp
  branches of low weight with compensation (a survivor carries 1/p): the rule is in `transport_binding.md`, "Direction
  continuity and sampled branches"; it is a compensation relative to the finite, cut walk.
  A proof that a closed class of events cannot reach its exit, or a periodic sum over it, is not
  built. In the pictures, the plate of glass lying on a floor (`gs_plate` at 240 x 135, `read_scene` at its defaults)
  shows a dense grain on the plate's top where the glass touches the surface under it (seen in the run of this page).
- **The shared reflectance tables.** The metallic-roughness law's budgets are read from tables shared by all
  materials, with nodes at `cos = (i/47)^2` and `roughness = (j/47)^2`, interpolated. Against a fine quadrature of the law's own integral (`breport=1 bfine=512` on `coat_ball`, `mat_metal`, `blog_phen_metal`, `mat_plastic`, run for this page) a lobe's budget differs by up to 2.1e-3 absolute (a ratio of 0.9997 to 1.0026). This is a stated limit of the first version; it is not refined.
- **Under a coat.** The base's budgets under a clear coat are capped where the tables' interpolation passes the law's
  bound: the interpolation put the sum of the coat's lobe and the base's budgets above 1 by up to 4e-5 where the base
  albedo is 1 (a white metal under a full coat at a grazing arrival), so the base's budgets are scaled to the room the
  coat leaves (`cpp/src/material/gltf.cpp`, in the code's own comment). It is the one place a budget is the table's
  estimate capped.
- **The diffuse-point certificate.** The certificate that an event is a plain diffuse surface point
  (`DIFFUSE_SURFACE_POINT`, key `certify`) is given only where the law's normal is the side's: a smooth-shaded
  (interpolated-normal) surface gets none, and neither does a mirror, a glossy or metallic or glass surface, a coat, a
  partial coverage, an emitter, a texture, a normal map or the back of a one-sided surface
  (`cpp/src/frontend/formula/formula_certificate.hpp`, the reasons listed there). The scenes `cert_mixed`, `cert_sheet`,
  `cert_zero` and `cert_close` hold one class each. The ability `DIFFUSE_SUPPORT`, which `gather=angular` uses,
  is given the same way: untextured uniform opaque diffuse surfaces only.
- **The solved light against particles** (`solve_truth`, the total flux leaving the cells' faces, the model over light
  particles; run for this page). Within 1.1 % in the scenes run for this page (`two_boxes` 1.0001, `slit` 1.0011, `blog_bleed` 0.9896) except `toy_two_sheets` 0.971, `toy_two_sheets_mirror` 0.963, `toy_occluders_small_lamp` 0.984 and `mat_glass_solid` 0.989 (the ratio over the faces' out-flux, the row `TOTAL, field + rays`). `arcade` was 0.973 (from a record; too long to run again here). The ratio is 1 in the total; how it is divided differs: for `slit` the flux-weighted deviation over the faces is 3.1 % while the total agrees to 0.1 %.
- **The toy scenes against their closed forms** (`results.md`). At the defaults every row is within 3 % of its closed form, except in two
  scenes. The floor of `toy_corner_layers` is longer than its bins can follow at `n = 8`, and reads one average where the
  light falls off; at `n = 16` its red rows lie within their bounds and the others within 5 % of them. In
  `toy_two_sheets_mirror` the light comes by way of a small mirror that few continuations find at `g = 2`, and the value is far
  too low; it approaches the closed form as `g` and `reps` grow.
- **Sources as rays.** `sources=rays` (the comparison setting, every source carried as rays) does not finish on
  `big_lamp` within 2400 s (from a record), and on `slit` it ends out of memory at the lamp end under a
  25 GB limit (from a record).
- **Single precision.** Single precision is the type of use: a program runs in it with no option and no numerics file, and the
  thresholds that guard rounding are formulas of the type's epsilon (`cpp/src/core/numerics.cpp`; `cpp/configs/numerics_fp32.txt`
  is them as a file). Every sum of the algorithm is single too; a long one, or one whose terms differ widely in size, keeps its
  rounding error beside it (`cpp/include/bolt/core/sum.hpp`), and a difference is taken term by term before it is summed. The thresholds are not tuned for a scene: a scene whose cutting or ownership check is refused at single precision
  is reported as refused, and nothing moves to double precision by itself (double precision is the research type, built only
  with `-DBOLT_RESEARCH_FP64=ON` and run with `--dtype=fp64`). The plane-grouping tolerances (two surfaces in one plane), the tolerance of a surface lying in a region's face and the tolerances of a polygon's vertices (merged, on a line) are the rounding bounds of the quantities they test;
  the other thresholds that guard rounding are a stated convention (the square root of epsilon for the tolerances of
  geometric tests), supported only by the scenes that run with them. Run for this page at 160 x 90: single and double precision agree in the mean to 0.1 % on `blog_bleed` (0.04631 against 0.04636) and on `two_lamps` (0.11492 in both); the eighteen pictures of the gallery are the evidence that the scenes of the gallery run to the end in single precision.
- **Reproducibility.** The programs are not bit-reproducible from run to run: parallel sums are added in the threads'
  order. Two runs of `room` at 96 x 54 in single precision differ in the mean over the pixels by 3e-8 relative and in a pixel by at most 3e-7; 65 % of the values are equal. A comparison is within that, never bit for bit.

## The read-out

The read takes one solution and makes a picture of it; what the solution does not hold, no reader adds.

- **The default, Flight.** Its three shares leave three kinds of error. The first flight is grain in a penumbra, since
  a connection takes few samples of a lamp. The turned light is sparse bright points where a glass or a mirror focuses a lamp,
  since a continuation has to find that path; `g` and `reps` close both. The complement is smooth and can be too bright or too
  dark over a whole surface; the calibration by the lines corrects the mean over a node, and a soft shadow narrower than
  a node stays missing (the wall beside the vases of `arcade`).
- **Where the calibration is weak.** It uses the receivers the camera sees directly. A narrow surface, or a surface seen
  only in a mirror, gives few samples or none, and keeps the field's own answer.
- **Patches of light and dark on small surfaces.** A surface that few of the builder's lines reach carries their scatter in its
  field (the box of `blog_mirror`). More samples of the read do not remove it; more builder directions do (`ld=2`).
- **The floor.** With more samples the error of 8 x 8 blocks settles at the precision of the field. Ray ends its lines one
  expansion later and settles a little lower; path tracing has no such floor.
- **The direction integrals** (`gather=rank`, `gather=angular`) integrate the whole hemisphere at every event. Neighbouring
  pixels repeat the same broad integral, so they cost many times Flight's segments for the same smooth light.
- **What it does not repair.** The scenes that are too bright or too dark in the mean (above) are so with every reader.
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
  whatever that costs. The first version is judged by its pictures and counts (`results.md`). `read_scene room 160 90`
  takes about a second on 16 cores in single precision; the largest pictures of the gallery take
  minutes on a machine with many cores.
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
