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
- **Pictures against the reference** (the tool's table of `tools/results_table.py`, picture `read_scene` at its
  defaults at 480 x 270 against the path-traced reference at 960 x 540; the run of tag main-651). Mean against the
  reference, block error: `slit` 1.096, 12.6 %; `reading_room` 1.099, 12.6 %; `blog_phen_mixed` 0.941, 6.6 %;
  `arcade` 0.960, 6.2 %; `blog_spheres` 0.958, 4.6 %; `blog_ladder` 0.965, 4.4 %; `workshop` 0.990, 8.1 %;
  `frosted_row` 0.992, 7.3 %; the scenes of simple diffuse content (`room`, `steps`, `two_boxes`, `two_lamps`, `big_lamp`,
  `small_lamp`, `enclosure`) are within 1 % in the mean and 2.2 % in block error at most. `slit` is about 10 % too bright.
- **The toy scenes against their closed forms** (tag main-651). `toy_two_sheets_mirror` (the lamp's image seen through
  two sheets twice): the default read gives 0.0387 for the coefficient whose closed form is 0.1485, 74 % too low.
- **Sources as rays.** `sources=rays` (the comparison setting, every source carried as rays) does not finish on
  `big_lamp` within 2400 s (main-651), and on `slit` it ends out of memory at the lamp end under a 25 GB limit.
- **Single precision.** `--dtype=fp32` with the written defaults refuses `room` at the ownership check ("triangles 11 and
  14 lie in one plane, face the same way and overlap": the thresholds of a type are one written default each); with the example numerics file
  (`../configs/numerics_fp32.txt`) `room`, `toy_uniform`, `blog_mirror`, `cell_turned` and `blog_phen_spheres` render
  (logs of the run of main-651, `room` in 5 s, `blog_phen_spheres` in 118 s at 240 x 135), and `cell_instances` ends
  after 1123 s at that size.
- **Reproducibility.** The programs are not bit-reproducible from run to run: parallel sums are added in the threads'
  order, so two runs of one program differ by about 1e-16 relative in a picture (the mean of `room` at 96 x 54 differs in
  its last digits). A comparison is within that, never bit for bit.

## The read-out

Two gathers exist for the camera's field part, `gather=raster` (the frame's fixed lattice of directions) and
`gather=rank` (a rank-1 lattice shifted per event). This section is written when the first version's read is chosen.

## The implementation

- **CPU only.** The C++ has no GPU code; the renderer for GPUs is a separate repository.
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
operators between cells, the numerics table's remaining literals, the choice and the text of the read-out, and the GPU
renderer built on this algorithm.
