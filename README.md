# BOLT: Blockwise Operator Light Transport

[![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-4C9989)](LICENSE)
<!-- The article's page goes here as a second badge when it exists: [![Article](https://img.shields.io/badge/article-BOLT-0F52BA)](ADDRESS) -->

**Light, object, light: every object is an operator of light, and a picture is the composition of those operators.**

BOLT is a rendering algorithm built on the composition of object-level optical operators. Each
object, with everything inside it, is cut out as a lighting cell that exchanges light with the rest of
the scene only through its faces. What a cell does to the light that arrives is its operator; how the
operator is computed is the cell's own business (a formula, a table, tracing lines, a network), and
global light transport stays one linear problem that is solved once. With every operator traced by rays,
BOLT is path tracing. It exists to be a matrix-heavy equivalent of path tracing, whose work is regular and
known before it runs, aimed at hardware that has neither a rasterisation unit nor a ray-tracing unit.

This repository holds the algorithm: the formulation, the cell contract, the implementation in C++ on
the CPU that is written from them, a reference implementation on toy scenes with the study of the cell
contract, and the blog. The renderer that implements BOLT on GPUs is a separate repository, Tomoshibi.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser-dark.svg">
  <img src="docs/images/teaser-light.svg" width="1280" alt="BOLT in one figure, a concept drawing with no measured number. Top, an object is an operator of light: a lamp sends light into a first object, whose operator is written y = M x + s (light in, light out, everything inside included), that sends light into a second object and so on to the camera; the scene is N operators joined on their faces, never a table of N squared pairs of objects, and empty space is an operator too. Middle left, the front end has one folder for each kind of cell (triangles, formula, analytic, emitter, medium, table, empty space), and every kind hands over the same unified cell: a region with its own face bins, the operator's field part, the operator's answer to a line, sources and declarations; it is the only boundary between the front end and the back end. Middle right, the back end sees only unified cells: before the loop, once (assembly of the faces, channels, build, lamp end, entry relation), the loop, in which only matrices act (u = A u + b: the cells' blocks, the hand-over and the empty space's table), after the loop, once (correction, differences, the cells' own products), and the read, a linear map of the solved light to pixels, for as many cameras as there are; a cell declares where its private method runs. Bottom left, field and rays are one light in two discretisations: a smooth curve on a face is held by one average a bin, and one narrow spike the bins cannot hold is a ray. Bottom middle, the share of an operator's output that is field and the share that is rays: almost all field for a diffuse box, a mixture for rough metal, almost all rays for a mirror or glass, all rays when there are no bins, which is path tracing; the split is drawn schematically and no threshold is set from outside. Bottom right, the read at a camera event is one derivation with two algorithms of equal standing: the rank gather, the original release's default, and the finite angular domain, an optional experimental read. Below, BOLT is a matrix-heavy equivalent of path tracing whose work is regular, known before it runs and aimed at hardware without a rasterisation or ray-tracing core; with every operator traced by rays it is path tracing.">
</picture>

## The first version, in pictures and numbers

The eighteen pictures of the first version of the C++ implementation, each computed from nothing at
1920 x 1080 in single precision with the program's defaults: no denoising, no filter across pixels, one
exposure for a picture and its reference. The pictures here are 1280 pixels wide.

<!-- BEGIN gallery -->
| | | |
| --- | --- | --- |
| ![blog_mirror](docs/pictures/blog_mirror.jpg)<br>`blog_mirror` | ![blog_spheres](docs/pictures/blog_spheres.jpg)<br>`blog_spheres` | ![blog_bleed](docs/pictures/blog_bleed.jpg)<br>`blog_bleed` |
| ![two_boxes](docs/pictures/two_boxes.jpg)<br>`two_boxes` | ![two_lamps](docs/pictures/two_lamps.jpg)<br>`two_lamps` | ![steps](docs/pictures/steps.jpg)<br>`steps` |
| ![enclosure](docs/pictures/enclosure.jpg)<br>`enclosure` | ![big_lamp](docs/pictures/big_lamp.jpg)<br>`big_lamp` | ![small_lamp](docs/pictures/small_lamp.jpg)<br>`small_lamp` |
| ![blog_ladder](docs/pictures/blog_ladder.jpg)<br>`blog_ladder` | ![dining_overview](docs/pictures/dining_overview.jpg)<br>`dining_overview` | ![dining_close](docs/pictures/dining_close.jpg)<br>`dining_close` |
| ![slit](docs/pictures/slit.jpg)<br>`slit` | ![three_rooms](docs/pictures/three_rooms.jpg)<br>`three_rooms` | ![blog_nextroom](docs/pictures/blog_nextroom.jpg)<br>`blog_nextroom` |
| ![workshop](docs/pictures/workshop.jpg)<br>`workshop` | ![arcade](docs/pictures/arcade.jpg)<br>`arcade` | ![reading_room](docs/pictures/reading_room.jpg)<br>`reading_room` |
<!-- END gallery -->

One row a picture. The reference is path tracing with no cells (the scene's own triangles and materials) at
4096 samples a pixel. **Mean** is the picture's mean over the reference's; **block error** is the mean absolute
difference of the two pictures taken on blocks of 8 x 8 pixels, as a percentage of the reference's mean (scatter
averages out in a block, so it measures the systematic part); **traced segments** is the number of line segments
the picture's run traced, over its pixels, beside what path tracing traces for one sample a pixel in the same scene.

<!-- BEGIN results -->
| picture | mean against the reference | block error | traced segments a pixel | the reference path tracer's segments a pixel a sample |
| --- | --- | --- | --- | --- |
| blog_mirror | 0.990 | 1.7 % | 222.1 | 10.0 |
| blog_spheres | 0.968 | 3.4 % | 957.2 | 9.4 |
| blog_bleed | 0.984 | 1.9 % | 204.8 | 11.6 |
| two_boxes | 0.997 | 0.6 % | 193.5 | 11.1 |
| two_lamps | 0.995 | 0.5 % | 193.3 | 9.4 |
| steps | 0.999 | 0.3 % | 193.5 | 13.5 |
| enclosure | 1.000 | 0.3 % | 197.2 | 10.5 |
| big_lamp | 1.000 | 0.4 % | 197.5 | 7.8 |
| small_lamp | 1.000 | 1.5 % | 197.1 | 12.3 |
| blog_ladder | 0.979 | 2.6 % | 2767.5 | 9.4 |
| dining_overview | 0.993 | 1.1 % | 109.6 | 2.3 |
| dining_close | 0.987 | 2.2 % | 187.0 | 3.1 |
| slit | 1.047 | 5.2 % | 193.4 | 12.1 |
| three_rooms | 0.985 | 2.6 % | 193.4 | 12.8 |
| blog_nextroom | 0.986 | 1.7 % | 199.3 | 11.8 |
| workshop | 0.995 | 2.6 % | 485.7 | 9.1 |
| arcade | 0.987 | 3.9 % | 1025.5 | 3.6 |
| reading_room | 1.012 | 3.2 % | 476.4 | 7.4 |
<!-- END results -->

Conditions for these existing renders: single precision, `read_scene gather=rank` (the read is the rank
gather of 8 x 8 directions at each camera event, one camera line a pixel), every frame built from nothing; the
dining room is a glTF scene with two cameras. The references are the cell-free path tracer's pictures. Details,
and how to make the table again, are in [`docs/results.md`](docs/results.md). The first version is a
clear, workable rendering with a mathematical meaning for every part:
[`docs/limits.md`](docs/limits.md) says plainly where it falls short.

## The ideas

Each part below says one idea in plain sentences and points at the document that derives it.

### Light, object, light

Global light transport is usually written as a question about pairs: how much light is there between this
point and that one. BOLT changes the unit and asks what one object does to the light that arrives. An object,
together with the region around it, is an **operator**: the linear map from the light that enters through its
faces to the light that leaves through them, with every bounce and every absorption inside it already counted,
written `y = M x + s` (`s` is what the object emits itself). Empty space is an operator too: it carries light
that leaves one face to another face, where it becomes entering light. A scene is `N` operators joined on their
faces, never a table of `N` squared pairs.

A two-cell example: cell A has a lamp (`s = 1`) and reflects 0.5 of what arrives, cell B has no lamp and reflects 0.4,
and they share one face with one bin. The light leaving A is `y_A = 0.5 y_B + 1`, B's is `y_B = 0.4 y_A`, so
`y_A = 1 / (1 - 0.2) = 1.25`, which is also the series `1 + 0.2 + 0.04 + ...`: the term `j` is the light that
crossed the face `j` times. Cutting a light path at a face and joining it again at the same position and direction
changes nothing in a vacuum, so the rewrite is exact. The mathematics is in [`docs/formulation.md`](docs/formulation.md),
sections 2 and 3.

### The lighting cell

A **lighting cell** is four things: a closed region whose faces each belong to exactly two cells (the empty space is
a cell too), its operator, its source, and its own face bins, the position bins times direction bins that the cell
cuts on each of its faces. The operator holds the cell's content and boundary and nothing else: no lamp, no
neighbour, no place in the scene. So the same object put into another scene, or moved as a whole, keeps its
operator, and only the hand-over between cells and the solve are made again; a change inside the cell rebuilds that
one cell's operator and no other.

Whatever form it is given in, a cell must be a legal operator: linear, non-negative, creating no light (a column of
its operator sums to at most 1; what is missing was absorbed), reciprocal, with all emission in its source. The
operator is the map itself. It can be evaluated by computing (a line asks, and
the cell works out on the spot what happens inside) or by looking up (the operator integrated in advance over
entering bin times leaving bin); both evaluate the same operator. The definition and its legality are in
[`docs/formulation.md`](docs/formulation.md) section 4, the unified cell in [`docs/implementation.md`](docs/implementation.md)
section 5.

### Field and rays: one light in two discretisations

Light on a face is a function of position and direction. It can be stored in two ways. The **field** keeps one
average a bin: light that varies slowly over a bin needs only a few numbers, it is dense but of low rank as a matrix,
and matrix work suits it best. **Rays** are followed one by one: each has an exact position and direction and carries
one sample, so structure that the bins cannot hold (the image in a mirror, the edge of a shadow, a caustic) is
sparse but of high rank, and lines suit it best. The two are the same light under two discretisations, with the
same standing, and each loses something: the field loses the structure inside a bin, rays lose the light outside
their samples. The part the bins can hold is the field and the rest is rays; the two are orthogonal and their
energies add.

The split is a cell's own answer. A line that enters a cell leaves it as two shares, a field share and a ray share,
and how much each holds is decided by the cell's operator (how fine its bins are, what its content does to light):
a diffuse box gives almost all field, a mirror or glass almost all rays, rough metal both, and no threshold is set
from outside. Each share is given to the computation that suits it and the results are added, which equals applying
the whole operator directly. Discontinuities (outlines, shadow edges, images in mirrors) are not in the field: visibility is
a property of lines. When the bins degenerate to nothing, all the light is rays and BOLT is **path tracing**: it is the
special case in which every part of every cell is traced one random sample at a time. The derivation is in
[`docs/formulation.md`](docs/formulation.md), sections 7 and 9.

### Bounded specialization: the contract

A cell is asked questions at its boundary and nothing else. Given a line that enters it, or a camera line that starts
inside it, it answers with an **event**: the weighted lines that leave (and the emission met on the way), and a row
of weights on its own unknowns (the field share). The framework needs only the field form of every cell and every
source; the ray form is needed exactly where visibility is, because a physical object has edges and so has
operations on lines. A cell that gives only a field is a frosted box whose resolution is its bins: it has no edges.
Everything else about a cell, what it is made of and how it computes, is its private realisation.

A cell may declare an **ability**, a shortcut that crosses its boundary, only where the shortcut is mathematically
the same as the general path; every stage that uses one has an identity that it equals the general path. A cell
whose content is hard to express as a split may ask the framework for all rays or all field. A source is a cell that
outputs two shares: a soft lamp or the sky is almost all field, a point light almost all rays. This confines
specialization to the scope of one cell, which is how a better local algorithm becomes part of the whole without
touching the rest. The contract is stated in [`docs/formulation.md`](docs/formulation.md) section 4;
[`docs/contract.md`](docs/contract.md) compares the candidates it was chosen among and gives its checks;
[`docs/cells.md`](docs/cells.md) says how a kind of cell is written.

### The front end and the unified cell

The front end has one folder a kind of cell, each reading its own content: triangles with materials (the plain form
and the form with its operator by formula), analytic shapes, emitters, media, tables, and the empty space with its
lamps and sky. Each hands over one type, the **unified cell**: its placement, its region and bins, its operator as the
field part, its answer to one line, its sources, its private items and its declarations. It is the only boundary
between the front end and the back end. The back end never sees a triangle, a material or the kind of a cell (a script,
`tools/backend_includes.py`, checks that its sources include nothing of the front end). A scene brings its regions
(cutting a found scene into cells lies outside the algorithm); a region is a cell and the empty space is the last
one. Adding a kind of cell is adding a folder. [`docs/architecture.md`](docs/architecture.md) draws it.

### The solve: before the loop, the loop, after the loop

The back end has three places and no fourth. **Before the loop**, once: the assembly of the faces (where cells touch,
how a touching part is cut into bins the two cells share, the hand-over, the empty space's table), the channels (where
a line goes after it leaves a cell), the build (the field part of a cell that gave only rays, by regular lines through
its ray part), the lamp end (the sources' light, entering the field once, where a cell's answer writes it) and the
entry relation. **The loop**: only matrices act, the cells' blocks, the hand-over and the table of the empty space,
repeating `u = A u + b` until the light no longer changes. **After the loop**, once: the correction (what an entry's
bins cannot hold of the solved light) and the differences, and the products the cells declared for after the solve.

A cell that has a private computation declares itself where it runs (the **once-solve service**): inside the loop,
as a split of its operator, or once before it, or once after it. What the read needs is a named product, made by the
loop or by one of these, and looked up by name. This keeps the operation count at the level of the backbone: no new
kind of work grows inside the loop. Every stage writes its product under a name and runs alone from the products before
it. [`docs/implementation.md`](docs/implementation.md), sections 3 to 6 (the callbacks of 6.4 are the once-solve service). The field iteration has a second realisation,
`solve=compressed`, which combines inputs whose downstream responses agree: [`docs/backend_choices.md`](docs/backend_choices.md).

### The read

A pixel is the camera's weight on the light. The camera is a cell whose face bins are the pixels, and the read-out
is one linear map from the solved light and the emission to the picture: the framework rasters only the cells' faces
and finds the first cell a camera line meets, and that cell answers privately, with its emission, the few lines that
go on and a row of weights on the solved field. The read uses the same operator the solve uses, evaluated at the
camera's own point instead of averaged into bins. Rays are its mandatory realisation; reading the field is
optional, and a per-cell choice.

The default **Hybrid** reader (`reader=hybrid`) observes the solved field on certified diffuse
receivers, using a separate pilot to choose between a complete field estimate and a direct term
with a reconstructed continuation. Strong discrete-path contributions can stay at the original
query. Unsupported events use **Ray** (`reader=ray`), the split gather with shell control.
**Field** (`reader=field`) instead reads the solved event rows with spatial reconstruction
where supported; `reader=field spatial=0` gives the underlying row read. The three strategies
use the same solve. Spatial reconstruction can soften narrow features and retain field errors.

An explicit **Split Gather** (`gather=split`, one push) combines projected field integration on certified
supports with conditional direction samples on the remaining domain. Unsupported events use the cell's
own sampling law. This approximation can retain spatial errors even as sampling noise decreases.
The optional **shared read** (`gather=shared`, one push) evaluates indirect light on sparse surface sites,
including sites reached after reflection and transmission. It keeps direct visibility at the actual hit and
falls back to the solved row where no compatible sites are found. Spatial sharing can blur small features.
The **rank gather** (`gather=rank`)
chooses the integration points first: at a camera event it takes a lattice of directions of rank one (a few
directions, each pixel's lattice shifted so that no direction is shared by two pixels and no outline is left in the
picture) and asks each one's response. The **finite angular domain** divides the same
integral by visible support first and computes each piece's share; it is an optional read of the program
(`gather=angular push=2 g=4 leaves=1024`), experimental, and its effect on special geometry rests on the scenes rendered so far. The read is the youngest part of the implementation; its research continues apart
from the first version. [`docs/formulation.md`](docs/formulation.md) sections 5 and 9, [`docs/implementation.md`](docs/implementation.md) section 7.

### What a frame costs, and why BOLT exists

Path tracing is correct and unified, and every one of its samples is random, irregular and used once; a real-time
frame can pay for one or two. Specialized methods came back for that reason, one for each phenomenon, and each adds a
special case. BOLT asks whether the unified mathematics can be kept while the way of computing is chosen by the
nature of the light. The cost is therefore counted by class, never as one number: raster cells, geometric units,
events, drawn samples, matrix multiply-adds, line segments and look-ups each have a column of their own in the cost
table every run prints (`<picture>_cost.txt`), and the sum in equivalent vector operations is only a conversion
(the weights are printed beside it). Stages before the read do not grow with the picture; the read does.

The aim is a read whose work is regular and whose cost is known before it runs: no walking, no reflecting, no
random traversal of an acceleration structure, no mass of random memory accesses. The random walk that ends on the
field is the ground truth that must look almost the same as path tracing. At its defaults the first
version of the C++ is not at that aim yet, and says so. It traces about 190 to 220 line segments a pixel in the simple
scenes, 480 in the workshop, about 1000 in the arcade and 2800 in the row of mirror balls, against 2 to 14 for path
tracing at one sample a pixel (roulette from the third event), so it is many times the segments of one sample. One
sample of path tracing is far noisier than these pictures, so the fair comparison is at equal quality, and it depends
on the error and on the scene (five scenes at 480 x 270, [`docs/results.md`](docs/results.md)):

- At the same error per pixel, away from edges, path tracing needs about 100, 34 and 17 times the segments of the read in
  the two lamps, the slit and the colour bleeding (19,300, 6,600 and 3,500 against 193, 193 and 204): there the read is
  much cheaper. In the four spheres path tracing needs about the same (1,100 against 930). In the row of mirror balls
  it needs fewer, 760 against 2,710: chains of mirrors take most of the read's segments and it saves nothing there.
- At the same error of 8 x 8 blocks, the systematic part, path tracing needs 4.8 and 2 times more in the two lamps and
  the slit, and fewer in the other three (2.3, 5 and 11 times fewer). The read's block error is the error of its field
  and bins and does not fall as it traces more, so with enough segments path tracing ends below it.

The first version is judged by its pictures and its counts; the cost of the read is a setting (`g`,
`reps`, `lat`, in the key table of [`cpp/README.md`](cpp/README.md)). How a frame's cost is counted is in
[`docs/implementation.md`](docs/implementation.md), section 6.

## Quick start

From the root of a clone. A C++20 compiler with OpenMP, CMake 3.22 or newer and Linux are all it needs; the tools
need Python with NumPy and Pillow.

```
cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/out/build --target read_scene -j 8
cpp/out/build/read_scene room 160 90
```

The programs run in single precision, the type of use, and need no option for it. Double precision is for research
and is built only when asked for (`-DBOLT_RESEARCH_FP64=ON` on the first line, which also builds the implementation
checks); then `read_scene --dtype=fp64 ...` runs it.

The last command reads the scene `room` into a picture of 160 x 90 pixels, prints each stage as it begins, the counts
and the cost by class, and writes under `cpp/out/`: `room_lookup_map.ppm`, the picture to look at (a standard binary
PPM), and `room_lookup_map.npy`, the same in linear radiance (NumPy). It takes about 15 seconds on 16 cores (the build before it, about two minutes). A few of
the gallery's pictures at a small size, and the tools that turn a run into pictures and a table, in under a minute:

```
tools/render_gallery.sh --size 160x90 cpp/out/build gallery_run small_lamp steps
python3 tools/gallery.py gallery_run gallery_pictures
```

The eighteen pictures at 1920 x 1080 are `tools/render_gallery.sh --dining PATH/TO/dining.gltf cpp/out/build gallery_run`
(the dining room is a glTF file with its `.regions` file beside it, which is not in this repository: without `--dining` the
script makes the other sixteen) and the same `gallery.py`; the largest scenes take from several minutes (the workshop 9 minutes, the arcade 12) on 86 threads to hours on 16 cores.
`cpp/README.md` has the programs, the keys of `read_scene` and the names of every scene, and
[`docs/getting_started.md`](docs/getting_started.md) goes on from here.

## Status and limits

- The C++ implementation (`cpp/`) is for the CPU: C++20, the standard library and OpenMP. It has no GPU code but one
  optional module (an OptiX realisation of the reference path tracer, off by default). The Python reference
  (`reference/`) is a separate implementation on toy scenes.
- The kinds of cell in the front end are the triangle kind and its formula form (the one `read_scene` uses by
  default), the analytic kind (a plane or a sphere), the emitter kind, the medium kind (a homogeneous medium), the table
  kind and the empty space with its sources. The back end has one folder a stage: interface, empty, assembly, carry,
  channels, solve, lamp and read, with the frame that runs them and the pencil of regular lines.
- Both real types are built from the same source. Single precision (`fp32`) is the type of use; double precision
  (`fp64`) is for research, built only with `-DBOLT_RESEARCH_FP64=ON` and run only with `--dtype=fp64`.
- It reads glTF 2.0 scenes with a file that says the regions, metallic-roughness materials with textures and normal
  maps, smooth and frosted glass, fog, clear coats and several kinds of lamp.
- What does not work, and what is left, is in [`docs/limits.md`](docs/limits.md).

## Layout

| folder | what it holds |
| --- | --- |
| `cpp/` | the implementation of the algorithm in C++ on the CPU, written from `docs/formulation.md` and `docs/implementation.md`: a front end (a folder a kind of cell), the unified cell, a back end (a folder a stage), the reference path tracer, with the programs and the checks of each; [`cpp/README.md`](cpp/README.md) has the folders, the programs and the keys |
| `docs/` | the formulation, the cell contract and the specification of the C++ implementation, and the guides: an index with a reading order in [`docs/README.md`](docs/README.md) |
| `tools/` | Python and shell tools: `render_gallery.sh` and `gallery.py` (the gallery's pictures), `results_table.py` with `pictures.py` and `reference_segments.sh` (the results table), `key_table.py` (the key and program tables of `cpp/README.md`), `numerics_example.py` (keeps `cpp/configs/numerics_fp32.txt` equal to the single-precision defaults), `backend_includes.py` (the back end's layering rule), `format.sh` (the code's layout), `teaser.py` (the picture at the top of this page) |
| `reference/` | the reference implementation of the algorithm in Python, on toy scenes, with the study of the cell contract that the documents quote (`reference/cell_contract/`) |
| `blog/` | the article about BOLT in its two editions, Traditional Chinese and English: one source fragment a section, the drawings, the pictures and the showcase, and in `blog/builder/` the tools that build the page and check it (`pip install -r blog/builder/requirements.txt`, then `python3 blog/builder/build.py` writes the site to `blog/builder/out/site/`; `.github/workflows/pages.yml` publishes it to GitHub Pages and is started by hand only); [`blog/README.md`](blog/README.md) |

`CLAUDE.md` holds the rules of the repository's C++ code, `LICENSE` the licence.

## Documentation

[`docs/README.md`](docs/README.md) is the index with a reading order. The three documents everything rests on are
[`docs/formulation.md`](docs/formulation.md) (the mathematics), [`docs/contract.md`](docs/contract.md) (what a cell must
answer) and [`docs/implementation.md`](docs/implementation.md) (what each stage of the C++ computes and by which identity
it is checked). The guides are [`docs/getting_started.md`](docs/getting_started.md), [`docs/architecture.md`](docs/architecture.md),
[`docs/cells.md`](docs/cells.md), [`docs/scenes.md`](docs/scenes.md), [`docs/results.md`](docs/results.md) and
[`docs/limits.md`](docs/limits.md).

## Licence

Everything in this repository is under [CC BY-NC 4.0](LICENSE): share and adapt with
attribution, for non-commercial purposes.

## How to cite

There is no paper to cite yet; its reference will stand here when it exists. Until then, cite the repository:

```
@misc{bolt,
  title  = {{BOLT}: Blockwise Operator Light Transport},
  author = {Kohaku-Blueleaf},
  year   = {2026},
  note   = {Source code and specification of the algorithm}
}
```
