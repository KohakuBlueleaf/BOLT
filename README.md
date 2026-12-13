# BOLT: Blockwise Operator Light Transport

BOLT is a rendering algorithm built on the composition of object-level optical operators. It
rethinks how light transport is represented, stored and solved.

Rendering has moved from specialized solutions for individual optical phenomena toward the
unified formulation of path tracing, and then, under performance demands, has gradually brought
specialized algorithms back in. BOLT starts from the abstraction "light → object → light" and
decomposes the complexity of global light transport into local optical operators. Each operator
chooses independently the representation and the computation that suit it best: precomputation,
reuse, on-demand tracing, or a neural network, while global light transport stays unified. In the
extreme form in which everything is evaluated by stochastic paths, BOLT is path tracing.

This repository holds the algorithm: the articles, the formulation, a reference implementation on
toy scenes, the implementation in C++ on the CPU, and the studies behind each result the articles
quote. The renderer that implements
BOLT on GPUs is a separate repository, Tomoshibi.

## Gallery

The eighteen pictures of the first version, rendered by `tools/render_gallery.sh` (see Quick start) and written to `docs/pictures/` by `tools/gallery.py`.

| | | |
| --- | --- | --- |
| ![blog_mirror](docs/pictures/blog_mirror.jpg)<br>`blog_mirror` | ![blog_spheres](docs/pictures/blog_spheres.jpg)<br>`blog_spheres` | ![blog_bleed](docs/pictures/blog_bleed.jpg)<br>`blog_bleed` |
| ![two_boxes](docs/pictures/two_boxes.jpg)<br>`two_boxes` | ![two_lamps](docs/pictures/two_lamps.jpg)<br>`two_lamps` | ![steps](docs/pictures/steps.jpg)<br>`steps` |
| ![enclosure](docs/pictures/enclosure.jpg)<br>`enclosure` | ![big_lamp](docs/pictures/big_lamp.jpg)<br>`big_lamp` | ![small_lamp](docs/pictures/small_lamp.jpg)<br>`small_lamp` |
| ![blog_ladder](docs/pictures/blog_ladder.jpg)<br>`blog_ladder` | ![dining_overview](docs/pictures/dining_overview.jpg)<br>`dining_overview` | ![dining_close](docs/pictures/dining_close.jpg)<br>`dining_close` |
| ![slit](docs/pictures/slit.jpg)<br>`slit` | ![three_rooms](docs/pictures/three_rooms.jpg)<br>`three_rooms` | ![blog_nextroom](docs/pictures/blog_nextroom.jpg)<br>`blog_nextroom` |
| ![workshop](docs/pictures/workshop.jpg)<br>`workshop` | ![arcade](docs/pictures/arcade.jpg)<br>`arcade` | ![reading_room](docs/pictures/reading_room.jpg)<br>`reading_room` |

*The pictures stand here when the first version's final run is made; until then the links point at files that are not in the tree yet.*

## Quick start

From the root of a clone; a C++20 compiler with OpenMP and CMake 3.22 or newer on Linux are all it needs.

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
    cmake --build cpp/out/build --target read_scene -j 8
    cpp/out/build/read_scene room 160 90

The programs run in single precision, the type of use, and need no option for it. Double precision is for research
and is built only when asked for (`-DBOLT_RESEARCH_FP64=ON` on the first line, which also builds the implementation
checks); then `read_scene --dtype=fp64 ...` runs it.

The last command reads the scene `room` into a picture of 160 x 90 pixels and writes it, with its
by-products, under `cpp/out/`: `room_lookup_map.ppm` is the picture to look at (a standard binary
PPM), `room_lookup_map.npy` the same in linear radiance (NumPy). The target `read_scene` builds in about three minutes on 8 cores and the run takes under a minute. `cpp/README.md` has the file list,
the keys of the program and the names of every scene; [`docs/getting_started.md`](docs/getting_started.md)
goes on from here.

A few of the gallery's pictures at a small size, in about two minutes (the tools need Python with NumPy and Pillow):

    tools/render_gallery.sh --size 160x90 cpp/out/build gallery_run small_lamp steps
    python3 tools/gallery.py gallery_run gallery_pictures

The eighteen pictures of the gallery, at 1920 x 1080, are `tools/render_gallery.sh --dining PATH/TO/dining.gltf cpp/out/build
gallery_run` and the same `gallery.py` (the dining room is a glTF file with its `.regions` file beside it, which is
not in this repository; the other seventeen are scenes of the code, and without `--dining` the script makes those).

## How it works

- **Light, object, light.** An object is an operator of light: the linear map from the light that
  enters its faces to the light that leaves them, with everything inside it included. A scene is the
  composition of such operators, never a table of pairs of objects ([`docs/formulation.md`](docs/formulation.md)).
- **A cell** is a region of the scene with its operator, its source and its own bins on every face.
  How the operator is computed is private to the cell: by a formula, by a table, by tracing lines
  ([`docs/contract.md`](docs/contract.md) says what a cell must answer).
- **Field and rays** are one light in two discretisations: the field is what the bins hold, the rays
  are the rest. With every operator traced by rays alone the result is path tracing.
- **Three steps.** Build (each cell's operator), solve (the global field and the rays' relations),
  read (the pixels from the solved light) ([`docs/implementation.md`](docs/implementation.md), sections 5 to 7).
- **Three layers in the code.** The front end, `cpp/src/frontend/<kind>/`: a folder a kind of cell,
  each reading its own content and producing a unified cell. The cell interface, `cpp/include/bolt/unified/`:
  the one type that every kind produces. The back end, `cpp/src/backend/<stage>/`: a folder a stage
  from unified cells to pixels, which sees only unified cells.
  [`docs/architecture.md`](docs/architecture.md) draws it; [`docs/cells.md`](docs/cells.md) says how to write a kind.

## Results

One row a picture of the gallery: the picture against the reference (the mean of the picture over the
mean of the reference, and the error of blocks of 8 x 8 pixels as a share of the reference's mean) and
the line segments the run made a pixel, beside the segments a pixel of path tracing at one sample. The
table is made by `tools/results_table.py` from a run folder and a reference folder; the same table, with
the method, is in [`docs/results.md`](docs/results.md).

<!-- BEGIN results -->
| picture | mean against the reference | block error | traced segments a pixel | the reference path tracer's segments a pixel a sample |
| --- | --- | --- | --- | --- |
| blog_mirror | | | | |
| blog_spheres | | | | |
| blog_bleed | | | | |
| two_boxes | | | | |
| two_lamps | | | | |
| steps | | | | |
| enclosure | | | | |
| big_lamp | | | | |
| small_lamp | | | | |
| blog_ladder | | | | |
| dining_overview | | | | |
| dining_close | | | | |
| slit | | | | |
| three_rooms | | | | |
| blog_nextroom | | | | |
| workshop | | | | |
| arcade | | | | |
| reading_room | | | | |
<!-- END results -->

*The rows are filled by `tools/results_table.py` from the first version's final run.*

The reference is the cell-free path tracer (`render_control`, which traces the scene's own triangles and
materials with no cell): many batches with independent random streams, added by `read_combine` into one
picture with the standard error of each pixel.

## Layout

| folder | what it holds |
| --- | --- |
| `cpp/` | the implementation of the algorithm in C++ on the CPU, written from `docs/formulation.md` and `docs/implementation.md`: a front end (a folder a kind of cell), the unified cell, a back end (a folder a stage), the reference path tracer, with the programs and the checks of each; [`cpp/README.md`](cpp/README.md) has the folders, the programs and the keys |
| `docs/` | the formulation, the cell contract and the specification of the C++ implementation, and the guides: an index with a reading order in [`docs/README.md`](docs/README.md), then getting started, architecture, how to write a kind of cell, the scenes, the results and the limits |
| `tools/` | Python and shell tools: `render_gallery.sh` and `gallery.py` (the gallery's pictures), `results_table.py` with `pictures.py` and `reference_segments.sh` (the results table), `key_table.py` (the key and program tables of `cpp/README.md`), `numerics_example.py` (keeps `configs/numerics_fp32.txt` equal to the single-precision defaults), `format.sh` (the code's layout, by `.clang-format`) |
| `configs/` | an example numerics file (`numerics_fp32.txt`): the single-precision defaults as a file to copy and edit, used as `--numerics=FILE` (see `cpp/README.md`) |
| `reference/` | the reference implementation of the algorithm in Python, on toy scenes |
| `studies/` | one folder per result the articles quote: the question, the method, the figure, how to run it |
| `blog/` | will hold the article, in Traditional Chinese and in English; the tree holds only its readme now |
| `paper/` | will hold the technical article in the form of a paper (web edition); the tree holds only its readme now |
| `figures/` | will hold the program that makes each figure of the articles; the tree holds only its readme now |
| `build/` | will hold the tools that build the articles' pages from their sources; the tree holds only its readme now |

`CLAUDE.md` holds the rules of the repository's C++ code, `LICENSE` the licence.

## Status and limits

What the tree holds, as it stands:

- The C++ implementation (`cpp/`) is for the CPU only: C++20, the standard library and OpenMP; the
  C++ has no GPU code. The Python reference (`reference/`) is a separate implementation on toy
  scenes.
- The kinds of cell of the front end (`cpp/src/frontend/`) are: the triangle kind and its formula
  form (the one `read_scene` uses by default), the analytic kind (a plane or a sphere), the emitter kind
  (a source only), the medium kind (a homogeneous medium), the table kind (an operator on its own bins
  only), and the empty space with its sources; the hand-written cells beside them serve to test the
  back end.
- The back end (`cpp/src/backend/`) has one folder a stage: interface, empty, assembly, carry,
  channels, solve, lamp, read, with the frame that runs them and the pencil of regular lines.
- Both real types are built from the same source. Single precision (`fp32`) is the type of use: it is what is built
  by default and what a program runs in when nothing is asked. Double precision (`fp64`) is for research: it is built
  only with `-DBOLT_RESEARCH_FP64=ON` and run only with `--dtype=fp64`; nothing ever moves to it by itself.
- `cpp/src/pathtracer/` holds the reference path tracer and its stored reference of a scene: the
  reference that several programs hold the new chain against.

The first version is a clear, workable rendering and its mathematical meaning, not the lowest error: the
pictures are within a few percent of the reference on simple scenes and visibly off on some (a scene's mean
10 % too bright, grain on glass, a toy scene 74 % low), and the read-out is a baseline whose research continues
apart. What does not work, and what is left, is in [`docs/limits.md`](docs/limits.md).

## Licence

Everything in this repository is under [CC BY-NC 4.0](LICENSE): share and adapt with
attribution, for non-commercial purposes.

## How to cite

There is no citation yet: it will stand here when the paper's reference exists. Until then, cite the repository by its name, BOLT: Blockwise Operator Light Transport.
