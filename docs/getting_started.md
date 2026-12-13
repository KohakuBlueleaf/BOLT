# Getting started

## Prerequisites

Linux, a C++20 compiler with OpenMP, and CMake 3.22 or newer. The code uses the standard library and
OpenMP only (`cpp/CMakeLists.txt` requires OpenMP and compiles with `-Wall -Wextra -Wpedantic`). The
tools in `../tools/` need Python with NumPy and Pillow. The program launcher reads `/proc/self/exe`,
which is why Linux is named.

## Build

From the root of a clone:

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
    cmake --build cpp/out/build -j 8

builds every library and program in single precision, the type of use. One
program is built with its target, for example `cmake --build cpp/out/build --target read_scene`
(which builds the libraries it needs). The programs are in the build folder,
`cpp/out/build/`. `cpp/out/` is not tracked.

Double precision is for research and is built only when asked for. Its build adds the programs as `NAME.fp64`, the
property programs and the implementation checks (the material laws against quadrature and closed forms), which are
double-precision programs and so exist only in it:

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release -DBOLT_RESEARCH_FP64=ON
    cmake --build cpp/out/build -j 8
    ctest --test-dir cpp/out/build

On 8 cores the target `read_scene` (with the libraries it needs) builds in about 3 minutes in the default build (about
twice as long with the option) and the whole tree in about 7 minutes with it, with no error and no warning (measured
from a clean clone of the tracked files, with other work running on the same machine). `read_scene room 160 90` then
takes about 25 seconds in single precision on 8 cores (about 40 in double precision).

## The two real types and the numerics file

Single precision (`NAME.fp32`) is the type of use: a program runs in it when no type is asked for, and the default
build makes it. Double precision (`NAME.fp64`) is for research: it exists only in a build made with
`-DBOLT_RESEARCH_FP64=ON` and runs only when asked for. `NAME` is a launcher: `NAME --dtype=fp32|fp64 ...` (default
`fp32`) runs the one asked for; if that type was not built, the launcher says so and the exit is non-zero, and
nothing is run in another type. Every real number of the code is a `Real` of that type
(`cpp/include/bolt/core/real.hpp`).

Every threshold that exists because of rounding or truncation is a named member of the numerics table
(`cpp/include/bolt/core/numerics.hpp`) with a written default under each type; under single precision the defaults
that guard rounding are stated in the table (`cpp/src/core/numerics.cpp`) as a formula of the type's epsilon, so a
program runs in single precision with no file. A program takes `--numerics=FILE` as its first argument (after the
launcher has taken `--dtype`): a file of lines `name = value` that sets the thresholds it names.
`configs/numerics_fp32.txt` (at the root of the repository) is the single-precision defaults as such a file, an
example to copy and edit. A picture's `.numerics` file records the type and the thresholds in force, in the same
format.

The order of a command line is `NAME [--dtype=fp32|fp64] [--numerics=FILE] POSITIONAL ... [key=value ...]`:
`--dtype=` is the launcher's and `--numerics=` the program's, each only at its own place. A program never
ignores an argument it does not take: a `--option` anywhere else (`--numerics=` after a positional argument, for
one), a `key=value` with a key the program does not know and one positional argument too many are each refused
with one sentence and the usage, and the sentence for `--numerics=` or `--dtype=` out of place gives the corrected
command line (`cpp/apps/common/arguments.hpp`, one reader for every program; the launcher does the same for
`--dtype=`).

A program ends with one of four exit codes, and the usage text of a program says them: 0, it ran; 2, an argument it
does not take was refused (above); 3, `PROGRAM: refused: <sentence>`, the input was refused (a scene that is not a
legal framing, a file that is missing, a name that is unknown), with the stage the program was in when it said so;
4, `PROGRAM: failed: <sentence>`, anything else that went wrong, and `out of memory under the memory limit` when
the memory ran out (a run under `ulimit -v` ends so). A program never ends in an abort: the entry
(`cpp/apps/common/entry.hpp`) wraps the body of every program and nothing else catches an exception.

## The programs one runs first

- `read_scene SCENE WIDTH HEIGHT [key=value ...]`: reads a scene into a picture (the front end cuts it
  into cells, the back end solves the field, the camera reads it). It prints the stages as they begin,
  the counts, and one `SUMMARY` line. `read_scene` with no argument prints every key with its default.
- `legal_scene SCENE`: every cell of a scene as an operator alone, checked for the properties a cell must
  have (non-negative, no light created, reciprocal, the field part against the ray part); no picture.
- `solve_truth SCENE`: the solve against light particles on the faces of a scene, with no read-out.
- `read_bench`, `read_combine`, `read_stats`, `read_table`: the bench of the read's forms, the averaging
  of batches into a reference, the statistics of repeated runs and the error-against-cost table; they are
  the tools of the accuracy studies.

`../cpp/README.md` lists every program with its usage line.

## What a run writes and how to look at it

`read_scene room 160 90` writes under `cpp/out/` (the key `out=DIR` changes it):

| file | what it holds |
| --- | --- |
| `room_lookup_map.ppm` | the picture to look at: binary PPM (P6), 8 bits, clipped to [0, 1] and displayed with gamma 2.2 |
| `room_lookup_map.npy` | the same picture in linear radiance, height x width x 3, rows from the top (NumPy `<f4`, or `<f8` for `fp64`) |
| `room_lookup_map.numerics` | the real type and the thresholds in force |
| `room_lookup_map_error.npy` | per pixel and channel, the standard error of the mean over the repetitions |
| `room_lookup_map_cost.txt` | the counts of the run by class |
| other `.npy` files | `_a` (the reconstruction's difference estimate, also as `.ppm`), `_delta`, `_value` (the emission part), `_carried` (the line-carried arrival part), `_cell`, `_path` |

There is no tool in the tree that makes a PNG from a result; the `.ppm` opens in common image tools, and
`../tools/gallery.py` writes JPEG files from the `.npy` pictures with one stated exposure rule.

## Pictures of a few scenes, in minutes

The tools of `../tools/` (they need Python with NumPy and Pillow) turn runs into pictures and a table. Two code scenes
at a small size, from the root of a clone:

    tools/render_gallery.sh --size 160x90 cpp/out/build gallery_run small_lamp steps
    python3 tools/gallery.py gallery_run gallery_pictures

`render_gallery.sh` runs `read_scene` at its defaults once a scene into `gallery_run/<scene>/` (a `run.log` and the
files above); with no scene names it makes the gallery's pictures, at 1920 x 1080 unless `--size` says otherwise
(the dining room's two pictures need `--dining FILE`, a glTF file that is not in this repository). The two scenes
above take about two minutes on 8 cores. `gallery.py` writes `gallery_pictures/<scene>.jpg` with one tone rule (its
text says it). `results_table.py RUN_FOLDER REFERENCE_FOLDER` prints a table of each picture against a reference
picture (the mean over the reference's mean and the error of blocks of 8 x 8 pixels): the references are the
cell-free path tracer's (`render_control`, `read_combine`; `results.md` says how they are made), a folder one
`<scene>_<W>x<H>/` a picture, and a picture with no reference shows `-`.

## The cost table

At its end, when it has solved the field, `read_scene` prints the cost of the run by class (`COST BY CLASS`): one
row a stage, each class apart, so that no class hides in another; `cost=1` adds the table of the frame's stages
with their notes. The columns of the class table, as the program prints them:

| column | what it counts |
| --- | --- |
| `stage` | the frame's stage (assembly, channels, builder, lamp end, read maps, kept relation, loop, correction, differences) or the read's rows |
| `grows with` | `FIXED` (made once for the scene) or `PER PIXEL` (grows with the pixels of the picture) |
| `frames` | `cacheable` (kept from frame to frame while the scene and the lamps stand) or `not` (it reads the camera) |
| `raster cells` | the cells of the rasters tested |
| `vector ops` | the geometric units (tests of a primitive, an intersection, a clip), each one vector operation |
| `events` | events (a line meeting a cell's content) |
| `drawn` | samples drawn at an event |
| `mult-adds` | matrix multiply-adds |
| `segments SPACE`, `segments PIXEL` | line segments (a cell's answer to a line, a stretch through the empty space, a connection), made once for the scene or a pixel's |
| `look-ups SP`, `look-ups PX` | look-ups of the field |
| `stored values` | memory (not added to the sum) |
| `combined (vec ops)` | the classes added as vector operations by the conversion the program prints (raster cell, vector operation, event, drawn sample, matrix multiply-add, line segment, look-up) |

The part after it, "AGAINST PATH TRACING at 1 sample a pixel", gives the frame's segments next to those of
path tracing for the same picture, from the mean events a pixel the reader counted. `docs/implementation.md`
section 6 (the frame) says what each stage counts.
