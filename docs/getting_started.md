# Getting started

This page takes you from a clone to a picture: what the build needs, how to run the program that reads a scene,
what it prints and writes, and how to turn runs into the gallery and the results table. Every command was run
as written, from the root of a clone, on 16 cores.

## Prerequisites

Linux, a C++20 compiler with OpenMP, and CMake 3.22 or newer. The code uses the standard library and OpenMP
only (`cpp/CMakeLists.txt` requires OpenMP and compiles with `-Wall -Wextra -Wpedantic`). The tools in
`../tools/` need Python 3 with NumPy and Pillow. The program launcher reads `/proc/self/exe`, which is why Linux
is named.

## Build

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
    cmake --build cpp/out/build -j 8

builds every library and program in single precision, the type of use. One program is built with its target, for
example `cmake --build cpp/out/build --target read_scene` (which builds the libraries it needs). The programs are
in the build folder, `cpp/out/build/`. `cpp/out/` is not tracked.

Double precision is for research and is built only when asked for. Its build adds the programs as `NAME.fp64`, the
property programs and the implementation checks (the material laws against quadrature and closed forms), which are
double-precision programs and so exist only in it:

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release -DBOLT_RESEARCH_FP64=ON
    cmake --build cpp/out/build -j 8
    ctest --test-dir cpp/out/build

The eight checks pass in about 70 seconds (the clear-coat check takes 66 of them).

From nothing, `read_scene` with the libraries it needs takes about 6 minutes of one core's time (1.7 minutes on 16 cores
shared with other work); the rest of the single-precision tree adds about 3.5 minutes of one core's time. The build with
`-DBOLT_RESEARCH_FP64=ON` is the whole tree in both types: about 18 minutes of one core's time (1.5 minutes on 16 cores, measured at tag `main-764`).
The build is incremental after that and ends with no error and no warning.

## The two real types and the numerics file

Single precision (`NAME.fp32`) is the type of use: a program runs in it when no type is asked for, and the default
build makes it. Double precision (`NAME.fp64`) is for research: it exists only in a build made with
`-DBOLT_RESEARCH_FP64=ON` and runs only when asked for. `NAME` is a launcher: `NAME --dtype=fp32|fp64 ...` (default
`fp32`) runs the one asked for; if that type was not built, the launcher says so and the exit is non-zero (2), and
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
the memory ran out (a run under `ulimit -v` ends so; a limit so small that not even the threads start ends with
libgomp's own message and status 1). A program never ends in an abort: the entry (`cpp/apps/common/entry.hpp`)
wraps the body of every program and nothing else catches an exception.

## Your first picture

    cpp/out/build/read_scene room 160 90

reads the scene `room` (a closed room with a lamp, in `cpp/src/scene/rooms/`) into a picture of 160 x 90 pixels. It
takes about 15 seconds on 16 cores, nearly all of it the frame (the stages before the read: 14 s here), and the
read of the picture 0.3 s. The usage is `read_scene SCENE WIDTH HEIGHT [key=value ...]`; `read_scene` with no argument
prints the usage and every key with its default (and exits with status 2).

It prints each stage as it begins (`[seconds] begin: ...`), the kinds of cells the scene's regions became, the counts of
the frame and of the read, the cost by class (below) and, last of the run's own lines, one `SUMMARY` line that
carries every key that changed the result, the mean of the picture (`mean=`), the seconds of the frame and of the read
(`frame_s=`, `read_s=`) and the line segments of the run (`segments=`).

The programs one runs after it:

- `legal_scene SCENE`: every cell of a scene as an operator alone, checked for the properties a cell must have
  (non-negative, no light created, reciprocal, linear, the field part against the ray part); no picture. For `room`, in
  12 s: six cells run, none failing.
- `solve_truth SCENE`: the solve against light particles counted on the faces of a scene, with no read: a table of
  rows (the lamp end, the cells' operators alone, the transport alone, the solve, the total of field and rays), each
  held against the particles' tally, and the ledgers of the lamp end and of the solve. For `room`, 16 s.
- `read_bench`, `read_combine`, `read_stats`, `read_table`: the bench of the read's forms, the averaging of batches into
  a reference, the statistics of repeated runs and the error-against-cost table; they are the tools of the accuracy studies.
- `control_segments SCENE WIDTH HEIGHT SAMPLES`: what path tracing without cells traces for the same picture, in line
  segments a pixel (shadow rays counted apart), for the cost lines.

`../cpp/README.md` lists every program with its usage line. To choose the solve, see
[`backend_choices.md`](backend_choices.md).

The read has two algorithms (README, "The read"): the rank gather, the default, and the finite angular domain, optional
and experimental: `read_scene small_lamp 160 90 gather=angular push=2 g=4 leaves=1024` reads the same scene with it
(`certify=1`, the default, lets the formula kind certify the surfaces it needs).

## What a run writes and how to look at it

`read_scene room 160 90` writes under `cpp/out/` (the key `out=DIR` changes it):

| file | what it holds |
| --- | --- |
| `room_lookup_map.ppm` | the picture to look at: binary PPM (P6), 8 bits, clipped to [0, 1] and displayed with gamma 2.2 |
| `room_lookup_map.npy` | the same picture in linear radiance, height x width x 3, rows from the top (NumPy `<f4`, or `<f8` for `fp64`) |
| `room_lookup_map.numerics` | the real type and the thresholds in force |
| `room_lookup_map_error.npy` | per pixel and channel, the standard error of the mean over the repetitions |
| `room_lookup_map_cost.txt` | the counts of the run by class |
| `room_lookup_map_a.npy` (also `.ppm`, `.numerics`) and `_delta.npy` | the first-order estimate of what the reconstruction changes in the look-ups (not negative), and the same signed |
| `_value.npy`, `_carried.npy` | the emission part and the line-carried arrival part of the picture |
| `_cell.npy`, `_path.npy` | per pixel, the cell of the first meeting and the paths its lines took |

There is no tool in the tree that makes a PNG from a result; the `.ppm` opens in common image tools, and
`../tools/gallery.py` writes JPEG files from the `.npy` pictures with one stated exposure rule.

## Pictures of a few scenes, in under a minute

The tools of `../tools/` turn runs into pictures and a table. Two code scenes at a small size, from the root of a
clone:

    tools/render_gallery.sh --size 160x90 cpp/out/build gallery_run small_lamp steps
    python3 tools/gallery.py gallery_run gallery_pictures

`render_gallery.sh` runs `read_scene` at its defaults once a scene into `gallery_run/<scene>/` (a `run.log` and the
files above); with no scene names it makes the gallery's pictures, at 1920 x 1080 unless `--size` says otherwise (the
dining room's two pictures need `--dining FILE`, a glTF file that is not in this repository, and without it the script
says so and leaves them out). The two scenes above take about 25 seconds on 16 cores. The eighteen pictures at 1920 x 1080 are long runs: from 8 seconds
(`two_boxes`) to 12 minutes (`arcade`) on 86 threads, and many times that on 16 cores. `gallery.py` writes
`gallery_pictures/<scene>.jpg` with one tone rule (its text says it; with no reference folder the exposure is the
picture's own). The gallery of the readme is `gallery.py RUN REFERENCES --width 960`, and `results_table.py RUN
REFERENCES` prints a table of each picture against a reference picture: [`results.md`](results.md) says how.

## The cost table

At its end, when it has solved the field, `read_scene` prints the cost of the run by class (`COST BY CLASS`): one
row a stage, each class apart, so that no class hides in another; `cost=1` adds the table of the frame's stages with
their counts, their seconds and their notes. The columns of the class table, as the program prints them:

| column | what it counts |
| --- | --- |
| `stage` | the frame's stage (assembly, builder, channels, lamp end, read maps, kept relation, loop, correction, differences) or one of the read's rows (gather build, camera raster, events, look-ups, lines, area visibility) |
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
| `combined (vec ops)` | the classes added as vector operations by the conversion the program prints beneath the table (raster cell 2, vector operation 3, event 33, drawn sample 17, matrix multiply-add 1, line segment 170, look-up 1) |

The table ends with the sums of the combined column (fixed or per pixel, cacheable or not) and the line
`MEASURED SEGMENTS: SPACE ... PIXEL ... TOTAL ...`. The run does not print path tracing's count: it is made by
`control_segments` for the same scene and size, and `../tools/results_table.py` sets the two side by side.
`implementation.md` section 6 (the frame) says what each stage counts.
