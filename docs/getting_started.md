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

builds every library, program and check; `ctest --test-dir cpp/out/build` runs the checks. One
program is built with its target, for example `cmake --build cpp/out/build --target read_scene`
(which builds the libraries it needs for both real types). The programs are in the build folder,
`cpp/out/build/`. `cpp/out/` is not tracked.

## The two real types and the numerics file

Every program is built twice, `NAME.fp64` (double precision) and `NAME.fp32` (single precision), and
`NAME` is a launcher: `NAME --dtype=fp64|fp32 ...` (default `fp64`) runs the one asked for. Every real
number of the code is a `Real` of that type (`cpp/include/bolt/core/real.hpp`).

Every threshold that exists because of rounding or truncation is a named member of the numerics table
(`cpp/include/bolt/core/numerics.hpp`) with one written default under each type. A program takes
`--numerics=FILE` as its first argument (after the launcher has taken `--dtype`): a file of lines
`name = value`. `../configs/numerics_fp32.txt` is an example to start from in single precision, and in practice
the file to use: with the written defaults `read_scene --dtype=fp32` refused every scene it was tried on (`room`,
`box`, `small_lamp`, `blog_mirror`, `toy_uniform`: the scene's ownership check refuses at single precision), and with
`--dtype=fp32 --numerics=../configs/numerics_fp32.txt` `room` and `small_lamp` ran. A
picture's `.numerics` file records the type and the thresholds in force, in the same format.

The order of a command line is `NAME [--dtype=fp64|fp32] [--numerics=FILE] POSITIONAL ... [key=value ...]`:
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
| `room_lookup_map.npy` | the same picture in linear radiance, height x width x 3, rows from the top (NumPy `<f8`, or `<f4` for `fp32`) |
| `room_lookup_map.numerics` | the real type and the thresholds in force |
| `room_lookup_map_error.npy` | per pixel and channel, the standard error of the mean over the repetitions |
| `room_lookup_map_cost.txt` | the counts of the run by class |
| other `.npy` files | `_a` (the reconstruction's difference estimate, also as `.ppm`), `_delta`, `_value` (the emission part), `_carried` (the line-carried arrival part), `_cell`, `_path` |

There is no tool in the tree that makes a PNG from a result; the `.ppm` opens in common image tools, and
`../tools/gallery.py` writes JPEG files from the `.npy` pictures with one stated exposure rule.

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
