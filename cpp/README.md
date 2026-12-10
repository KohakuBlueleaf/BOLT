# cpp

The implementation of BOLT in C++ on the CPU, written from the mathematics:
[`docs/formulation.md`](../docs/formulation.md) is what is computed and
[`docs/implementation.md`](../docs/implementation.md) is how each stage computes it and by
which identity it is checked. It is made to be right and to be read; every stage has one
realisation.

## The chain

    scene -> ownership -> interface (faces, parts, bins, entries)
          -> cells (ray form) -> field forms and the empty space's table
          -> solve -> read (path tracing | traced | field)

| module | holds |
| --- | --- |
| `core` | vectors, the frame of a plane, the direction squares |
| `geometry` | polygons in a plane (clip, intersect, area, point in polygon), rays against triangles and regions |
| `scene` | surfaces, materials, the camera, the regions; the scenes themselves |
| `interface` | faces, parts, open supports, position pieces, entries, the hand-over across a shared part |
| `cells` | the cell contract and the kinds of cell that answer it |
| `empty` | the empty space's table by geometry |
| `field` | a cell's field form and source from its ray form |
| `solve` | the two linear systems and the ledger |
| `read` | the camera: the control path tracer, the traced estimator, the field read |
| `io` | arrays and pictures written to files |

A module is `include/bolt/<module>/` and `src/<module>/`; `apps/` holds the programs, one a
stage; `checks/` holds one program an identity; `scenes/` the scene descriptions.

## Build and run

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
    cmake --build cpp/out/build -j 8
    ctest --test-dir cpp/out/build

Every program is built for both real types; `NAME --dtype=fp64|fp32 ...` (default `fp64`)
runs the one asked for, and `--numerics=FILE` sets thresholds (`configs/numerics_fp32.txt` is
an example to start from in single precision).

Outputs go under `cpp/out/`, which is not tracked.
