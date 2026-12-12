# cpp

The implementation of BOLT in C++ on the CPU, written from the mathematics:
[`docs/formulation.md`](../docs/formulation.md) is what is computed and
[`docs/implementation.md`](../docs/implementation.md) is how each stage computes it and by
which identity it is checked. It is made to be right and to be read; every stage has one
realisation.

## The chain

The program has three parts: a **front end**, the **unified cell** and a **back end**.

    front end (one folder a kind of cell)      frontend/handmade, frontend/triangles, frontend/formula
          -> unified cell (the boundary type)  unified
          -> back end (unified cells to pixels) backend/interface -> empty -> assembly
                                                -> carry -> channels -> solve -> lamp -> read

A kind of cell reads its own content (a formula, a mesh, ...) and produces a unified cell;
the back end sees only unified cells and never includes the front end (checked by
`backend_includes`). The earlier chain (`earlier/`: scene -> ownership -> interface ->
cells -> field forms -> solve -> read: path tracing | traced | field) is still here beside
the new back end and is removed when the new back end's first run-through passes.

| folder | holds |
| --- | --- |
| `core` | vectors, the frame of a plane, the direction squares, the numerics table |
| `geometry` | polygons in a plane (clip, intersect, area, point in polygon), rays against triangles and regions |
| `io` | arrays and pictures written to files |
| `material` | the materials and the medium's law |
| `scene` | surfaces, materials, the camera, the regions; the scenes themselves |
| `unified` | the unified cell (the boundary type) and the framework's services on it |
| `frontend/handmade` | the hand-written unified cells: operators by formulas on a box |
| `frontend/triangles` | the cell contract and the kind of cell made of triangles |
| `frontend/formula` | the cell in its mathematical form: the triangle kind's cell, for every surface material, with its field part by (EXT-SYS), (MATFORM) |
| `backend/interface` | faces, parts, open supports, position pieces, entries, the hand-over across a shared part |
| `backend/empty` | the empty space's table by geometry |
| `backend/assembly` | the assembled scene: cells' entries, global numbering, hand-over, table |
| `backend/carry` | the carrier, the rays-only walk, the table-only ray part |
| `backend/channels` | the stored cell-to-cell step of a line, by bundle (the next cell of a line) |
| `backend/solve`, `backend/lamp`, `backend/read` | the solve of the field, the lamp's side, the read-out of the solved field |
| `backend/pencil` | a pencil of regular lines (the camera's, a light's) and its visibility map, by lines and by raster of the lent triangles, and the look-up in it |
| `earlier/field`, `earlier/solve`, `earlier/read` | the earlier chain: a cell's field form, the two linear systems and the ledger, the camera (control, traced, field read) |

A module is `include/bolt/<path>/` and `src/<path>/`; the two trees mirror each other.
`apps/<path>/` holds the programs of that module, one a stage, `checks/<path>/` its
checks, one program an identity (`checks/common/` and `apps/common/` hold what several
share); `cmake/bolt.cmake` the build functions; `scenes/` the scene descriptions.

Where things go: a new kind of cell is a folder `frontend/<kind>/` (it produces unified
cells); a new
stage of the back end is a folder `backend/<stage>/`, which includes `core`, `geometry`,
`io`, `unified` and other back-end folders only. Each module has its own build list,
`src/<path>/CMakeLists.txt`, naming the module (`bolt_module`), its checks (`bolt_check`)
and its programs (`bolt_app`); a new area is added to the list of areas in
`CMakeLists.txt`.

## Build and run

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
    cmake --build cpp/out/build -j 8
    ctest --test-dir cpp/out/build

Every program is built for both real types; `NAME --dtype=fp64|fp32 ...` (default `fp64`)
runs the one asked for, and `--numerics=FILE` sets thresholds (`configs/numerics_fp32.txt` is
an example to start from in single precision).

Outputs go under `cpp/out/`, which is not tracked.
