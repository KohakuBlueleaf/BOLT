# Architecture

The program has three parts: a front end (one folder a kind of cell), the unified cell (the one boundary type) and a
back end (one folder a stage, from unified cells to pixels). `pathtracer/` is the reference path tracer, a module
beside them that belongs to none. This page draws the chain, says who answers the questions of the cell contract and
gives the rules of the folders; the readme says why the chain has this shape.

## The chain as data flow

```mermaid
flowchart LR
    S["scene<br/>surfaces, materials, lamps, camera, regions"] --> C["cut into cells<br/>one region, one cell"]
    C --> K["a kind builds the unified cell<br/>cpp/src/frontend/KIND/"]
    K --> U["unified cell<br/>cpp/include/bolt/unified/"]
    U --> A["assembly<br/>faces, entries, hand-over"]
    A --> B["builder, lamp side<br/>the cells' field parts and the sources"]
    B --> L["solve<br/>the field, the rays' relations"]
    L --> R["read<br/>the pixels"]
```

A scene is a set of regions with their content, the lamps without geometry, a sky and a camera
(`cpp/include/bolt/scene/types.hpp`). **Cut into cells**: each region is one cell; the front end gives it
the kind its content asks for (`cpp/include/bolt/frontend/triangles/scene_unified.hpp`). **A kind builds the
unified cell**: the one type every kind produces, which the back end consumes and in which it sees no
triangle, no material and no kind. **The back end's stages**, in the order the frame runs them
(`cpp/src/backend/frame/`): assembly (the faces where cells touch, the entries, the hand-over across a shared
part, the empty space's table), channels (the stored cell-to-cell step of a line), the builder (the field
part of a cell that only has rays, by lines through its ray part), the lamp side (the sources), the maps
the read looks up, the entry relation, the loop (the solve of the field), its corrections and the
differences. **The read** turns the solved light and the emission into the picture.

Every stage writes its product under a name into one registry (`cpp/include/bolt/backend/frame/products.hpp`)
and a later stage looks it up; the specification of each stage is a section of `implementation.md`: the
interface 3, the empty space 4, the unified cell 5, the solve 6, the read 7.

Two stages have more than one realisation, chosen by keys: the solve of the field (`solve=standard` or `compressed`,
see `backend_choices.md`) and the read (`reader=flight`, the default, `hybrid`, `ray` or `field`; `implementation.md`,
READ2). The direction integrals `gather=rank` and `gather=angular` stay available (`implementation.md` 7.1.1).

Four short specifications refine single places, by the stage they belong to. Solve and the lamp side:
`field_in.md` (a relation line that lands on an in-entry) and `transport_binding.md` (binding and
transporting fields, the launch ledger, the parallel source's lattice). Read: `coverage.md` (the finite
coverage of the parallel gather) and `furnace.md` (the direct term of a finite bin).

## The questions of the cell contract and who answers them

A unified cell answers eight questions (`cpp/include/bolt/unified/unified_cell.hpp`): where it is
(`placement`), what region and bins it has (`geometry`), what it can do beyond the contract (`abilities`: a
flag exists only where a shortcut across the cell's boundary equals the general path), which parts it gives
and on what premise (`declaration`), its operator as the field part (`field`, or the callback `express`
that makes it on the entries the assembly gave), its operator on one line (`rays`: `answer`, `transmit`
and the callables of `ray_part.hpp`), its emitters (`source`) and its private items (`callbacks`).
`implementation.md` section 5.1 is the specification. Where each kind answers them:

| kind | folder | gives | geometry | field part | ray part | source | abilities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| triangles | `frontend/triangles/` | rays only | `triangle_region.cpp` (from `region_content.*`) | built by the framework from the lines (`unified/build_field.hpp`) | `triangle_region.cpp` (`answer`), `piece_tree.cpp` | `region_emitters.cpp` | `LENDS_TRIANGLES`, `PASSES_UNCHANGED`, `FLAT_MIRRORS`, `ANALYTIC_SOURCE` (the formula kind adds more, next row) |
| formula | `frontend/formula/` | the triangle kind's cell with its field part by formula | the triangle kind's | `formula_cell.cpp` (`express`, with `formula_operator.cpp`, `formula_tau.cpp`, `formula_law.cpp`, `formula_patches.cpp`, `formula_leaving.cpp`, `formula_phase.cpp`, `formula_correction.cpp`, `formula_geometry.cpp`) | the line-built triangle cell's | `express_source` (`SOURCE_FIELD`) | `PRIVATE_UNKNOWNS`, `DIFFUSE_SURFACE_POINT` (the certificate of a plain diffuse surface point, `formula_certificate.cpp`, key `certify`), `DIFFUSE_SUPPORT` (key `certify`, used by the angular read), plus the products `arrival` and `support` |
| analytic | `frontend/analytic/` | rays only | `frontend/common/region_cell.cpp` | built by the framework | `analytic_cell.cpp` with `plane.cpp`, `sphere.cpp`, `glass.cpp` | none | `ANALYTIC_KERNEL` (a Lambert surface) |
| emitter | `frontend/emitter/` | both | `frontend/common/region_cell.cpp` | `emitter_cell.cpp` (`express`: an empty block, the body is black) | `emitter_cell.cpp` (`answer`, `transmit`) | `emitter_cell.cpp` (`emit`) | `SOURCE_ONLY`, `ANALYTIC_SOURCE` |
| medium | `frontend/medium/` | rays only | `medium_cell.cpp`, `region_geometry.cpp` | built by the framework | `medium_cell.cpp`, `inside_length.cpp` | none | none |
| table | `frontend/table/` | field only | `frontend/common/region_cell.cpp` | `table_cell.cpp` (`express`) | none (the framework gives a line that reaches it the entry it falls in: `backend/carry/rays_from_field.hpp`) | none | none |
| empty | `frontend/empty/` | both | none (it owns no region) | the assembly's table (`backend/empty/`) | `empty_space.cpp` | `empty_space.cpp`, `scene_sources.cpp`, `environment_map.cpp` | `EMPTY`, `SOURCE_FIELD` |
| handmade | `frontend/handmade/` | the hand-written cells that test the back end, one header a cell | `box.cpp` | by formula | by formula | `lamp.cpp` | per cell |

Each row is read from the kind's own files; `implementation.md` 5.1 to 5.5 specify them.

## The folder rules

From `../CLAUDE.md` and `../cpp/README.md`:

- A module is `include/bolt/<path>/` and `src/<path>/`, the two trees mirroring each other; programs
  sit under the same path (`apps/<path>/NAME.cpp`, a program that measures a property of the algorithm in
  `apps/<path>/properties/`), the implementation checks of the material laws in `checks/material/`, and the module's
  own build list is `src/<path>/CMakeLists.txt`.
- `core`, `geometry`, `io`, `material`, `scene` are the shared base; `unified` is the boundary type.
- `frontend/<kind>/` is a kind of cell each, producing unified cells; a new kind is a new folder, found by
  the build by its folder.
- `backend/<stage>/` is a stage from unified cells to pixels; it includes `core`, `geometry`, `io`,
  `unified` and other back-end folders only, and nothing of `frontend/`, `scene/`, `material/` or
  `pathtracer/` (the script `tools/backend_includes.py` tests it, transitively). A stage outside the front end never
  tests a primitive or reads a material: it asks the cell.
- One responsibility a module; a folder holds about a dozen files at most; a file holds one scoped thing
  and its name says what; one cell, one check, one program a file.
- One realisation a stage, the plainest that is exact or converges to the exact value: no mode, preset or
  tuning knob; a count a scene or a program takes is an argument.
- Every real is a `Real`; every threshold that exists because of rounding or truncation is a named member
  of the numerics table; no ray is offset to get off a surface or through a face.
- Every stage writes its product to files and runs alone from the files before it.
