# How a kind of cell is written

What a cell is, and what the contract asks of it, is in [`contract.md`](contract.md) and in the readme's section on the
lighting cell; this page is the order in which to read and write one in the code.

A kind of cell is a folder `cpp/src/frontend/<kind>/` (headers in `cpp/include/bolt/frontend/<kind>/`)
that reads its own content and produces a **unified cell**, the type in
`cpp/include/bolt/unified/unified_cell.hpp`. The back end never sees the content. The specification is
`implementation.md` section 5; this page is the order to read and write it in.

## What a kind must hand over

- **A region and its bins** (`geometry`, `placement`): a convex region given by its faces, each face with
  its own axes and outward normal, and the cell's own bins on every face, in the cell's own frame.
  The kinds that stand on a convex region take it from `frontend/common/region_cell.cpp`
  (`region_cell(region, n, K)`: `n` positions and `K` x `K` direction squares on a face).
- **A declaration** (`declaration`): which parts it gives (`Gives::BOTH`, `FIELD_ONLY`, `RAYS_ONLY`), and for
  one part alone the premise (the part left out is zero or small) in words, with a test that measures it.
- **An operator**, in at least one form. The *field part* is the operator on the cell's entries as blocks
  (`field`, or the callback `express(entries)` that makes it on whatever entries the assembly gives the cell).
  The *ray part* is what the operator does to one line, as callables (`rays.answer`, `rays.transmit`, ...,
  `cpp/include/bolt/unified/ray_part.hpp`). A cell that gives rays only has its field part built by the
  framework (`unified/build_field.hpp`); a cell that gives the field only is given a ray part by the framework
  (`backend/carry/rays_from_field.hpp`: a line that reaches it lands in the entry that holds it).

The cell must be a **legal operator** (`unified/legal.hpp`, run by the programs `legal_scene` and
`arrangement_legal`): linear, non-negative, creating no light (every column of the field part sums to at most
1), reciprocal, with all emission in its source, and its field part agreeing with its ray part.

## What a kind may hand over

- **A source** (`source`): the emitters' light in both forms. Emission is only here and in the answers'
  emit items; no operator creates light.
- **Abilities** (`abilities`): a flag exists only where a shortcut across the cell's boundary is mathematically
  the same as the general path (`LENDS_TRIANGLES`, `PASSES_UNCHANGED`, `FLAT_MIRRORS`, `ANALYTIC_SOURCE`,
  `ANALYTIC_KERNEL`, `SOURCE_FIELD`, `SOURCE_ONLY`, `PRIVATE_UNKNOWNS`, `EMPTY`, `DIFFUSE_SURFACE_POINT`: the certificate that an event is a plain diffuse surface point, which the read uses to compute the incident integral once per surface point; `DIFFUSE_SUPPORT`: every met side of the lent triangles is opaque and purely diffuse with a constant albedo a triangle, which the optional angular read uses; it certifies the response law, not constant illumination); every stage that uses a
  shortcut has an identity that it equals the general path.
- **Callbacks** (`callbacks`): private items the cell declares by name, each saying when it runs (once before
  the loop, inside it, once after it), what it takes and which named products it makes. The back end calls by
  the declaration and knows no content.
- **Costs** (`declaration.costs`): the most entries of a row, the most lines of an event, the lines an entry
  was made with.

## The shortest kind: the table

`frontend/table` is a cell that is only a table: its operator is given on its own bins, with no ray part, no
source and no ability. Its files:

| file | what it is |
| --- | --- |
| `cpp/include/bolt/frontend/table/table_cell.hpp` | the class `TableCell`: made `from_triplets` (the operator as `T[out, in]` on the cell's own entries) or `from_kernel` (a density per measure of two entries), and `unified()` |
| `cpp/src/frontend/table/table_cell.cpp` | about 200 lines: `make_state` takes the region's placement and geometry from `region_cell` and declares `Gives::FIELD_ONLY` with its premise; `express(entries)` re-expresses the table on whatever entries the assembly gives (by area, so that a column's sum is the table's own); `unified()` hands over the cell with `callbacks.express` set |
| `cpp/src/frontend/table/CMakeLists.txt` | the module (`bolt_module`) and its program (`bolt_app`) |
| `cpp/apps/frontend/table/render_table.cpp` | the program that renders the hand-made room with its floor replaced by a table |

To write a new kind: copy this folder's shape (a header, one or two sources, a build list), choose what the
kind gives, make its unified cell, check it with `legal()` (`unified/legal.hpp`), and add a program that shows its pictures against
an independent truth (a property program under `apps/frontend/<kind>/properties/` if it states a property of the kind:
`../CLAUDE.md` names the three natures of verifying content, and an exact identity says the bookkeeping is right, never
that a stage is right). The build finds a new folder under `src/frontend/` by itself (`cpp/CMakeLists.txt` globs
`src/frontend/*/CMakeLists.txt`); no line is added to a list of areas.

## How a scene names a kind

A scene (`cpp/include/bolt/scene/types.hpp`) names no kind. `cpp/include/bolt/frontend/triangles/scene_unified.hpp`
makes the cells of a scene: one cell of the triangle kind for each region (the formula kind where it accepts
the region's content, the line-built form otherwise; the key `kind=lines` of `read_scene` asks for the
line-built form for every region), a region's medium (`scene.media`) filling its cell, and the empty space's
cell with the scene's lamps without geometry and its sky. The analytic, emitter and table kinds are made in code
from a region and their own parameters (the programs `render_analytic`, `render_emitter`, `render_table` do
it); a scene file does not select them.
