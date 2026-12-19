# docs

The formulation of Pluma as reference text, the specification of its C++ implementation, and the
guides to the code. The ideas in one page, with figures, are in the [`../README.md`](../README.md).

## Reading order

**You want a picture.** [`getting_started.md`](getting_started.md) (build, render one scene, look at
the files), then [`scenes.md`](scenes.md) for what you can render, and [`results.md`](results.md) for
the pictures of the first version against their reference.

**You want the algorithm.** [`formulation.md`](formulation.md) (the mathematics: sections 1 to 4 for
the operator of a cell and the contract, 5 and 6 for the read-out and the finite representation, 7 for
path tracing as a special case), then [`contract.md`](contract.md) (what a cell must answer, with the
candidates compared), then [`architecture.md`](architecture.md) (where each part is in the code) and
[`implementation.md`](implementation.md) (what each stage computes and by which identity it is checked).

**You want to choose a solver.** [`backend_choices.md`](backend_choices.md): `solve=standard|compressed`, what each is
(the page also describes a direct reader that has been abandoned).

**You want to write a kind of cell.** [`architecture.md`](architecture.md), then [`cells.md`](cells.md)
(what a kind must hand over, the shortest existing kind as an example), then section 5 of
[`implementation.md`](implementation.md) (the unified cell) and the rules in `../CLAUDE.md`.

**You want a single point worked out.** Four short specifications refine one place each of the read and the
solve: [`coverage.md`](coverage.md) (the finite coverage of the parallel gather), [`field_in.md`](field_in.md)
(a relation line that lands on an in-entry), [`furnace.md`](furnace.md) (the direct term of a finite bin) and
[`transport_binding.md`](transport_binding.md) (binding and transporting fields, the parallel source's lattice).

**You want to check a claim.** [`results.md`](results.md) says how each number is made and by which
tool; [`implementation.md`](implementation.md) section 9 lists the checks in the order the stages are
built and section 8 the truth each stage is held against; [`limits.md`](limits.md) says what is not
claimed. The programs and their arguments are in [`../cpp/README.md`](../cpp/README.md).

## Files

| file | what it holds |
| --- | --- |
| [`formulation.md`](formulation.md) | the mathematics the articles rest on: the interface light field, the exact reformulation \(y=MHy+s\) and its regrouping of the Neumann series, the contract (C1)-(C4) and what a cell answers, the read-out, finite representation and the cut by the first smoothing event, path tracing as a specialization, numerical consistency, and (section 9) "Two carriers in general, the one error of the field, the read by carriers". Every equation has a bold name; the articles refer to equations by these names. |
| [`contract.md`](contract.md) | the cell contract in full: the candidate definitions K0 to K5 of what a cell must answer, the three facts each is judged by, their comparison and counts, and the checks of the cell-contract study (`../reference/cell_contract/`) with their numbers. |
| [`implementation.md`](implementation.md) | the specification of `../cpp/`, the implementation on the CPU: what each stage computes and by which identity it is checked, from the rules that hold everywhere through the scene, ownership, the interface, the empty space, the unified cell, the solve and the read, the truth for the stages, the checks, the scenes, sharp events and the ray end's materials. It is written from the formulation; where the two disagree the formulation is right. |
| [`coverage.md`](coverage.md) | finite coverage in the parallel gather: the cover and order test of `implementation.md` 7.1.1 C refined (footprints kept beside the solved centre fragments, the bound of an edge function on a raster cell). |
| [`field_in.md`](field_in.md) | a relation line that lands on an in-entry: the equation of `implementation.md` 6.4, 6.6 and 6.7 for a cell with no ray part, and the ledger and the check that tell it. |
| [`furnace.md`](furnace.md) | the direct term of a finite bin (`implementation.md` 7.1, `formulation.md` 9.3.1): who owns the emission met by a camera or by a push, a triangular bin as a finite measure, the visibility on its support, its finite penumbra. |
| [`transport_binding.md`](transport_binding.md) | binding and transporting fields: only finite coefficients, a column conditioned on not continuing, the retained measure and the conditional centroid, the particle comparisons' classes, the parallel source's lattice, the launch ledger. |
| [`backend_choices.md`](backend_choices.md) | the two solves (`standard`, `compressed`), with the compressed solve's mathematics, framework, concept, logic and intuition; the page also describes a direct reader, which has been abandoned. |
| [`getting_started.md`](getting_started.md) | prerequisites, build (with its time), the two real types and the numerics file, the order of a command line and the exit codes, the first picture and the programs one runs after it, what a run writes and how to look at it, pictures of a few scenes in under a minute, the cost table's columns. |
| [`architecture.md`](architecture.md) | the chain as data flow, the answer of each kind of cell to each question of the cell contract, the folder rules. |
| [`cells.md`](cells.md) | how a kind of cell is written. |
| [`scenes.md`](scenes.md) | the eighteen scenes of the gallery, the other named scenes, the toy scenes with their closed forms, how two regions share a face, what of glTF is read and what is not. |
| [`results.md`](results.md) | the eighteen pictures against their reference and the toy scenes against their closed forms, with the method and the tools that make the tables. |
| [`limits.md`](limits.md) | what is not built, what is refused, what is known not to work as it should (with the numbers and the runs they are from), the read-out's place, the implementation's departures from its own rules, and the directions that follow. |
| [`frontend_gpu_report.zh-TW.md`](frontend_gpu_report.zh-TW.md) | the front end on the GPU, in Chinese: the times against the CPU, what runs where, what was checked and what was not, the limits, how to run it. |
| [`frontend_gpu_optimisation.zh-TW.md`](frontend_gpu_optimisation.zh-TW.md) | the record of its optimisations, in Chinese: stage by stage, each change with its times before and after and its cost, and what was tried and not taken. |
| [`images/`](images/), [`pictures/`](pictures/) | the readme's figures (light and dark SVG, drawn by `../tools/readme_figures.py`) and the gallery's eighteen pictures (JPEG, made by `../tools/gallery.py`). |
