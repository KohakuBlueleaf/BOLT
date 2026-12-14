# BOLT

The algorithm's repository: the articles, the formulation, the Python reference on toy
scenes, the studies, and `cpp/`, the C++ implementation on the CPU.

## cpp: rules

- It is written from `docs/formulation.md` and `docs/implementation.md` and from nothing
  else. No code is taken from any renderer. Where the documents do not say what to compute,
  the question goes back to the documents first: the answer is written there, then
  implemented.
- One realisation a stage, the plainest that is exact or converges to the exact value. No
  mode, preset or tuning knob. A count a scene or a program takes (bins, squares, lattice
  sizes) is an argument with no hidden default elsewhere.
- No scaling, clamp or renormalisation that makes a sum come out right. An identity that
  does not hold is a fault to find, and a check or a property that shows it is read until its cause is found.
- Every real is a `Real` (`core/real.hpp`; single precision `fp32` is the type of use and the default, double precision `fp64` is for research and is built only with `-DBOLT_RESEARCH_FP64=ON`; the user picks `--dtype=fp32|fp64` at start-up);
  `double` and `float` are written nowhere else. Every threshold that exists because of
  rounding or truncation is a named member of `core/numerics.hpp`, adjustable by
  `--numerics=FILE`, with a written default under each type (under `fp32` a stated formula of epsilon, `cpp/src/core/numerics.cpp`); no such literal in
  the code or the checks. No length is a parameter; tolerances are relative to what they
  guard. No ray is offset to get off a surface or through a face.
- A stage outside `frontend/` never tests a primitive or reads a material: it asks the cell.
- Every stage writes its product to files and runs alone from the files before it.

## Code conventions

- C++20, the standard library and OpenMP only. `snake_case` functions, variables and files,
  `PascalCase` types, `UPPER_CASE` constants; 4 spaces, braces always. Layout is the
  formatter's (`.clang-format` at the root, clang-format 23.1.5): the sources are formatted
  (`cpp/checks` is left out), and whoever changes a file formats that file before the
  commit (`clang-format -i --style=file FILE...`, or `tools/format.sh` for all of them);
  code is not rewrapped by hand.
- Layout (`cpp/README.md` has the table): `include/bolt/<path>/` and `src/<path>/` mirror
  each other, and programs sit under the same path: `apps/<path>/NAME.cpp` (a program that
  measures a property of the algorithm sits in `apps/<path>/properties/`); `cpp/checks/<path>/NAME.cpp`
  holds the implementation checks only. `core`, `geometry`, `io`, `material`, `scene` are the shared
  base; `unified` is the boundary type; `frontend/<kind>/` a kind of cell each, producing
  unified cells; `backend/<stage>/` the stages from unified cells to pixels, including
  nothing of `frontend/`, `scene/`, `material/` or `pathtracer/` (`tools/backend_includes.py` tests it, by hand);
  `pathtracer/` the reference path tracer and its stored reference of a scene: a module beside the front end
  and the back end, belonging to neither. `pathtracer/optix/` is the one place with CUDA and OptiX: a
  realisation of the control's estimator on NVIDIA GPUs, optional (CMake option `BOLT_WITH_OPTIX`, off by
  default, `OptiX_INSTALL_DIR` given by the user), certified against the CPU control by the same keyed numbers
  (same keys, same picture to single precision) and refusing by name a scene it does not read.
- One responsibility a module; a folder holds about a dozen files at most. A file holds one
  scoped thing and its name says what; content that should be separate is not coupled in
  one file; there is no cap on a file's size. One program, one check a file.
  Whoever adds to an area edits that area's build list (`cpp/src/<path>/CMakeLists.txt`)
  only. A header says what a function computes in one to three lines, by the equation's
  name where there is one; reasons and derivations go to `docs/`.
- Three natures of verifying content, kept apart. An *implementation check* holds an implementation to a closed form or
  a quadrature (a material law: its energy, its reciprocity, its sampling density against the integral; an
  error-statistics algorithm against a known distribution): it is a program under `cpp/checks/<path>/` that prints the
  numbers of its identity and returns non-zero when it fails, registered in its area's build list with `bolt_check`, and
  it runs under `ctest`. A *property check* measures and prints a property that holds for every scene of a class (a
  furnace, an invariance under rotation, translation or scale, a ledger, a reciprocity, a convergence to a closed form as
  a parameter refines): it is a program under `apps/<path>/properties/`, registered with `bolt_property` (built for double precision only), that prints its
  numbers, ends with status 0 when it ran and is not a test. A *toy experiment* is a small constructed scene with a
  closed-form expectation, kept in the scene module's `toy/` folder with its expected values and printed by `read_scene`
  and `read_bench`. A property check and a toy experiment are read as numbers: neither is a gate nor a judgement of
  correctness. There is no unit test of a cell, of a helper or of an earlier design's internal: such a test goes when the
  design it was written for changes. An exact identity (a sum, a ledger, the same thing computed twice) says the
  bookkeeping is right, never that a stage is right: a stage's evidence is a comparison with an independent truth with its
  standard error and a measurement of each approximation's premise (docs/implementation.md 9).
- A commit's subject is "Area: what changed" in sentence case. No machine names, local
  paths, credentials or names of people in tracked files.

## Checks before a commit

    cmake --build cpp/out/build -j 8 && ctest --test-dir cpp/out/build --output-on-failure

`ctest` runs the implementation checks. `python3 tools/backend_includes.py` keeps the layering rule of the back end
(its sources include nothing of the front end): run it by hand before a commit that touches `backend/` or `unified/`. A property program is run when its subject changes
(`cpp/out/build/furnace`, for example) and its numbers are read.
