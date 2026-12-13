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
  does not hold is a fault to find; the check fails until it is found.
- Every real is a `Real` (`core/real.hpp`; the user picks `--dtype=fp64|fp32` at start-up);
  `double` and `float` are written nowhere else. Every threshold that exists because of
  rounding or truncation is a named member of `core/numerics.hpp`, adjustable by
  `--numerics=FILE`, with one written default under every type; no such literal in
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
  each other, and checks and programs sit under the same path: `checks/<path>/NAME.cpp`,
  `apps/<path>/NAME.cpp`. `core`, `geometry`, `io`, `material`, `scene` are the shared
  base; `unified` is the boundary type; `frontend/<kind>/` a kind of cell each, producing
  unified cells; `backend/<stage>/` the stages from unified cells to pixels, including
  nothing of `frontend/`, `scene/`, `material/` or `pathtracer/` (`backend_includes`);
  `pathtracer/` the reference path tracer and its stored reference of a scene: a module beside the front end
  and the back end, belonging to neither.
- One responsibility a module; a folder holds about a dozen files at most. A file holds one
  scoped thing and its name says what; content that should be separate is not coupled in
  one file; there is no cap on a file's size. One cell, one check, one program a file.
  Whoever adds to an area edits that area's build list (`cpp/src/<path>/CMakeLists.txt`)
  only. A header says what a function computes in one to three lines, by the equation's
  name where there is one; reasons and derivations go to `docs/`.
- A check is a program under `cpp/checks/<path>/` that prints the numbers of its identity
  and returns non-zero when it fails; it is registered in its area's build list with
  `bolt_check`.
  An exact identity (a sum, a ledger, the same thing computed twice) says the bookkeeping is
  right, never that a stage is right: a stage's evidence is a comparison with an independent
  truth with its standard error, on the hand-written unified cells as well as on the front
  end's kinds, and a measurement of each approximation's premise (docs/implementation.md 9).
- A commit's subject is "Area: what changed" in sentence case. No machine names, local
  paths, credentials or names of people in tracked files.

## Checks before a commit

    cmake --build cpp/out/build -j 8 && ctest --test-dir cpp/out/build --output-on-failure
