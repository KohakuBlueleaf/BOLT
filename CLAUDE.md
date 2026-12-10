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
- Every real is a `double`. No length is a parameter; tolerances are relative to what they
  guard. No ray is offset to get off a surface or through a face.
- A stage outside `cells/` never tests a primitive or reads a material: it asks the cell.
- Every stage writes its product to files and runs alone from the files before it.

## Code conventions

- C++20, the standard library and OpenMP only. `snake_case` functions, variables and files,
  `PascalCase` types, `UPPER_CASE` constants; 88 columns, 4 spaces, braces always.
- One responsibility a module; a folder holds about a dozen files at most. A header says
  what a function computes in one to three lines, by the equation's name where there is one;
  reasons and derivations go to `docs/`.
- A check is a program under `cpp/checks/` that prints the numbers of its identity and
  returns non-zero when it fails; it is registered in `cpp/CMakeLists.txt` with `bolt_check`.
- A commit's subject is "Area: what changed" in sentence case. No machine names, local
  paths, credentials or names of people in tracked files.

## Checks before a commit

    cmake --build cpp/out/build -j 8 && ctest --test-dir cpp/out/build --output-on-failure
