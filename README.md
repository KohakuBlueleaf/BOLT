# BOLT: Blockwise Operator Light Transport

BOLT is a rendering algorithm built on the composition of object-level optical operators. It
rethinks how light transport is represented, stored and solved.

Rendering has moved from specialized solutions for individual optical phenomena toward the
unified formulation of path tracing, and then, under performance demands, has gradually brought
specialized algorithms back in. BOLT starts from the abstraction "light → object → light" and
decomposes the complexity of global light transport into local optical operators. Each operator
chooses independently the representation and the computation that suit it best: precomputation,
reuse, on-demand tracing, or a neural network, while global light transport stays unified. In the
extreme form in which everything is evaluated by stochastic paths, BOLT is path tracing.

This repository holds the algorithm: the articles, the formulation, a reference implementation on
toy scenes, the implementation in C++ on the CPU, and the studies behind each result the articles
quote. The renderer that implements
BOLT on GPUs is a separate repository, Tomoshibi.

## Layout

| folder | what it holds |
| --- | --- |
| `blog/` | will hold the article, in Traditional Chinese and in English; the tree holds only its readme now |
| `paper/` | will hold the technical article in the form of a paper (web edition); the tree holds only its readme now |
| `docs/` | the formulation (`formulation.md`: notation, the operator of a cell, the contract, the mathematics), the cell contract in full (`contract.md`), and the specification of the C++ implementation (`implementation.md`: what each stage computes and by which identity it is checked) |
| `figures/` | will hold the program that makes each figure of the articles; the tree holds only its readme now |
| `reference/` | the reference implementation of the algorithm in Python, on toy scenes |
| `cpp/` | the implementation of the algorithm in C++ on the CPU, written from `docs/formulation.md` and `docs/implementation.md`: a front end (a folder a kind of cell), the unified cell, a back end (a folder a stage), the earlier chain kept beside them, with the programs and the checks of each; [`cpp/README.md`](cpp/README.md) has the folders, the programs and how to build and render a picture |
| `studies/` | one folder per result the articles quote: the question, the method, the figure, how to run it |
| `build/` | will hold the tools that build the articles' pages from their sources; the tree holds only its readme now |
| `configs/` | an example numerics file (`numerics_fp32.txt`): thresholds to start from in single precision, used as `--dtype=fp32 --numerics=FILE` (see `cpp/README.md`) |

## Status

What the tree holds, as it stands:

- The C++ implementation (`cpp/`) is for the CPU only: C++20, the standard library and OpenMP; the
  C++ has no GPU code. The Python reference (`reference/`) is a separate implementation on toy
  scenes.
- The kinds of cell of the front end (`cpp/src/frontend/`) are: the triangle kind and its formula
  form, the analytic kind (a plane or a sphere), the emitter kind (a source only), the medium kind
  (a homogeneous medium), the table kind (an operator on its own bins only), and the empty space
  with its sources; the hand-written cells beside them serve to test the back end.
- The back end (`cpp/src/backend/`) has one folder a stage: interface, empty, assembly, carry,
  channels, solve, lamp, read, with the frame that runs them and the pencil of regular lines.
- Both real types are built from the same source: every program is built for double precision
  (`fp64`) and single precision (`fp32`), and the user picks one at start-up (three programs of
  the earlier chain are built for `fp64` only).
- The earlier chain (`cpp/src/earlier/`) is still in the tree: its path tracer is the reference
  that several programs and checks hold the new chain against.

## Licence

Everything in this repository is under [CC BY-NC 4.0](LICENSE): share and adapt with
attribution, for non-commercial purposes.
