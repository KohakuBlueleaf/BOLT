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
| `blog/` | the article, in Traditional Chinese and in English |
| `paper/` | the technical article in the form of a paper (web edition) |
| `docs/` | the formulation: notation, the operator of a cell, the cell contract, the mathematics; the specification of the C++ implementation |
| `figures/` | the program that makes each figure of the articles |
| `reference/` | the reference implementation of the algorithm in Python, on toy scenes |
| `cpp/` | the implementation of the algorithm in C++ on the CPU, stage by stage from the formulation |
| `studies/` | one folder per result the articles quote: the question, the method, the figure, how to run it |
| `build/` | the tools that build the articles' pages from their sources |

## Licence

Everything in this repository is under [CC BY-NC 4.0](LICENSE): share and adapt with
attribution, for non-commercial purposes.
