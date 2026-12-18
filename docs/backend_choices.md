# Choosing a solver and a reader

Choose `solve=standard|compressed` and the reader independently. The default is
`standard` with `reader=flight`; `hybrid`, `ray` and `field` read the same solution
in other ways ([implementation, READ2](implementation.md)). This page is about the
two solves and the two older readers `reader=rank|direct`. `read=lookup|lines` still
selects the underlying read operation. The examples in `cpp/examples/four.sh` use separate
tags so that different settings never overwrite each other.

Use fp32 for rendering. To reproduce the single-precision settings on a build
without the updated built-in numerics, put `--dtype=fp32` followed by
`--numerics=cpp/configs/numerics_fp32.txt` before the scene name, from the repository root.

Changing only `solve` does not change the correction order. With no explicit
`order`, Rank defaults to 2 and experimental Direct to 0. These are not matched
experiments. Use `order=0` on **all** four commands for a matched comparison.
`read_bench` requires an explicit shared order for mixed readers. For example:

```
read_bench two_lamps 480 270 order=0 ref=reader=rank list=reader=direct
```

## Compressed solve

- **Mathematics.** Write the fine iteration as `u' = b + F D u`, with `D u = u + H u`.
  Only combine inputs when their downstream responses agree, so `F R P = F`.
  The iteration for `x = P D u` is `x' = P D (b + F R x)`.
- **Framework.** Sparse transport, source terms, callbacks and accepted corrections
  are those of the fine problem. A changed right-hand side is solved anew.
- **Concept.** `P` sums equivalent inputs on a piece. `R` injects the sum at one
  representative; private and unproven inputs stay separate.
- **Logic.** Compare actual sparse response columns including the active relation.
  Recover the full field and certify its residual using the original operator before publishing.
- **Intuition.** The next interaction cannot tell those inputs apart. This reduces
  iterated coordinates, not necessarily runtime, storage or the number of fine outputs.

## Experimental Direct reader

- **Mathematics.** On receiver piece `p`, the mass of hat `i` is its integral over
  `p`. Assemble its incident load on that same domain. The row sums of the local
  Gram matrix equal the masses, so the piece integral can be checked per channel.
- **Framework.** Record the existing landings and relation visits, without changing
  the number of traced directions. Build the observation from the retained solution.
- **Concept.** The reader replaces only the eligible first diffuse integral. Explicit
  source connections, emission, the path prefix and sharp chains remain in the reader.
- **Logic.** Keep geometry identifiers distinct from coefficient ownership. A node
  on two pieces has two local coefficients. Use the same barycentric cuts to deposit
  and integrate. Divide each load by its own positive mass: the interpolant is a
  convex combination of conditional means. Its integral equals the sum of the loads
  without a fitted gain or inverse-Gram sharpening. This reproduces constants,
  not every linear gradient or sub-piece shadow.
- **Intuition.** Shared geometric support does not grant permission to move light from
  one receiver to another. A zero-load piece must stay dark even against a bright neighbour.

Direct requires sparse transport, lookup, `push=1`, `gather=rank`, and supported
field sources with complete connection laws and replayable histories. Positive
correction orders are rejected: a limiter applied to the total does not certify
nonnegative direct and residual components separately. Unsupported frames fail;
ineligible points keep the Rank sequence. Inspect `DIRECT_PRIMARY` and `DIRECT_REPEAT`
for actual usage and fallback. A result with no Direct participation is not a Direct
benchmark. Piece conservation alone does not guarantee correct pointwise shadows;
seams, spatial bands and indirect shadow errors remain possible.
