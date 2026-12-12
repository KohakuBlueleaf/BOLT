# Limits

What is not built, what is refused by name, and what follows from it. Each item is a refusal the code
makes where it is met, or a statement of `implementation.md` (section 12 lists them).

## Not built

- **Materials.** A transmission factor other than 1 (a transmitting surface is the smooth or the frosted
  dielectric, of metallic 0); a clear coat over a mirror or over a dielectric.
- **Media.** A medium that emits, in the formula kind (the line-built kind has it).
- **Glass.** The cut of a chain of events inside a glass body has no weight to derive it from: a reflection
  beyond the critical angle carries 1, and a line trapped in glass ends by a named work budget with its weight
  booked as unresolved. A proof that a closed class of events cannot reach its exit, or a periodic sum over it,
  is not built.
- **Content shared between cells.** Stored sides inside a cell and their look-up, and instances sharing one
  operator beyond what the builder's cache shares by the equal numbers of the cell in its own frame; each
  would enter as one kind of cell or one module behind the contract, with its own identity.
- **Cutting found scenes.** A scene comes with its regions; cutting a found scene into cells is not part of
  the algorithm.

- **A parallel source's lines.** The aim: the flux that every receiving face bin gets from a parallel source
  approaches the integral of the bin's projected measure, independent of any common rotation of the source's
  lattice. The first version only turns the lattice's two axes by a fixed irrational slope (`transport_binding.md`),
  which decorrelates a finite lattice from aligned thin strips and guarantees neither isotropy nor cover. The
  two forms that do not rest on an angle are not built: the beam cut against each bin's first visible support
  and shared by the measure of the intersection; and, where no geometry is lent, a uniformly random phase and
  azimuth per beam, which is invariant under rotation in distribution.

## Refused at load (glTF)

Sparse accessors, morph targets, vertex colours, skins, a required extension that is not read, a textured
material on a primitive without texture coordinates, a file with no regions file. See `scenes.md`.

## The implementation

- **CPU only.** The C++ has no GPU code; the renderer for GPUs is a separate repository.
- **Single precision.** `--dtype=fp32` needs the example numerics file (`../configs/numerics_fp32.txt`); with the
  written defaults the scenes tried (`room`, `box`, `small_lamp`, `blog_mirror`, `toy_uniform`) were refused by the
  scene's ownership check. The thresholds of a type are one written default each; the example file is the
  single-precision set that ran.
- **Speed.** Every stage has one realisation, the plainest that is exact or converges to the exact value;
  speed is whatever that costs. The first version is judged by its pictures and counts (`results.md`), not by
  time.
- **The repository's own rules, and where the code departs from them.** Every real is a `Real`, and every
  threshold that exists because of rounding is a named member of the numerics table (`../CLAUDE.md`). Some
  programs and one kind still write `double` (the statistics programs `read_stats`, `read_table`,
  `read_bench`, time measurements and printed counts, the diagnostics of the formula kind), and a number of
  small thresholds are written as literals in the code instead of as named members. They are known and listed
  for repair.
- **Reference path tracer.** It lives in `cpp/src/earlier/` (its name is that of the chain it was written
  beside); it is to be given a module of its own.

## Directions

The directions that follow are the ones the list above names: the missing materials and media, the glass
cut, sharing operators between cells, the numerics table's remaining literals, and the GPU renderer built
on this algorithm.
