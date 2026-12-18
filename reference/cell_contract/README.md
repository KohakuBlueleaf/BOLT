# The cell contract

**The question.** What must a cell answer so that the global algorithm never sees its content,
every path of light still has exactly one carrier, and Pluma with every cell traced is path tracing?
And can a cell's field form (a table on its face bins) and its ray form (rays in, rays out) be used
together without losing or double-counting light?

**The answer** is in [`docs/contract.md`](../../docs/contract.md): a cell has one operator, the ray
form is what it must provide, and the field form is its bin average, a cache. The two carriers are
joined by a partition of paths at the first smoothing event, with the mark "smoothed yet" carried by
the light, never by the cell (Proposition 5 of [`docs/formulation.md`](../../docs/formulation.md)).

**The method.** A toy room of 1.5 x 1.0 x 1.5 m in 3 x 2 x 3 cells of 0.5 m, seen by a 32 x 24
camera, holds one cell of each kind: a triangle-mesh open box, a two-sided mirror, a glass sphere, a
height-field water basin with no triangles, a fog cell holding a cube, a fog cell holding the camera,
and an area lamp. The cells answer the contract's queries from their own content (`bolt.cells`); the
global algorithm (`bolt.world`, `bolt.field`) only carries rays between boundaries, solves the field
on the bins and asks cells. A guard counts every primitive test and material read made outside the
owning cell's code. Each renderer is compared with a global reference path tracer on the same room
(`bolt.path_tracer`), per path class (the number of smoothing events of a path: 0, 1, 2, 3 or more);
one check is exact linear algebra on a chain of cells.

## Running

From the repository root, with Python, numpy and torch (and matplotlib for the figures):

```
export PYTHONPATH=reference/src        # or: pip install -e reference
export BOLT_DEVICE=cuda                # optional; the default is the CPU
python reference/cell_contract/check_i_traced.py 2048
```

Each program writes its records (JSON, `.pt`, `.npy`) to `records/` and the figures to `out/` in
this folder; neither folder is kept in the repository. Programs that compare with the reference read
the records of earlier programs, so run them in this order: `check_i_traced.py 2048`,
`check_i_k4repeat.py`, `check_i_null.py`, `check_i_pool.py`; then any of the others;
`check_ref.py run` (as many pairs as wanted, in pieces) before `check_ref.py pool`;
`check_ref_thin.py` before `ROOM=thin python check_field.py P D`; `check_field.py` at the three
levels before `counts_field.py`; `check_field_mixed.py solve` before `... render`; `check_field.py`,
`check_field_noise.py` and `check_field_mixed.py` before `figs_field.py`; `show_render.py ref` before
`show_render.py diff`.

The times below are those of the original runs on one Tesla V100 (float64); on a CPU every program
except `check_iv_linear.py` and the figure programs is much slower.

## The checks

Every number below is the original run's, with the same seeds as the programs. The marks (i) to
(vii) are those of section 4 of `docs/contract.md`. An error "± e" of a picture total (or of a
class's total) comes from the per-pixel standard errors of the channel sum, pixels independent
(`path_tracer.compare`, `analysis.per_class`); `check_error.py` tests that error against the spread
of independent runs. The errors first recorded with these runs summed the per-entry errors of the
three channels as if they were independent, and were too small by a factor of 1.5 to 1.7; the
pictures and values are unchanged, only the errors were recomputed by running the programs again
with the same seeds.

| program | what it tests | original result | time |
| --- | --- | --- | --- |
| `check_error.py [spp [N]]` | the standard error itself: the reference tracer on the full room with 24 independent seeds at 256 spp, the empirical standard deviation of the picture total against the error quoted for one run, with and without NEE | ratio 1.03 (NEE) and 0.95 (no NEE), pass range 0.71 to 1.29; the per-entry flattening gives 1.77 and 1.57; classes 0.70 to 1.03 | about 2.5 minutes |
| `check_ref.py run [first last [spp]]`, then `check_ref.py pool` | check 0: the reference path tracer with next-event estimation (4096 spp) against the same tracer without it (BSDF sampling only, 8192 spp), full room, in six independent pairs | mean of the six pairs +0.08 % ± 0.12 % (empirical error of the mean; the pairs: -0.11, +0.01, +0.44, -0.12, -0.18, +0.46 %, standard deviation 0.29 % against 0.26 % quoted for one pair); classes 0, 1, 2, >= 3: +0.30 % ± 0.34 %, -0.12 % ± 0.14 %, +0.09 % ± 0.17 %, -0.07 % ± 0.12 % | about 2 minutes a pair |
| `check_i_traced.py 2048` | (i) every cell traced: K4, K1 and K3 against the reference REF_a (8192 spp); REF_b (2048 spp) as the null comparison | total against REF_a: K4 -0.21 % ± 0.27 %, K1 +0.28 % ± 0.40 %, K3 +0.42 % ± 0.27 %, REF_b -0.11 % ± 0.27 %; content accesses outside cell code 0 for K4 and K1, 9.6e6 for K3 (its event records) | about 5 minutes |
| `check_i_k4repeat.py` | (i) K4 with two more seeds (2048 spp each) | total +0.35 % ± 0.27 % and +0.04 % ± 0.27 %; outside accesses 0 | about 3 minutes |
| `check_i_null.py` | (i) six more reference runs (2048 spp) against REF_a: the real spread of the comparison | empirical standard deviation of the total 0.23 % against 0.27 % quoted (0.24 % expected, since all six share REF_a); class 0: 0.64 % against 0.66 % (0.59 %) | about 2 minutes |
| `check_i_pool.py` | (i) all K4 runs (6,144 spp) against all reference runs (22,528 spp), per class | total +0.14 % ± 0.16 %; classes 0, 1, 2, >= 3: +0.27 % ± 0.38 %, +0.02 % ± 0.16 %, -0.21 % ± 0.15 %, +0.25 % ± 0.14 % | seconds |
| `check_ii_hybrid.py 1024` | (ii) some cells only a table (row sampling), the rest traced: set A (four cells beside the camera) and set B (the open-box cell), at (P, D) = (4, 16) to (256, 1024) | set A, the 389 pixels looking through a stored cell: +7.07, +3.07, +0.36, -0.51 %; the other 379 pixels: -0.18, +0.06, +0.02, -0.52 %; set B, 63 pixels: -3.05, -1.57, +1.22, +1.13 %; a stored table of 64 samples a row at (16, 64): +4.38 % (set A) against +3.07 % for the exact projection; outside accesses 0 | about 10 minutes |
| `check_iv_linear.py` | (iv-b) the partition at the first smoothing event in exact linear algebra: a chain of 10 cells, 8 states a face and direction, every quantity split by class | the two-carrier split equals the exact solution to 3.3e-16 over all interface states; break A (the field carries only the smoothing part) -27.9 %, break B (the read also follows the ray through sharp cells) +64.5 %, break C (one event labelled differently in the two forms) +71.3 % | under 1 second |
| `check_iv_partition.py 1024` | (iv-a) the partition in the renderer, and two cases built to break it | mark reset at every boundary: +57.53 % ± 0.66 % of the picture, predicted +57.19 %; no chain through sharp branches after a smoothing event: -4.02 % ± 0.47 %, predicted -3.56 %; outside accesses 0 | about 3 minutes |
| `check_matched.py` | (vii) the reference and K4 traced with matched random numbers (keyed by what each decides; Russian roulette off, paths cut after 24 smoothing events), four path sets of 16 spp | K4 - REF, relative: class 0 exactly 0; classes 1, 2, >= 3: -1.7e-5 ± 1.4e-5, -1.0e-5 ± 2.8e-5, -1.4e-5 ± 1.3e-5; total -0.8e-5 ± 1.0e-5; largest over the four sets 8.8e-5 | about 2 minutes |
| `check_field.py P D` (P D = 4 16, 16 64, 64 256) | (v) K4's field mode end to end: every cell's field form from its own ray form (393,216 rays a cell), source by deposit (2^21 particles), the solve, classes >= 2 read through handles; two renders of 4096 spp against the pooled reference | total -0.16, -0.06, -0.16 % (± 0.14 %); class >= 3 -1.29, -1.18, -1.35 % (± 0.07 %); bias of classes >= 2 0.57, 0.30, 0.45 % of the mean pixel, correlation length 3.1, 2.7, 1.2 px; outside accesses 0 | about 2 minutes a level |
| `check_ref_thin.py`, then `ROOM=thin python check_field.py P D` | (v) the same room with its walls 1 micrometre (not 1 mm) inside the outer cell faces, against its own reference (2 x 8192 spp): the leak behind the walls | class >= 3 +0.07, +0.14, -0.07 % (± 0.08 %); class 2 +0.10, +0.69, +0.44 % (± 0.11 %); total -0.21, -0.11, -0.19 % (± 0.15 %) | about 2.5 minutes, then 2 minutes a level |
| `check_field_noise.py P D` | (v) the field's own Monte Carlo parts: renders with the same paths through fields that differ only in the deposit seed or only in the build seed | rms in % of the mean pixel (deposit / build): 4 x 16 0.04 / 0.08, 16 x 64 0.08 / 0.22, 64 x 256 0.22 / 0.77 | about 1.5 minutes a level |
| `check_field_mixed.py solve` | (vi) the fog-and-cube cell traced, the rest field, at 4 x 16: what stays the same, and where a traced cell's light re-enters the field | the other 17 field forms hash bit-identical; source bit-identical; solution within 1.8e-15; deferring re-entry to the next smoothing event: identity to 7e-13, the field misses 18.0 % of the smoothed boundary flux (9.7 % on the cell's exits), the picture loses 5.6 % (15.3 % of classes >= 2) | about 2 minutes |
| `check_field_mixed.py render` | (vi) the mixed picture, and the matched difference to the all-field picture | T traced -0.37 % ± 0.14 % (8192 spp); matched: classes 0 and 1 differ by exactly 0, paths whose first smoothing event lies in another cell change by at most 2.7e-15, those in T by 0.56 %, 538 of 768 pixels unchanged to 1e-14 | about 4 minutes |
| `counts_field.py` | the field mode's operation counts for one frame, beside K4 traced and the reference, at equal error | a path: 33.6 tests (field mode), 75.6 (K4 traced), 328 (reference); build 4.93e7 tests, deposit 3.85e7; solve 1.5e8, 1.3e9, 2.2e9 multiply-adds; the equal-error table of `docs/contract.md` | seconds |
| `show_render.py ref\|traced\|field\|mixed`, then `diff` | pictures for showing only, 256 x 192, each rendered once (128, 32, 64, 48 spp); no statistic comes from them | `records/show_*.pt` | 1.5 to 2.5 minutes each |
| `figs.py` | the drawing of the recommended contract | `out/contract.png` | seconds |
| `figs_field.py` | the figure of the field mode (records of `check_field.py`, `check_field_noise.py`, `check_field_mixed.py`, the thin runs and `check_i_pool.py`) | `out/field.png` | seconds |

Three results of `docs/contract.md` come from programs that are not in this folder, because they
use an earlier package's tracer and patch tables: check 0's comparison of the reference with an
independent path tracer on the room without water and fog (+0.09 % ± 0.31 %; the error recomputed
with the corrected function from a run with the original seeds), check (iii), the patch
table against the bin average of the ray form (energies within 0.1 %; the part that touched the
content keeps a floor of 2.8 % for the open box, 5.4 % for the mirror and 69.5 % for the glass
sphere per out-position at 64 times the lines), and the counts of the candidates in section 3
(`counts.py`).
