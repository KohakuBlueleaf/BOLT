# reference

The reference implementation of BOLT in Python (numpy and torch) on toy scenes: cells that answer
rays from their own content, the field on the cells' faces and its solve, the camera's read-out,
and a global path tracer on the same scenes as the control. It is written to be read and checked,
not to be fast; the renderer is Tomoshibi.

Everything is float64. The names and equations below are those of
[`docs/formulation.md`](../docs/formulation.md) (the equation names in parentheses) and of the
contract in [`docs/contract.md`](../docs/contract.md) (the candidates K0 to K5).

## Use

```
pip install -e reference          # or: export PYTHONPATH=reference/src
```

The package needs numpy and torch. Tensors are made on the CPU unless the environment variable
`BOLT_DEVICE` names another torch device, for example `BOLT_DEVICE=cuda`; `bolt.guard.set_device`
does the same from Python, before a scene is built.

```python
from bolt import path_tracer, toy_room, world

sc = toy_room.scene("full")
ref = path_tracer.render(sc, toy_room.CAMERA, spp=64, seed=1)       # the control
k4 = world.render_k4(world.make_world(sc), toy_room.CAMERA, 64, seed=2)  # every cell traced
print(path_tracer.compare(k4, ref))     # the picture total; compare(k4, ref, k) for class k
```

A renderer's result holds per-pixel means and standard errors per entry (`cls`, `cls_se`, `img`,
`se`) and the per-pixel standard errors of the channel sums (`cls_se_sum`, `se_sum`); the error of a
total over pixels and channels is built from the latter, since a pixel's three channels come from
the same paths.

The programs that produce the numbers the articles quote are in
[`studies/cell_contract/`](../studies/cell_contract/).

## Modules

| module | what it holds | the equation it implements |
| --- | --- | --- |
| `guard` | the number type, the device, the content-access guard and its counters | the contract's invisibility: every primitive test and material read is counted as *outside* unless the owning cell's code runs; a renderer meets the contract when `G.outside == 0` (section 4) |
| `geometry` | primitives with exact intersections (rectangle, triangle mesh, sphere, sinusoidal height field), materials and their sampling, ray-box helpers | the first hit \(\mathrm{hit}(q,l)\) and the BSDF \(f_{\mathrm r}\) of (RE): cosine lobe, mirror, smooth dielectric with Fresnel weights \(F,\ 1-F\) |
| `face_bins` | the position and direction bins of a cubic cell's face (equal-area square position bins, equal-solid-angle direction bins) | (BIN) and (AVG): \(x_{f,i,k}=\int_{a_i\times\Omega_k}L\,d\nu\) with \(\nu(a_i\times\Omega_k)=A_i\mu_k\) |
| `keyed_random` | random numbers keyed by what they decide (path, smoothing events so far, sharp events since the last one, purpose) | no equation: it makes two estimators of one \(L_{\mathrm{pix}}\) draw the same number for the same decision, so they can be compared path by path (section 7, matched check) |
| `toy_room` | the toy room of the cell-contract study (1.5 x 1.0 x 1.5 m, 3 x 2 x 3 cells of 0.5 m) and its split into cells | (A3) and (A4): cells \(C_c\) with disjoint interiors, each surface point owned by one cell, \(\Sigma_c=\Sigma\cap C_c\) |
| `path_tracer` | the global reference path tracer (K0's tracer), the camera, per-pixel statistics, picture comparison | (PTEST) with next-event estimation at smoothing vertices and the classical rule (an emission counts iff \(\varsigma=0\) or \(\sigma\ge1\)), its score split into the classes \(\Lambda_0,\Lambda_1,\Lambda_2,\Lambda_{\ge3}\) of (ACCT) |
| `cells` | ray cells: the contract's queries (`trace`, `sample`, `connect`, `transmit`, the emitter's samples; K1's `walk`, K3's `first`; `deposit`) answered from the cell's own content | the ray form of the kernel \(k_c(r'\leftarrow r)\); (C-STOCH): \(\mathbb E[t\,x(R)]=(M_cx)(r')\), \(\mathbb E[t_s]=s_c(r')\) |
| `world` | the global algorithm over the cells (boxes, neighbours, the lamp cell) and the traced renderers K4, K1, K3 | (HAND): \(x=Hy\) is the identity on rays, so a crossing continues the ray; with every cell traced, \(\mathbb E[\text{class-}k\text{ score}]=\Lambda_k\) (section 7) |
| `field` | the field mode: field forms built from each cell's own ray form, the source by deposit, the solve, the read through handles | (FIELD) \(F_c=P_hM_cP_h\); (CARRY) on the bins as \(u_1=F^0Hu_1+b_1\), \(u_2=FHu_2+F^1Hu_1+b_2\); (READ) restricted to smoothed light |
| `stored` | cells that keep only a field form (a table on their face bins), answered by row sampling; the backward and forward tables | (HYB): \(\mathbb E[\hat L]=\mathcal R\bigl(\sum_j\tilde{\mathcal A}^j\tilde s\bigr)\), each crossing of a stored cell replacing \(k_c\) by \(P_hk_cP_h\) |
| `analysis` | pooling of independent runs, per-class differences, the error map and its spatial character | the bias part of (ERR) without a noise model: for independent renders and references, \(\mathbb E[e_a(p)\,e_b(p+\delta)]\) is the bias autocovariance |
