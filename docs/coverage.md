# Finite coverage in the parallel gather

This refines the cover and order test of implementation 7.1.1 C. A centre sample
is evidence of light, not of coverage at the query. Extending its plane to the
query can put a neighbouring facet of a convex surface in front of the event;
rejecting its entire lending cell instead would lose real folds and other walls.
And a silhouette can pass between all four sample lines.

Use the parallel pencil of 7.2 and only `LENDS_TRIANGLES`. Alongside the solved
centre fragments keep the projected footprints and, at each raster cell, the
indices of all footprints that may overlap the cell. For an inward edge function
`E`, the maximum on the cell is `E(centre) + |E_a| half_a + |E_b| half_b`.
Reject only if this is negative beyond the pencil's rounding allowance. This
includes overlaps without a centre fragment; it makes no extra lighting events.
As in the pencil, edge-on projections of zero area are left out.

At the query's projected coordinates evaluate the three inward edge functions
of the local list. Outside a footprint its plane is irrelevant. Of the covering
layers other than `GatherSelf` (cell and key, including the patch keys), take the
least query depth `n . (p - x) / (n . d)` ahead by `gather_beyond_depth` raster
cells. An unresolved edge at or before the winner requires the general line.
Only an empty forward set proves escape. In particular, a layer without a
centre sample can prevent escape or obscure a sampled layer behind it.

Read light only from the winning footprint. If all four surrounding centres
sample it, use their bilinear interpolation. At its boundary use the nearest of
those centres sampling it, with unit weight, not a blend across a gap or a
material boundary. If none samples it, or coverage varies on it, request the
caller's line. Marked fragments retain the reader's rule. This is a local
approximation of the light, not of the extent of the surface; the sample
distance is at most one lattice diagonal in projection. The angular exposure
estimate remains separate from the centre direction's visibility. Its reference
is the same covered layer. Neighbour planes still estimate the depth jump, but
a change to a facet of the event's own cell cannot by itself justify sharing
light with that facet; leave such a change undecided.

An interior surface is queried from the true incoming face, obtained by the reverse convex ray exit from the sample. This avoids a finite backstep through adjacent surfaces. If the cell's first crossing does not identify that sample, no cached light is known. Mark this for continuation, separately from a known absorbing fragment. For an interior sample of a cell that cannot pass the entering line unchanged, the actual receiver must trace the continuation, so that attenuation and in-scatter are not applied twice.

The centre directions requiring a physical continuation form a residual sum. For each cube face independently, let b_i be the RGB throughput of such a direction and m_i its largest component. Draw one direction with probability m_i / sum m and carry b_i divided by that probability. This preserves the conditional expectation of the discrete sum, not each individual path. It never samples from an empty set. Use a separate keyed variate for the draw, independent of the line's later choices. No direction proved by the map participates; the replacement applies only to unresolved centre directions of the point gather. The cost counter counts actual continuations, not candidates. This does not resolve angular quadrature bias.

On committing the field, record cells where at least one fragment is marked for continuation. An unresolved direction to such a cell (including a footprint with no centre sample) may see a reflected image of an emitter. This is a sampling hint, not proof of visibility or material type. Without a hint, retain the centre rule to avoid introducing variance on smooth cells. Tracing the same central direction at every receiver produces translated copies of that image. In this case replace the central radiance by the integral over the selected direction bin: draw uniform (a,b) on its cube rectangle, set d = normalize(F + a X + b Y), and weight by the rectangle area divided by |F + a X + b Y|^3, the cube's solid angle Jacobian. Multiply by the cell's density at d and the same per-channel quadrature factor used for the node, then divide by the probability of selecting the bin. This estimates the continuous contribution inside that bin for channels represented at its centre, not the old centre sum. Never use a centre visibility result for the sampled direction: trace it from the actual receiver. Unsampled support and the boundary between resolved and unresolved bins remain angular discretisation errors.

For a selected reflective bin, split its rectangle into four equal-area strata in (a,b), jitter within each with a separate branch key and weight each by 1/4 before the solid angle Jacobian. Do not draw another face reservoir. If the path already spent its glossy lattice, use one draw instead; the estimator still integrates the same selected bin. This trades more lines for lower variance, not an exact cure for bright samples. Isolated peaks on the image of a glossy object can be legitimate subpixel highlights; never discard their energy by thresholding the image. A randomized direction, reservoir choice or area fallback must enable repeated estimates. The camera map is built once, and the extra evaluations are reported separately from the first sample diagnostics.

Check against cell lines on convex and folded surfaces in one cell, and on an
occluder narrower than the spacing with both a wall and empty space behind it.
Compare the fallback count as well as the picture: a same-cell candidate alone
is not a reason to take a line.
