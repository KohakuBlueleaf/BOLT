# The direct term of a finite bin (implementation 7.1, formulation 9.3.1)

The emission met by the camera belongs to the camera, including on a surface
that reflects. In a push the emission met by a straight continuation belongs
to the preceding event if it used a connection or map for that source. Only
the response at the next event is then gathered. In a uniform enclosure the
three terms at one push are therefore `e`, `rho e`, `rho (L - e)`. An error
in the middle term survives a change from raster to lines.

A triangular source bin of area A represents a finite measure, not a point.
The centre approximation `A cos_s / r²` to its solid angle is not uniform
as the distance to a neighbouring wall goes to zero. Use the bin's actual
support, including for a group of one (its generator at subdivision two
supplies the edge vectors). Use the existing map for each bin's visibility. Thus an exposed portion and
a shared portion of the same bin still use one visibility estimate. A bin
crossing an aperture can require subdivision for this reason. No light is
discarded on grounds of proximity.

At x, split the support at the receiver's tangent plane. For each side let
`M = integral d dOmega` over its directions d toward the bin. By Stokes'
theorem M is half the boundary integral of `d cross dd`: each great-circle
edge contributes its angle times its unit axis, oriented toward the bin.
Take `|M| K(M/|M|)` for the integral of the event's kernel K, querying the
cell on each nonempty side; the kernel itself includes the receiver cosine.
This is exact for any linear function of direction on each side, in particular
a cosine response. The source radiance is `strength / A` for a cosine pencil
(otherwise times `law(c)/c` along the same direction, c the source cosine).
Directional variation beyond this first moment and variation of visibility
within a piece remain quadrature errors; refining the bins resolves them.
This is a change of measure for area bins only. Point, spot, directional and
sky pencils, source connections and reads from the solved field are unchanged.

## Visibility on the support

For opaque coverage on cells lending their full visibility and passing empty segments unchanged, integrate a finite source bin by subtracting projected blockers. From a receiver x each blocker triangle defines three planes through x and its edges (keep the interior of the cone) and its own plane (keep points beyond it, not the emitter endpoint itself). Their intersection with the emitter triangle is the shadow. Starting with the full emitter, split each remaining convex polygon at each plane and retain its outside pieces; discard only the last inside piece. Repetition removes the **union**, not the sum, of overlapping shadows. Ignore a receiver-coplanar blocker and a source-coplanar blocker to the plane roundoff. Sum angular moments of all remaining pieces **before** evaluating the response on each side. This counts no connection rays but requires polygon work per receiver. Use the map footprint (number of samples in one face) as a bound on the input triangles and intermediate polygons, reverting to the map from scratch if the support is too complex, non-opaque or unavailable.

A live polygon count alone allows quadratic revisits. For B samples per face, charge at most 3B input vertices across all polygon/occluder pairs per bin (one triangular input per sample). Before charging, reject a blocker with a strict coordinate gap from the receiver/bin box or outside the existing whole-bin plane tests. After charging, test all three cone planes for a strictly separated polygon before cutting at any one of them. This avoids subdividing an untouched piece on the way to finding it outside a later plane. Commit polygons only after the complete pass: exhaustion rejects the whole attempt with no visible fragment or moment carried into the map fallback. The budget counts input vertices, not every intermediate clip or floating-point operation.

Report occluder triangles considered and polygon edges submitted for clipping separately for the build and pixel stages, including abandoned attempts. These are counts, not FLOP equivalents. Do not add them to the visibility segments. The source-plane and receiver-plane incidence predicate uses the gather's relative face coincidence tolerance, scaled by the local point and triangle spans. Bound the retained triangle data by the largest candidate face before copying it. An opaque cell too large for the remaining budget can instead use one slot for a bounding ball containing every lent triangle vertex. Use only when the original lending and unchanged-pass guarantees hold. Every possible segment to the source bin is inside the tetrahedron formed by the receiver and the three bin vertices. If all four vertices project on a common axis strictly beyond the ball radius plus face-coincidence slack, no segment can touch that cell. All omitted cells must pass this test. First remove the known opaque shadows. A full-bin separation certificate suffices, but if inconclusive, test the triangles of a fan over each remaining polygon instead. Each surviving triangle must prove separation from every omitted cell. Cap the additional bound tests by the face size; on budget exhaustion or any failed certificate, including tangency, fall back to the original map for the whole bin. No partial moment is added on failure. Bounds tested and support successes/requests are reported separately; the one-off construction scans each oversized opaque mesh twice, with no stored triangle copy.

## Finite penumbra of an area bin

A ramp on a centre ray is not the integral of a cut triangular emitter. For a bin with one resolved opaque blocker edge, use its local normal and offset on the emitter plane (the SHARE construction). Instead of multiplying the full moment by the planar area fraction, clip the triangle to the lit half-plane **before** its receiver-horizon split. Sum the visible polygon's oriented edge moments, using the original radiance per area. Internal edges cancel. A fully visible bin needs no change, an empty one contributes zero. For the default ramp, require a binary centre visibility and an estimated boundary with the centre on the indicated side. For an ambiguous edge, horizon of a volume event or partial transmission keep the centre transmittance rather than inferring a half-plane. When the map itself cannot classify even the central direction, spend its one required visibility segment on a projected-solid-angle draw on the bin.

For unit shading normal n, displacement d = y − x, distance h to the source plane and bin area A, let g = h |n·d| / |d|⁴. Its integral Z is the sum of the two oriented projections of the horizon-split angular moments. Relative to uniform area the density is p = b + (1−b) A g / Z, with b = 1/8 for a straddling bin and zero otherwise. Both sides are supported, even for a response different from a cosine. Use uniform-area rejection with upper bound from |d| ≥ max(h, distance to the axis-aligned box) and |n·d| ≤ min(|d|, maximum vertex magnitude along n relative to x). Up to 16 local proposals use no visibility or kernel query. Conditional on success the density is p; on exhaustion, missing shading normal or unusable geometry draw a fresh independent uniform point with p = 1. Evaluate distance, emission law, actual receiver kernel and transmittance together at the selected point, and divide the uniform-area estimator by p. The normalizer is analytic, not a sum of candidate weights. A fully exposed Lambertian on a single side has constant weight on the successful branch. Report proposals and accepted draws apart from rays. This preserves the within-bin covariance of response and transmittance on that fallback. The selection of bins by the initial moment and the centre-based map on resolved directions remain approximations. No second visibility segment is requested. This targets the penumbra independently of the sampling of indirect branches.

Clip at the horizon, evaluate the angular moments and draw the barycentric displacements in receiver-relative coordinates. If the altitude or plane distance is too small relative to the coordinate extent for a world-space endpoint to retain half the significand, select uniform area before any proposal. The single segment still uses a world-space endpoint, so this does not remove quantization in badly translated scenes. Patch indexing and lookup require LENDS_TRIANGLES; stale stored triangles without that flag are not geometry. The ordinary per-event lookup then resolves uncertainty by a connection.

In the default edge-enabled RAMP for shaped hemisphere bins, neither a dark centre nor a zero representative response certifies a dark bin. Keep each nonzero moment estimate separately by horizon side and channel. Exclude channels of zero path weight, source strength, or explicitly authorized ANALYTIC_KERNEL albedo. A whole triangle strictly behind the emitter is dark by the hemisphere contract. Do not infer the law normal from visibility normals.

For the remaining zero entries, use one shared uniform area point, evaluating only its side's missing channels with actual law, distance, kernel and transmittance. With a support proof choose a triangle in the surviving polygon fans proportional to area and multiply by total surviving area / original area; no visibility launch. Otherwise sample the original bin and launch one bin_visibility segment only for a nonzero masked sample. This residual does not take the centre map factor. The UNSURE estimator already samples the entire contribution and replaces both terms. The area draw is counted even when the result is zero. Non-default forms retain the older gates; their visibility prescriptions have not been redesigned. Nonzero moment errors, inferred map geometry, finite-precision endpoints and high variance near the emitter are not addressed. No claim of global unbiasedness.

## One uncertain connection after a partial support proof

Only at an already uncertain area-map query, after successful known-shadow subtraction with exactly one unrepresented cell, try a conservative split. Expand that cell's enclosing ball by twice the relative face slack. A plane through the receiver tangent to the enlarged ball partitions each remaining polygon. Verify separation from the original ball for every clear-side vertex and the receiver. The opposite side is **uncertain**, never assumed blocked: the enclosed mesh may have holes. If the certificate fails, the fan budget is exceeded or either side is empty, discard the attempted split and draw the original whole bin instead.

Keep one kernel sample per partition (no analytic-kernel assumption). Let A be the original bin area, P the partition area, T the sampled fan triangle area. Select a triangle with probability T/P then draw with density p/T using the relative density above. Its total density in the partition is p/P. Multiply the original uniform-area sample by P/(A p). Sum once across the two disjoint partitions. Only the uncertain sample calls general transmittance, so a successful split adds one local kernel evaluation and no connection. Count the additional kernel calls in AREA SPLITS and tangent cuts in the edge ledger. This controls visibility variance for a tight bound; a loose bound, e.g. around a hole, can increase variance.
