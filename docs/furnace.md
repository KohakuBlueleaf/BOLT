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

Report occluder triangles considered and polygon edges submitted for clipping separately for the build and pixel stages, including abandoned attempts. These are counts, not FLOP equivalents. Do not add them to the visibility segments. The source-plane and receiver-plane incidence predicate uses the gather's relative face coincidence tolerance, scaled by the local point and triangle spans. Bound the retained triangle data by the largest candidate face before copying it.

## Finite penumbra of an area bin

A ramp on a centre ray is not the integral of a cut triangular emitter. For a bin with one resolved opaque blocker edge, use its local normal and offset on the emitter plane (the SHARE construction). Instead of multiplying the full moment by the planar area fraction, clip the triangle to the lit half-plane **before** its receiver-horizon split. Sum the visible polygon's oriented edge moments, using the original radiance per area. Internal edges cancel. A fully visible bin needs no change, an empty one contributes zero. For the default ramp, require a binary centre visibility and an estimated boundary with the centre on the indicated side. For an ambiguous edge, horizon of a volume event or partial transmission keep the centre transmittance rather than inferring a half-plane. When the map itself cannot classify even the central direction, spend its one required visibility segment on a uniform area point of the bin rather than on the same centre at every receiver. At that same point evaluate distance, emission law, receiver kernel and transmittance together. The uniform area PDF 1/A cancels the 1/A in the bin's strength per unit area. This preserves the within-bin covariance of response and transmittance on that fallback. The selection of bins by the initial moment and the centre-based map on resolved directions remain approximations. No second visibility segment is requested. This targets the penumbra independently of the sampling of indirect branches.
