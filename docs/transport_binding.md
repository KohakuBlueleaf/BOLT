# Binding and transporting fields

Only finite coefficients describe a discrete transport operator. Reject a non-finite coefficient before iteration with the cell, block and local matrix coordinates. Never silently replace missing energy by zero.

A column may be conditioned on not continuing through a fine inlet only if each writer has a paired continuation. Use this rule only for built ray exits with nonzero tabulated reach, not explicit field blocks, pure table answers, or outlets with directly expressed sources. Keep the original geometry and the ordinary ray share elsewhere. All launchers use the same decision. In particular an auxiliary sampler for a field-only operator does not constitute a kept ray path. Sky visibility is the unconditioned reverse sink.

For retained measure fraction d, the reconstructed average is U/(d nu), not U/nu. The conditional centroid shift is minus the removed moment divided by d. Evaluate the slope with respect to the conditional centroid: the moment used for each target is M' + T' lines_moment, with prefactor d nu. No slope is estimated from an empty support. Physical rays already holding their actual exit positions and directions receive no second correction.

Particle comparisons classify the source's own emission crossing by its carrier: FIELD goes in RF like the solved source vector, RAYS goes in RR. BOTH remains an aggregate RR diagnostic until the component identity is available. This label does not change a particle's trajectory or its physical weight.

A parallel source integrates a disc in its transverse plane. Rotate the two sampling axes together by the angle whose tangent is the reciprocal golden ratio before applying the lattice shift. The projection of successive columns along either original axis then advances by an irrational fraction of a row instead of repeating an identical intercept. The disc, area Jacobian, propagation direction and number of strata are unchanged. This reduces coherent misses of long axis-aligned thin strips, not a guarantee for arbitrary orientations. Both raster and line evaluations use the same frame.

Report the actual SPACE and PIXEL counts independently. A ray may cross multiple cells; an event count is not a PT ray count. Never infer an independent path trace from the number of BOLT lookups.

## Medium segments

`transmit` takes a whole connection, whereas `medium_row` writes the row of a walk inside the cell. Clip the interval against local face half-spaces first. A disjoint cell contributes zero. In receiver-to-target order, multiply each segment's in-scatter by the transmission up to its entry, not an exponential of the distance to the receiver in that cell's material. The target radiance still uses the whole connection's visibility. The decomposition assumes that between the two endpoints there is no unaccounted scattering surface; uncertain surface coverage goes through the line reader instead.

## Launch ledger

A launch is one directed transport or visibility request sent for traversal, even if it misses. Crossing an interface, processing a row or visiting another cell on that same request is not another launch. Charge a separately traced branch, a shadow connection and an unresolved map query once each. Include direct-bin sublines and independent transmittance probes. Do not count an emission sample rejected before tracing. Report raster samples separately: a map hit, a polygon cut and a fragment evaluation are not new rays. In comparisons also give a conservative budget charging the primary camera sample even on raster entry. Retain the older segment ledger as a separate work indicator, never as the number of launches. Accumulate over all repetitions and distinguish frame construction, view preparation and pixel work. A reused frame pays the last two; do not amortise the first view. A partial ledger must state its scope.
