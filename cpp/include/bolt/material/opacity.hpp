// The opacity law (docs/implementation.md 13.5) as pure functions: a surface point is THERE
// with a coverage a, from the alpha of its base colour. No cell, no scene, no tracer.
#pragma once

#include "bolt/core/real.hpp"

namespace bolt {

    // glTF's alphaMode: OPAQUE (coverage 1), MASK (1 where alpha reaches the cutoff, else 0),
    // BLEND (the alpha).
    enum class AlphaMode { OPAQUE, MASK, BLEND };

    // A material's opacity: its mode, the MASK cutoff, the base colour factor's alpha and the
    // index of the scene's texture whose alpha channel multiplies it (-1: none).
    struct OpacityLaw {
        AlphaMode mode = AlphaMode::OPAQUE;
        Real cutoff = 0.5;
        Real factor = 1.0;
        int texture = -1;
        // True where a point may be partly covered (the cell meets it with the pass beside
        // its own event).
        bool partial() const { return mode != AlphaMode::OPAQUE; }
    };

    // The alpha at a point: the factor times the texture's alpha there (`texture_alpha`; 1
    // for a material with no texture).
    Real surface_alpha(const OpacityLaw& law, Real texture_alpha);

    // The coverage a in [0, 1] of a point of alpha `alpha`.
    Real coverage(const OpacityLaw& law, Real alpha);

}  // namespace bolt
