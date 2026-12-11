// A material's clear coat (docs/implementation.md 13.6): the numbers the scene's material
// carries; the law is material/clearcoat.hpp's.
#pragma once

#include "bolt/core/real.hpp"

namespace bolt {

    // A material's clear coat: the factor and the roughness, and the indices of the scene's
    // textures that multiply them (their red and green channels: -1 none). factor 0 and no
    // texture: no coat.
    struct ClearCoatLaw {
        Real factor = 0.0, roughness = 0.0;
        int factor_texture = -1, roughness_texture = -1;
        bool present() const { return factor > 0.0 || factor_texture >= 0; }
    };

}  // namespace bolt
