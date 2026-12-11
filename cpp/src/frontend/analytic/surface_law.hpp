// A material's law on a smooth side (private to frontend/analytic): the draw of the
// line
// that stands for the whole of the response, and the response toward a direction, by
// the
// pure functions of material/.
#pragma once

#include "bolt/frontend/common/region_cell.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    namespace analytic_detail {

        enum class LawKind { LAMBERT, MIRROR, ROUGH };

        // Throws std::invalid_argument for a material that emits or has a texture.
        LawKind law_of(const Material& m);

        // The field-law line from the point `origin` of a side (its frame, normal
        // facing
        // the line) for a line that arrived with `wo` (toward the viewer): Lambert, the
        // cosine draw with weight rho; rough, the law's mixture draw (the technique by
        // a
        // number keyed by the draw).
        LineDraw smooth_draw(const Material& m, LawKind kind, const Frame& side,
                             Vec3 wo,
                             Vec3 origin, Vec2 u);

        // The value of the response toward wi (cosine included) and the density with
        // which the draw would have given wi.
        void smooth_response(const Material& m, LawKind kind, const Frame& side,
                             Vec3 wo,
                             Vec3 wi, Colour* value, Real* density);

    }  // namespace analytic_detail

}  // namespace bolt
