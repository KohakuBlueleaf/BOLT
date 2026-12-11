// The kind of cell whose surfaces are given by a formula and traced exactly, with no
// triangle (docs/implementation.md 5.3): a plane or a sphere inside a convex region.
// The ray part is exact (every answer is the formula's); the field part is the
// framework's
// builder's (the cell declares RAYS_ONLY). A surface's law is a material of the scene
// (scene/types.hpp) read through the pure functions of material/: a Lambert reflector
// (smoothing: an event with no row and no ray line, the field-law line the cosine
// draw),
// a mirror (sharp: the cell follows it itself, a PASS with the weight k), or the glTF
// metallic-roughness surface (smoothing: the law's own draw and response). A sphere may
// also be glass (an event with two ray lines, as the formulation's smooth dielectric).
#pragma once

#include <variant>

#include "bolt/scene/types.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // A plane through the region. Its front side is the side `normal` looks to; a line
    // that meets the back of a one-sided plane ends. `in_face` >= 0 says the plane lies
    // in that face of the region (its normal the face's outward normal, `point` and
    // `normal` ignored): a line that enters the face meets the front at distance 0, one
    // inside that reaches it meets its back. Two-sided is for a plane inside the
    // region.
    // World coordinates (the cell's frame is the region's: the kind converts).
    struct PlaneSurface {
        Vec3 point{}, normal{};
        int in_face = -1;
        Material material;
        bool two_sided = false;
    };

    // A smooth dielectric: the sphere refracts, with this index of refraction outside
    // 1.
    struct Glass {
        Real index = 1.5;
    };

    // A sphere inside the region (centre and radius in the world), opaque with the law
    // of
    // a material, or glass.
    struct SphereSurface {
        Vec3 centre{};
        Real radius = 0.0;
        std::variant<Material, Glass> law;
    };

    class AnalyticCell {
    public:
        // Throws std::invalid_argument for a material that emits or has a texture (an
        // emitter is the emitter kind; a texture needs the point's uv), a face out of
        // range, a sphere not inside the region, an index below 1.
        static AnalyticCell plane(const Region& region, int n, int K,
                                  const PlaneSurface& surface);
        static AnalyticCell sphere(const Region& region, int n, int K,
                                   const SphereSurface& surface);

        // The unified cell: the region (n positions, K x K squares), the exact ray
        // part,
        // the declaration RAYS_ONLY, no source; identical cells have one content id.
        UnifiedCell unified() const { return cell_; }

    private:
        UnifiedCell cell_;
    };

}  // namespace bolt
