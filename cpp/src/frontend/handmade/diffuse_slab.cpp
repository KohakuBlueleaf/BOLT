#include "bolt/frontend/handmade/diffuse_slab.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

#include "diffuse_surface.hpp"

namespace bolt {

    using namespace detail;

    HandmadeCell diffuse_slab(Vec3 half, int n, int K, int face, Colour rho,
                              SlabParts parts, const FieldBuildCounts& passage) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        // A cell that gives the rays only has no row: its light is all in its lines.
        const RayPart rays = diffuse_rays(box, rho, -1, parts != SlabParts::RAYS_ONLY);
        h.cell.declaration.content = content_id(1, *box, rho, 0.0);
        h.cell.abilities.set(Ability::ANALYTIC_KERNEL);
        h.cell.abilities.albedo = [rho](const Handle&) { return rho; };
        if (parts != SlabParts::FIELD_ONLY) {
            h.cell.rays = rays;
        }
        if (parts == SlabParts::RAYS_ONLY) {
            h.cell.declaration.gives = Gives::RAYS_ONLY;
            h.cell.declaration.premise = "the field part is the framework's builder's";
            return h;
        }
        h.cell.declaration.gives =
            parts == SlabParts::BOTH ? Gives::BOTH : Gives::FIELD_ONLY;
        if (parts == SlabParts::FIELD_ONLY) {
            h.cell.declaration.premise = "the rays leave the face the field leaves by";
            h.cell.declaration.premise_test =
                "the largest weight of a sharp line of an event (the surface has none)";
            h.cell.declaration.premise_bound = 0.0;
            h.cell.declaration.premise_measure = [box, rays] {
                return sharp_size(rays, *box);
            };
        }
        // The field part: the surface's columns by their closed form, the others by
        // free passage through the box (the twin: the same ray part, built with
        // `passage`).
        // express is correct on any legal entries of the geometry: it binds them first.
        h.cell.callbacks.express = [box, rays, rho, passage](const CellEntries& e) {
            box->rebind(e);
            return diffuse_field(*box, rays, rho, passage, e, nullptr);
        };
        h.cell.field =
            diffuse_field(*box, rays, rho, passage, h.entries, &h.field_rays);
        return h;
    }

}  // namespace bolt
