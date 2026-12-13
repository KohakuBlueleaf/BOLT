// The certificate of a diffuse surface point (Ability::DIFFUSE_SURFACE_POINT, docs/implementation.md 5.1 and the
// kind's section): which events of the formula kind's content are one opaque Lambert surface by the field and
// nothing else, decided by the kind's own material record and the patches it made, and the account of the
// decision (`breport`). Private to the kind.
#pragma once

#include <string>
#include <vector>

#include "formula_patches.hpp"
#include "bolt/frontend/formula/event_place.hpp"
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/unified/abilities.hpp"
#include "bolt/unified/entries.hpp"
#include "bolt/unified/locate.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    namespace detail {

        // Why an event has no certificate (CERTIFIED: it has one). Each is counted apart.
        enum class Reason {
            CERTIFIED,
            MEDIUM,          // the cell holds a medium: an answer may carry its items before the event
            NO_PLACE,        // the handle is not a surface event (a collision)
            NOT_LAMBERT,     // a mirror, the glTF law (glossy, metal, glass, frosted): any further line
            COAT,            // a clear coat
            COVERAGE,        // coverage below 1 or varying (a partly covering surface)
            EMISSION,        // the surface emits
            TEXTURE,         // a textured base colour
            NORMAL_MAP,      // a normal map
            ONE_SIDED_BACK,  // the back of a one-sided surface: it absorbs
            NORMALS_DIFFER,  // the law's normal is not the side's (interpolated normals): the cut is not certified
            NO_PATCH,        // no patch of the kind holds the point
            COUNT
        };
        const char* reason_name(Reason r);

        // What the decision reads: the cell's content and what its last `express` made.
        struct CertificateContext {
            const Scene* scene = nullptr;
            const std::vector<Piece>* pieces = nullptr;
            const PatchSet* patches = nullptr;
            const EntryLocator* locator = nullptr;
            const CellEntries* entries = nullptr;
            const CellGeometry* geometry = nullptr;
            const EventPlaceFn* place = nullptr;
            bool medium = false;
        };

        // The decision for the event of `handle`: CERTIFIED with `*out` the certificate, else the reason (`*where` the
        // decoded place where the handle was a surface event, for the account).
        Reason certify_event(const CertificateContext& context, const Handle& handle, DiffuseSurfacePoint* out,
                             EventPlace* where = nullptr);

        // The account of a cell's certificates (under `breport`): at one event on every side of every surface patch
        // the certificate or its reason, and for a few events the identity itself and, for the events whose normals
        // differ, what the kind's density and field-law line really do where the law's cosine is above the surface
        // and the side's below. `rays` is the cell's finished ray part. The text for stderr.
        std::string certificate_account(const CertificateContext& context, const RayPart& rays, const std::string& name,
                                        int l_u);

    }  // namespace detail

}  // namespace bolt
