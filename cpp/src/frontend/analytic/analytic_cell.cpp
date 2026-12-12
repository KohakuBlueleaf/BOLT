#include "bolt/frontend/analytic/analytic_cell.hpp"

#include <algorithm>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "shapes.hpp"

namespace bolt {

    namespace {

        using namespace analytic_detail;

        // The content id: what the operator is in the cell's own frame, bit for bit.
        class Content {
        public:
            Content& add(Real r) {
                h_ = mix64(h_ ^ pack_real(r));
                return *this;
            }
            Content& add(Vec3 v) { return add(v.x).add(v.y).add(v.z); }
            Content& add(const Material& m) {
                add(m.rho).add(m.emitted).add(m.metallic).add(m.roughness);
                return add(Real(m.mirror ? 1 : 0)).add(Real(m.gltf ? 1 : 0));
            }
            std::uint64_t value() const { return h_; }

        private:
            std::uint64_t h_ = 0x616e616c79746963ULL;
        };

        UnifiedCell base_cell(const RegionCell& rc) {
            UnifiedCell c;
            c.placement = rc.placement;
            c.geometry = rc.geometry;
            c.declaration.gives = Gives::RAYS_ONLY;
            c.declaration.premise = "the framework builds the field part from the "
                                    "lines";
            return c;
        }

        void set_smooth_abilities(UnifiedCell& c, const Material& m, LawKind kind,
                                  int event_lines) {
            c.declaration.costs.max_event_lines = event_lines;
            if (kind == LawKind::LAMBERT) {
                c.abilities.set(Ability::ANALYTIC_KERNEL);
                const Colour rho = m.rho;
                c.abilities.albedo = [rho](const Handle&) { return rho; };
            }
        }

    }  // namespace

    AnalyticCell AnalyticCell::plane(const Region& region, int n, int K,
                                     const PlaneSurface& surface) {
        RegionCell rc = region_cell(region, n, K);
        const LawKind kind = law_of(surface.material);
        const int faces = static_cast<int>(rc.geometry.faces.size());
        if (surface.in_face >= faces || surface.in_face < -1) {
            throw std::invalid_argument("analytic plane: the face is out of range");
        }
        if (surface.in_face >= 0 && surface.two_sided) {
            throw std::invalid_argument(
                "analytic plane: a two-sided surface in a face is refused (split it "
                "into "
                "its two sides)");
        }
        Vec3 p0, normal;
        if (surface.in_face >= 0) {
            FaceGeometry& f = rc.geometry.faces[static_cast<std::size_t>(surface.in_face)];
            // The plane is the face: its footprint is the whole face.
            f.footprint = {f.polygon};
            p0 = f.origin;
            normal = f.normal();
        } else {
            p0 = rc.placement.to_local(surface.point);
            normal = normalize(rc.placement.to_local_direction(surface.normal));
        }
        AnalyticCell out;
        UnifiedCell& c = out.cell_;
        c = base_cell(rc);
        const auto geometry = std::make_shared<const CellGeometry>(rc.geometry);
        c.rays = plane_rays(geometry, p0, normal, surface.in_face, surface.two_sided,
                            surface.material);
        set_smooth_abilities(c, surface.material, kind, 0);
        Content id;
        id.add(Real(1)).add(p0).add(normal).add(Real(surface.in_face))
            .add(Real(surface.two_sided ? 1 : 0)).add(surface.material);
        c.declaration.content = id.value();
        return out;
    }

    AnalyticCell AnalyticCell::sphere(const Region& region, int n, int K,
                                      const SphereSurface& surface) {
        const RegionCell rc = region_cell(region, n, K);
        const Glass* glass = std::get_if<Glass>(&surface.law);
        const Material* material = std::get_if<Material>(&surface.law);
        if (glass && !(glass->index >= 1.0)) {
            throw std::invalid_argument("analytic sphere: an index of refraction below "
                                        "1");
        }
        if (!(surface.radius > 0.0)) {
            throw std::invalid_argument("analytic sphere: the radius");
        }
        const Vec3 centre = rc.placement.to_local(surface.centre);
        Real scale = 0.0;
        for (const FaceGeometry& f : rc.geometry.faces) {
            scale = std::max({scale, length(f.eu), length(f.ev)});
        }
        for (const FaceGeometry& f : rc.geometry.faces) {
            // The distance of the centre inside the face's plane must be the radius.
            if (-dot(centre - f.origin, f.normal()) <
                surface.radius - numerics().region_corner_distance * scale) {
                throw std::invalid_argument("analytic sphere: the sphere is not inside "
                                            "the region");
            }
        }
        AnalyticCell out;
        UnifiedCell& c = out.cell_;
        c = base_cell(rc);
        const auto geometry = std::make_shared<const CellGeometry>(rc.geometry);
        Content id;
        id.add(Real(2)).add(centre).add(surface.radius);
        if (glass) {
            c.rays = glass_rays(geometry, centre, surface.radius, glass->index);
            c.declaration.costs.max_event_lines = 2;
            id.add(glass->index);
        } else {
            const LawKind kind = law_of(*material);
            c.rays = sphere_rays(geometry, centre, surface.radius, *material);
            if (kind != LawKind::MIRROR) {
                set_smooth_abilities(c, *material, kind, 0);
            }
            id.add(*material);
        }
        c.declaration.content = id.value();
        return out;
    }

}  // namespace bolt
