#include "bolt/frontend/triangles/scene_unified.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/empty/scene_sources.hpp"
#include "bolt/frontend/triangles/blocked.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
#include "bolt/geometry/slice.hpp"
#include "bolt/material/medium.hpp"
#include "../../geometry/load_cells.hpp"
#include "../../geometry/load_meshes.hpp"

namespace bolt {

    namespace {

        // The scene's largest coordinate: what the tolerance of "a point lies on a surface's
        // plane" is taken against (as the ownership's plane groups take it).
        Real scene_size(const Scene& scene) {
            Real size = 0.0;
            for (const Triangle& t : scene.triangles) {
                for (const Vec3& p : t.p) {
                    size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
                }
            }
            return size;
        }

        // The sphere that holds every region: the centre of their corners' bounding box
        // and the distance to its far corner.
        void bounding_sphere(const Scene& scene, Vec3* centre, Real* radius) {
            const Real inf = std::numeric_limits<Real>::infinity();
            Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
            for (const Region& r : scene.regions) {
                for (int f = 0; f < r.face_count(); ++f) {
                    for (const Vec3& p : r.polygon(f)) {
                        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                    }
                }
            }
            if (scene.regions.empty()) {
                lo = hi = Vec3{};
            }
            *centre = 0.5 * (lo + hi);
            *radius = 0.5 * length(hi - lo);
        }

    }  // namespace

    UnifiedScene unified_scene(std::shared_ptr<const Scene> scene, int n, int K, const std::vector<CellCounts>& counts,
                               const KindChoice& kind) {
        // A medium fills the region it names (validate_media refuses one outside its range).
        validate_media(*scene);
        std::vector<const Medium*> medium_of(scene->regions.size(), nullptr);
        for (const Medium& m : scene->media) {
            medium_of[static_cast<std::size_t>(m.region)] = &m;
        }
        if (load::session)
            load::session->generate = load::session->lap();
        const Ownership own = own_scene(*scene);
        if (load::session)
            load::session->clip = load::session->lap();
        const load::Meshes index(*scene);
        const Real tolerance = numerics().plane_group_distance * scene_size(*scene);
        UnifiedScene out;
        if (load::session)
            load::session->mesh = load::session->lap();
        load::cells(out, scene->regions.size(), [&](std::size_t c, UnifiedScene& out, bool fast) {
            const Region& r = scene->regions[c];
            MeshIndex local;
            const auto& meshes = index.select(r, fast, local);
            const CellCounts given = c < counts.size() ? counts[c] : CellCounts{};
            const int cell_n = given.n > 0 ? given.n : r.n > 0 ? r.n : n;
            const int cell_K = given.K > 0 ? given.K : r.K > 0 ? r.K : K;
            const std::string refusal = kind.formula ? formula_refusal(*scene, own.cells[c], medium_of[c])
                                                     : "the line-built kind was asked for";
            // The formula kind adds the medium itself (9.5): its triangle cell is the surfaces only.
            const TriangleRegion region(scene, static_cast<int>(c), own.cells[c], cell_n, cell_K,
                                        blocked_sets(meshes, r), tolerance, refusal.empty() ? nullptr : medium_of[c],
                                        body_sections(*scene, meshes, r));
            if (refusal.empty()) {
                out.cells.push_back(formula_cell(region.unified_cell(), scene, own.cells[c], kind.lattice, medium_of[c],
                                                 r.name, region.lobe_of(), region.event_place(), region.event_start(),
                                                 region.lobe_kernel_of(), region.lattice_of()));
                out.kinds.push_back(medium_of[c] ? "formula (with its medium)" : "formula");
            } else {
                out.cells.push_back(region.unified_cell());
                out.kinds.push_back("lines (" + refusal + ")");
            }
            out.pieces.push_back(region.piece_count());
            out.emitters.push_back(region.emitter_count());
        });
        for (const Real a : own.dropped_area) {
            out.dropped_area += a;
        }
        Vec3 centre{};
        Real radius = 0.0;
        bounding_sphere(*scene, &centre, &radius);
        // The empty space: the scene's lamps without geometry and its sky, every one read
        // (frontend/empty).
        out.cells.push_back(scene_empty_space(*scene, centre, radius, kind.sky_d, kind.sources_as_rays));
        out.camera = carry_camera(scene->camera);
        return out;
    }

    CarryCamera carry_camera(const Camera& camera) {
        CarryCamera c;
        c.position = camera.eye;
        c.forward = camera.forward;
        c.up = camera.up;
        c.fov_x_degrees = 2.0 * std::atan(camera.tan_half_x) * 180.0 / PI;
        c.width = camera.width;
        c.height = camera.height;
        return c;
    }

}  // namespace bolt
