#include "bolt/frontend/triangles/blocked.hpp"

#include "bolt/geometry/region.hpp"

namespace bolt {

    std::vector<ConvexSet> blocked_sets(const MeshIndex& meshes, const Region& region) {
        std::vector<ConvexSet> out;
        for (int f = 0; f < region.face_count(); ++f) {
            const RegionFace rf = region.face(f);
            out.push_back(intersect(blocked_set(meshes, PlaneCoords{rf.origin, rf.eu, rf.ev}),
                                    ConvexSet{face_polygon_st(region, f)}));
        }
        return out;
    }

    std::vector<std::vector<BodySection>> body_sections(const Scene& scene,
                                                        const MeshIndex& meshes,
                                                        const Region& region) {
        std::vector<std::vector<BodySection>> out(
            static_cast<std::size_t>(region.face_count()));
        for (std::size_t k = 0; k < meshes.meshes.size(); ++k) {
            int material = -1;
            for (const Triangle& t : meshes.triangles[k]) {
                const Material& m = scene.materials[static_cast<std::size_t>(t.material)];
                if (m.gltf && m.transmission > 0.0) {
                    material = t.material;
                    break;
                }
            }
            if (material < 0) {
                continue;
            }
            for (int f = 0; f < region.face_count(); ++f) {
                const RegionFace rf = region.face(f);
                // The mesh's box (widened) on one side of the face's plane: no section.
                bool above = true, below = true;
                for (int corner = 0; corner < 8; ++corner) {
                    const Vec3 c{(corner & 1) ? meshes.hi[k].x : meshes.lo[k].x,
                                 (corner & 2) ? meshes.hi[k].y : meshes.lo[k].y,
                                 (corner & 4) ? meshes.hi[k].z : meshes.lo[k].z};
                    const Real d = dot(c - rf.origin, rf.normal);
                    above = above && d > 0.0;
                    below = below && d < 0.0;
                }
                if (above || below) {
                    continue;
                }
                ConvexSet section = intersect(
                    blocked_set(meshes.triangles[k], PlaneCoords{rf.origin, rf.eu, rf.ev}),
                    ConvexSet{face_polygon_st(region, f)});
                if (!section.empty()) {
                    out[static_cast<std::size_t>(f)].push_back({std::move(section), material});
                }
            }
        }
        return out;
    }

    std::vector<ConvexSet> blocked_sets(const Scene& scene, const Region& region) {
        return blocked_sets(mesh_index(scene.triangles), region);
    }

}  // namespace bolt
