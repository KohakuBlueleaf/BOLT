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

    std::vector<ConvexSet> blocked_sets(const Scene& scene, const Region& region) {
        return blocked_sets(mesh_index(scene.triangles), region);
    }

}  // namespace bolt
