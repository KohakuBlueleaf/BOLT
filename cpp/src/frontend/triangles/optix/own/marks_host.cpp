// What the kept pieces take of their triangles and materials, made by the threads here and sent to the device
// (SceneMarks, kept_pieces.hpp).
#include <algorithm>

#include "../walk/resident_inputs.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
#include "kept_pieces.hpp"

namespace bolt::device_own {

    using device_walk::check;

    SceneMarks::SceneMarks(const Scene& scene) : triangle_(held_.stream), material_(held_.stream) {
        const std::size_t n = scene.triangles.size(), material_count = scene.materials.size();
        std::vector<MaterialMarks> materials;
        std::vector<char> reads;
        for (std::size_t i = 0; i < material_count; ++i) {
            const Material& m = scene.materials[i];
            const int partial = partly_covered(m);
            materials.push_back({(met_from_both_sides(m) ? device_walk::TWO_SIDED : 0) |
                                     (partial != 0 ? device_walk::PARTIAL : 0) | (partial == 2 ? device_walk::FINE : 0),
                                 m.emitted.x != 0.0 || m.emitted.y != 0.0 || m.emitted.z != 0.0 ? 1 : 0,
                                 material_content_hash(m, static_cast<int>(i))});
            reads.push_back(device_walk::reads_parent(m) ? 1 : 0);
        }
        // Memory not zeroed first: the threads that fill it are the first to touch it.
        device_walk::HostBlock room;
        room.allocate(n * sizeof(TriangleMarks));
        TriangleMarks* marks = reinterpret_cast<TriangleMarks*>(room.data);
        bool any = false;
        int most = 0;
#pragma omp parallel for schedule(static) reduction(|| : any) reduction(max : most) if (n > 1024)
        for (std::size_t i = 0; i < n; ++i) {
            const Triangle& t = scene.triangles[i];
            const bool parent = reads[static_cast<std::size_t>(t.material)] != 0 || t.smooth();
            marks[i] = {t.material, t.mesh, parent ? 0 : -1, triangle_content_hash(t)};
            any = any || parent;
            most = std::max(most, t.mesh + 1);
        }
        meshes = most;
        for (std::size_t i = 0; any && i < n; ++i) {
            if (marks[i].parent == 0) {
                marks[i].parent = static_cast<int>(parents.size());
                parents.push_back(static_cast<int>(i));
            }
        }
        triangle_.allocate(n * sizeof(TriangleMarks));
        material_.allocate(material_count * sizeof(MaterialMarks));
        check(cudaMemcpyAsync(triangle_.data, marks, n * sizeof(TriangleMarks), cudaMemcpyHostToDevice, held_.stream),
              "the triangles' marks up");
        check(cudaMemcpyAsync(material_.data, materials.data(), material_count * sizeof(MaterialMarks),
                              cudaMemcpyHostToDevice, held_.stream),
              "the materials' marks up");
        held_.wait();
    }

}  // namespace bolt::device_own
