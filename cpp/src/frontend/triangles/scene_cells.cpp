#include "bolt/frontend/triangles/scene_cells.hpp"

#include "bolt/frontend/triangles/blocked.hpp"
#include "bolt/frontend/triangles/footprint.hpp"
#include "bolt/frontend/triangles/ownership.hpp"

namespace bolt {

    std::vector<AssemblyCell> assembly_cells(const Scene& scene, int n, int K,
                                             const std::vector<CellCounts>& counts) {
        const MeshIndex meshes = mesh_index(scene.triangles);
        const Ownership own = own_scene(scene);
        std::vector<AssemblyCell> cells;
        for (std::size_t c = 0; c < scene.regions.size(); ++c) {
            const Region& r = scene.regions[c];
            const CellCounts given = c < counts.size() ? counts[c] : CellCounts{};
            AssemblyCell cell;
            cell.region = r;
            cell.n = given.n > 0 ? given.n : r.n > 0 ? r.n : n;
            cell.K = given.K > 0 ? given.K : r.K > 0 ? r.K : K;
            cell.blocked = blocked_sets(meshes, r);
            cell.footprint = footprints(own.cells[c], r);
            cells.push_back(std::move(cell));
        }
        return cells;
    }

    Interface build_interface(const Scene& scene, int n, int K,
                              const std::vector<CellCounts>& counts) {
        Interface itf = build_interface(assembly_cells(scene, n, K, counts));
        itf.n = n;
        itf.K = K;
        return itf;
    }

}  // namespace bolt
