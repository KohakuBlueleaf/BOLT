// The landings of the nodes by rays (OptiX): rays of each node, stratified over its piece and its directions, traced
// against the pieces that have entries and, behind them, the faces: what a ray meets first is where its light lands.
#pragma once
#include <optix.h>

#include <memory>

#include "bolt/frontend/triangles/optix/empty/device_table.hpp"
#include "table_arrays.hpp"

namespace bolt::device_table {

    struct Triangle {
        int a, b, c;
    };
    // The triangles and their corners: those of the scene's polygons, in their order, then the faces'; by triangle the
    // piece it is of, or ~ the face.
    struct Surfaces {
        V3* corners;
        Triangle* triangles;
        int* surface;
    };
    void make_surfaces(const TableScene& scene, const Surfaces& to, cudaStream_t s);

    // A launch's parameters: every thread a node of the batch.
    struct RayParams {
        TableScene scene;
        Batch batch;
        OptixTraversableHandle surfaces;
        // By triangle (Surfaces).
        const int* surface;
    };

    // The structure of the scene's surfaces, and the launches against it.
    class SurfaceStructure {
    public:
        SurfaceStructure(const TablePipeline& pipeline, const TableScene& scene, cudaStream_t s);
        ~SurfaceStructure();
        SurfaceStructure(const SurfaceStructure&) = delete;
        SurfaceStructure& operator=(const SurfaceStructure&) = delete;
        // The first `nodes` leaves of the batch landed.
        void land(const TableScene& scene, const Batch& batch, int nodes, cudaStream_t s) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt::device_table
