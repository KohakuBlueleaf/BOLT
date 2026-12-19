// The landings of the nodes by rays (OptiX): rays of each node, stratified over its piece and its directions, traced
// against the faces of the regions; the piece hit is found in the face's grid.
#pragma once
#include <optix.h>

#include <memory>
#include <vector>

#include "bolt/frontend/triangles/optix/empty/device_table.hpp"
#include "table_arrays.hpp"

namespace bolt::device_table {

    // A launch's parameters: every thread a node of the batch.
    struct RayParams {
        TableScene scene;
        Batch batch;
        OptixTraversableHandle faces;
        const int* triangle_face;
    };

    // The structure of the regions' faces, and the launches against it.
    class FaceStructure {
    public:
        FaceStructure(const TablePipeline& pipeline, const std::vector<Face>& faces, cudaStream_t s);
        ~FaceStructure();
        FaceStructure(const FaceStructure&) = delete;
        FaceStructure& operator=(const FaceStructure&) = delete;
        // The first `nodes` leaves of the batch landed.
        void land(const TableScene& scene, const Batch& batch, int nodes, cudaStream_t s) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt::device_table
