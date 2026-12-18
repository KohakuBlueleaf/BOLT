// What the field parts made on the device read of the scene besides the walks' inputs, made once before the runs (as
// WalkInputs is): by cell its numbering and counts; by entry piece its medians, its quarters' shares and its start
// grid (made on the device from the walk's polygons); by in-entry and out-entry its piece and square; in one block of
// the device's memory. Beside it, the host's page-locked room the runs' products come down through. Every run of
// device_fields over the same cells, in the same order, with the same l_d, reads it.
#pragma once
#include <cstddef>
#include <memory>
#include <vector>

#include "bolt/frontend/triangles/optix/walk/device_walks.hpp"
#include "bolt/frontend/triangles/optix/walk/walk_inputs.hpp"

namespace bolt {

    namespace device_walk {
        struct ResidentPost;
    }

    class PostInputs {
    public:
        // The post's inputs of `cells` (their geometries, entries and starting lines' plans, read now) for the walks'
        // inputs `inputs` of the same cells and `counts`' l_d, made on the device. Throws std::invalid_argument for a
        // cell with more faces than the device's tables hold.
        PostInputs(const std::vector<DeviceWalkCell>& cells, const WalkInputs& inputs, const FieldBuildCounts& counts);
        ~PostInputs();
        PostInputs(const PostInputs&) = delete;
        PostInputs& operator=(const PostInputs&) = delete;

        // The device's memory held and the host's page-locked memory held, in bytes; the time taken, in milliseconds
        // of the host's clock.
        std::size_t bytes() const;
        std::size_t host_bytes() const;
        Real setup_ms() const;
        // The arrays and their places (private to frontend/triangles/optix).
        const device_walk::ResidentPost& arrays() const;

    private:
        std::unique_ptr<device_walk::ResidentPost> impl_;
    };

}  // namespace bolt
