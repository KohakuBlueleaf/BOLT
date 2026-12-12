// The gather of the read (docs/implementation.md 7.1, 9.3 of the formulation): the light
// that arrives at an integrating event of a camera line, taken from a FIXED lattice of
// directions for the whole frame. For each node of the lattice one LAYERED PARALLEL RASTER
// of the scene along the node's direction keeps every surface fragment in every raster cell,
// sorted by depth; each fragment holds the solved light that leaves it toward the line (made
// once, by the read's own answer at an event). The gather at a point is then a sum over the
// nodes of the cell's weight times the light of the next fragment beyond the point along the
// node, taken bilinearly between the raster's cells with a depth test. The lines of one node
// are parallel: nothing is walked.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/pencil/pencil.hpp"
#include "bolt/core/colour.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    // A node of the lattice of directions: a unit direction and the exact solid angle it stands
    // for (the sum over the lattice is 4 pi).
    struct DirectionNode {
        Vec3 direction{};
        Real solid_angle = 0.0;
    };

    // The lattice: the nodes of a k x k lattice on each of the six faces of the direction cube
    // (the cell centres of the cube map), 6 k^2 nodes, each its exact solid angle.
    std::vector<DirectionNode> direction_lattice(int k);

    // A surface fragment of one node's raster.
    struct GatherFragment {
        // The distance along the node's direction from the raster's plane to the surface point
        // of the raster cell's centre line.
        Real depth = 0.0;
        // The lending cell and its key of the triangle (Visibility::key).
        int cell = -1;
        std::uint64_t key = 0;
        // The unit normal of the triangle's plane (to tell a point's own surface from another).
        Vec3 normal{};
        // The back of a one-sided surface: the line is absorbed there (the light is 0).
        bool absorbs = false;
        // The event is not an integrating one (a branch or a narrow lobe's line goes on from it):
        // it is not a terminal; a line that lands on it is followed by lines from where it left.
        bool marked = false;
        // B: the solved light that leaves the fragment toward the line (`light`, the pass the
        // gather reads) and the next pass's value (`next`).
        Colour light{}, next{};
    };

    // The next fragments beyond a point along a node: at most four (the raster cells around the
    // point's line) with the bilinear weights of the cells that pass the depth test, summing to 1.
    struct GatherBeyond {
        int count = 0;
        long index[4]{};
        Real weight[4]{};
    };

    // What the raster says of a node at a point (GatherField::exposure): NONE no change of the first fragment inside
    // the node, SHARED one straight edge inside it (the share of the node on the centre's fragment's side is
    // `share`, the fragment across is `far`), UNDECIDED more than one edge, or an edge into nothing.
    struct GatherExposure {
        enum class State { NONE, SHARED, UNDECIDED } state = State::NONE;
        long far = -1;
        Real share = 1.0;
    };

    class GatherField {
    public:
        // The rasters of the lent triangles of `carrier`'s cells for every node, `cells` raster
        // cells a side. Gives up (usable() false) when a cell holds content it does not lend
        // (or a medium), or the fragments exceed `max_fragments`.
        GatherField(const Carrier& carrier, std::vector<DirectionNode> nodes, int cells,
                    long max_fragments);

        bool usable() const { return usable_; }
        const std::vector<DirectionNode>& nodes() const { return nodes_; }
        int cells_a_side() const { return cells_; }
        long raster_cells() const { return raster_cells_; }
        long fragment_count() const { return fragment_count_; }
        // The world size of a raster cell (the lattices of all nodes are alike).
        Real cell_size() const { return cell_size_; }
        // The point of the scene held and the radius of the sphere that holds it.
        Vec3 centre() const { return centre_; }
        Real radius() const { return radius_; }

        // The fragments of node k (the raster's own order: by cell, by depth).
        std::vector<GatherFragment>& fragments(int node) { return layers_[static_cast<std::size_t>(node)].fragments; }
        const std::vector<GatherFragment>& fragments(int node) const {
            return layers_[static_cast<std::size_t>(node)].fragments;
        }
        const PencilView& view(int node) const { return layers_[static_cast<std::size_t>(node)].view; }
        // The point of fragment `index` of node k.
        Vec3 point(int node, long index) const;
        // The first fragment of raster cell `cell` (j * cells + i) of node k; the cell's fragments
        // run to the next cell's first.
        long first_of(int node, long cell) const {
            return layers_[static_cast<std::size_t>(node)].first[static_cast<std::size_t>(cell)];
        }
        // The centre and the radius of the sphere that holds the scene's regions (without building a field).
        static void scene_bounds(const Carrier& carrier, Vec3* centre, Real* radius);

        // The next fragments beyond the world point x along node k (see GatherBeyond); false:
        // the line leaves the scene there (or the raster has nothing beyond).
        bool beyond(int node, Vec3 x, GatherBeyond* out) const;

        // The exposure of node k at the world point x, `width` the node's angular width (the square root of its
        // solid angle); false: the raster has nothing beyond the point in its nearest cell.
        bool exposure(int node, Vec3 x, Real width, GatherExposure* out) const;

        // Makes the passes' values the current ones (light = next).
        void commit_pass();

    private:
        struct Layer {
            PencilView view;
            // The first fragment of raster cell (j * width + i); size cells^2 + 1.
            std::vector<long> first;
            std::vector<GatherFragment> fragments;
        };
        void rasterise(int node);
        long first_in_cell(int node, int i, int j, Vec3 x, Real depth_x, bool has_want, Real want) const;

        std::vector<DirectionNode> nodes_;
        int cells_ = 0;
        long max_fragments_ = 0, raster_cells_ = 0, fragment_count_ = 0;
        Vec3 centre_{};
        Real radius_ = 0.0, cell_size_ = 0.0;
        bool usable_ = true;
        struct Triangle {
            Vec3 p[3];
            int cell = -1;
            std::uint64_t key = 0;
            bool two_sided = false;
        };
        std::vector<Triangle> triangles_;
        std::vector<Layer> layers_;
    };

}  // namespace bolt
