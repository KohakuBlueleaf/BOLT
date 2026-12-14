// The gather of the read (docs/implementation.md 7.1, 9.3 of the formulation): the light
// that arrives at an integrating event of a camera line, taken from a FIXED lattice of
// directions for the whole frame. For each node of the lattice one LAYERED PARALLEL RASTER
// of the scene along the node's direction keeps every surface fragment in every raster cell,
// sorted by depth; each fragment holds the solved light that leaves it toward the line (made
// once, by the read's own answer at an event). The gather at a point is then a sum over the
// nodes of the cell's weight times the light of the next fragment beyond the point along the
// node, sampled within its projected footprint (docs/coverage.md). The lines of one node
// are parallel: nothing is walked.
#pragma once

#include <algorithm>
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
        // The unit normal of the triangle's plane.
        Vec3 normal{};
        // The back of a one-sided surface: the line is absorbed there (the light is 0).
        bool absorbs = false;
        // The event is not an integrating one (a branch or a narrow lobe's line goes on from it):
        // it is not a terminal; a line that lands on it is followed by lines from where it left.
        bool marked = false;
        // Index of the finite footprint that supplied this sample.
        int footprint = -1;
        // B: the solved light that leaves the fragment toward the line WITHOUT the emission an event that
        // sent the line took itself (`light`, the pass the gather reads: U = L - E where a map or a connection
        // covers E) and the next pass's value (`next`).
        Colour light{}, next{};
        // The emission toward the line that `light` leaves out because the event that sent the line takes the
        // sources' emission by a map or a connection: a gather at an event that has no kernel (nothing connects
        // from it) adds it, so the emission is counted once whichever event reads the fragment.
        // (double buffered like `light`: a pass writes `emitted_next`, GatherField::commit_pass makes it current, so
        // no thread reads what another writes.)
        Colour emitted{}, emitted_next{};
    };

    // The next fragments beyond a point along a node: at most four (the raster cells around the
    // point's line) with bilinear weights, or the closest sample on the same footprint at an edge.
    struct GatherBeyond {
        int count = 0;
        long index[4]{};
        Real weight[4]{};
        bool may_continue = false;  // Known footprint belongs to a cell with marked fragments.
    };

    // What the raster says of a node at a point (GatherField::exposure): NONE no change of the first fragment inside
    // the node, SHARED one straight edge inside it (the share of the node on the centre's fragment's side is
    // `share`, the fragment across is `far`), UNDECIDED more than one edge, or an edge into nothing.
    struct GatherExposure {
        enum class State { NONE, SHARED, UNDECIDED } state = State::NONE;
        long far = -1;
        Real share = 1.0;
    };

    // The surface a query point is on, by IDENTITY (never by a distance to a plane): the cell and its key of what
    // the event met (Visibility::key: a triangle), and for a point of a patch the sorted keys of the patch's
    // triangles of that cell. A fragment of that surface is the point's own and is never beyond it; any other
    // fragment, a coplanar neighbour included, is beyond it only where the line from the point along the node
    // lies in its projected footprint and meets its plane ahead (the depth along the QUERY LINE).
    struct GatherSelf {
        int cell = -1;
        std::uint64_t key = 0;
        const std::vector<std::uint64_t>* patch = nullptr;
        bool holds(int c, std::uint64_t k) const {
            return c == cell && (k == key || (patch != nullptr && std::binary_search(patch->begin(), patch->end(), k)));
        }
    };

    class GatherField {
    public:
        // The rasters of the lent triangles of `carrier`'s cells for every node, `cells` raster
        // cells a side. Gives up (usable() false) when a cell holds content it does not lend (a medium's
        // cell lends its triangles and is allowed: its boxes are the gather's nodes), or the fragments
        // exceed `max_fragments`.
        GatherField(const Carrier& carrier, std::vector<DirectionNode> nodes, int cells, long max_fragments);

        bool usable() const { return usable_; }
        const std::vector<DirectionNode>& nodes() const { return nodes_; }
        int cells_a_side() const { return cells_; }
        long raster_cells() const { return raster_cells_; }
        long long raster_tests() const { return raster_tests_; }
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

        // The next fragments beyond the world point x (on the surface `self`) along node k (see GatherBeyond).
        // 0: samples on the first covering layer. 2: no forward footprint covers the query (escape).
        // 1: uncertain coverage or no local sample of the first layer; the caller takes the line.
        int beyond(int node, Vec3 x, const GatherSelf& self, GatherBeyond* out) const;

        // The exposure of node k at the world point x, `width` the node's angular width (the square root of its
        // solid angle); false: the raster has nothing beyond the point in its nearest cell.
        bool exposure(int node, Vec3 x, Real width, const GatherSelf& self, GatherExposure* out) const;

        // Makes the passes' values the current ones (light = next).
        void commit_pass();

    private:
        struct Footprint {
            Vec2 corner[3];  // counter-clockwise in the parallel raster
        };
        struct Overlap {
            int footprint, next;
        };
        struct Layer {
            long long tests = 0;
            PencilView view;
            // The first fragment of raster cell (j * width + i); size cells^2 + 1.
            std::vector<long> first;
            std::vector<GatherFragment> fragments;
            // The projected layers overlapping each raster cell, even those missing its centre.
            std::vector<Footprint> footprints;
            std::vector<int> head;
            std::vector<Overlap> overlaps;
        };
        void rasterise(int node);
        // First footprint ahead of x at its projection q in raster cell (i, j); -1 escape, -2 unresolved.
        int first_covered(const Layer& layer, int i, int j, Vec2 q, Vec3 x, const GatherSelf& self, Real* depth) const;

        std::vector<DirectionNode> nodes_;
        int cells_ = 0;
        long long raster_tests_ = 0;
        long max_fragments_ = 0, raster_cells_ = 0, fragment_count_ = 0;
        Vec3 centre_{};
        Real radius_ = 0.0, cell_size_ = 0.0;
        bool usable_ = true;
        struct Triangle {
            Vec3 p[3], normal;
            int cell = -1;
            std::uint64_t key = 0;
            bool two_sided = false;
            bool cover_varies = false;
        };
        std::vector<Triangle> triangles_;
        std::vector<char> marked_cells_;
        std::vector<Layer> layers_;
    };

}  // namespace bolt
