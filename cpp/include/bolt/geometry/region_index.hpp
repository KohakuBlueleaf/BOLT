// An index over a scene's regions: a bounding-volume tree of their boxes (each widened
// by region_tree_pad of its size: a box only culls, never decides). Its answers are
// those of testing every region in order; only the regions a ray or a point can reach
// are tested.
#pragma once

#include <vector>

#include "bolt/geometry/region.hpp"

namespace bolt {

    class RegionIndex {
    public:
        explicit RegionIndex(const std::vector<Region>& regions);

        // The region a ray from outside first enters (region_entry, t > 0 strictly; of
        // equal t the lower index), or -1: the answer of testing every region in order.
        int first_entry(Vec3 o, Vec3 d, RegionExit* entry) const;

        // The regions whose box holds the point p, in increasing index (a superset of
        // the regions whose boundary or inside holds p).
        void near(Vec3 p, std::vector<int>* out) const;

    private:
        struct Node {
            Vec3 lo, hi;
            int first = 0, count = 0,
                second = 0;  // a leaf: members [first, first + count)
        };
        int build(int begin, int end);

        const std::vector<Region>& regions_;
        std::vector<Vec3> lo_, hi_;
        std::vector<int> members_;
        std::vector<Node> nodes_;
    };

    // region_across (geometry/region.hpp) with the index: the same answer and the same
    // count of faces that hold q, testing only the regions whose box holds q.
    int region_across(const std::vector<Region>& regions, const FacesAcross& across,
                      const RegionIndex& index, int r, int f, Vec3 q, int* face,
                      Vec2* st, int* held);

}  // namespace bolt
