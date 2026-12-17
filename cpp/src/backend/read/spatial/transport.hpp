#pragma once

#include "bolt/backend/read/reader.hpp"
#include "bolt/core/sum.hpp"
#include <map>
#include <span>
#include <tuple>
#include <vector>

namespace bolt {
    // A certified first meeting and the disjoint terms of its observation. No frontend handles survive the walk.
    struct SpatialSample {
        enum class Pilot { NONE, FIELD, MIXED };
        int cell = -1, surface = -1, side = 0, chart = -1;
        Vec3 local{};
        Pilot pilot = Pilot::NONE;
        bool branched = false, retry = false;
        Vec3 position{}, normal{};
        Colour reflectance{}, field{}, direct{}, continuation{};
        Colour result{};
        LookupTally tally{};

        auto key() const { return std::tuple{cell, surface, side}; }
        void decide(const SpatialSample& other);
    };

    // The sums of one node of the broad correction, each with its error. The difference V - F is formed for each sample
    // before it is summed, never as the difference of two sums; one sample alone gives no correction.
    class BroadNode {
    public:
        // A sample of weight a with the continuation V and the field F it was met with.
        void add(Real a, const Colour& continuation, const Colour& field);
        // The relative correction of channel i: the trusted share of the summed difference, over the summed field.
        Real response(int i) const;

    private:
        CompensatedSum field_[3], difference_[3], square_[3], mass_, mass2_;
    };

    // What the broad correction needs of the cells and no repetition changes: the pitch of each cell's nodes and,
    // where the cell declares barriers, the metric of each chart that has them (the chart's own coordinates for its
    // nodes, so that two sides of a dark strip share no node). Made once for a read.
    struct BroadLayout {
        explicit BroadLayout(const Carrier&);
        std::vector<Real> pitch;
        std::vector<std::map<int, SurfaceMetric>> barriers;
    };
    // Finish one repetition on the fine camera lattice. Mark rejected probes for a ray retry.
    void compose_broad(const BroadLayout&, const CarryCamera&, std::span<SpatialSample>, ReadStats&);
    void compose_mixed(const Reader&, const Carrier&, const CarryCamera&, std::span<SpatialSample>, ReadStats&);
    void compose_spatial(const Carrier&, const CarryCamera&, bool hybrid, std::span<SpatialSample>, ReadStats&);
}  // namespace bolt
