#pragma once

#include "bolt/backend/read/reader.hpp"
#include <span>
#include <tuple>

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

    // Finish one repetition on the fine camera lattice. Mark rejected probes for a ray retry.
    void compose_broad(const Carrier&, const CarryCamera&, std::span<SpatialSample>, ReadStats&);
    void compose_mixed(const Reader&, const Carrier&, const CarryCamera&, std::span<SpatialSample>, ReadStats&);
    void compose_spatial(const Carrier&, const CarryCamera&, bool hybrid, std::span<SpatialSample>, ReadStats&);
}  // namespace bolt
