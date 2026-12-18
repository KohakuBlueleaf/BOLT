// The direct light by connection (docs/implementation.md 7, 7.1): from an event of a cell
// to a point of a source, the event's kernel, the transmittance of the straight segment
// through every cell it crosses, over the density in the source's measure. The form of
// the carrier's walk, kept apart so that the read can draw a lattice of points.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/stats.hpp"

namespace bolt {

    class Connector {
    public:
        // Every source cell that has `toward` can be connected to (the solved field holds all the
        // light: the read does not ask which carrier a source's light is in).
        explicit Connector(const Carrier& carrier);

        // The cells that have a source with `toward`, in the order of the carrier.
        const std::vector<int>& sources() const { return sources_; }

        // The light from the point of source cell `sources()[k]` that its `toward` gives
        // for u, at the event `a` of cell `e` (world point xw), for a line of weight
        // `weight`: weight x kernel x transmittance x radiance over the density (0 when
        // the connection is not made). `key` keys the choice at an edge. With
        // `skip_unreachable` a point of the source that no line can reach (a point light, a
        // spot, a directional light: the sources whose lines are a pencil) is not connected
        // to: its light is the light map's (lights.hpp).
        Colour connection(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, std::size_t k, Vec2 u,
                          ReadStats* stats, bool skip_unreachable = false) const;

        // The light of the source's BROAD part (`Source::toward_broad`) at the event, per unit weight: the mean of
        // `n` connections toward points of a rank-one lattice shifted by `shift` (a keyed pair in [0,1)^2); n is a
        // power of two from 4 to 256. Counts go to *stats (`broad_draws`, `broad_walks`, `broad_blocked`).
        Colour broad(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, std::size_t k, Vec2 shift,
                     int n, ReadStats* stats) const;

        // The continuous ray slots' direct response to a source no continuation can hit.
        // Per unit event weight. The field kernel is owned by the row, map or connection.
        Colour discrete_slots(int e, const Answer& a, Vec3 xw, std::uint64_t key, std::size_t k, Vec2 u,
                              ReadStats* stats) const;

    private:
        // The connection to the point `t` that a source's `toward` or `toward_broad` gave (density, point, radiance).
        Colour connect_to(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, int s,
                          const SourceToward& t, ReadStats* stats) const;

        const Carrier& carrier_;
        std::vector<int> sources_;
    };

}  // namespace bolt
