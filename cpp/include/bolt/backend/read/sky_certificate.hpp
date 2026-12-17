// What is proven in bulk about the sky's beams at events (docs/implementation.md 7.3): for each
// event and each beam entered for it, three facts of the queries of the direct term, as bit sets over
// the beams: the centre is lit (L), the centre is dark (D), no penumbra reaches the point (H). Each
// fact fixes the value the query would give, so the query is not made.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/backend/read/sky_counts.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    // One beam of the sky: the map of its pencil and what the proofs read of the pencil.
    struct SkyBeam {
        const PencilMap* map = nullptr;
        // The angular width of the pencil (SourcePencil::width), and the sphere that holds the scene
        // (its centre in the world and its radius).
        Real width = 0.0;
        Vec3 centre{};
        Real radius = 0.0;
    };

    // Whether a normal is exactly a unit vector of an axis (the only events the stage takes).
    inline bool sky_on_axis(Vec3 n) {
        return (std::abs(n.x) == 1 && n.y == 0 && n.z == 0) || (std::abs(n.y) == 1 && n.x == 0 && n.z == 0) ||
               (std::abs(n.z) == 1 && n.x == 0 && n.y == 0);
    }

    // One event: its cell, its world point and its world geometric normal (exactly a unit vector of
    // an axis, else the event is left out).
    struct SkyEventIn {
        int cell = -1;
        Vec3 point{}, normal{};
    };

    // The product of the stage: by event, `words` words of 64 bits, a bit a beam (the beam's place in the
    // list given to the stage).
    struct SkyCertificates {
        int words = 0;
        std::vector<std::uint64_t> lit, dark, clear;
    };

    // For each event the beams `entered` for it (`words` words an event, in the order of `events`), the
    // certificates of the pairs. The groups of one beam are made on the beam's own thread; the function
    // keeps no state between calls.
    SkyCertificates certify_sky(const std::vector<SkyBeam>& beams, const std::vector<SkyEventIn>& events,
                                const std::vector<std::uint64_t>& entered, SkyCounts* counts);

    // What the read holds of one event: its identity (the cell, the point, the key of its triangle, which
    // the read checks against the event it reaches) and its three bit sets.
    struct SkyEvent {
        int cell = -1;
        Vec3 point{};
        std::uint64_t key = 0;
        const std::uint64_t *lit = nullptr, *dark = nullptr, *clear = nullptr;

        bool present() const { return lit != nullptr; }
        bool same(int c, Vec3 p, std::uint64_t k) const {
            return present() && c == cell && k == key && p.x == point.x && p.y == point.y && p.z == point.z;
        }
    };

    // The verdict of one beam: +1 the centre is lit, -1 dark, 0 not proven; whether no penumbra reaches.
    struct SkyVerdict {
        int centre = 0;
        bool clear = false;
    };

    inline SkyVerdict sky_verdict(const SkyEvent& e, int beam) {
        SkyVerdict v;
        const std::uint64_t bit = std::uint64_t(1) << (beam % 64);
        const std::size_t word = static_cast<std::size_t>(beam / 64);
        v.centre = (e.lit[word] & bit) != 0 ? 1 : (e.dark[word] & bit) != 0 ? -1 : 0;
        v.clear = (e.clear[word] & bit) != 0;
        return v;
    }

}  // namespace bolt
