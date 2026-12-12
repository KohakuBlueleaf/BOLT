// The direct light of the sources that declare a pencil, read from the lamp end's visibility
// maps (docs/implementation.md 7.1, 7.2): at an event the kernel toward the source, the source's
// declared strength and law, and the map's seen or hidden at the event's point, exact edges and
// no line (a point the map is not sure of is resolved by one line of the general path, the
// look-up's own rule). The same integral as a connection's, the map in the place of the segment's
// transmittance.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/read/inputs.hpp"
#include "bolt/backend/read/stats.hpp"

namespace bolt {

    class LightMaps {
    public:
        // `maps` are the lamp end's light maps in the order it made them (the k-th of a cell
        // is the k-th of that cell's `source.pencils`); `field_carried` is by cell the
        // carrier of the source (1: the field's: nothing is connected to it). A cell is
        // MAPPED when it has pencils, is not field-carried and every one of its pencils has a
        // map of the shape it declares (a point or a spot a perspective one, a directional
        // a parallel one).
        LightMaps(const Carrier& carrier, const std::vector<ReadLightMap>& maps,
                  const std::vector<char>& field_carried);

        bool mapped(int cell) const {
            return static_cast<std::size_t>(cell) < mapped_.size() && mapped_[static_cast<std::size_t>(cell)];
        }
        const std::vector<int>& mapped_cells() const { return cells_; }

        // The light of every mapped cell's pencils at the event `a` of cell `e` (world point
        // xw), for a line of weight `weight`: weight x kernel x seen x strength (and the
        // law, and 1 / r^2). `key` keys a choice at an edge. The counts of the look-ups are
        // added to *stats.
        Colour direct(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key,
                      ReadStats* stats) const;

    private:
        const Carrier& carrier_;
        // By cell: its maps (in the order of its pencils), and whether it is mapped.
        std::vector<std::vector<const PencilMap*>> maps_;
        std::vector<char> mapped_;
        std::vector<int> cells_;
    };

}  // namespace bolt
