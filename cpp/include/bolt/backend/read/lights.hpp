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
        // `edge`: a PARALLEL pencil that declares a width is read with its edge as a ramp (the map
        // gives, once, the distance of each lattice cell to the nearest change of what the lines
        // through it first meet).
        LightMaps(const Carrier& carrier, const std::vector<ReadLightMap>& maps,
                  const std::vector<char>& field_carried, bool edge = true);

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
        // By cell and pencil: the edge field of its map (empty: the hard map).
        struct EdgeField {
            int width = 0, height = 0;
            // By lattice cell: the offset (cells) to the nearest cell with a neighbour of another
            // first meeting, and that cell's neighbour across the change.
            std::vector<std::int16_t> dx, dy;
            std::vector<int> partner;
        };
        // By cell, pencil, view (a PARALLEL map has one view, a point's cube six).
        std::vector<std::vector<std::vector<EdgeField>>> edges_;
        // The ramp share (1 lit .. 0 shadow) of the point `xw` for the pencil `k` of cell `s`
        // whose map answered `t` (1 or 0): t where no change is within the ramp.
        Real ramp(const std::vector<EdgeField>& fields, const PencilMap& map, const SourcePencil& sp,
                  Vec3 xw, Real t) const;
        std::vector<char> mapped_;
        std::vector<int> cells_;
    };

}  // namespace bolt
