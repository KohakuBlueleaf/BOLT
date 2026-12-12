// The direct light of the sources that declare a pencil, read from the lamp end's visibility
// maps (docs/implementation.md 7.1, 7.2): at an event the kernel toward the source, the source's
// declared strength and law, and the map's seen or hidden at the event's point, exact edges and
// no line (a point the map is not sure of is resolved by one line of the general path, the
// look-up's own rule). The same integral as a connection's, the map in the place of the segment's
// transmittance.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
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
        // `patch_split`: the per-patch list (ReadInputs::patch_split; 0: none).
        LightMaps(const Carrier& carrier, const std::vector<ReadLightMap>& maps,
                  const std::vector<char>& field_carried, bool edge = true, int patch_split = 0);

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
                  Vec3 xw, Real t, Vec3 normal) const;
        std::vector<char> mapped_;
        std::vector<int> cells_;
        bool edge_ramp_ = true;

        // The transmittance of pencil k of cell s at the point of the event `a` of cell e: the
        // map's look-up (counted into *counts) and the penumbra ramp.
        Colour visibility(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                          PencilLookupCounts* counts) const;

        // THE PER-PATCH LIST (7.2). The receiver's triangle is cut into split x split patches (a
        // regular subdivision, the triangle's own barycentric lattice). For a patch and a pencil,
        // once, from probes (the patch's corners, edge middles and centre, each by the look-up and
        // the ramp as a point is) and the pencil's edge field: WHOLLY LIT (all probes see it, with
        // no ramp, and no change of what the lines meet within the patch's footprint in the
        // lattice and the margin of a cell), WHOLLY IN SHADOW likewise, else MIXED (looked up for
        // every point). The footprint's centre is where the edge field is read: the nearest change
        // must be farther than the probes' spread and a cell and a half.
        enum PatchState : std::uint8_t { UNKNOWN = 0, LIT = 1, SHADOW = 2, MIXED = 3 };
        int patch_split_ = 0;
        // By cell: the index in its lent triangles of a key.
        std::vector<std::unordered_map<std::uint64_t, int>> triangle_of_;
        // By cell: the number of the cell's first pencil among all mapped pencils.
        std::vector<std::size_t> pencil_base_;
        std::size_t pencil_total_ = 0;
        struct PatchKey {
            int cell;
            std::uint64_t key;
            std::uint32_t tile;
            bool operator==(const PatchKey& o) const {
                return cell == o.cell && key == o.key && tile == o.tile;
            }
        };
        struct PatchKeyHash {
            std::size_t operator()(const PatchKey& k) const {
                return static_cast<std::size_t>((static_cast<std::uint64_t>(k.cell) + 1) * 0x9e3779b97f4a7c15ULL ^
                                                (k.key * 0xbf58476d1ce4e5b9ULL + k.tile * 0x94d049bb133111ebULL));
            }
        };
        struct PatchShard {
            std::mutex mutex;
            std::unordered_map<PatchKey, std::unique_ptr<std::atomic<std::uint8_t>[]>, PatchKeyHash> tiles;
        };
        static constexpr int PATCH_SHARDS = 64;
        std::unique_ptr<PatchShard[]> shards_;
        PatchState patch_state(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                               ReadStats* stats) const;
    };

}  // namespace bolt
