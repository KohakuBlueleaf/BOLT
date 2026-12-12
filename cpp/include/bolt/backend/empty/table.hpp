// The empty space's table by geometry (docs/implementation.md 4): free passage between the
// regions' exposed parts, G[in-entry <- out-entry] and sink[out-entry], with
// sum_in G + sink = 1 for every out-entry (TAU), computed without a line.
#pragma once

#include <array>
#include <vector>

#include "bolt/backend/interface/interface.hpp"

namespace bolt {

    struct EmptyTable {
        int q = 0;
        // The s x s rule of sub-directions that divides a direction's weight among the
        // receiving squares (1: the square of the direction's centre).
        int s = 1;
        // The strata across d_n (section 4): a sub-square whose landing moves by m is
        // divided into t = ceil(m / c) strata equal in d_n, at most 16; c = 0: none.
        Real c = 0.0;
        Triplets G;                // rows in-entries, columns out-entries on exposed parts
        std::vector<Real> sink;  // by entry: the share of an out-entry that meets nothing
        // By entry: how much WHERE in an out-entry the light leaves changes WHERE it lands (the
        // receiver's unevenness s2 of ray_share.hpp, for an out-entry on an exposed part; 0
        // elsewhere): the dispersion across the position lattice of the piece of where its
        // directions land: the effect size (table_effect, exact, no noise) of the table of the
        // piece's four quarters by measure (its two medians) by the face the light lands on (or
        // nothing: the sink), from the same directions and fragments the table is made of. The
        // direction square is not cut: the dispersion is across positions.
        std::vector<Real> spread;
        // By entry: the mean distance the light of an out-entry travels to the pieces it lands on
        // (the landed shares of its columns' fragments weighted, along the directions): one number a
        // column, for the pattern that survives the way (b_pos). 0 for an entry that lands nowhere.
        std::vector<Real> distance;
        // By entry: the share that lands on a receiving face where it has no entry (a shared
        // part, a blocked set, a dropped piece): nothing from the empty space can, so this
        // is rounding; reported, never added anywhere.
        std::vector<Real> lost;
        // Counts of the work done (not products): directions landed, faces examined as
        // receivers, receivers kept, of them those that took nothing, fragment splits,
        // receiving pieces intersected, values written.
        struct Counts {
            long directions = 0, faces_tested = 0, receivers = 0, receivers_idle = 0,
                 splits = 0, splits_idle = 0, piece_tests = 0, values = 0;
            // Samples divided into strata, the strata landed, and samples whose t
            // reached the cap of 16 with m / c above it.
            long strata_samples = 0, strata = 0, at_cap = 0;
            // The sub-directions (s x s a landed direction) looked up in a receiving face's
            // squares.
            long sub_directions = 0;
        } counts;
    };

    // The table with a q x q rule of directions in every square (midpoints in the square's
    // own coordinates, equal shares of its projected solid angle; the squares of the
    // emitting and of the receiving face each in that face's own frame and of its own cell's
    // K; a direction within 1e-12 of a receiving square's interior boundary shared equally
    // by the squares that meet there): for each direction the
    // out-entry's piece is partitioned exactly into the parts whose parallel projection
    // first meets each receiving face, and those by the receiving pieces. Each landed share is
    // divided among the receiving face's squares by an s x s rule of sub-directions over the
    // sub-square the direction stands for (section 4; s = 1: the centre's square alone, the
    // landing always the centre's).
    // Across d_n (section 4): a sub-square whose centroid landing moves by m (over the
    // square root of the receiving piece's area) between its inner and outer edges is
    // divided into t = ceil(m / c) strata equal in d_n (at most 16; m infinite, so 16,
    // where an edge direction does not reach a receiver's plane, or the centroid's lines
    // along the centre and along an edge meet a face and none), each with its exact
    // share and its node at its mean d_n at the centre's azimuth, each landed and
    // attributed by the s x s rule over its own part of the sub-square. Every sub-square
    // of every square is tested. c = 0: no strata.
    EmptyTable empty_table(const Interface& itf, int q, int s = 8, Real c = 0.25);

    // The part of the computation for one out-piece and one direction d (d . normal > 0):
    // for each receiving in-entry, the share of the piece's area; and the shares to the
    // sink and lost. Exposed for the checks.
    struct Landing {
        std::vector<int> entries;
        std::vector<Real> shares;
        Real sink = 0.0, lost = 0.0;
        // The shares of the piece that land, and their sum weighted by the distance along the
        // direction from the piece to the receiving plane at the fragment's mean vertex.
        Real landed_mass = 0.0, depth_mass = 0.0;
        // With `medians` given to land: by receiving face (the interface's face index; -1 the
        // sink), the share of each quarter of the piece (pu + 2 pv, cut at the medians) of the
        // piece's area that lands on it.
        struct Class {
            int face = -1;
            std::array<Real, 4> share{};
        };
        std::vector<Class> classes;
        long faces_tested = 0, receivers = 0, receivers_idle = 0, splits = 0, splits_idle = 0,
             piece_tests = 0;
    };
    Landing land(const Interface& itf, int piece, Vec3 d);

    // The pieces' bounding boxes (a receiving piece is intersected only when its box meets
    // the landing fragment's), and a tree over the regions' boxes (each widened by 1e-9 of
    // its size) that gives, for a
    // piece and a direction, the regions whose box's shadow along the direction on the
    // piece's plane meets the piece's bounding box: a superset of the receivers the
    // per-face test keeps, so land's answer is the same, found without testing every
    // region.
    class ReceiverIndex {
    public:
        explicit ReceiverIndex(const Interface& itf);
        // The candidate regions, in increasing index, for the plane coordinates `pe` with
        // the point `at3` and normal `ne`, the direction d (d . ne = dne) and the bounding
        // box [lo, hi] in pe's (s, t).
        void candidates(const PlaneCoords& pe, Vec3 at3, Vec3 ne, Real dne, Vec3 d, Vec2 lo,
                        Vec2 hi, std::vector<int>* out) const;

        // Whether the line from x along w meets the (padded) box of region `r`: a cheap
        // test before a region's planes.
        bool ray_meets_box(int r, Vec3 x, Vec3 w) const;

        // A piece's bounding box in its face's (s, t).
        Vec2 piece_lo(int piece) const { return piece_lo_[piece]; }
        Vec2 piece_hi(int piece) const { return piece_hi_[piece]; }

    private:
        struct Node {
            Vec3 lo, hi;
            int first = 0, count = 0, second = 0;
        };
        std::vector<Vec2> piece_lo_, piece_hi_;
        int build(int begin, int end);
        std::vector<Vec3> lo_, hi_;
        std::vector<int> members_;
        std::vector<Node> nodes_;
    };

    Landing land(const Interface& itf, const ReceiverIndex& index, int piece, Vec3 d,
                 const Vec2* medians = nullptr);

}  // namespace bolt
