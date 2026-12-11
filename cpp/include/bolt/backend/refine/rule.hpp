// Which leaves a cell splits (docs/implementation.md 6.3): from the solved light of the
// out-entries, its first difference in position (D_pos), the distance in direction of the
// lights it is made of (D_dir), the scatter of the lamp side's estimate (D_scatter) and the
// leaves the last round split. A cell judges each of its pieces by the light it sends
// through it, by its own light alone: no scene-wide criterion, no budget, no length.
#pragma once

#include <array>
#include <map>
#include <set>
#include <vector>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/colour.hpp"

namespace bolt {

    // 6.3: a child whose r is not below this share of its parent's is at an edge of the
    // light; tau = TAU_FACTOR T^2 (e - d) is the r a piece may keep, d the direction term
    // of its light (4/3 is the inverse of b_pos's 3/4 fall of a read's zone, section 7).
    constexpr Real EDGE_RATIO = 0.75;
    constexpr Real TAU_FACTOR = 4.0 / 3.0;

    // A leaf: cell, face, base grid cell (iu, iv), level, x, y (the interface's cell
    // numbering, the one LeafSplit uses).
    using LeafKey = std::array<int, 7>;

    // A piece of a leaf that was split: its part, polygons and r, before the split.
    struct ParentPiece {
        int part = 0;
        ConvexSet polygons;
        Real r = -1.0;
    };

    // What the rule remembers from round to round: the leaves found at an edge and their
    // descendants (split only below their face's deepest settled level), and the leaves
    // the last round split, with their pieces.
    struct RuleMemory {
        std::set<LeafKey> at_edge;
        std::map<LeafKey, std::vector<ParentPiece>> parents;
    };

    // The light the rule reads, by global entry (radiances for the differences): u is the
    // solve's flux of out-entries, d_pos its first difference, d_dir the distance in
    // direction of its lights, d_scatter the first difference of the lamp side's scatter
    // solved apart (empty: none is taken out).
    struct RuleLight {
        const std::vector<Colour>* u = nullptr;
        const std::vector<Colour>* d_pos = nullptr;
        const std::vector<Colour>* d_dir = nullptr;
        const std::vector<Colour>* d_scatter = nullptr;
    };

    // For every piece, over its out-entries, the three channels summed, against the sum of
    // their mean radiances: r(P) = sum of max(0, D_pos - D_scatter), the direction term
    // d(P) = sum of D_dir; both -1 for a piece through which no light leaves.
    struct PieceLight {
        std::vector<Real> r, d;
    };
    PieceLight piece_light(const Interface& itf, const RuleLight& light);

    struct RuleRound {
        // r and d by piece (scatter taken out), and r without taking it out.
        std::vector<Real> r, d, raw;
        // The leaves to split, in the order of their first piece.
        std::vector<LeafSplit> splits;
        // Leaves found at an edge this round (as LeafSplit names them) with their ratio;
        // of the splits, those of a leaf at an edge below its face's settled level; leaves
        // at an edge above tau held at their face's level, and waiting on a face with no
        // settled leaf.
        std::vector<LeafSplit> edges;
        std::vector<Real> edge_ratios;
        int edge_split = 0, edge_held = 0, edge_waiting = 0;
        // Leaves with a lit piece: those whose pieces are all at most their tau (settled),
        // and those with a piece above it; pieces whose direction term takes all of e
        // (held by direction: rays, whatever the position bins).
        int leaves_settled = 0, leaves_above = 0, pieces_held_by_direction = 0;
    };

    // The rule of 6.3 on one solve: judges the children of the last round's splits (an
    // edge: r not below EDGE_RATIO of the parent's), the settled level of every face, and
    // chooses the leaves to split: those with a piece above its tau = TAU_FACTOR T^2 (e -
    // d), a piece with d >= e being rays' whatever the bins; a leaf at an edge only while
    // its level is below its face's deepest settled level. Updates `memory`.
    RuleRound judge(const Interface& itf, const RuleLight& light, Real e, Real T,
                    RuleMemory& memory);

}  // namespace bolt
