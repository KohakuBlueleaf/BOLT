// The loop of docs/implementation.md 6.3 on the back end's frame: the frame (assemble, bind,
// the lamp end, the solve, the differences) with the splits so far, the scatter of the
// lamp end's estimate, the rule, the splits; until the rule asks for nothing or the rounds
// given are made. The leaves a cell splits are its own: no scene-wide criterion or budget;
// with no leaf split the products are the frame's own, to the bit.
#pragma once

#include <functional>
#include <vector>

#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/refine/rule.hpp"
#include "bolt/backend/refine/scatter.hpp"

namespace bolt {

    // The counts and the two numbers of a run: there is no default. `frame.splits` is the
    // loop's own (it starts empty and is filled by the loop). `e` is the read's boundary and
    // `T` the zone a piece may keep, in its own widths (a pure number): a piece keeps r up to
    // TAU_FACTOR T^2 (e - d), d its direction term. `rounds` is the most rounds that split.
    struct RefineCounts {
        FrameCounts frame;
        LampCounts lamp;
        Real e = 0.0, T = 0.0;
        int rounds = 0;
    };

    // What the rule saw of one face of a cell in a round (the cell as the frame was given
    // it, the face its own): its pieces and those with light, the lit pieces with r above their
    // tau, the pieces held by direction, the leaves the round splits,
    // r and d of the lit pieces (median, largest), and, over the pieces above tau, how often
    // each direction square holds the piece's largest D_pos.
    struct FaceRound {
        int cell = 0, face = 0;
        int pieces = 0, lit = 0, above = 0, held = 0, split = 0;
        Real r_median = 0.0, r_max = 0.0, d_median = 0.0;
        std::vector<int> squares_above;
    };

    // What one round did: the rule's decisions and the frame's cost table (the scatter's
    // row last).
    struct RefineRound {
        int round = 0;
        std::size_t pieces = 0;
        int entries = 0;
        int split = 0, edge_split = 0, edges_found = 0, edge_held = 0, edge_waiting = 0;
        int leaves_settled = 0, leaves_above = 0, pieces_held_by_direction = 0;
        std::vector<FaceRound> faces;
        std::vector<StageCost> costs;
        Real seconds = 0.0;
    };

    struct Refinement {
        // The splits so far, in order (LeafSplit's cell numbering: the cells with a region, in
        // the order given), and the leaves found at an edge, with their ratios.
        std::vector<LeafSplit> splits, edges;
        std::vector<Real> edge_ratios;
        std::vector<RefineRound> rounds;
        // The rule asked for nothing at the last round (else the rounds given were made).
        bool ended = false;
        // The last round's frame (made with exactly `splits`; its cells are bound to its
        // assembly), the scatter's solution du (its d_pos by entry is D_scatter), r and d by
        // piece (scatter taken out; r not taken out).
        FrameResult frame;
        const FieldSolution& scatter() const {
            return frame.products.get<FieldSolution>(PRODUCT_SCATTER);
        }
        std::vector<Real> r, d, r_raw;
    };

    // The loop on `cells` (copied into each round's frame). `report` is called after every
    // round. Throws std::invalid_argument for e or T not positive or rounds negative.
    Refinement refine(const std::vector<UnifiedCell>& cells, const RefineCounts& counts,
                      const std::function<void(const RefineRound&)>& report = {});

}  // namespace bolt
