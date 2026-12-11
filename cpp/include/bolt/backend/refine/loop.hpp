// The loop of docs/implementation.md 6.3 on unified cells: solve, rule, splits, assemble
// again, bind the cells to the new entries, lamp side, solve; until the rule asks for
// nothing or the rounds given are made. The leaves a cell splits are its own: no scene-wide
// criterion or budget; with no leaf split the products are those of the unrefined
// assembly, to the bit.
#pragma once

#include <functional>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/refine/rule.hpp"
#include "bolt/backend/refine/scatter.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/solve.hpp"

namespace bolt {

    // The counts and the two numbers of a run: there is no default. `e` is the read's
    // boundary (the same number the read is given) and `T` the zone a piece may keep, in its
    // own widths (a pure number): a piece keeps r up to TAU_FACTOR T^2 (e - d), d its direction
    // term. `rounds` is the most rounds that
    // split; the products are then those of the interface after the last split.
    struct RefineCounts {
        int handover_m = 0, table_q = 0, table_s = 0;
        FieldBuildCounts passage;
        LampCounts lamp;
        SolveOptions solve;
        Real e = 0.0, T = 0.0;
        int rounds = 0;
    };

    // What one round did and what it cost, in counts.
    struct RefineRound {
        int round = 0;
        std::size_t pieces = 0;
        int entries = 0;
        // The rule's decisions on this round's solve.
        int split = 0, edge_split = 0, edges_found = 0, edge_held = 0, edge_waiting = 0;
        int leaves_settled = 0, leaves_above = 0, pieces_held_by_direction = 0;
        // The cells with a region whose field part's key (cell, counts, entries, bit for
        // bit) is the previous round's, and those that changed (all of them in round 0).
        int cells_unchanged = 0, cells_changed = 0;
        // The operators: cells the framework's builder built, cells that took a built part
        // from the cache (the cache lives one call), cells that expressed their own, and the
        // lines the builder walked; of the cells the builder built or took from the cache,
        // those whose key was the previous round's (what a cache kept between rounds would
        // have spared).
        long builds = 0, cache_hits = 0, expressed = 0, builder_lines = 0;
        int builder_cells_unchanged = 0;
        // The lamp side's lines (both streams) and answers.
        long lamp_lines = 0, lamp_steps = 0;
        // The two solves (S and dS): plain rounds, applications of T, and the values one
        // application touches, with the coarse level's set-up and corrections.
        int rounds_u = 0, rounds_du = 0;
        long applications_u = 0, applications_du = 0;
        Real t_count = 0.0, coarse_build = 0.0, coarse_correction = 0.0;
        long corrections_u = 0, corrections_du = 0;
        // Seconds: assemble, operators, lamp side, the two solves, the differences (both),
        // the rule.
        Real s_assemble = 0.0, s_operators = 0.0, s_lamp = 0.0, s_solve = 0.0,
             s_differences = 0.0, s_rule = 0.0;
    };

    struct Refinement {
        // The splits so far, in order (LeafSplit's cell numbering: the cells with a region,
        // in the order given), and the leaves found at an edge, with their ratios.
        std::vector<LeafSplit> splits, edges;
        std::vector<Real> edge_ratios;
        std::vector<RefineRound> rounds;
        // The rule asked for nothing at the last round (else the rounds given were made).
        bool ended = false;
        // The products of the last build and solve, made with exactly `splits`: the
        // assembly, the cells' operators (the cells are bound to this assembly's entries),
        // the lamp side with its scatter, the solution of the field (d_pos and d_dir made),
        // the solution of the scatter du (its d_pos by entry is D_scatter), r by piece
        // (scatter taken out; and not).
        AssembledScene scene;
        Operators operators;
        ScatterLamp lamp;
        FieldSolution solution, scatter;
        std::vector<Real> r, r_raw;
    };

    // The loop on `cells` (bound to the entries of the last round on return; a cell with no
    // ray part and a field part has the table's ray part on those entries, as bind() gives
    // it). `report` is called after every round. Throws std::invalid_argument for a count
    // below its least, e or T not positive.
    Refinement refine(std::vector<UnifiedCell>& cells, const RefineCounts& counts,
                      const std::function<void(const RefineRound&)>& report = {});

}  // namespace bolt
