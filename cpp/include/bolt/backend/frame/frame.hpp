// The back end's frame and its one entry (docs/implementation.md 6, the frame): unified
// cells and the counts to the solved field, with every other operation of the back end a
// stage that runs once before the loop or once after it.
//
//   assemble -> bind (prepare_operators; a cell that gives the field part only gets the
//   framework's table ray part) -> the carrier of the bound cells
//   -> the stages once BEFORE the loop, in the order their needs give
//   -> THE LOOP (the solve, with the cells' own BEFORE_SOLVE and AFTER_SOLVE callbacks in
//      the same two places)
//   -> the stages once AFTER the loop -> the result.
//
// The read stays its own call on the result (several cameras and several e read one
// solve). This area may include every stage; no stage includes it.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "bolt/backend/frame/stage.hpp"
#include "bolt/backend/solve/solve.hpp"

namespace bolt {

    // The counts of the run: none has a default. The assembly's lattices (the hand-over's
    // m, the empty space's table q and s), the framework's builder's counts, the solve's
    // options and the refinements of the faces' grids (as for assemble).
    // Which cells' unmixed light (their KEPT blocks) goes by lines, and lands as field at its
    // first exit from a cell that mixes it (the entry relation G, relation.hpp). NONE: every
    // cell's KEPT blocks in bins (today); CONTENT: every cell with a region (not the empty
    // space, never); LIST: the cells of `kept_cells` (a vector by cell; a cell with no
    // region is never chosen).
    enum class KeptChoice { NONE, CONTENT, LIST };

    struct FrameCounts {
        int handover_m = 0, table_q = 0, table_s = 0;
        KeptChoice kept = KeptChoice::NONE;
        std::vector<char> kept_cells;
        // How the relation of the chosen cells is made (the stage the frame adds). LINES and
        // LINES_CUT take the builder's own counts (builder.l_p, builder.l_d) and these (no
        // default: 0 is refused by the relation).
        KeptMaking kept_making = KeptMaking::BLOCKS;
        int kept_max_events = 0, kept_max_steps = 0;
        std::uint64_t kept_stream = 0;
        FieldBuildCounts builder;
        // The storage of the cells' IN -> OUT blocks in the operators (prepare_operators).
        StorageMode storage;
        SolveOptions solve;
        std::vector<LeafSplit> splits;
        // A shared part has the same pieces on both sides and the position hand-over across
        // it is the identity (section 3, common pieces). Off: each cell cuts its own.
        bool common_pieces = false;
    };

    // What the frame returns: the registry (cells, scene, operators, carrier, solution and
    // what the stages made) and the cost of each stage, in the order they ran.
    struct FrameResult {
        Products products;
        std::vector<StageCost> costs;
        Real seconds = 0.0;

        std::vector<UnifiedCell>& cells() {
            return products.get<std::vector<UnifiedCell>>(product::CELLS);
        }
        const std::vector<UnifiedCell>& cells() const {
            return products.get<std::vector<UnifiedCell>>(product::CELLS);
        }
        const AssembledScene& scene() const {
            return products.get<AssembledScene>(product::SCENE);
        }
        const Operators& operators() const {
            return products.get<Operators>(product::OPERATORS);
        }
        const Carrier& carrier() const { return products.get<Carrier>(product::CARRIER); }
        FieldSolution& solution() { return products.get<FieldSolution>(product::SOLUTION); }
        const FieldSolution& solution() const {
            return products.get<FieldSolution>(product::SOLUTION);
        }
    };

    // The order the stages run in: indices into the list, the stages before the loop and
    // the stages after it, each in an order their needs allow (the list's order where
    // they allow it).
    struct StageOrder {
        std::vector<std::size_t> before, after;
    };

    // Orders the stages and refuses, by name and before anything runs: a stage with no
    // name or no run, two stages of one name, a product made by two stages or by a stage
    // and the frame, a need that nobody makes, a need that is made only after the
    // stage's turn (a stage before the loop that needs the solution or a product of a
    // stage after it), stages that need each other, and a loop with no stage that makes
    // product::S and product::LAID_IN. std::invalid_argument.
    StageOrder order_stages(const std::vector<Stage>& stages);

    // The frame from unified cells: assemble, bind, the carrier, the stages, the loop,
    // the stages. `cells` are bound (to one assembly's entries) and moved into the result.
    // Counts below 1 for the lattices throw std::invalid_argument.
    FrameResult run_frame(std::vector<UnifiedCell> cells, const FrameCounts& counts,
                          const std::vector<Stage>& stages);

    // The same from cells already bound (the arrangements' bind(), a host that assembles
    // itself): the scene and the operators are taken as they are (the cells must be the
    // ones they were made from, bound to their entries, with the ray parts they are to
    // have), and only the carrier, the stages and the loop run. The assembly's and the
    // builder's rows of the cost table carry the counts of what was given, with no time.
    FrameResult run_frame_bound(std::vector<UnifiedCell> cells, AssembledScene scene,
                                Operators operators, const FrameCounts& counts,
                                const std::vector<Stage>& stages);

    // The standard stages: the lamp end and the differences, in the order they run.
    std::vector<Stage> standard_stages(const LampCounts& lamp);

}  // namespace bolt
