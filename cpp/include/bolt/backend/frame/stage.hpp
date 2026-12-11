// A stage of the back end's frame (docs/implementation.md 6, the frame). The frame of the
// solve is ONCE BEFORE THE LOOP, THE LOOP, ONCE AFTER THE LOOP: inside the loop only
// matrices act (the cells' blocks, the hand-over, the empty space's table), so every
// other operation of the back end is a stage that runs once before the loop or once
// after it. A stage names the products it needs and the products it makes; the frame
// orders the stages by them, refuses a need nobody makes and two makers of one name
// before anything runs, and puts what a stage makes in the registry.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/frame/products.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/solve/operators.hpp"

namespace bolt {

    // When a stage runs. There is no stage in the loop.
    enum class When { BEFORE_LOOP, AFTER_LOOP };

    // What a stage did, by class, as counts (the time beside): lines and segments (answers
    // of the ray parts), multiply-adds of matrices, stored values, entries made.
    struct StageCost {
        std::string name;
        When when = When::BEFORE_LOOP;
        long lines = 0, segments = 0;
        Real multiply_adds = 0.0, stored_values = 0.0;
        // The multiply-adds of one round (the loop only), the rounds, the entries a stage
        // made a value for.
        Real multiply_adds_per_round = 0.0;
        long rounds = 0, entries = 0;
        Real seconds = 0.0;
        // What else the stage counted, in words.
        std::string note;
    };

    // The names of the products the frame itself makes.
    namespace product {
        constexpr const char* CELLS = "cells";            // std::vector<UnifiedCell>
        constexpr const char* SCENE = "scene";            // AssembledScene
        constexpr const char* OPERATORS = "operators";    // Operators
        constexpr const char* CARRIER = "carrier";        // Carrier
        constexpr const char* SOLUTION = "solution";      // FieldSolution (after the loop)
        // The cells whose unmixed light goes by lines, std::vector<char> by cell (the
        // frame's choice, FrameCounts::kept; the empty space never).
        constexpr const char* KEPT_CELLS = "kept_cells";
        // The relation G (EntryRelation): made once before the loop when a stage makes it;
        // the loop uses it when it is there. Absent: every cell's KEPT blocks in bins.
        constexpr const char* KEPT_RELATION = "kept_relation";
        // What the standard stages make.
        constexpr const char* S = "S";                    // std::vector<Colour> (lamp end)
        constexpr const char* LAID_IN = "laid_in";        // std::vector<Colour> (lamp end)
        constexpr const char* LAMP_LEDGER = "lamp_ledger";  // LampLedger
        constexpr const char* LAMP_CHANNELS = "lamp_channels";  // LampChannels (6.6)
        // By cell, the carrier of its source's light (RAYS, FIELD or NONE): the read is
        // given it and never derives it.
        constexpr const char* SOURCE_CARRIERS = "source_carriers";  // std::vector<SourceCarrier>
        // The light's visibility maps by source cell (7.2), when the lamp end took the first
        // segment of a pencil from a map: for the read's connections.
        constexpr const char* LIGHT_MAPS = "light_maps";  // std::vector<LampSide::LightMap>
        constexpr const char* DIFFERENCES = "differences";  // DifferenceReport
        constexpr const char* PARTICLE_TALLY = "particle_tally";  // ParticleTally
    }  // namespace product

    // What a stage's run is given: the bound cells, the assembled scene, the operators, the
    // carrier of the bound cells and the registry (which holds the solution once the loop
    // has run).
    struct StageContext {
        const std::vector<UnifiedCell>& cells;
        const AssembledScene& scene;
        const Operators& ops;
        const Carrier& carrier;
        Products& products;
    };

    struct Stage {
        std::string name;
        When when = When::BEFORE_LOOP;
        // The products it needs (made by the frame or by another stage that runs
        // earlier) and the products it makes (run puts them in the registry under
        // exactly these names).
        std::vector<std::string> needs, makes;
        // Runs the stage; fills the counts of `cost` (its name, when and seconds are
        // the frame's).
        std::function<void(StageContext&, StageCost&)> run;
    };

    // The lamp end (before the loop): the right-hand side of the field equation by lines
    // that stay rays until their first field-law line, or by a source's field form (6.5,
    // 6.6). Makes product::S, product::LAID_IN (the vectors by unknown the solve takes),
    // product::LAMP_LEDGER, product::LAMP_CHANNELS and product::SOURCE_CARRIERS.
    Stage lamp_end_stage(const LampCounts& counts);
    // The same with pencils (lamp_pencil.hpp): with counts.pencil_first not OFF the first
    // segment of their lines is the map's, and the stage also makes product::LIGHT_MAPS; its
    // row of the cost table counts the map's lines and raster.
    Stage lamp_end_stage(const LampCounts& counts, std::vector<LampPencil> pencils);

    // How the relation G is made (the same stage, three realisations, chosen by name):
    //   BLOCKS     holds exactly the chosen cells' own KEPT blocks (relation_from_kept_blocks:
    //              lost 0): the exact identity with today's solve, the check's;
    //   LINES      the lamp side's kept_relation: the lines of the builder's measure through
    //              every cell to the first field-law line, where the light re-enters the field
    //              (the definition's second term of A);
    //   LINES_CUT  the same with the line stopped at its first exit from the cell it entered
    //              and binned there (cut_at_exit): the cells' own KEPT columns to noise, the
    //              identity through the whole solve.
    enum class KeptMaking { BLOCKS, LINES, LINES_CUT };

    // The relation G of the cells chosen (before the loop; product::KEPT_RELATION), made as
    // asked (`counts` are the lines' counts of BY_LINES, ignored by FROM_BLOCKS); the frame
    // adds this stage when a choice is made and no stage makes the relation.
    Stage kept_relation_stage(KeptMaking making = KeptMaking::BLOCKS,
                              const KeptCounts& counts = KeptCounts{});

    // The differences of 6.2 (after the loop): d_pos and d_dir of the solution by entry
    // (in place in product::SOLUTION), and their report as product::DIFFERENCES.
    Stage differences_stage();

    // The truth of the lamp side by particles (after the loop; optional): product::
    // PARTICLE_TALLY.
    Stage particle_tally_stage(const TallyCounts& counts,
                               const std::vector<std::vector<int>>& blocks = {});

}  // namespace bolt
