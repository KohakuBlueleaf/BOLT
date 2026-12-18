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
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/frame/products.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/solve/operators.hpp"

namespace bolt {

    // When a stage runs. There is no stage in the loop.
    enum class When { BEFORE_LOOP, AFTER_LOOP };

    // A count of one kind inside a class, named by its unit.
    struct NamedCount {
        std::string name;
        OpCount count = 0;
    };

    // The multiply-adds of one matrix (a channel): `per_round` times the `applications`
    // the loop made of it, and what it cost `once` (a set-up, an application outside the
    // rounds).
    struct MatrixCount {
        std::string matrix;
        OpCount per_round = 0;
        OpCount applications = 0;
        OpCount once = 0;

        OpCount total() const { return per_round * applications + once; }
    };

    // What a stage did, by class, as counts (the time beside; docs/implementation.md 6,
    // the frame): LINES walked through cells and their SEGMENTS (a cell's answer to a
    // line), of the segments the EVENTS (an answer at the cell's content, which gives
    // lines) and the lines DRAWN at events; GEOMETRIC operations that are not lines, by
    // unit; MULTIPLY-ADDS of matrices, by matrix; STORED values, by what holds them;
    // entries made. A stage fills the lists; the frame sums them into `multiply_adds`
    // and `stored_values` (a stage that gives no list keeps the sums it set).
    struct StageCost {
        std::string name;
        When when = When::BEFORE_LOOP;
        OpCount lines = 0, segments = 0, events = 0, draws = 0;
        OpCount dispatched = 0, dispatch_pilots = 0;
        std::vector<NamedCount> geometric;
        std::vector<MatrixCount> matrices;
        std::vector<NamedCount> stored;
        OpCount multiply_adds = 0, stored_values = 0;
        // The multiply-adds of one round (the loop only), the rounds, the entries a stage
        // made a value for.
        OpCount multiply_adds_per_round = 0;
        OpCount rounds = 0, entries = 0;
        Real seconds = 0.0;
        // What else the stage counted that is not a cost (shares, faults counted), in words.
        std::string note;
        // The cell-to-cell steps of the lines a stage carried and what finding them cost
        // (the channels): the table prints the faces tested a line, and the frame books the
        // faces tested as a geometric operation.
        ChannelCounts channel;

        // The sum of the geometric operations (all units).
        OpCount geometric_total() const {
            OpCount s = 0;
            for (const NamedCount& g : geometric) {
                s += g.count;
            }
            return s;
        }
    };

    // The names of the products the frame itself makes.
    namespace product {
        constexpr const char* CELLS = "cells";          // std::vector<UnifiedCell>
        constexpr const char* SCENE = "scene";          // AssembledScene
        constexpr const char* OPERATORS = "operators";  // Operators
        constexpr const char* CARRIER = "carrier";      // Carrier
        // The channels (backend/channels): the stored cell-to-cell step of a line by
        // bundle, made once before the stages, by every stage that carries lines.
        constexpr const char* CHANNELS = "channels";  // Channels
        constexpr const char* SOLUTION = "solution";  // FieldSolution (after the loop)
        // The cells whose unmixed light goes by lines, std::vector<char> by cell (every cell with
        // a region and a ray part; the empty space never).
        constexpr const char* KEPT_CELLS = "kept_cells";
        // The relation G (EntryRelation): made once before the loop; the loop applies it in the
        // place of the chosen cells' KEPT blocks.
        constexpr const char* KEPT_RELATION = "kept_relation";
        // What the standard stages make.
        constexpr const char* S = "S";                            // std::vector<Colour> (lamp end)
        constexpr const char* LAID_IN = "laid_in";                // std::vector<Colour> (lamp end)
        constexpr const char* LAMP_LEDGER = "lamp_ledger";        // LampLedger
        constexpr const char* LAMP_SEQUENCES = "lamp_sequences";  // LampSequences (6.6)
        // The lamp end's ray shares (LampShares) and its rays' crossings by global entry
        // (std::vector<Colour>): the light of the lamp's lines that is not in S where it crosses.
        constexpr const char* LAMP_SHARES = "lamp_shares";
        constexpr const char* LAMP_CROSSINGS = "lamp_crossings";
        // The incident light of the lamp's rows by unknown (std::vector<Colour>, parallel to S): what
        // arrived at each unknown before the response, never holding the correction's source.
        constexpr const char* FIRST_BOUNDARY = "lamp_first_boundary";
        constexpr const char* FIRST_EXIT = "lamp_first_exit";
        constexpr const char* AFTER_FIRST = "lamp_after_first";
        constexpr const char* LAMP_INCIDENT = "lamp_incident";
        // By cell, the carrier of its source's light (RAYS, FIELD, BOTH for a cell of two parts, or
        // NONE): the read is given it and never derives it.
        constexpr const char* SOURCE_CARRIERS = "source_carriers";  // std::vector<SourceCarrier>
        // The light's visibility maps by source cell (7.2), when the lamp end took the first
        // segment of a pencil from a map: for the read's connections.
        constexpr const char* LIGHT_MAPS = "light_maps";  // std::vector<LampSide::LightMap>
        // The maps of the pencils whose lines the lamp end took (its own lattices): the read's
        // stage joins them with its own into product::LIGHT_MAPS.
        constexpr const char* LAMP_MAPS = "lamp_maps";            // std::vector<LampSide::LightMap>
        constexpr const char* DIFFERENCES = "differences";        // DifferenceReport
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
    // product::LAMP_LEDGER, product::LAMP_SEQUENCES and product::SOURCE_CARRIERS.
    Stage lamp_end_stage(const LampCounts& counts);
    // The same with pencils (lamp_pencil.hpp): with counts.pencil_first not OFF the first
    // segment of their lines is the map's, and the stage also makes product::LAMP_MAPS (the
    // read's stage, read_maps_stage, makes product::LIGHT_MAPS from them); its
    // row of the cost table counts the map's lines and raster.
    Stage lamp_end_stage(const LampCounts& counts, std::vector<LampPencil> pencils);

    // The read's maps (after the lamp end): the visibility maps of every pencil the read looks up,
    // the lamp end's own and those of the sources in the field form (read_light_maps); makes
    // product::LIGHT_MAPS (with counts.pencil_first OFF: none). Needs product::LAMP_MAPS and
    // product::SOURCE_CARRIERS.
    Stage read_maps_stage(const LampCounts& counts);

    // The relation G of the cells chosen (before the loop; product::KEPT_RELATION): the lamp
    // side's exit_relation, the ray parts of the builder's exits carried on through the cells,
    // shared again at every exit after a field-law event (the definition's second term of A).
    // The frame adds this stage when no stage makes the relation. `counts` are the lines'.
    Stage kept_relation_stage(const KeptCounts& counts);

    // The differences of 6.2 (after the loop): d_pos and d_dir of the solution by entry
    // (in place in product::SOLUTION), and their report as product::DIFFERENCES.
    Stage differences_stage();

    // The truth of the lamp side by particles (after the loop; optional): product::
    // PARTICLE_TALLY.
    Stage particle_tally_stage(const TallyCounts& counts, const std::vector<std::vector<int>>& blocks = {});

}  // namespace bolt
