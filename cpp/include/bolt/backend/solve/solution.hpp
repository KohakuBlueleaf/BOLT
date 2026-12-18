// What the solve of the field returns (docs/implementation.md 6.4). Every vector by
// unknown has the assembly's numbering (EntryNumbering): the global entries, then each
// cell's private unknowns.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "bolt/core/colour.hpp"

namespace bolt {

    // The ledger of the field (6): where the light that was put into the solve went.
    // Every member is a flux, a channel each.
    struct FieldLedger {
        // Put in: the right-hand side's S (out-entries and private unknowns) and the
        // flux laid on in-entries.
        Colour S{}, laid_in{};
        // Signed source deposited on solved targets. The vacuum portion may
        // be nonzero even for a conserving table: escaping paths are not targets.
        Colour correction{};
        // Last accepted pass only. Boundary moments are not in the original
        // sink, lost_in_transport or residual; subtract them once for the
        // balance against physical sources with the corrected boundary flux.
        Colour vacuum_deposit{}, sink_moment{}, lost_moment{};
        Colour residual_with_boundary() const { return residual - sink_moment - lost_moment; }
        // Taken out in the cells that the framework's builder made, by the builder's own
        // losses applied to the cell's input (in-field and laid-in, private values):
        // absorbed (a line ended or met an emitter), cut (a walk's cut weight), and
        // lost (left by no entry).
        Colour absorbed{}, cut{}, lost_in_cell{};
        // The weight that lines still carried when a cell's work budget ended them (a line trapped in
        // glass: Answer::unresolved, the builder's FieldLosses::unresolved), a term of its own: never
        // absorbed. Zero for a cell that has no budget to end a line.
        Colour unresolved{};
        // Taken out in the cells that stated no losses (`express`): their input less
        // their output, the cell's own sum.
        Colour taken{};
        // Sent to the sink by the empty space's table, and sent by no hand-over and no
        // table (the share the transport does not place).
        Colour sink{}, lost_in_transport{};
        // The light of the out-entries whose whole column the landing rule continues as lines
        // (Transport::lines): taken out of the field, carried on by the rays; near zero when the
        // exits' lines were all continued (a column of this kind receives no field).
        Colour to_lines{};
        // The light the relation G sent by lines that did not land in the field again
        // (absorbed on the way, sent to the sink, cut): zero without a relation.
        Colour lost_by_lines{};
        // put in - taken out in the cells (absorbed, cut, lost, unresolved) - sink - lost - to_lines: the solve's
        // convergence error and the builders' columns' gap together.
        Colour residual{};
        // For the cells made by the builder: their input less their output less the
        // builder's own losses: what their columns do not book (rounding).
        // With a relation made by lines the chosen builder cells are booked by their own
        // sum (in `taken`), and this is the difference of that sum from the builder's own
        // losses: the noise between two estimates of the light that left them unmixed.
        Colour builder_gap{};
        // Internal transfer: relation lines received on IN, not part of the lamp's laid_in.
        Colour relation_in{};
    };

    struct FieldSolution {
        // By unknown: the flux each out-entry sends on and each private unknown's value;
        // zero on the in-entries.
        std::vector<Colour> u;
        // By unknown: the in-field T u on the in-entries (T = hand-over + the empty
        // space's table, applied to u); zero elsewhere.
        std::vector<Colour> xu;
        // By unknown: xu plus both the lamp's laid_in and the relation's deposits on IN
        // (what callbacks are given as `in_field`).
        std::vector<Colour> in_field;
        // By global entry, radiances (6.2): the first difference in position and the
        // distance in direction of the light an entry holds; empty until made.
        std::vector<Colour> d_pos, d_dir;
        // By unknown, only when a callback takes RELATION_LANDED and the relation has a value on a
        // private unknown: the flux G lands on each private unknown from the solved xu (the part of
        // the solved light that G put there and no right-hand side holds; the landing of the
        // laid-in light is in the right-hand side); empty otherwise.
        std::vector<Colour> relation_landed;
        // By unknown: the lamp's incident light (SolveOptions::incident, empty if none), and, only
        // when a callback takes RELATION_INCIDENT and the relation has an incident twin, the incident
        // twin of what G landed on each private unknown from the solved in-field (empty otherwise).
        std::vector<Colour> incident, relation_incident, after_first, first_z, first_in, first_out, first_rel;
        std::vector<char> flight_local;
        std::vector<Colour> first_relation_input;
        // The multiply-adds of making it, once after the loop: the values of G on private unknowns.
        OpCount relation_landed_count = 0;
        // By unknown: 1 where the unknown is STRUCTURALLY DARK (nothing can ever put light on
        // it: dark.hpp), made once before the loop; the number of non-zeros that pass read and
        // of the dark entries and private unknowns.
        std::vector<char> dark;
        OpCount dark_edges = 0;
        long dark_entries = 0, dark_private = 0;
        // The flux through each of the four blocks of the definition at the solution (a channel
        // mean each): `block_ff` field in -> field out (the out-entries' value the cells' blocks and
        // tables give), `block_fr` field in -> rays out (what G and H send on as lines: the kept
        // share of every source at its solved flux), `block_rf` rays in -> field (the lamp end's S
        // and what the relation landed), `block_rr` rays in -> rays out, unmixed (the relation's
        // crossings; the frame adds the lamp end's). A block that is zero is seen at once.
        Real block_ff = 0.0, block_fr = 0.0, block_rf = 0.0, block_rr = 0.0;
        // By cell: the named products its callbacks made.
        std::vector<std::map<std::string, std::vector<Colour>>> products;
        FieldLedger ledger;
        // Rounds made (plain rounds; each is one application of T), and the
        // applications of T, of an APPLY-only pass and of the coarse level's
        // corrections made in all.
        int rounds = 0;
        long t_applications = 0, apply_passes = 0, corrections = 0;
        // Projected rounds still apply F; their H is replaced by PH.
        // Only full residual checks and publication send the fine H there.
        OpCount projections = 0, ph_terms = 0, projection_inputs = 0, representatives = 0;
        OpCount callback_rhs_calls = 0, coarse_h_calls = 0;
        // The coarse level: its block size (0 a face part, -2 none), its unknowns, and
        // the counts of its set-up and one correction, in values touched.
        int coarse_block = -2, coarse_unknowns = 0;
        OpCount coarse_build_count = 0, coarse_correction_count = 0;
        // The values of the coarse rows R T held.
        OpCount coarse_row_values = 0;
        // The values one application of T touches (F's nonzeros, the transport's, the
        // unknowns).
        OpCount t_count = 0;
        // Of those, the values of the relation G (zero without one).
        OpCount relation_count = 0;
        // The loop's two matrices in the storage mode they ran in (Operators::mode): the
        // values the cells' blocks (with G) store and the multiply-adds of one round of
        // them, and the same of the transport H.
        OpCount blocks_stored = 0, blocks_multiply_adds = 0;
        OpCount transport_stored = 0, transport_multiply_adds = 0;
        // The last plain round's change, relative to the solution's sum (the worst
        // channel): what the stop read.
        Real last_change = 0;
    };

}  // namespace bolt
