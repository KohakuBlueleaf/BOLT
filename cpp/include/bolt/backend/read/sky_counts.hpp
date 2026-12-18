// What the stage of the sky's certificates and the read counted of them (docs/implementation.md 7.3).
#pragma once

namespace bolt {

    // What the stage and the read counted of the proofs (docs/implementation.md 7.3).
    struct SkyCounts {
        // THE STAGE. Events and pairs entered; of the pairs entered, those with L or D, with H, with
        // both (nothing to ask), with L or D alone (the ramp is made), with H alone (the centre is made).
        long long events = 0, entered = 0, centre = 0, clear = 0, both = 0, centre_only = 0, clear_only = 0;
        // The groups (beam, cell, axis, sign) proven, those left to the queries as smaller than the
        // lattice's shorter side, and those refused (a map of several views or with an unlent cell or
        // no cell records, a line close to the plane's), the pairs left out of a proven group (a point
        // near a lattice cell's border or not ahead of the lattice).
        long long groups = 0, groups_small = 0, groups_refused = 0, pairs_left_out = 0;
        // The work: the first meetings read of the scan domains (depth reads), the edges with a possible
        // change, their rectangles, the cells of the prefix sums, the buckets and the planes tested.
        long long depth_reads = 0, edges = 0, rectangles = 0, prefix_cells = 0, buckets = 0, planes = 0;
        // The time of the stage, and of the walk to the first events (the beams entered included).
        long long stage_nanoseconds = 0, walk_nanoseconds = 0;
        // THE READ. The pairs asked of the look-up at an event by a sky beam (the per-patch list had
        // left them undecided), and of those the ones the bits answered: the centre, the ramp, both.
        long long asked = 0, asked_covered = 0, asked_centre = 0, asked_clear = 0, asked_both = 0;

        void add(const SkyCounts& o) {
            events += o.events;
            entered += o.entered;
            centre += o.centre;
            clear += o.clear;
            both += o.both;
            centre_only += o.centre_only;
            clear_only += o.clear_only;
            groups += o.groups;
            groups_small += o.groups_small;
            groups_refused += o.groups_refused;
            pairs_left_out += o.pairs_left_out;
            depth_reads += o.depth_reads;
            edges += o.edges;
            rectangles += o.rectangles;
            prefix_cells += o.prefix_cells;
            buckets += o.buckets;
            planes += o.planes;
            stage_nanoseconds += o.stage_nanoseconds;
            walk_nanoseconds += o.walk_nanoseconds;
            asked += o.asked;
            asked_covered += o.asked_covered;
            asked_centre += o.asked_centre;
            asked_clear += o.asked_clear;
            asked_both += o.asked_both;
        }
    };

}  // namespace bolt
