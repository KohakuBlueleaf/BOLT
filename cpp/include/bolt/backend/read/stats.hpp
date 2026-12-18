// What a read counted (docs/implementation.md 7.1): the work of a picture, by kind.
#pragma once

#include <algorithm>
#include <vector>

#include "bolt/core/colour.hpp"
#include "bolt/backend/read/observation_cost.hpp"
#include "bolt/backend/read/own_shadow_counts.hpp"
#include "bolt/backend/read/sky_counts.hpp"
#include "bolt/core/real.hpp"

namespace bolt {

    struct ReadStats {
        OpCount projected = 0, projection_mac = 0, projection_response = 0;
        OpCount flight_hits = 0, flight_refused = 0, flight_lines = 0, flight_chain = 0;
        // Events met by camera lines (each draws the lattice of its field part) and by
        // the lines of a lattice (each draws one line).
        long camera_events = 0, reader_events = 0;
        // Lines of the lattices drawn at camera events.
        long lattice_lines = 0;
        long long angular_events = 0, angular_pilots = 0, angular_domains = 0, angular_lines = 0;
        long long angular_masses = 0, angular_splits = 0, angular_pairs = 0, angular_prepares = 0;
        long long angular_products = 0, angular_projected = 0, angular_edges = 0, angular_cuts = 0;
        // Dispatch counts, not candidate draws, cell visits or fragment lookups.
        long long primary_walks = 0, outgoing_walks = 0, bare_walks = 0;
        long long bin_visibility = 0, medium_probes = 0, area_draws = 0;
        long long read_launches() const {
            return primary_walks + outgoing_walks + bare_walks + connections + map_unsure + bin_visibility +
                   medium_probes;
        }
        // Reads of an in-entry (a line stopped there); candidates refused by the
        // boundary rule (the line went on as a ray); candidates with no in-entry that
        // holds the point.
        long reads = 0, refused = 0, unreadable = 0;
        // Camera lines that reached a cell with no ray part and read its out-field.
        long table_reads = 0;
        // Events whose row was taken (the cell's mode ROW) instead of the lattice.
        long row_reads = 0;
        // Connections made and those blocked (transmittance 0).
        long connections = 0, blocked = 0;
        // The broad part of a source sampled at an event: the draws, those that made a connection (walks of the
        // segment) and those of them blocked. Walks and blocks are counted in `connections` and `blocked` too.
        long broad_draws = 0, broad_walks = 0, broad_blocked = 0;
        // Answers asked in all, and by the lines that find the reader's own light.
        long steps = 0, bare_steps = 0;
        // The stretches of a line through the empty space between regions (each a segment of the line
        // with no region's answer): counted at the run's own and at the reader's own light's lines.
        long empty_stretches = 0;
        // The refused candidates by the cell whose in-entry they would have read: those
        // the direction term alone refuses (w D_dir > e L(p) in a channel) and the rest
        // (the position term).
        std::vector<long> refused_dir, refused_pos;
        // The answers of ray-only lines (a line that has read the field goes on as a ray
        // to find the never-mixed light along it), the reads whose ray-only line the short
        // cut left out, and by global entry the light those lines found (a channel sum, as
        // a share of the pixel): where never-mixed light lands.
        long tail_steps = 0, tail_skipped = 0;
        std::vector<Real> tail_light;
        // Paths cut by weight and by a count.
        long cut_by_weight = 0, cut_by_count = 0;
        long branch_trials = 0, branch_skips = 0;
        struct ShellWork {
            long long locate = 0, valid = 0, trials = 0, skipped = 0;
            void add(const ShellWork& w) {
                locate += w.locate;
                valid += w.valid;
                trials += w.trials;
                skipped += w.skipped;
            }
        } shell_in, shell_out;
        // Camera lines (and gather lines) a cell ended by its work budget (a line trapped in
        // glass, Answer::unresolved), counted: they read nothing beyond their end.
        long unresolved_lines = 0;
        // The flux of those lines: the sum, over the lines, of the pixel's share of the line times the weight it
        // still carried when the cell ended it (Answer::unresolved), a channel each: the picture's missing light is
        // this number times what the line would have found (the unresolved weight is not light).
        Colour unresolved_weight{};
        // The read by look-up (7.1): events of camera lines whose answer had a row and were read
        // by it (and the entries of those rows), events with no row that took the read by lines;
        // events that took the sources' emission term by the lamp end's maps (`arrival_map`, counted at the
        // look-up wherever the event is); camera lines that had no first meeting from the camera's map
        // and were walked from the camera; lines the sharp chains went on as; the maps' answers
        // (asked, seen, hidden, not sure and resolved by a line of the general path).
        long lookup_events = 0, fallback_events = 0, row_entries = 0;
        // Counts per primary sample, separate from event/row fallback.
        long observation_candidates = 0, observation_used = 0, observation_fallback = 0;
        ObservationQuery observation_query;
        // Camera samples, including subpixels. A pilot is work, not another observation.
        OpCount spatial_queries = 0, spatial_pilots = 0, spatial_field = 0, spatial_mixed = 0, spatial_rejected = 0;
        OpCount spatial_links = 0, spatial_nodes = 0, spatial_rotations = 0, spatial_operations = 0;
        long arrival_map = 0;
        // What the read could not read and did not say before: rows of answers that are not an event
        // (a medium's in-scatter along a segment) taken, row items whose product the solution does not
        // hold, camera or reader lines that reached a cell with no ray part at a point no out-entry holds,
        // and fragments whose run did not return an event at their own surface (never followed on).
        long segment_rows = 0, row_item_missing = 0, face_unheld = 0, gather_missed = 0;
        // Lines that ended on a cell with no ray part (or that gives the field only) with the read of its exit:
        // such a cell cannot be pushed through, its region is its visibility (implementation 7.1).
        long field_only_ends = 0;
        long walked_from_camera = 0, chain_lines = 0;
        long map_asked = 0, map_seen = 0, map_hidden = 0, map_unsure = 0;
        // Work of finite visibility independent of ray and map counts.
        long long support_triangles = 0, shadow_clip_edges = 0, support_bounds = 0;
        long long support_requests = 0, support_success = 0;
        long long area_proposals = 0, area_accepted = 0, area_splits = 0;
        // The per-patch list (7.2): the (event, pencil) pairs answered by the list of the receiver's
        // patch with no look-up (wholly lit, wholly in shadow), those with a change across the
        // patch (looked up), and the look-ups the lists' own making cost (a patch's probes, once).
        long patch_lit = 0, patch_shadow = 0, patch_mixed = 0, patch_probes = 0;
        long patch_unsure = 0;  // map-only classification, not a fallback dispatch
        // The edge ramp's reads of the map (7.2): the lattice cells read by its ring search of the nearest
        // change and by its integral over the footprint (the probes of the per-patch list included).
        long long edge_search_reads = 0, edge_area_reads = 0;
        // The sky's certificates (7.3): the stage's work and the pairs of the read they answered.
        SkyCounts sky;
        // The receiver's own shadows of a parallel beam (7.2).
        OwnShadowCounts own_shadow;
        // The not sure look-ups by reason (the order of Unsure in pencil/lookup.hpp).
        std::vector<long> map_reasons;
        // The gather (7.1): raster cells made (nodes x cells), fragments kept, fragment answers
        // (the rows read once a fragment: B), fragments that are not terminals (marked), events
        // gathered at, look-ups a node made at those events, lines the gather took by lines (a
        // line that lands on a marked fragment, or on nothing), and events whose cell could not
        // say its density (taken by lines).
        long long gather_tests = 0;  // Triangle/point tests, including discarded layers.
        long gather_raster_cells = 0, gather_fragments = 0, gather_answers = 0, gather_marked = 0, gather_events = 0,
             gather_lookups = 0, gather_fallback_lines = 0, gather_unknown = 0;
        // The gather at nodes on the visible patches (ReadOptions::nodes): nodes made (SPACE: each holds
        // the light of the next fragment along every direction of the lattice), the look-ups of the
        // fragments made for them, the pixels' events that took their gather by interpolation between the
        // nodes of their patch, and the events that could not (no patch, or a node of the cell is outside
        // the patch: they gather at their own point).
        long gather_nodes_made = 0, gather_node_lookups = 0, gather_node_events = 0, gather_node_misses = 0;
        // The forms of the gather (GatherForm): nodes cut (found by the detector, or shared by their edge),
        // nodes the form could not decide (given to lines), the lines sent inside cut nodes, and the look-ups
        // of the finer lattice's rasters.
        long gather_cut = 0, gather_undecided = 0, gather_sub_lines = 0, gather_fine_lookups = 0;
        // The medium's boxes as gather nodes (9.5, 9.3.1): boxes whose stored value was made (SPACE), the row items
        // of a segment that read a stored box value instead of the solution (PIXEL), and the node lines of a box
        // that landed on a marked fragment (taken as nothing).
        long box_made = 0, box_reads = 0, box_marked = 0;
        // The numbers stored for the boxes (SPACE: an isotropic box 3, a box of squares the lattice's nodes x 3), and
        // the evaluations of the medium's in-scatter along a gather line (PIXEL).
        long box_values = 0, scatter_evals = 0;
        // By cell: the events read by look-up, the events read by lines, the camera lines that
        // ended on the faces of a cell with no ray part (or that gives the field only).
        std::vector<long> lookup_by_cell, fallback_by_cell, face_by_cell;
        long long index_vertices = 0, index_boxes = 0, index_bytes = 0, box_tests = 0, box_skipped = 0;

        template <class T> static void add_to(std::vector<T>& a, const std::vector<T>& b) {
            a.resize(std::max(a.size(), b.size()), 0);
            for (std::size_t k = 0; k < b.size(); ++k) {
                a[k] += b[k];
            }
        }

        void add(const ReadStats& o) {
            projected += o.projected;
            projection_mac += o.projection_mac;
            projection_response += o.projection_response;
            flight_hits += o.flight_hits;
            flight_refused += o.flight_refused;
            flight_lines += o.flight_lines;
            flight_chain += o.flight_chain;
            tail_steps += o.tail_steps;
            tail_skipped += o.tail_skipped;
            add_to(tail_light, o.tail_light);
            add_to(refused_dir, o.refused_dir);
            add_to(refused_pos, o.refused_pos);
            camera_events += o.camera_events;
            reader_events += o.reader_events;
            lattice_lines += o.lattice_lines;
            angular_events += o.angular_events;
            angular_pilots += o.angular_pilots;
            angular_domains += o.angular_domains;
            angular_lines += o.angular_lines;
            angular_products += o.angular_products;
            angular_projected += o.angular_projected;
            angular_edges += o.angular_edges;
            angular_masses += o.angular_masses;
            angular_splits += o.angular_splits;
            angular_pairs += o.angular_pairs;
            angular_prepares += o.angular_prepares;
            angular_cuts += o.angular_cuts;
            reads += o.reads;
            refused += o.refused;
            unreadable += o.unreadable;
            table_reads += o.table_reads;
            row_reads += o.row_reads;
            connections += o.connections;
            blocked += o.blocked;
            broad_draws += o.broad_draws;
            broad_walks += o.broad_walks;
            broad_blocked += o.broad_blocked;
            steps += o.steps;
            bare_steps += o.bare_steps;
            empty_stretches += o.empty_stretches;
            shell_in.add(o.shell_in);
            shell_out.add(o.shell_out);
            branch_trials += o.branch_trials;
            branch_skips += o.branch_skips;
            cut_by_weight += o.cut_by_weight;
            cut_by_count += o.cut_by_count;
            unresolved_lines += o.unresolved_lines;
            unresolved_weight = unresolved_weight + o.unresolved_weight;
            lookup_events += o.lookup_events;
            fallback_events += o.fallback_events;
            observation_query.add(o.observation_query);
            spatial_queries += o.spatial_queries;
            spatial_pilots += o.spatial_pilots;
            spatial_field += o.spatial_field;
            spatial_mixed += o.spatial_mixed;
            spatial_rejected += o.spatial_rejected;
            spatial_links += o.spatial_links;
            spatial_nodes += o.spatial_nodes;
            spatial_rotations += o.spatial_rotations;
            spatial_operations += o.spatial_operations;
            observation_candidates += o.observation_candidates;
            observation_used += o.observation_used;
            observation_fallback += o.observation_fallback;
            row_entries += o.row_entries;
            arrival_map += o.arrival_map;
            segment_rows += o.segment_rows;
            row_item_missing += o.row_item_missing;
            face_unheld += o.face_unheld;
            field_only_ends += o.field_only_ends;
            gather_missed += o.gather_missed;
            walked_from_camera += o.walked_from_camera;
            chain_lines += o.chain_lines;
            primary_walks += o.primary_walks;
            outgoing_walks += o.outgoing_walks;
            bare_walks += o.bare_walks;
            area_draws += o.area_draws;
            bin_visibility += o.bin_visibility;
            medium_probes += o.medium_probes;
            support_triangles += o.support_triangles;
            support_bounds += o.support_bounds;
            index_vertices += o.index_vertices;
            index_boxes += o.index_boxes;
            index_bytes += o.index_bytes;
            box_tests += o.box_tests;
            box_skipped += o.box_skipped;
            support_requests += o.support_requests;
            support_success += o.support_success;
            area_proposals += o.area_proposals;
            area_accepted += o.area_accepted;
            area_splits += o.area_splits;
            shadow_clip_edges += o.shadow_clip_edges;
            map_asked += o.map_asked;
            patch_lit += o.patch_lit;
            patch_shadow += o.patch_shadow;
            patch_mixed += o.patch_mixed;
            patch_probes += o.patch_probes;
            patch_unsure += o.patch_unsure;
            edge_search_reads += o.edge_search_reads;
            edge_area_reads += o.edge_area_reads;
            sky.add(o.sky);
            own_shadow.add(o.own_shadow);
            map_seen += o.map_seen;
            map_hidden += o.map_hidden;
            map_unsure += o.map_unsure;
            add_to(map_reasons, o.map_reasons);
            gather_tests += o.gather_tests;
            gather_raster_cells += o.gather_raster_cells;
            gather_fragments += o.gather_fragments;
            gather_answers += o.gather_answers;
            gather_marked += o.gather_marked;
            gather_events += o.gather_events;
            gather_lookups += o.gather_lookups;
            gather_fallback_lines += o.gather_fallback_lines;
            gather_unknown += o.gather_unknown;
            box_made += o.box_made;
            box_reads += o.box_reads;
            box_marked += o.box_marked;
            box_values += o.box_values;
            scatter_evals += o.scatter_evals;
            gather_cut += o.gather_cut;
            gather_undecided += o.gather_undecided;
            gather_sub_lines += o.gather_sub_lines;
            gather_fine_lookups += o.gather_fine_lookups;
            gather_nodes_made += o.gather_nodes_made;
            gather_node_lookups += o.gather_node_lookups;
            gather_node_events += o.gather_node_events;
            gather_node_misses += o.gather_node_misses;
            add_to(lookup_by_cell, o.lookup_by_cell);
            add_to(fallback_by_cell, o.fallback_by_cell);
            add_to(face_by_cell, o.face_by_cell);
        }
    };

    // What one line of the read by look-up predicts of its own error (docs/implementation.md
    // 7.1), summed over its tree with the shares of its pixel: the first-order size of the
    // representation term of the look-ups (a channel each: `delta` signed, the reconstructed
    // read less the read of one value an entry; `span` not negative, the weights times the
    // largest difference between the neighbouring values a row combines) and whether any part
    // of the line was made by lines with a random number (a connection's lattice, a lattice
    // of reader lines, a draw of the chain), which is what the pixel's standard error
    // estimates.
    struct LookupTally {
        Colour delta{}, span{};
        // The parts of the value at camera events (for locating a deficit): the emission the answers
        // gave and the sources' emission term at pushed events (connections, maps); what is left of the
        // pixel is the field-carried part.
        Colour value{}, carried{}, row_sum{};
        bool random = false;
    };

}  // namespace bolt
