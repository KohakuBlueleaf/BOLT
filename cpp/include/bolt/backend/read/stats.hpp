// What a read counted (docs/implementation.md 7.1): the work of a picture, by kind.
#pragma once

#include <algorithm>
#include <vector>

namespace bolt {

    struct ReadStats {
        // Events met by camera lines (each draws the lattice of its field part) and by
        // the lines of a lattice (each draws one line).
        long camera_events = 0, reader_events = 0;
        // Lines of the lattices drawn at camera events.
        long lattice_lines = 0;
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
        // Answers asked in all, and by the lines that find the reader's own light.
        long steps = 0, bare_steps = 0;
        // The refused candidates by the cell whose in-entry they would have read: those
        // the direction term alone refuses (w D_dir > e L(p) in a channel) and the rest
        // (the position term).
        std::vector<long> refused_dir, refused_pos;
        // Paths cut by weight and by a count.
        long cut_by_weight = 0, cut_by_count = 0;

        static void add_to(std::vector<long>& a, const std::vector<long>& b) {
            a.resize(std::max(a.size(), b.size()), 0);
            for (std::size_t k = 0; k < b.size(); ++k) {
                a[k] += b[k];
            }
        }

        void add(const ReadStats& o) {
            add_to(refused_dir, o.refused_dir);
            add_to(refused_pos, o.refused_pos);
            camera_events += o.camera_events;
            reader_events += o.reader_events;
            lattice_lines += o.lattice_lines;
            reads += o.reads;
            refused += o.refused;
            unreadable += o.unreadable;
            table_reads += o.table_reads;
            row_reads += o.row_reads;
            connections += o.connections;
            blocked += o.blocked;
            steps += o.steps;
            bare_steps += o.bare_steps;
            cut_by_weight += o.cut_by_weight;
            cut_by_count += o.cut_by_count;
        }
    };

}  // namespace bolt
