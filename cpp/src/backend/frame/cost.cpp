#include "bolt/backend/frame/cost.hpp"

namespace bolt {

    StageCost read_row(const ReadCost& read) {
        StageCost row;
        row.name = "read";
        row.lines = read.primary_lines + read.stats.lattice_lines;
        row.segments = read.stats.steps;
        row.seconds = read.seconds;
        row.note = "primary lines " + std::to_string(read.primary_lines) + ", lattice lines " +
                   std::to_string(read.stats.lattice_lines) + ", connections " +
                   std::to_string(read.stats.connections) + ", reads of the field " +
                   std::to_string(read.stats.reads);
        return row;
    }

    void print_cost_table(std::FILE* out, const FrameResult& frame, const ReadCost* read) {
        std::fprintf(out,
                     "%-16s %-7s %12s %12s %12s %12s %12s %10s %8s  %s\n", "stage", "when",
                     "lines", "segments", "mult-adds", "stored", "entries", "rounds", "seconds",
                     "note");
        const auto row = [&](const StageCost& c, const char* when) {
            std::fprintf(out,
                         "%-16s %-7s %12ld %12ld %12.4g %12.4g %12ld %10ld %8.2f  %s\n",
                         c.name.c_str(), when, c.lines, c.segments, c.multiply_adds,
                         c.stored_values, c.entries, c.rounds, c.seconds, c.note.c_str());
            if (c.channel.steps > 0) {
                // The row of the channels: the faces tested a line, over the cell-to-cell steps.
                const ChannelCounts& n = c.channel;
                std::fprintf(out,
                             "%-16s %-7s %12s %12s  faces tested a line %.3f over %ld steps "
                             "(shared %ld, listed %ld, sink %ld, no bundle %ld, fallbacks "
                             "%ld)\n",
                             "", "", "", "", n.faces_a_step(), n.steps, n.shared, n.listed,
                             n.stored_sink, n.no_bundle, n.fallbacks);
            }
            if (c.multiply_adds_per_round > 0.0) {
                std::fprintf(out, "%-16s %-7s %12s %12s %12.4g  (one round)\n", "", "", "", "",
                             c.multiply_adds_per_round);
                if (c.name == "loop" && frame.products.has(product::KEPT_RELATION)) {
                    const FieldSolution& s = frame.solution();
                    std::fprintf(out,
                                 "%-16s %-7s %12s %12s %12.4g  (of those, G's; the blocks' "
                                 "%.4g)\n", "", "", "", "", s.relation_count,
                                 s.t_count - s.relation_count);
                }
            }
        };
        for (const StageCost& c : frame.costs) {
            const bool is_loop = c.name == "loop";
            const bool frame_row = c.name == "assembly" || c.name == "builder" || c.name == "channels";
            row(c, frame_row ? "bind" : is_loop ? "loop" : c.when == When::BEFORE_LOOP ? "before" : "after");
        }
        if (read) {
            row(read_row(*read), "read");
        }
        std::fprintf(out, "total of the frame %.2f s\n", frame.seconds);
    }

}  // namespace bolt
