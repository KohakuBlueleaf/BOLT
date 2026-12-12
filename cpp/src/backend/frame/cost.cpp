#include "bolt/backend/frame/cost.hpp"

#include <cinttypes>
#include <string>

namespace bolt {

    StageCost read_row(const ReadCost& read) {
        const ReadStats& s = read.stats;
        StageCost row;
        row.name = "read";
        row.lines = read.primary_lines + s.lattice_lines + s.connections;
        row.segments = s.steps;
        row.events = s.camera_events + s.reader_events;
        row.draws = s.lattice_lines + s.reader_events;
        row.matrices.push_back(
            {"reads of the field (in-entries, out-fields, rows)", 0, 0,
             static_cast<OpCount>(s.reads + s.table_reads + s.row_reads)});
        row.seconds = read.seconds;
        row.note = "primary lines " + std::to_string(read.primary_lines) + ", lattice lines " +
                   std::to_string(s.lattice_lines) + ", connections " +
                   std::to_string(s.connections) + " (blocked " + std::to_string(s.blocked) +
                   "), refused " + std::to_string(s.refused);
        settle_cost(row);
        return row;
    }

    void settle_cost(StageCost& c) {
        const ChannelCounts& n = c.channel;
        if (n.faces_tested + n.live_faces_tested > 0) {
            c.geometric.push_back({"faces tested by the lines' steps (channels)",
                                   static_cast<OpCount>(n.faces_tested + n.live_faces_tested)});
        }
        if (!c.matrices.empty()) {
            c.multiply_adds = 0;
            for (const MatrixCount& m : c.matrices) {
                c.multiply_adds += m.total();
            }
        }
        if (!c.stored.empty()) {
            c.stored_values = 0;
            for (const NamedCount& h : c.stored) {
                c.stored_values += h.count;
            }
        }
    }

    namespace {

        // The sums of rows, by class; the geometric operations by unit in the order met.
        struct Totals {
            OpCount lines = 0, segments = 0, events = 0, draws = 0;
            OpCount geometric = 0, multiply_adds = 0, stored = 0;
            Real seconds = 0.0;
            std::vector<NamedCount> by_unit;

            void add(const StageCost& c) {
                lines += c.lines;
                segments += c.segments;
                events += c.events;
                draws += c.draws;
                geometric += c.geometric_total();
                multiply_adds += c.multiply_adds;
                stored += c.stored_values;
                seconds += c.seconds;
                for (const NamedCount& g : c.geometric) {
                    by_unit.push_back({c.name + ": " + g.name, g.count});
                }
            }
        };

        // A count is printed whole, every digit.
        constexpr const char* HEAD =
            "%-16s %-7s %12s %12s %12s %12s %14s %14s %12s %10s %7s %8s  %s\n";
        constexpr const char* SUB = "%-16s %-7s   ";
        constexpr const char* COUNTS =
            "%-16s %-7s %12" PRId64 " %12" PRId64 " %12" PRId64 " %12" PRId64 " %14" PRId64
            " %14" PRId64 " %12" PRId64;

        void print_row(std::FILE* out, const StageCost& c, const char* when) {
            std::fprintf(out, COUNTS, c.name.c_str(), when, c.lines, c.segments, c.events,
                         c.draws, c.geometric_total(), c.multiply_adds, c.stored_values);
            std::fprintf(out, " %10" PRId64 " %7" PRId64 " %8.2f  %s\n", c.entries, c.rounds,
                         c.seconds, c.note.c_str());
            if (!c.geometric.empty()) {
                std::fprintf(out, SUB, "", "");
                std::fprintf(out, "geometric:");
                for (std::size_t k = 0; k < c.geometric.size(); ++k) {
                    std::fprintf(out, "%s %s %" PRId64, k ? "," : "", c.geometric[k].name.c_str(),
                                 c.geometric[k].count);
                }
                std::fprintf(out, "\n");
            }
            for (const MatrixCount& m : c.matrices) {
                std::fprintf(out, SUB, "", "");
                std::fprintf(out, "mult-adds of %s: ", m.matrix.c_str());
                if (m.applications > 0) {
                    std::fprintf(out, "%" PRId64 " a round x %" PRId64 " + ", m.per_round,
                                 m.applications);
                }
                std::fprintf(out, "%" PRId64 " once = %" PRId64 "\n", m.once, m.total());
            }
            if (!c.stored.empty()) {
                std::fprintf(out, SUB, "", "");
                std::fprintf(out, "stored:");
                for (std::size_t k = 0; k < c.stored.size(); ++k) {
                    std::fprintf(out, "%s %s %" PRId64, k ? "," : "", c.stored[k].name.c_str(),
                                 c.stored[k].count);
                }
                std::fprintf(out, "\n");
            }
            if (c.channel.steps > 0) {
                // The channels: the faces tested a line, over the cell-to-cell steps.
                const ChannelCounts& n = c.channel;
                std::fprintf(out, SUB, "", "");
                std::fprintf(out,
                             "faces tested a step %.3f over %ld steps (shared %ld, listed %ld, "
                             "sink %ld, no bundle %ld, fallbacks %ld)\n",
                             n.faces_a_step(), n.steps, n.shared, n.listed, n.stored_sink,
                             n.no_bundle, n.fallbacks);
            }
        }

        void print_totals(std::FILE* out, const char* name, const Totals& t) {
            std::fprintf(out, COUNTS, name, "", t.lines, t.segments, t.events, t.draws,
                         t.geometric, t.multiply_adds, t.stored);
            std::fprintf(out, " %10s %7s %8.2f\n", "", "", t.seconds);
        }

    }  // namespace

    void print_cost_table(std::FILE* out, const FrameResult& frame, const ReadCost* read) {
        std::fprintf(out, HEAD, "stage", "when", "lines", "segments", "events", "draws",
                     "geometric", "mult-adds", "stored", "entries", "rounds", "seconds", "note");
        Totals totals;
        for (const StageCost& c : frame.costs) {
            const bool is_loop = c.name == "loop";
            const bool frame_row = c.name == "assembly" || c.name == "builder" || c.name == "channels";
            print_row(out, c, frame_row ? "bind" : is_loop ? "loop" : c.when == When::BEFORE_LOOP ? "before" : "after");
            totals.add(c);
        }
        print_totals(out, "frame total", totals);
        if (!totals.by_unit.empty()) {
            std::fprintf(out, SUB, "", "");
            std::fprintf(out, "geometric by unit:");
            for (std::size_t k = 0; k < totals.by_unit.size(); ++k) {
                std::fprintf(out, "%s %s %" PRId64, k ? ";" : "", totals.by_unit[k].name.c_str(),
                             totals.by_unit[k].count);
            }
            std::fprintf(out, "\n");
        }
        if (read) {
            const StageCost r = read_row(*read);
            print_row(out, r, "read");
            totals.add(r);
            print_totals(out, "with the read", totals);
        }
        std::fprintf(out, "total of the frame %.2f s\n", frame.seconds);
    }

}  // namespace bolt
