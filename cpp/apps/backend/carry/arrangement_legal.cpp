// The legality of every cell of a hand-written arrangement (docs/implementation.md
// 5.1, legal()): the cells as the arrangement gives them, on their own entries, each
// with the rows of legal() (non_negative, column_sums, reciprocity, linearity,
// both_parts, emission_in_source, premise rows). The empty space has no region and no
// entries: it is not asked. A cell declared illegal on purpose (the zero-field slab,
// whose premise is false) says so by its rows.
// Usage: arrangement_legal [--numerics=FILE] NAME  (exits with the number of cells
// that have a row that fails).
#include <cstdio>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/unified/legal.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv, {"NAME", 1, {}}, nullptr)) {
        return 2;
    }
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s NAME\n", argv[0]);
        return 2;
    }
    // The counts of this program: the cells' bins, the framework's builder for the
    // lines through a slab's empty box (finer than trace_handmade's, so that a column
    // is held to a noise that its line count really has), the builder the field part
    // is held to, and the number of standard errors a sampled quantity may stand from
    // its truth.
    ArrangementCounts counts;
    counts.n = 6;
    counts.K = 4;
    counts.passage = {8, 8, 64, 9};
    FieldBuildCounts build{4, 4, 64, 17};
    const Real standard_errors = 6.0;
    const Arrangement arrangement = make_arrangement(argv[1], 8, 8, counts);
    int failing = 0;
    for (std::size_t c = 0; c < arrangement.cells.size(); ++c) {
        const HandmadeCell& h = arrangement.cells[c];
        if (!h.cell.geometry.has_region()) {
            std::printf(
                "cell %zu: the empty space (no region, no entries): not asked\n", c);
            continue;
        }
        LegalOptions options;
        options.field_rays = h.field_rays;
        options.build = build;
        options.standard_errors = standard_errors;
        const LegalReport report = legal(h.cell, h.entries, options);
        std::printf("cell %zu (%d entries in, %d out): %s\n", c, h.entries.in_count(),
                    h.entries.out_count(), report.ok() ? "legal" : "NOT LEGAL");
        for (const LegalRow& row : report.rows) {
            std::printf("    %-20s %-6s worst %-10.4g bound %-10.4g %s\n",
                        row.name.c_str(), row.ok ? "ok" : "FAILS", row.worst,
                        row.bound, row.note.c_str());
        }
        failing += report.ok() ? 0 : 1;
    }
    std::printf("%s: %zu cells, %d not legal\n", argv[1], arrangement.cells.size(),
                failing);
    return failing;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
