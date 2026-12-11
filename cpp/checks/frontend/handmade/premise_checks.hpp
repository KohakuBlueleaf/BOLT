// Check of check_handmade: the premise of a cell that gives one part.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_premise(Fixture& f) {
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] HandmadeCell& field = f.field;
        [[maybe_unused]] HandmadeCell& mirror = f.mirror;
        [[maybe_unused]] const FieldBuildCounts& build = f.build;

        // --- the premise of a cell that gives one part ---
        std::printf("the premise\n");
        {
            HandmadeCell zero = zero_field_slab(HALF, N, K, SURFACE, RHO);
            LegalOptions o;
            o.build = build;
            o.standard_errors = STANDARD_ERRORS;
            const LegalReport r = legal(zero.cell, zero.entries, o);
            bool premise_refused = false;
            for (const LegalRow& row : r.rows) {
                if (row.name == "premise") {
                    premise_refused = !row.ok;
                    std::printf(
                        "    premise: %s, measured %.4f against the bound %.4f: %s\n",
                        row.ok ? "ok" : "REFUSED", row.worst, row.bound,
                        row.note.c_str());
                }
            }
            expect(premise_refused, "a field part declared zero with a false premise "
                                    "is refused by legal()");
            std::printf("  declaration: %s\n", zero.cell.declaration.premise.c_str());
            // A field-only cell with no test: the bound is recorded and the row says it
            // was not evaluated (and passes).
            HandmadeCell untested = field;
            untested.cell.declaration.premise_measure = nullptr;
            const LegalReport u =
                legal(untested.cell, untested.entries, options_of_build(build));
            bool recorded = false;
            for (const LegalRow& row : u.rows) {
                recorded =
                    recorded || (row.name == "premise" && row.ok &&
                                 row.note.find("not evaluated") != std::string::npos);
            }
            expect(recorded,
                   "field only with no test: the bound is recorded, 'not evaluated'");
            check_legal("field only, premise holds (the diffuse slab without rays)",
                        field, build);
            check_legal("rays only (the mirror slab): nothing to bound", mirror, build);
        }
    }

}  // namespace handmade_check
