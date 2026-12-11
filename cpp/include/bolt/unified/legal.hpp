// The legality of a unified cell (docs/implementation.md 5.1), checked on the object
// alone, whatever made it: its operator is linear, non-negative, creates no light
// (every column of the field part sums to at most 1) and is reciprocal, all emission is
// in the source, and where it gives both parts its field part is the bin average of its
// ray part. Each property is one row of the report.
#pragma once

#include <string>
#include <vector>

#include "bolt/unified/build_field.hpp"

namespace bolt {

    struct LegalOptions {
        // How the field part as it stands was made: by in-entry the number of lines of
        // its column (a build's `rays`), or empty for a closed form (then only rounding
        // is allowed between its two sides of reciprocity).
        std::vector<int> field_rays;
        // By in-entry: the sampling error of the column's total weight (a build's
        // `column_se`), or empty for a closed form: a column may exceed 1 by this many
        // standard errors (below).
        std::vector<Colour> column_se;
        // The number of lines of the cell's source drawn to compare its field form with
        // (0: not compared).
        int source_lines = 0;
        // The counts of the build that a cell giving both parts is compared with.
        FieldBuildCounts build;
        // The relative tolerance the cell's LOW_RANK blocks were truncated at (0:
        // none). The rows non-negative, reciprocity and both parts are held to rounding
        // plus this (measured: the most negative value stays below it); the column sums
        // are not: a converted block has the SPARSE block's column sums.
        Real storage_tolerance = 0.0;
        // The number of standard errors a sampled quantity may stand from its truth.
        Real standard_errors = 0.0;
        // The most lines drawn over the in-entries that hold KEPT light to find a pass
        // or a ray line, where the probes at the entries' centres found none (the row
        // kept_block).
        long kept_witness_lines = 20000;
    };

    struct LegalRow {
        std::string name;
        bool ok = false;
        // The worst value of the row's measure and the bound it is held to.
        Real worst = 0.0, bound = 0.0;
        // What the numbers are, in words.
        std::string note;
    };

    struct LegalReport {
        std::vector<LegalRow> rows;
        bool ok() const {
            for (const LegalRow& r : rows) {
                if (!r.ok) {
                    return false;
                }
            }
            return true;
        }
    };

    // The row `regions` (section 3): the regions every face of the geometry declares lie
    // inside the face's polygon, overlap no area (one region with another, and the polygons
    // of one region with each other), each within numerics().piece_sliver of the area it is
    // held against (the allowance a share is dropped by). `worst` is the largest relative
    // excess, `bound` the allowance. A geometry that declares nothing is ok.
    LegalRow regions_row(const CellGeometry& geometry);

    // The rows, in order: non_negative, column_sums, reciprocity, linearity,
    // both_parts, emission_in_source, source_forms, kept_block, premise, regions. A row that
    // does not apply to the cell (no ray part, one part alone) is ok and says so in its
    // note.
    //
    // The sampling noise of a column's value T made of N lines whose weights lie in [0,
    // 1] is at most sqrt(p (1 - p) / N), p = (T N + 1) / (N + 2) (the variance of a
    // flux fraction of N independent lines; a stratified lattice has less); a
    // comparison involving sampled values is held to standard_errors times the root of
    // the sum of the variances, plus the rounding threshold times the values.
    LegalReport legal(const UnifiedCell& cell, const CellEntries& entries,
                      const LegalOptions& options);

}  // namespace bolt
