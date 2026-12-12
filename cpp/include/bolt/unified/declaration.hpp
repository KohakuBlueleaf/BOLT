// The declaration of a unified cell (docs/implementation.md 5.1): which parts it gives,
// on what premise, at what cost.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "bolt/core/real.hpp"

namespace bolt {

    // Which parts the cell gives: both, the field only or the rays only.
    enum class Gives { BOTH, FIELD_ONLY, RAYS_ONLY };

    // The carrier of its source the cell asks for (formulation 9.1: the split of the source into
    // `s_R` and `s_F` is the cell's): NO_PREFERENCE (the frame's rule: a source that has a field
    // form is carried by it, as a lamp is in the field: an area lamp, the sky; one with only a ray
    // form by lines), FIELD (the field form is the cell's own `e`: laid at once, no line drawn),
    // RAYS (the ray form, lines and pencils, whatever the field form), or PARTS (the field form
    // and the ray form are two PARTS of the cell's light, not two forms of one light: the sky
    // beside a sun; the field part is laid at once and the ray part is lines, and no light is in
    // both: the cell's ray part alone is its narrow sources: `toward_rays`, `emit_rays` and
    // `rays_power`, the pencils that are not `in_field` and `emit_rest` for the narrow sources that
    // declare none; `emit`, `toward` and `bounds.power` hold the whole source, the field part
    // included, and the lamp end never draws that).
    enum class SourceAsks { NO_PREFERENCE, FIELD, RAYS, PARTS };

    // What a row or an event may cost.
    struct Costs {
        // The most entries of a row (the most nonzero values of a column or row of the
        // field part); 0 when not declared.
        int max_row_entries = 0;
        // The most lines of an event; 0 when not declared.
        int max_event_lines = 0;
        // The lines an entry of its field part was made with, for a cell that makes its own
        // (`express`) by lines or says how exact it is by a count of them; 0 when it does not
        // say (a cell the framework's builder builds: the builder's own count of the column is
        // used). The lamp end's count of lines a lit entry takes it.
        int lines_a_entry = 0;
    };

    struct Declaration {
        // Equal for cells whose operators are the same in their own frames (set by the
        // kind); 0: the cell is its own (the field part's cache does not share it).
        std::uint64_t content = 0;
        Gives gives = Gives::BOTH;
        // The carrier of its source the cell asks for.
        SourceAsks source = SourceAsks::NO_PREFERENCE;
        // For one part alone: the premise (the part left out is zero or small), in
        // words.
        std::string premise;
        // The test that measures the premise, in words.
        std::string premise_test;
        // For a cell that gives the field only: the size of what a ray part would add
        // that the premise allows (the largest column sum, relative to 1; 0: zero), and
        // the test itself: it returns the size measured. legal() evaluates it. (A cell
        // that gives the rays only has nothing to bound: the framework builds the field
        // part.)
        Real premise_bound = 0.0;
        std::function<Real()> premise_measure;
        Costs costs;
    };

}  // namespace bolt
