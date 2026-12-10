// The declaration of a unified cell (docs/implementation.md 5.1): which parts it gives,
// on what premise, at what cost.
#pragma once

#include <cstdint>
#include <string>

namespace bolt {

    // Which parts the cell gives: both, the field only or the rays only.
    enum class Gives { BOTH, FIELD_ONLY, RAYS_ONLY };

    // What a row or an event may cost.
    struct Costs {
        // The most entries of a row (the most nonzero values of a column or row of the
        // field part); 0 when not declared.
        int max_row_entries = 0;
        // The most lines of an event; 0 when not declared.
        int max_event_lines = 0;
    };

    struct Declaration {
        // Equal for cells whose operators are the same in their own frames (set by the
        // kind); 0: the cell is its own (the field part's cache does not share it).
        std::uint64_t content = 0;
        Gives gives = Gives::BOTH;
        // For one part alone: the premise (the part left out is zero or small), in
        // words.
        std::string premise;
        // The test that measures the premise, in words.
        std::string premise_test;
        Costs costs;
    };

}  // namespace bolt
