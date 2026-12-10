// The content guard (rule 0.7): every primitive test and every material read calls
// touch(); a cell's code runs inside a CellScope, so an access counted outside any
// scope was made by code outside the cells.
#pragma once

#include <cstdint>

namespace bolt::guard {

    // Marks the code of a cell for its lifetime (nests).
    struct CellScope {
        CellScope();
        ~CellScope();
        CellScope(const CellScope&) = delete;
        CellScope& operator=(const CellScope&) = delete;
    };

    // One primitive test or one material read.
    void touch();

    // Adds this thread's counts to the totals; call at the end of every parallel
    // region.
    void flush();

    // The totals flushed so far, and their reset.
    std::uint64_t inside();
    std::uint64_t outside();
    void reset();

}  // namespace bolt::guard
