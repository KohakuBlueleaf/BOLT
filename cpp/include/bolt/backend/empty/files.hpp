// The empty table's products as files (rule 0.5): empty.json (q and the index maps) and the
// table as sparse triplets empty_rows, empty_cols, empty_vals; empty_sink and empty_lost by
// entry.
#pragma once

#include <string>

#include "bolt/backend/empty/table.hpp"

namespace bolt {

    void write_empty_table(const EmptyTable& t, const Interface& itf, const std::string& dir);

}  // namespace bolt
