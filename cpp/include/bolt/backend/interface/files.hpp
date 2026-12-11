// The interface's products as files (rule 0.5): interface.json (sizes and the index maps)
// and .npy arrays of the regions, faces' grids, parts, pieces, dropped pieces and entries;
// the hand-over as sparse triplets. The interface is read back from them alone.
#pragma once

#include <string>

#include "bolt/backend/interface/interface.hpp"

namespace bolt {

    // Write the interface and its hand-over (direction part by an m x m lattice) into the
    // folder `dir` (created).
    void write_interface(const Interface& itf, const std::string& scene_name, int m,
                         const std::string& dir);
    // Read an interface written by write_interface.
    Interface read_interface(const std::string& dir);

    // The numerical thresholds in force (numerics_text) as a JSON member "numerics": an
    // object of name: value, for a product's header (each line indented by two spaces,
    // ending with a comma).
    std::string numerics_json();

    // Sparse triplets as <prefix>_rows.npy, <prefix>_cols.npy (int32), <prefix>_vals.npy.
    void write_triplets(const Triplets& t, const std::string& dir, const std::string& prefix);

}  // namespace bolt
