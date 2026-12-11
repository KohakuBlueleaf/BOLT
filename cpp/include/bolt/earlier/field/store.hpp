// The field stage's files (docs/implementation.md 0.5): a field form, a solution, read
// back by the stages after it. Every array is a .npy of doubles; a directory holds one
// product and a header.json of its sizes.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "bolt/earlier/field/field_form.hpp"

namespace bolt {

    // By entry, three channels: written as (entries, 3), read back.
    void write_colours(const std::string& path, const std::vector<Colour>& v);
    std::vector<Colour> read_colours(const std::string& path);

    // A field form in the directory dir (made if missing) and read back.
    void save_field_form(const std::string& dir, const FieldForm& ff, int entries);
    FieldForm load_field_form(const std::string& dir);

    // The directory of a scene's field stage for its counts, under the output directory.
    std::string field_dir(const std::string& out, const std::string& scene, int n, int K,
                          int l_p, int l_d);

    // The ordered leaf splits of a refined interface (6.3) as (splits, 7) int32, a row
    // (cell, face, iu, iv, level, x, y); and read back (throws on another shape).
    void write_splits(const std::string& path, const std::vector<LeafSplit>& splits);
    std::vector<LeafSplit> read_splits(const std::string& path);

    // The option --splits=FILE of the stages' programs, taken out of argv (argc lowered) so
    // the arguments after it are counted as without it: the splits read from FILE, and the
    // tag a refined product's directory and pictures add to their names, "_splits-<FILE's
    // name without .npy>" ("" and no splits when the option is not given).
    struct SplitsOption {
        std::string tag;
        std::vector<LeafSplit> splits;
    };
    SplitsOption take_splits_option(int& argc, char** argv);

}  // namespace bolt
