// A glTF 2.0 file as bytes: its JSON, its buffers (a .bin beside it, a data URI or the
// BIN chunk of a .glb) and its accessors read out as numbers. Private to scene/.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bolt/scene/json.hpp"

namespace bolt {

    // An accessor's elements: `components` numbers an element, `values` count * components
    // of them, normalized integers mapped as the specification says.
    struct Accessed {
        int components = 0;
        std::vector<Real> values;
    };

    class GltfDocument {
    public:
        // Reads the .gltf or .glb at `path`; throws std::invalid_argument naming the
        // fault (a bad header, a missing buffer, a buffer shorter than it says).
        explicit GltfDocument(const std::string& path);

        const Json& root() const { return root_; }
        // The folder of the file (with its trailing '/'), for images beside it.
        const std::string& directory() const { return directory_; }

        // Whether accessor `index` has a sparse part (not read).
        bool is_sparse(int index) const;
        // The elements of accessor `index` as reals.
        Accessed read(int index) const;
        // The elements of a SCALAR accessor of integers (unsigned byte, short, int).
        std::vector<std::uint32_t> read_indices(int index) const;
        // The bytes of buffer view `index`.
        std::string view_bytes(int index) const;
        // The bytes a URI names: a data URI decoded, else the file beside the glTF.
        std::string uri_bytes(const std::string& uri) const;

    private:
        Json root_;
        std::string directory_;
        std::vector<std::string> buffers_;
    };

}  // namespace bolt
