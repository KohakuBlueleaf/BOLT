#include "bolt/backend/empty/files.hpp"

#include <filesystem>
#include <fstream>

#include "bolt/backend/interface/files.hpp"
#include "bolt/io/npy.hpp"

namespace bolt {

    void write_empty_table(const EmptyTable& t, const Interface& itf, const std::string& dir) {
        std::filesystem::create_directories(dir);
        write_triplets(t.G, dir, "empty");
        write_npy(dir + "/empty_sink.npy", t.sink);
        write_npy(dir + "/empty_lost.npy", t.lost);
        std::ofstream j(dir + "/empty.json");
        j << "{\n"
          << "  \"q\": " << t.q << ",\n"
          << "  \"s\": " << t.s << ",\n"
          << "  \"c\": " << t.c << ",\n"
          << "  \"rings\": " << t.rings << ",\n"
          << "  \"entries\": " << itf.entry_count() << ",\n"
          << "  \"values\": " << t.G.vals.size() << ",\n"
          << numerics_json()
          << "  \"index\": {\n"
          << "    \"empty\": \"G: rows in-entries, cols out-entries of exposed parts, vals the "
             "share of the out-entry's flux; entries as in the interface's interface.json\",\n"
          << "    \"empty_sink\": \"by entry: the share of an out-entry that meets nothing\",\n"
          << "    \"empty_lost\": \"by entry: the share landing where no entry is (rounding)\"\n"
          << "  }\n"
          << "}\n";
    }

}  // namespace bolt
