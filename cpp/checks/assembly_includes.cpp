// Check (docs/implementation.md 5, the back end's first stages): the faces' assembly, the
// empty space's table, the solve and the lamp side on unified cells read no scene and no
// cell of the front end. No source file of interface/, empty/, assembly/, fieldsolve/,
// lampside/ or readout/ (include/ and src/) includes a header of scene/ or cells/, directly or
// through the headers it includes.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    bolt::numerics_from_args(argc, argv);
    const fs::path root = BOLT_SOURCE_DIR;
    const std::regex quoted("^\\s*#\\s*include\\s*\"(bolt/[^\"]+)\"");
    long files = 0, reached = 0, faults = 0;
    for (const char* folder : {"interface", "empty", "assembly", "fieldsolve", "lampside", "readout"}) {
        std::vector<fs::path> todo;
        for (const char* top : {"include/bolt", "src"}) {
            for (const auto& entry : fs::directory_iterator(root / top / folder)) {
                if (entry.is_regular_file()) {
                    todo.push_back(entry.path());
                }
            }
        }
        for (const fs::path& start : todo) {
            ++files;
            // The headers reached from this file, each once.
            std::set<std::string> seen;
            std::vector<fs::path> stack{start};
            while (!stack.empty()) {
                const fs::path file = stack.back();
                stack.pop_back();
                std::ifstream in(file);
                std::string line;
                while (std::getline(in, line)) {
                    std::smatch m;
                    if (!std::regex_search(line, m, quoted)) {
                        continue;
                    }
                    const std::string header = m[1];
                    if (!seen.insert(header).second) {
                        continue;
                    }
                    ++reached;
                    if (header.rfind("bolt/scene/", 0) == 0 || header.rfind("bolt/cells/", 0) == 0 ||
                        header.rfind("bolt/solve/", 0) == 0 || header.rfind("bolt/field/", 0) == 0 ||
                        header.rfind("bolt/read/", 0) == 0) {
                        ++faults;
                        std::printf("  %s reaches %s\n",
                                    fs::relative(start, root).generic_string().c_str(),
                                    header.c_str());
                    }
                    stack.push_back(root / "include" / header);
                }
            }
        }
    }
    const bool ok = files > 0 && faults == 0;
    std::printf("files of interface/, empty/, assembly/, fieldsolve/, lampside/ and readout/: %ld, includes "
                "followed: %ld, reaching scene/, cells/, solve/, field/ or read/: %ld  %s\n",
                files, reached, faults, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
