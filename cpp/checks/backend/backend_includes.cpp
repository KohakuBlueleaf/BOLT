// Check (docs/implementation.md 5, the back end): the back end reads nothing of the front
// end. No source file of include/bolt/backend/, src/backend/ or unified/ (include/ and
// src/) includes a header of frontend/, scene/, material/ or pathtracer/, directly or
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
    const char* forbidden[] = {"bolt/frontend/", "bolt/scene/", "bolt/material/",
                               "bolt/pathtracer/"};
    long files = 0, reached = 0, faults = 0;
    std::vector<fs::path> todo;
    for (const char* folder : {"include/bolt/backend", "src/backend", "include/bolt/unified",
                               "src/unified"}) {
        if (!fs::is_directory(root / folder)) {
            continue;
        }
        for (const auto& entry : fs::recursive_directory_iterator(root / folder)) {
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
                for (const char* prefix : forbidden) {
                    if (header.rfind(prefix, 0) == 0) {
                        ++faults;
                        std::printf("  %s reaches %s\n",
                                    fs::relative(start, root).generic_string().c_str(),
                                    header.c_str());
                        break;
                    }
                }
                stack.push_back(root / "include" / header);
            }
        }
    }
    const bool ok = files > 0 && faults == 0;
    std::printf("files of backend/ and unified/: %ld, includes followed: %ld, reaching "
                "frontend/, scene/, material/ or pathtracer/: %ld  %s\n",
                files, reached, faults, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
