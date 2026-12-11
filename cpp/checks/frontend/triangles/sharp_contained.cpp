// Check: nothing outside cells/ learns what a mirror is (docs/implementation.md 11): no
// source file under src/, include/ or apps/ outside a cells/ or scene/ folder names it
// (the whole words "mirror" or "mirrors", any case). The cells answer every line by its
// passage.
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>

#include "bolt/core/numerics.hpp"

int main(int argc, char** argv) {
    bolt::numerics_from_args(argc, argv);
    (void)argv;
    namespace fs = std::filesystem;
    const fs::path root = BOLT_SOURCE_DIR;
    const std::regex word("\\bmirrors?\\b", std::regex::icase);
    long files = 0, naming = 0;
    for (const char* top : {"src", "include", "apps"}) {
        for (const auto& entry : fs::recursive_directory_iterator(root / top)) {
            const fs::path ext = entry.path().extension();
            if (!entry.is_regular_file() || (ext != ".cpp" && ext != ".hpp")) {
                continue;
            }
            const std::string path = entry.path().generic_string();
            if (path.find("/frontend/") != std::string::npos ||
                path.find("/scene/") != std::string::npos) {
                continue;
            }
            ++files;
            std::ifstream in(entry.path());
            std::string line;
            int number = 0;
            while (std::getline(in, line)) {
                ++number;
                if (std::regex_search(line, word)) {
                    ++naming;
                    std::printf(
                        "  %s:%d names the mirror\n",
                        fs::relative(entry.path(), root).generic_string().c_str(),
                        number);
                }
            }
        }
    }
    const bool ok = files > 0 && naming == 0;
    std::printf(
        "source files outside cells/ and scene/: %ld; lines naming the mirror: %ld  "
        "%s\n",
        files, naming, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
