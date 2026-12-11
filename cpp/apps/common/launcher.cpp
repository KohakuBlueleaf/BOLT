// The launcher of a program (docs/implementation.md 0.1): reads --dtype=fp64|fp32 from
// its arguments (default fp64), removes it and runs the sibling binary of that type
// (NAME.fp64 or NAME.fp32, next to this one) with the rest. One source for every
// program; the program's name is BOLT_APP_NAME.
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string dtype = "fp64";
    std::vector<char*> rest;
    rest.push_back(nullptr);  // the program's own path, set below
    const std::string flag = "--dtype=";
    for (int k = 1; k < argc; ++k) {
        if (std::strncmp(argv[k], flag.c_str(), flag.size()) == 0) {
            dtype = argv[k] + flag.size();
        } else {
            rest.push_back(argv[k]);
        }
    }
    if (dtype != "fp64" && dtype != "fp32") {
        std::fprintf(stderr, "%s: --dtype=%s is not a type; the types are fp64 and fp32\n",
                     BOLT_APP_NAME, dtype.c_str());
        return 2;
    }
    std::error_code ec;
    const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) {
        std::fprintf(stderr, "%s: cannot find its own path: %s\n", BOLT_APP_NAME,
                     ec.message().c_str());
        return 2;
    }
    const std::string sibling =
        (self.parent_path() / (std::string(BOLT_APP_NAME) + "." + dtype)).string();
    if (!std::filesystem::exists(sibling)) {
        std::fprintf(stderr, "%s: there is no %s build of this program (yet)\n",
                     BOLT_APP_NAME, dtype.c_str());
        return 2;
    }
    rest[0] = const_cast<char*>(sibling.c_str());
    rest.push_back(nullptr);
    execv(sibling.c_str(), rest.data());
    std::fprintf(stderr, "%s: cannot run %s: %s\n", BOLT_APP_NAME, sibling.c_str(),
                 std::strerror(errno));
    return 2;
}
