// interface_dump SCENE n K [m] [OUT]: the scene's interface (each cell given the count n,
// K x K squares, the hand-over's direction part by an m x m lattice, m = 32 when not given)
// written to OUT/SCENE/n<n>_K<K>/interface (OUT = the build's cpp/out when not given).
#include <chrono>
#include <cstdio>
#include <string>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/backend/interface/files.hpp"
#include "bolt/scene/scenes.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE n K [m] [OUT]", 5, {}}, nullptr)) {
        return 2;
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: interface_dump SCENE n K [m] [OUT]\n");
        return 2;
    }
    const std::string name = argv[1];
    const int n = std::stoi(argv[2]), K = std::stoi(argv[3]);
    const int m = argc > 4 ? std::stoi(argv[4]) : 32;
    const std::string out = argc > 5 ? argv[5] : BOLT_OUT_DIR;
    const std::string dir = out + "/" + name + "/n" + std::to_string(n) + "_K" + std::to_string(K) +
                            "/interface";
    const auto t0 = std::chrono::steady_clock::now();
    const Scene scene = scene_by_name(name, 16, 16);
    const Interface itf = build_interface(scene, n, K);
    const auto t1 = std::chrono::steady_clock::now();
    write_interface(itf, name, m, dir);
    const auto t2 = std::chrono::steady_clock::now();
    Real dropped = 0.0;
    for (const DroppedPiece& d : itf.dropped) {
        dropped += d.area;
    }
    int shared = 0;
    for (const Part& p : itf.parts) {
        shared += p.shared ? 1 : 0;
    }
    std::printf("%s n %d K %d: regions %zu, parts %zu (%d shared), pieces %zu, dropped %zu "
                "(area %.3e), entries %d; build %.3f s, hand-over and files %.3f s -> %s\n",
                name.c_str(), n, K, itf.regions.size(), itf.parts.size(), shared,
                itf.pieces.size(), itf.dropped.size(), dropped, itf.entry_count(),
                std::chrono::duration<Real>(t1 - t0).count(),
                std::chrono::duration<Real>(t2 - t1).count(), dir.c_str());
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
