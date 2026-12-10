// The solution held against light particles entry by entry (docs/implementation.md 8).
// Usage: field_truth SCENE n K l_p l_d m q lamp_p lamp_d PER_BATCH BATCHES [FIRST_BATCH]
// (reads the lamp end and the solution written by solve_field).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/field/store.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/solve/truth.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    if (argc != 12 && argc != 13) {
        std::fprintf(stderr,
                     "usage: %s SCENE n K l_p l_d m q lamp_p lamp_d PER_BATCH BATCHES "
                     "[FIRST_BATCH]\n",
                     argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[2]), K = std::atoi(argv[3]);
    const int l_p = std::atoi(argv[4]), l_d = std::atoi(argv[5]);
    const int m = std::atoi(argv[6]), q = std::atoi(argv[7]);
    const int lamp_p = std::atoi(argv[8]), lamp_d = std::atoi(argv[9]);
    const long per_batch = std::atol(argv[10]);
    const int batches = std::atoi(argv[11]);
    const int first = argc == 13 ? std::atoi(argv[12]) : 0;
    const Scene scene = scene_by_name(argv[1], 16, 9);
    const auto t0 = std::chrono::steady_clock::now();
    const Interface itf = build_interface(scene, n, K);
    const std::string dir = solve_dir(field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d), m,
                                      q, lamp_p, lamp_d);
    const Solution s = load_solution(dir);
    const LampEnd le = load_lamp_end(dir);
    const ParticleCounts c = count_particles(scene, itf, per_batch, batches, first);
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("field_truth %s n %d K %d l_p %d l_d %d m %d q %d lamp %dx%d:\n",
                scene.name.c_str(), n, K, l_p, l_d, m, q, lamp_p, lamp_d);
    report_against_particles(itf, le.S, s, c, true);
    std::printf("  %.1f s\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
