// The solution held against light particles entry by entry (docs/implementation.md 8).
// Usage: field_truth SCENE n K l_p l_d m q lamp_p lamp_d env_p env_d SOURCE [ref=FILE],
// SOURCE lamps or environment (reads the lamp end and the solution written by solve_field;
// u and xu are held only where all the light is of that source). The particles are read from
// the scene's reference store (made once by reference_store SCENE OUT; ref is the file, or
// the folder holding it under the scene's name, or the folder in the environment
// BOLT_REFERENCE).
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <string>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/field/store.hpp"
#include "bolt/earlier/read/reference_scene.hpp"
#include "bolt/earlier/read/reference_store.hpp"
#include "bolt/earlier/solve/truth.hpp"

using namespace bolt;

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::string ref;
    for (int k = 1; k < argc;) {
        if (std::string(argv[k]).rfind("ref=", 0) == 0) {
            ref = std::string(argv[k]).substr(4);
            for (int j = k; j + 1 < argc; ++j) {
                argv[j] = argv[j + 1];
            }
            argc -= 1;
        } else {
            ++k;
        }
    }
    if (argc != 13) {
        std::fprintf(stderr,
                     "usage: %s SCENE n K l_p l_d m q lamp_p lamp_d env_p env_d SOURCE "
                     "[ref=FILE]\n",
                     argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[2]), K = std::atoi(argv[3]);
    const int l_p = std::atoi(argv[4]), l_d = std::atoi(argv[5]);
    const int m = std::atoi(argv[6]), q = std::atoi(argv[7]);
    const int lamp_p = std::atoi(argv[8]), lamp_d = std::atoi(argv[9]);
    const int env_p = std::atoi(argv[10]), env_d = std::atoi(argv[11]);
    const std::string source = argv[12];
    const Scene scene = reference_scene(argv[1]);
    const auto t0 = std::chrono::steady_clock::now();
    const Interface itf = build_interface(scene, n, K);
    const std::string dir = solve_dir(field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d), m,
                                      q, lamp_p, lamp_d, env_p, env_d);
    const Solution s = load_solution(dir);
    const LampEnd le = load_lamp_end(dir);
    const bool env = source == "environment";
    if (!env && source != "lamps") {
        std::fprintf(stderr, "SOURCE is lamps or environment\n");
        return 2;
    }
    const ReferenceReader store(reference_path(ref, argv[1]));
    store.require_scene(scene);
    const ParticleCounts c =
        count_particles_from_store(store, itf, env ? Particles::ENVIRONMENT : Particles::LAMPS);
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("field_truth %s n %d K %d l_p %d l_d %d m %d q %d lamp %dx%d env %dx%d, "
                "particles of the %s:\n",
                scene.name.c_str(), n, K, l_p, l_d, m, q, lamp_p, lamp_d, env_p, env_d,
                source.c_str());
    // A source's particles hold that source's part of S, and u and xu only where the
    // scene has no other source.
    std::vector<Colour> S_part(le.S.size());
    for (std::size_t e = 0; e < S_part.size(); ++e) {
        S_part[e] = env ? le.S_env[e] : le.S[e] - le.S_env[e];
    }
    const Colour other = env ? le.emitted : le.entered;
    const bool alone = other.x + other.y + other.z == 0.0;
    report_against_particles(itf, S_part, alone ? &s : nullptr, c, true);
    std::printf("  %.1f s\n", std::chrono::duration<Real>(t1 - t0).count());
    return 0;
}

// A scene the path tracer refuses (what it does not read, a rule of the scene's data) ends the
// program with the sentence and the status 2.
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
