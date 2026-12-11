// Makes the reference of a scene once: the cell-free particles (read/particles.hpp) traced on
// the scene's own triangles and materials, every crossing of a region's face written to a
// store (read/reference_store.hpp) that the rulers then read.
// Usage: reference_store [--numerics=FILE] SCENE OUT [particles=N] [batches=B] [first=F]
//   SCENE   a scene by its name (scenes.hpp, the kit, a glTF file by its path, or
//           arr:NAME for the scene of a hand-written arrangement);
//   OUT     the file, or a folder (the scene's name in it);
//   keys    particles (a batch's, 125000), batches (8), first (the number of the first
//           batch, 0: another value is an independent run).
// The lamps' particles are made if the scene has an emitter, the environment's if it has an
// environment; each source gets `batches` batches of `particles`. Prints, a source at a
// time, the particles a second, the crossings and the file's size.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <omp.h>

#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/earlier/read/reference_scene.hpp"
#include "bolt/earlier/read/reference_store.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        if (eq == std::string::npos) {
            positional.push_back(a);
        } else {
            keys[a.substr(0, eq)] = a.substr(eq + 1);
        }
    }
    if (positional.size() != 2) {
        std::fprintf(stderr,
                     "usage: %s [--numerics=FILE] SCENE OUT [particles=N] [batches=B] "
                     "[first=F]\n",
                     argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const long per_batch = key("particles", 125000);
    const int batches = static_cast<int>(key("batches", 8));
    const long first = key("first", 0);
    if (per_batch < 1 || batches < 2 || first < 0) {
        std::fprintf(stderr, "particles at least 1, batches at least 2, first at least 0\n");
        return 2;
    }
    const std::string name = positional[0];
    const Scene scene = reference_scene(name);
    const std::string path = reference_path(positional[1], name);
    bool lamps = false;
    for (const Triangle& t : scene.triangles) {
        const Colour e = scene.materials[static_cast<std::size_t>(t.material)].emitted;
        lamps = lamps || e.x + e.y + e.z > 0.0;
    }
    const bool environment = scene.environment.x + scene.environment.y + scene.environment.z > 0.0;
    std::printf("reference of %s -> %s: %zu regions, %zu triangles, %s%s%s; %d batches of %ld "
                "particles from batch %ld; %d threads\n",
                name.c_str(), path.c_str(), scene.regions.size(), scene.triangles.size(),
                lamps ? "lamps" : "", lamps && environment ? " and " : "",
                environment ? "environment" : (lamps ? "" : "no emitter and no environment"),
                batches, per_batch, first, omp_get_max_threads());
    std::fflush(stdout);
    ReferenceWriter writer(path, name, scene);
    for (const std::uint32_t source : {REFERENCE_LAMPS, REFERENCE_ENVIRONMENT}) {
        if (!(source == REFERENCE_LAMPS ? lamps : environment)) {
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const std::uint64_t before = writer.crossings();
        Colour emitted;
        for (int b = 0; b < batches; ++b) {
            writer.begin_batch(source, static_cast<std::uint64_t>(first + b),
                               static_cast<std::uint64_t>(per_batch));
            const auto on = [&](int t, const Crossing& c) { writer.add(t, c); };
            const long at = (first + b) * per_batch;
            const ParticleLedger led = source == REFERENCE_LAMPS
                                           ? trace_particles(scene, per_batch, at, on)
                                           : trace_environment_particles(scene, per_batch, at, on);
            writer.end_batch(led);
            emitted = emitted + led.emitted + led.entered;
        }
        const Real seconds =
            std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
        const std::uint64_t made = writer.crossings() - before;
        std::printf("  %s: %ld particles in %.1f s = %.4g particles/s; %llu crossings (%.1f a "
                    "particle); emitted power %.6g a batch\n",
                    source == REFERENCE_LAMPS ? "lamps" : "environment",
                    per_batch * batches, seconds,
                    static_cast<Real>(per_batch) * batches / seconds,
                    static_cast<unsigned long long>(made),
                    static_cast<Real>(made) / (static_cast<Real>(per_batch) * batches),
                    (emitted.x + emitted.y + emitted.z) / batches);
    }
    std::printf("  file %s: %.4g MB (%llu bytes)\n", path.c_str(),
                static_cast<Real>(writer.bytes()) / 1.0e6,
                static_cast<unsigned long long>(writer.bytes()));
    return 0;
}
