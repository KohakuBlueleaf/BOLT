// Makes the reference of a scene once: the cell-free particles (read/particles.hpp) traced on
// the scene's own triangles and materials, every crossing of a region's face written to a
// store (read/reference_store.hpp) that the rulers then read.
// Usage: reference_store [--numerics=FILE] SCENE OUT [particles=N] [batches=B] [first=F]
//   SCENE   a scene by its name (scenes.hpp, the kit, a glTF file by its path, or
//           arr:NAME for the scene of a hand-written arrangement);
//   OUT     the file, or a folder (the scene's name in it);
//   keys    particles (a batch's, 125000), batches (8), first (the number of the first
//           batch, 0: another value is an independent run), max_bytes (the bound of the
//           file's size) and budget (seconds of the run): with either, a probe of some
//           thousand particles (runs of 500, 1 and 2000) measures the crossings and the
//           seconds a particle and a batch's set-up, and the particles are the fewest of `particles` x batches, what fits
//           max_bytes (40 bytes a crossing) and what fits budget, each at 0.8 of what the
//           probe says, in `batches` batches; the probe and the count chosen are printed
//           and the count is in the file's block headers; read=1 reads the store OUT of the
//           scene through once instead (checks it is the scene's, prints the particles,
//           the crossings and the seconds the read took, the chunks converted and summed).
// The lamps' particles are made if the scene has an emitter, a point lamp or a spot, the
// environment's if it has an environment, a sky map or a directional lamp; each source gets `batches` batches of `particles`. Prints, a source at a
// time, the particles a second, the crossings and the file's size.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <omp.h>

#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/particles.hpp"
#include "bolt/pathtracer/reference_scene.hpp"
#include "bolt/pathtracer/reference_store.hpp"
#include "../common/arguments.hpp"

using namespace bolt;

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE OUT [particles=N] [batches=B] [first=F] [key=value ...]", 2, {"batches", "budget", "first", "max_bytes", "particles", "read"}}, &taken)) {
        return 2;
    }
    std::vector<std::string> positional = taken.positional;
    std::map<std::string, std::string> keys = taken.keys;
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
    long per_batch = key("particles", 125000);
    const Real budget = static_cast<Real>(key("budget", 0));
    const Real max_bytes = static_cast<Real>(key("max_bytes", 0));
    const int batches = static_cast<int>(key("batches", 8));
    const long first = key("first", 0);
    if (per_batch < 1 || batches < 2 || first < 0) {
        std::fprintf(stderr, "particles at least 1, batches at least 2, first at least 0\n");
        return 2;
    }
    const std::string name = positional[0];
    const Scene scene = reference_scene(name);
    const std::string path = reference_path(positional[1], name);
    // A scene the tracer cannot follow is not stored: no file is made of it.
    if (key("read", 0) == 0) {
        const std::string unread = unread_by_control(scene);
        if (!unread.empty()) {
            std::fprintf(stderr, "no store is made: the control path tracer cannot follow the "
                                 "scene: %s\n", unread.c_str());
            return 2;
        }
    }
    if (key("read", 0) != 0) {
        const auto t0 = std::chrono::steady_clock::now();
        const ReferenceReader store(path);
        store.require_scene(scene);
        std::uint64_t crossings = 0, particles = 0;
        Real flux = 0.0;
        for (const std::uint32_t source : {REFERENCE_LAMPS, REFERENCE_ENVIRONMENT}) {
            for (const StoredBatch& b : store.batches(source)) {
                particles += b.particles;
            }
            store.read(
                source, [](const StoredBatch&) {},
                [&](const Crossing* c, std::size_t n) {
                    crossings += n;
                    for (std::size_t i = 0; i < n; ++i) {
                        flux += c[i].flux.x + c[i].flux.y + c[i].flux.z;
                    }
                },
                [](const StoredBatch&) {});
        }
        std::printf("read %s: %llu particles, %llu crossings, %.1f s to read through once "
                    "(flux sum %.6g)\n",
                    path.c_str(), static_cast<unsigned long long>(particles),
                    static_cast<unsigned long long>(crossings),
                    std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count(),
                    flux);
        return 0;
    }
    bool lamps = false;
    for (const Triangle& t : scene.triangles) {
        const Colour e = scene.materials[static_cast<std::size_t>(t.material)].emitted;
        lamps = lamps || e.x + e.y + e.z > 0.0;
    }
    // The two classes of the store (pathtracer/particles): the sources inside the scene (the
    // emitters, the point and spot lamps) and those beyond it (the constant environment or the
    // sky map, the directional lamps).
    lamps = lamps || !scene.points.empty() || !scene.spots.empty();
    const bool environment = scene.environment.x + scene.environment.y + scene.environment.z > 0.0 || !scene.sky.empty() || !scene.directionals.empty();
    std::printf("reference of %s -> %s: %zu regions, %zu triangles, %s%s%s; %d batches of %ld "
                "particles from batch %ld; %d threads\n",
                name.c_str(), path.c_str(), scene.regions.size(), scene.triangles.size(),
                lamps ? "lamps" : "", lamps && environment ? " and " : "",
                environment ? "environment" : (lamps ? "" : "no emitter and no environment"),
                batches, per_batch, first, omp_get_max_threads());
    std::fflush(stdout);
    if (budget > 0.0 || max_bytes > 0.0) {
        // The probe: runs of the particles of each source that is made (500, then 1, then
        // 2000), not stored (their numbers are far above any batch's, so that the stream is
        // no batch's); each run builds the tracer, so the run of one particle is the set-up
        // a batch pays and the difference of the last two the seconds of the rest. It gives
        // the seconds a particle, the set-up and the crossings a particle.
        Real seconds_each = 0.0, setup_each = 0.0, crossings_each = 0.0;
        for (const std::uint32_t source : {REFERENCE_LAMPS, REFERENCE_ENVIRONMENT}) {
            if (!(source == REFERENCE_LAMPS ? lamps : environment)) {
                continue;
            }
            std::vector<long> seen(static_cast<std::size_t>(omp_get_max_threads()), 0);
            const auto count = [&](int t, const Crossing&) { seen[static_cast<std::size_t>(t)] += 1; };
            const auto run = [&](long n, long at) {
                const auto p0 = std::chrono::steady_clock::now();
                if (source == REFERENCE_LAMPS) {
                    trace_particles(scene, n, at, count);
                } else {
                    trace_environment_particles(scene, n, at, count);
                }
                return std::chrono::duration<Real>(std::chrono::steady_clock::now() - p0).count();
            };
            // The first run (500) warms what a first run builds once and counts the
            // crossings; then one particle (the set-up a batch pays) and 2000 (the
            // seconds of the rest); the last two are left out if the first took over 20 s.
            const long warm_n = 500, long_n = 2000;
            const Real t_warm = run(warm_n, 1L << 40);
            Real c = t_warm / static_cast<Real>(warm_n), a = 0.0;
            long n = warm_n;
            if (t_warm < 20.0) {
                const Real t_one = run(1, (1L << 40) + 1000000);
                const Real t_long = run(long_n, (1L << 40) + 2000000);
                n += 1 + long_n;
                if (t_long > t_one) {
                    c = (t_long - t_one) / static_cast<Real>(long_n - 1);
                    a = t_one;
                }
            }
            long crossings = 0;
            for (const long v : seen) {
                crossings += v;
            }
            seconds_each += c;
            setup_each += a;
            crossings_each += static_cast<Real>(crossings) / static_cast<Real>(n);
        }
        // What fits: the bytes (40 a crossing) and the budget of seconds (the batches' set-ups
        // taken out), each at `margin` of what the probe says.
        const Real margin = 0.8;
        Real fits = static_cast<Real>(per_batch) * batches;
        const Real by_bytes = max_bytes > 0.0 ? margin * max_bytes / (40.0 * crossings_each) : fits;
        const Real by_time =
            budget > 0.0 ? std::max<Real>(0.0, margin * budget - batches * setup_each) / seconds_each
                         : fits;
        std::printf("  probe: %.1f crossings a particle, %.4g particles/s, a batch's set-up %.1f s; "
                    "asked %.0f particles; fit to %.4g bytes: %.0f; fit to %.0f s: %.0f\n",
                    crossings_each, 1.0 / seconds_each, setup_each, fits, max_bytes, by_bytes,
                    budget, by_time);
        fits = std::min(fits, std::min(by_bytes, by_time));
        per_batch = std::max<long>(static_cast<long>(fits / batches), 500);
        std::printf("  taken: %d batches of %ld particles = %ld\n", batches, per_batch,
                    per_batch * batches);
    }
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
