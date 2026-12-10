// Light particles for the later stages' truth (docs/implementation.md 8): particles
// from the emitters (a point by area, a direction by cos / pi) followed by the
// control's own walk (weight rho at every surface event, no Russian roulette, cut after
// the walk's cut), reporting every crossing of a region's face along the way.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // One crossing of a region's face: into or out of the region, at the face's two
    // coordinates, along the direction, carrying the flux; scattered once a surface
    // event has happened on the particle's path.
    struct Crossing {
        int region = -1, face = -1;
        bool into = false;
        Vec2 st;
        Vec3 direction;
        Colour flux;
        bool scattered = false;
        // Light of the environment (else of the lamps).
        bool environment = false;
    };

    struct ParticleLedger {
        long particles = 0;
        // emitted (by the lamps) + entered (the environment's particles that enter a
        // region) = absorbed + sink + cut.
        Colour emitted, entered, absorbed, sink, cut;
        // Per region: flux emitted by and absorbed in its cell, flux crossing into and
        // out of its faces.
        std::vector<Colour> region_emitted, region_absorbed, region_in, region_out;
        // Events whose point lies on a region's edge or in no cell (a null set): booked
        // nowhere.
        long unowned_events = 0;
    };

    // Traces `count` particles, keyed by their index from `first`; calls
    // on_crossing(thread, crossing) for every crossing (thread is the OpenMP thread
    // number, for per-thread accumulators). Each particle carries pi * total emitter
    // area * Le / count.
    ParticleLedger trace_particles(
        const Scene& scene, long count, long first,
        const std::function<void(int, const Crossing&)>& on_crossing);

    // Particles of the environment (docs/implementation.md 4.1): from a disc of radius
    // R covering the scene (R the radius of the sphere about the regions' corners),
    // across a direction uniform on the sphere, each carrying L_env pi R^2 4 pi /
    // count; only those that enter a region are booked (`entered`), then followed as
    // the lamps' are. Their crossings carry environment = true.
    ParticleLedger trace_environment_particles(
        const Scene& scene, long count, long first,
        const std::function<void(int, const Crossing&)>& on_crossing);

}  // namespace bolt
