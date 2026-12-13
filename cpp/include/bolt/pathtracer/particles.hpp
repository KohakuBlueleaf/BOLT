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
        // The point in the face's own two coordinates, and in the world.
        Vec2 st;
        Vec3 point;
        Vec3 direction;
        Colour flux;
        // The particle that crosses: its index (the number it was keyed by: `first` + its
        // number in the batch) and this crossing's number among its crossings, 0 for the
        // first. A particle's crossings come one after another on one thread, so a binner
        // knows where a particle starts (ordinal 0) without inferring it from the crossing.
        long particle = -1;
        int ordinal = 0;
        // True once the particle has had a smoothing surface event or a scattering in a
        // medium since it started (a sharp surface or free passage is not one).
        bool scattered = false;
        // On every crossing: the sharp surfaces met since the particle's last smoothing
        // event (or since its emission): with scattered false, light that has met no
        // smoothing event since its source.
        int sharp_events = 0;
        // Light of the environment (else of the lamps).
        bool environment = false;
        // For a crossing OUT of a region, what happened in this visit of it (since the
        // particle last crossed into it, or since it was emitted in it):
        // - visit_events: its surface events inside the region in this visit (0: it
        // passed
        //   through untouched). Emission is not an event.
        // - born_here: the visit began at the particle's emission by an emitter of this
        //   region (a first exit of a lamp's particle); then it has no in-crossing and
        //   in_face is -1. A re-entry starts a new visit; the environment's particles
        //   start outside every region, so for them born_here is never set.
        // - in_face, in_st, in_direction: the crossing by which it came INTO the region
        // in
        //   this visit (its face, face coordinates and direction); in_face -1 when
        //   born_here.
        // For a crossing INTO a region these are 0, false and -1.
        int visit_events = 0;
        bool born_here = false;
        // visit_sharp_events: the sharp surfaces (docs/implementation.md 11) met inside
        // the region in this visit; visit_events counts smoothing events only, so a
        // line that only met a sharp surface inside the region has visit_events 0 and
        // visit_sharp_events 1 or more.
        int visit_sharp_events = 0;
        int in_face = -1;
        Vec2 in_st;
        Vec3 in_direction;
    };

    struct ParticleLedger {
        long particles = 0;
        // emitted (by the lamps) + entered (the environment's particles that enter a
        // region) = absorbed + sink + cut.
        Colour emitted, entered, absorbed, sink, cut;
        // Per region: flux emitted by, absorbed in and cut in its cell, flux crossing into
        // and out of its faces.
        std::vector<Colour> region_emitted, region_absorbed, region_cut, region_in, region_out;
        // Events whose point lies on a region's edge or in no cell (a null set): booked
        // nowhere.
        long unowned_events = 0;
    };

    // Traces `count` particles, keyed by their index from `first`; calls
    // on_crossing(thread, crossing) for every crossing (thread is the OpenMP thread
    // number, for per-thread accumulators). Each particle carries pi * total emitter
    // area * Le / count.
    ParticleLedger trace_particles(const Scene& scene, long count, long first,
                                   const std::function<void(int, const Crossing&)>& on_crossing);

    // Particles of the environment (docs/implementation.md 4.1): from a disc of radius
    // R covering the scene (R the radius of the sphere about the regions' corners),
    // across a direction uniform on the sphere, each carrying L_env pi R^2 4 pi /
    // count; only those that enter a region are booked (`entered`), then followed as
    // the lamps' are. Their crossings carry environment = true.
    ParticleLedger trace_environment_particles(const Scene& scene, long count, long first,
                                               const std::function<void(int, const Crossing&)>& on_crossing);

}  // namespace bolt
