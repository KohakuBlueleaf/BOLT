// The reference tracer on NVIDIA OptiX (docs/implementation.md 7, 11, 13, 2): the same estimator as ControlTracer with
// estimator.hpp, the same keyed numbers, the same scene object, in single precision on the device. Optional (the
// build option BOLT_WITH_OPTIX); certified against the CPU tracer. A scene that uses what the device side does not
// have (a law, a medium) is refused with its name.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "bolt/core/real.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // What the device side does not have, as one sentence; "" when it reads everything the scene holds.
    std::string unread_by_optix_control(const Scene& scene);

    // What a run took: per pixel and channel (rows from the top) the mean of the samples and the sum of the squared
    // differences of the samples to that mean (m2: it does not cancel the way a sum of squares does), what the stops
    // took, and the time. Every real is single precision: the device adds a launch's samples as differences to a
    // reference, the launches' partials are added as compensated sums of two singles.
    struct OptixSums {
        int width = 0, height = 0;
        long samples = 0;
        std::vector<Real> mean, m2;
        Real cut = 0.0;      // the weight the stop of the sharp chains absorbed
        Real dropped = 0.0;  // the weight of the branches dropped at smooth normals
        unsigned long long paths = 0, segments = 0;
        Real seconds = 0.0;         // the time of the launches
        Real steady_seconds = 0.0;  // the launches after the first (its start-up apart) and their segments
        unsigned long long steady_segments = 0;
        int launches = 0;
    };

    class OptixControl {
    public:
        // Builds the device scene of `scene` on the device `device` (the CUDA ordinal); throws std::invalid_argument
        // for a scene the device side refuses and std::runtime_error for a failure of CUDA or OptiX.
        OptixControl(const Scene& scene, int device);
        ~OptixControl();
        OptixControl(const OptixControl&) = delete;
        OptixControl& operator=(const OptixControl&) = delete;

        // Takes the samples first_sample .. first_sample + samples - 1 of every pixel (added to the sums so far).
        // `launch_seconds`: the work of one launch is kept near this long.
        void render(int first_sample, int samples, Real launch_seconds = 2.0);

        // The roulette's N (docs/implementation.md 7): the first N events of a path never end by it (default 0).
        void set_roulette_from(int n);

        // The most events a path has (default EVENTS_DEFAULT; 0: no cap): the camera's hit is event 1, the last event
        // still takes its direct light and nothing goes on from it (a glTF-law event's line is still followed for its
        // straight hit of an emitter, as in the CPU estimator).
        void set_max_events(int n);

        OptixSums sums() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt
