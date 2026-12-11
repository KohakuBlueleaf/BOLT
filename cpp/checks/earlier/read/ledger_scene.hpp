// One scene's particle ledger (checks particles_ledger and particles_ledger_materials): the
// ledger closes, emitted = absorbed + sink + cut, and for every region flux out - flux in =
// emitted in it - absorbed in it - cut in it, each to check_ledger of the emitted power; the
// crossings reported to the callback add up to the ledger's.
#pragma once

#include <cmath>
#include <cstdio>
#include <vector>

#include <omp.h>

#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/earlier/read/sum.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    // True if the ledger of `particles` particles of the scene closes.
    inline bool ledger_closes(const char* name, long particles) {
        const Scene s = scene_by_name(name, 16, 9);
        std::vector<std::vector<Sum>> seen(
            static_cast<std::size_t>(omp_get_max_threads()),
            std::vector<Sum>(s.regions.size()));
        const ParticleLedger led =
            trace_particles(s, particles, 0, [&](int thread, const Crossing& c) {
                seen[static_cast<std::size_t>(thread)]
                    [static_cast<std::size_t>(c.region)]
                        .add((c.into ? -1.0 : 1.0) * (c.flux.x + c.flux.y + c.flux.z));
            });
        auto sum = [](Colour c) { return c.x + c.y + c.z; };
        const Real e = sum(led.emitted);
        const Real global =
            std::abs(e - sum(led.absorbed) - sum(led.sink) - sum(led.cut)) / e;
        Real worst = 0.0, worst_seen = 0.0;
        for (std::size_t r = 0; r < s.regions.size(); ++r) {
            const Real net = sum(led.region_out[r]) - sum(led.region_in[r]);
            worst = std::max(worst, std::abs(net - sum(led.region_emitted[r]) +
                                             sum(led.region_absorbed[r]) +
                                             sum(led.region_cut[r])) /
                                        e);
            Real cb = 0.0;
            for (const auto& t : seen) {
                cb += t[r].value();
            }
            worst_seen = std::max(worst_seen, std::abs(cb - net) / e);
        }
        const Real tol = numerics().check_ledger;
        const bool ok = global <= tol && worst <= tol && worst_seen <= tol;
        std::printf(
            "%-10s particles %ld  emitted %.6f  sink %.3e  cut %.3e  global %.2e  "
            "worst region %.2e  callback %.2e  unowned events %ld  %s\n",
            name, led.particles, e, sum(led.sink) / e, sum(led.cut) / e, global, worst,
            worst_seen, led.unowned_events, ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace bolt
