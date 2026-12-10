// Check: the particles' ledger closes. Emitted = absorbed + sink + cut, and for every
// region flux out - flux in = emitted in it - absorbed in it, each to 1e-12 of the
// emitted power; the crossings reported to the callback add up to the ledger's.
#include <cmath>
#include <cstdio>
#include <vector>

#include <omp.h>

#include "bolt/read/particles.hpp"
#include "bolt/read/sum.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main() {
    int failures = 0;
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box",
                             "sphere_tight", "prism", "ramp", "grid_2", "grid_4",
                             "grid_8", "mirror_wall", "mirror_box", "mirror_tilt"}) {
        const Scene s = scene_by_name(name, 16, 9);
        std::vector<std::vector<Sum>> seen(
            static_cast<std::size_t>(omp_get_max_threads()),
            std::vector<Sum>(s.regions.size()));
        const ParticleLedger led =
            trace_particles(s, 50000, 0, [&](int thread, const Crossing& c) {
                seen[static_cast<std::size_t>(thread)]
                    [static_cast<std::size_t>(c.region)]
                        .add((c.into ? -1.0 : 1.0) * (c.flux.x + c.flux.y + c.flux.z));
            });
        auto sum = [](Colour c) { return c.x + c.y + c.z; };
        const double e = sum(led.emitted);
        const double global =
            std::abs(e - sum(led.absorbed) - sum(led.sink) - sum(led.cut)) / e;
        double worst = 0.0, worst_seen = 0.0;
        for (std::size_t r = 0; r < s.regions.size(); ++r) {
            const double net = sum(led.region_out[r]) - sum(led.region_in[r]);
            worst = std::max(worst, std::abs(net - sum(led.region_emitted[r]) +
                                             sum(led.region_absorbed[r])) /
                                        e);
            double cb = 0.0;
            for (const auto& t : seen) {
                cb += t[r].value();
            }
            worst_seen = std::max(worst_seen, std::abs(cb - net) / e);
        }
        const bool ok = global <= 1e-12 && worst <= 1e-12 && worst_seen <= 1e-12;
        std::printf(
            "%-10s particles %ld  emitted %.6f  sink %.3e  cut %.3e  global %.2e  "
            "worst region %.2e  callback %.2e  unowned events %ld  %s\n",
            name, led.particles, e, sum(led.sink) / e, sum(led.cut) / e, global, worst,
            worst_seen, led.unowned_events, ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}
