// Check: the cell-free particles (read/particles, solve/truth's count_particles) cover every
// scene class: the rooms, the stages of the kit, the textured, rough and mirror scenes, the
// medium and the environment. On each scene of the list, with 150 particles of the lamps
// (the environment's for env_constant):
// - the ledger closes: emitted + entered = absorbed + sink + cut, and for every region flux out
//   - flux in = emitted in it - absorbed in it - cut in it, each to 1e-12 of the power;
// - count_particles accepts the scene (an emitter anywhere, in a face or inside a region) and
//   places every crossing on an entry (the flux it cannot place is 0);
// - its S, u and xu, summed by region, equal a second tally of the same particles made here
//   from the crossings alone and keyed by the particle's number (not by the thread's state):
//   S the first exit after the particle's first smoothing event or scattering, u every exit
//   after one, xu every entry after one, to 1e-12 of the power.
// Arguments: [PARTICLES] (150: every identity here is exact or a count of flux that must be 0;
// rough_row (ten balls of 36,480 triangles, 7 s to build) is left to glossy_gold, mat_rough_row,
// mat_plastic and mat_metal, which hold the same law on meshes as large).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include <omp.h>

#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/earlier/read/entry_tally.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    Real total(Colour c) {
        return c.x + c.y + c.z;
    }

    bool run(const std::string& name, long particles) {
        const auto started = std::chrono::steady_clock::now();
        struct Lap {
            std::chrono::steady_clock::time_point t0;
            ~Lap() {
                std::printf("      (%.1f s)\n",
                            std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0)
                                .count());
            }
        } lap{started};
        const Scene s = scene_by_name(name, 16, 9);
        const bool environment = s.environment.x + s.environment.y + s.environment.z > 0.0 &&
                                 name == "env_constant";
        const Interface itf = build_interface(s, 4, 2);
        const std::size_t nr = s.regions.size();
        const int threads = omp_get_max_threads();
        // The second tally: per region, S, u and xu; per thread, the particles' state keyed
        // by their number.
        struct Tally {
            std::vector<Real> S, u, xu;
            std::unordered_map<long, bool> exited;
        };
        std::vector<Tally> tally(static_cast<std::size_t>(threads));
        for (Tally& t : tally) {
            t.S.assign(nr, 0.0);
            t.u.assign(nr, 0.0);
            t.xu.assign(nr, 0.0);
        }
        std::vector<std::vector<Real>> seen(static_cast<std::size_t>(threads),
                                            std::vector<Real>(nr, 0.0));
        const auto on_crossing = [&](int thread, const Crossing& c) {
            Tally& t = tally[static_cast<std::size_t>(thread)];
            seen[static_cast<std::size_t>(thread)][static_cast<std::size_t>(c.region)] +=
                (c.into ? -1.0 : 1.0) * total(c.flux);
            if (!c.scattered) {
                return;
            }
            const std::size_t r = static_cast<std::size_t>(c.region);
            if (c.into) {
                t.xu[r] += total(c.flux);
            } else {
                t.u[r] += total(c.flux);
                if (!t.exited[c.particle]) {
                    t.exited[c.particle] = true;
                    t.S[r] += total(c.flux);
                }
            }
        };
        const ParticleLedger led =
            environment ? trace_environment_particles(s, particles, 0, on_crossing)
                        : trace_particles(s, particles, 0, on_crossing);
        const Real power = total(led.emitted) + total(led.entered);
        const Real global = std::abs(power - total(led.absorbed) - total(led.sink) -
                                     total(led.cut)) /
                            power;
        Real worst = 0.0, worst_seen = 0.0;
        for (std::size_t r = 0; r < nr; ++r) {
            const Real net = total(led.region_out[r]) - total(led.region_in[r]);
            worst = std::max(worst, std::abs(net - total(led.region_emitted[r]) +
                                             total(led.region_absorbed[r]) +
                                             total(led.region_cut[r])) /
                                        power);
            Real cb = 0.0;
            for (const auto& v : seen) {
                cb += v[r];
            }
            worst_seen = std::max(worst_seen, std::abs(cb - net) / power);
        }
        // count_particles on the same particles (one batch from number 0).
        const ParticleCounts c = count_particles(
            s, itf, particles, 1, 0, environment ? Particles::ENVIRONMENT : Particles::LAMPS);
        std::vector<Real> cS(nr, 0.0), cu(nr, 0.0), cxu(nr, 0.0);
        for (int e = 0; e < itf.entry_count(); ++e) {
            const PositionPiece& pc = itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))];
            const std::size_t r = static_cast<std::size_t>(pc.cell);
            const std::size_t i = static_cast<std::size_t>(e);
            if (itf.entry_side(e) == SIDE_OUT) {
                cS[r] += total(c.S[i]);
                cu[r] += total(c.u[i]);
            } else {
                cxu[r] += total(c.xu[i]);
            }
        }
        Real dS = 0.0, du = 0.0, dxu = 0.0;
        for (std::size_t r = 0; r < nr; ++r) {
            Real S = 0.0, u = 0.0, xu = 0.0;
            for (const Tally& t : tally) {
                S += t.S[r];
                u += t.u[r];
                xu += t.xu[r];
            }
            dS = std::max(dS, std::abs(S - cS[r]) / power);
            du = std::max(du, std::abs(u - cu[r]) / power);
            dxu = std::max(dxu, std::abs(xu - cxu[r]) / power);
        }
        const Real tol = numerics().check_ledger;
        const bool ok = global <= tol && worst <= tol && worst_seen <= tol && dS <= tol &&
                        du <= tol && dxu <= tol && c.unbinned == 0.0;
        std::printf(
            "%-14s %s %ld particles, power %.4f: ledger global %.1e, by region %.1e, callback "
            "%.1e; count_particles unplaced flux %.1e, S %.1e, u %.1e, xu %.1e (by region, of "
            "the power)  %s\n",
            name.c_str(), environment ? "environment" : "lamps", particles, power, global,
            worst, worst_seen, c.unbinned, dS, du, dxu, ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const long particles = argc > 1 ? std::atol(argv[1]) : 150;
    bool ok = true;
    for (const char* name :
         {"room", "steps", "slit", "three_rooms", "sphere", "mirror_wall", "blog_mirror",
          "mat_diffuse", "cell_contact", "cell_turned", "contact_stage", "tex_base",
          "glossy_gold", "cell_medium", "env_constant", "mat_plastic",
          "mat_metal", "mat_rough_row", "light_rect"}) {
        ok = run(name, particles) && ok;
    }
    return ok ? 0 : 1;
}
