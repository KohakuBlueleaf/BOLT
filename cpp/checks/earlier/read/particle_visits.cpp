// Check: a crossing out of a region knows its visit (read/particles.hpp: visit_events,
// born_here, in_face, in_st, in_direction).
// (1) On scenes big_lamp and sphere, for every region: its out flux is the flux of the
//     crossings born there, plus those that passed untouched (0 events), plus those
//     touched (1 or more), to rounding; every out crossing not born there has its
//     in-crossing.
// (2) An empty region (scene room with a box region in the air holding no surface):
// every
//     out crossing has 0 events and its in-crossing's direction is its own, to
//     rounding.
// (3) The ball's box in big_lamp: the flux leaving it untouched and unscattered (the
// lamp's
//     own light passing it by), by face, against plain lines from the lamp (the same
//     emission law, other keys): a line that reaches the box before anything the
//     control meets enters the box's cell, whose ray form lets it out by a face or
//     stops it at the ball; within 3 standard errors on every face.
// (4) The mirror box of mirror_box (docs/implementation.md 11): every crossing out of
//     it has visit_events 0 (a sharp surface is not a smoothing event), some have
//     visit_sharp_events > 0, and none has fewer sharp events since its last smoothing
//     event than in the visit.
// Arguments: [PARTICLES] (20000: the identities of (1), (2) and (4) are exact; (3) is held to 3
// standard errors a face, so that a lamp light passed to the wrong face is caught).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <omp.h>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/earlier/read/sum.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    Real total(Colour c) {
        return c.x + c.y + c.z;
    }

    int region_named(const Scene& s, const char* name) {
        for (std::size_t r = 0; r < s.regions.size(); ++r) {
            if (s.regions[r].name == name) {
                return static_cast<int>(r);
            }
        }
        return -1;
    }

    // (1) The partition of every region's out flux.
    bool partition(const char* name, long count) {
        const Scene s = scene_by_name(name, 16, 9);
        const std::size_t nr = s.regions.size();
        const std::size_t threads = static_cast<std::size_t>(omp_get_max_threads());
        // Per thread and region: all out, born, untouched, touched; and orphans.
        std::vector<std::vector<Sum>> all(threads, std::vector<Sum>(nr)),
            born(threads, std::vector<Sum>(nr)),
            untouched(threads, std::vector<Sum>(nr)),
            touched(threads, std::vector<Sum>(nr));
        std::vector<long> orphans(threads, 0);
        trace_particles(s, count, 0, [&](int thread, const Crossing& c) {
            if (c.into) {
                return;
            }
            const std::size_t t = static_cast<std::size_t>(thread);
            const std::size_t r = static_cast<std::size_t>(c.region);
            const Real f = total(c.flux);
            all[t][r].add(f);
            if (c.born_here) {
                born[t][r].add(f);
            } else if (c.visit_events == 0) {
                untouched[t][r].add(f);
            } else {
                touched[t][r].add(f);
            }
            orphans[t] += !c.born_here && c.in_face < 0;
        });
        Real worst = 0.0, out_all = 0.0;
        long orphan = 0;
        for (std::size_t r = 0; r < nr; ++r) {
            Real a = 0.0, parts = 0.0;
            for (std::size_t t = 0; t < threads; ++t) {
                a += all[t][r].value();
                parts += born[t][r].value() + untouched[t][r].value() +
                         touched[t][r].value();
            }
            out_all += a;
            worst = std::max(worst, std::abs(a - parts));
        }
        for (long o : orphans) {
            orphan += o;
        }
        const bool ok = worst <= numerics().check_visits * out_all && orphan == 0;
        std::printf(
            "%-9s %ld particles: out flux = born + untouched + touched, worst region "
            "%.2e of the out flux; out crossings without their in-crossing %ld  %s\n",
            name, count, worst / out_all, orphan, ok ? "ok" : "FAIL");
        return ok;
    }

    // (2) An empty region in the air of scene room.
    bool empty_region(long count) {
        Scene s = scene_room(16, 9);
        s.regions.push_back({"air",
                             {2.0, 1.5, 2.5},
                             {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}},
                             {0.4, 0.4, 0.4}});
        const int air = static_cast<int>(s.regions.size()) - 1;
        const std::size_t threads = static_cast<std::size_t>(omp_get_max_threads());
        std::vector<long> outs(threads, 0), touched(threads, 0), entryless(threads, 0);
        std::vector<Real> turn(threads, 0.0);
        trace_particles(s, count, 0, [&](int thread, const Crossing& c) {
            if (c.into || c.region != air) {
                return;
            }
            const std::size_t t = static_cast<std::size_t>(thread);
            outs[t] += 1;
            touched[t] += c.visit_events != 0;
            entryless[t] += c.in_face < 0;
            turn[t] = std::max(turn[t], length(c.in_direction - c.direction));
        });
        long o = 0, tc = 0, el = 0;
        Real worst = 0.0;
        for (std::size_t t = 0; t < threads; ++t) {
            o += outs[t];
            tc += touched[t];
            el += entryless[t];
            worst = std::max(worst, turn[t]);
        }
        const bool ok =
            o > 0 && tc == 0 && el == 0 && worst <= numerics().check_visits_empty;
        std::printf(
            "an empty region (room with a box of air): out crossings %ld, with an "
            "event %ld, without their in-crossing %ld, largest turn between in and "
            "out %.2e  %s\n",
            o, tc, el, worst, ok ? "ok" : "FAIL");
        return ok;
    }

    // (3) The ball's box in big_lamp: untouched, unscattered out flux by face against
    // lines.
    bool ball_box(long count) {
        const Scene s = scene_big_lamp(16, 9);
        const int box = region_named(s, "ball");
        const Region& region = s.regions[static_cast<std::size_t>(box)];
        const int faces = region.face_count();
        const std::size_t threads = static_cast<std::size_t>(omp_get_max_threads());
        std::vector<std::vector<Sum>> pw(threads, std::vector<Sum>(faces)),
            pw2(threads, std::vector<Sum>(faces));
        trace_particles(s, count, 0, [&](int thread, const Crossing& c) {
            if (c.into || c.region != box || c.born_here || c.visit_events != 0 ||
                c.scattered) {
                return;
            }
            const std::size_t t = static_cast<std::size_t>(thread);
            const Real f = total(c.flux);
            pw[t][static_cast<std::size_t>(c.face)].add(f);
            pw2[t][static_cast<std::size_t>(c.face)].add(f * f);
        });
        // The lines: the lamp's emission by power and cos / pi, keyed apart.
        const ControlTracer tr(s);
        const auto cells = make_cells(s, own_scene(s));
        const Cell& cell = *cells[static_cast<std::size_t>(box)];
        std::vector<std::vector<Sum>> lw(threads, std::vector<Sum>(faces)),
            lw2(threads, std::vector<Sum>(faces));
        const std::uint64_t stream = 1ULL << 46;
#pragma omp parallel for schedule(dynamic, 1024)
        for (long n = 0; n < count; ++n) {
            const std::size_t t = static_cast<std::size_t>(omp_get_thread_num());
            auto u = [&](Purpose p) {
                return keyed_uniform(stream + static_cast<std::uint64_t>(n), 0, 0, p);
            };
            const LightPoint lp = tr.light_by_power(
                u(PURPOSE_EMITTER), {u(PURPOSE_EMITTER_U), u(PURPOSE_EMITTER_V)});
            const PathEvent at = tr.event(lp.piece, lp.point, false);
            const Vec3 d =
                tr.sample(at, {u(PURPOSE_DIRECTION_U), u(PURPOSE_DIRECTION_V)});
            Real t_hit;
            bool back = false;
            const int hit =
                tr.nearest(lp.point, d, tr.planes()[static_cast<std::size_t>(lp.piece)],
                           t_hit, back);
            RegionExit entry;
            if (!region_entry(region, lp.point, d, entry) ||
                (hit >= 0 && entry.t > t_hit)) {
                continue;
            }
            const CellEvent e =
                cell.enter(entry.face, entry.st, region_world(region, entry.point), d);
            if (e.kind != CellEvent::EXIT) {
                continue;
            }
            const Real f = total(tr.source_flux(lp, count));
            lw[t][static_cast<std::size_t>(e.exit.face)].add(f);
            lw2[t][static_cast<std::size_t>(e.exit.face)].add(f * f);
        }
        bool ok = true;
        Real worst = 0.0;
        std::printf(
            "the ball's box in big_lamp, untouched and unscattered out flux by face "
            "(particles | lines | difference in standard errors):\n");
        for (int f = 0; f < faces; ++f) {
            Real a = 0.0, a2 = 0.0, b = 0.0, b2 = 0.0;
            for (std::size_t t = 0; t < threads; ++t) {
                a += pw[t][static_cast<std::size_t>(f)].value();
                a2 += pw2[t][static_cast<std::size_t>(f)].value();
                b += lw[t][static_cast<std::size_t>(f)].value();
                b2 += lw2[t][static_cast<std::size_t>(f)].value();
            }
            const Real se = std::sqrt(a2 + b2);
            const Real z = se > 0.0 ? (a - b) / se : 0.0;
            worst = std::max(worst, std::abs(z));
            std::printf("  face %d: %.6f | %.6f | %+.2f\n", f, a, b, z);
        }
        ok = worst < 3.0;
        std::printf("  largest |z| %.2f  %s\n", worst, ok ? "ok" : "FAIL");
        return ok;
    }

    // (4) Sharp surfaces: the mirror box of scene mirror_box (all its faces mirrors).
    bool mirror_box(long count) {
        const Scene s = scene_mirror_box(16, 9);
        const int box = region_named(s, "mirror_box");
        const std::size_t threads = static_cast<std::size_t>(omp_get_max_threads());
        std::vector<long> outs(threads, 0), smoothing(threads, 0), touched(threads, 0),
            unsharp(threads, 0);
        trace_particles(s, count, 0, [&](int thread, const Crossing& c) {
            if (c.into || c.region != box) {
                return;
            }
            const std::size_t t = static_cast<std::size_t>(thread);
            outs[t] += 1;
            smoothing[t] += c.visit_events != 0;
            touched[t] += c.visit_sharp_events > 0;
            // A line leaving after a sharp surface has met it since its last smoothing
            // event, so its sharp count since then is at least this visit's.
            unsharp[t] += c.sharp_events < c.visit_sharp_events;
        });
        long o = 0, sm = 0, tc = 0, un = 0;
        for (std::size_t t = 0; t < threads; ++t) {
            o += outs[t];
            sm += smoothing[t];
            tc += touched[t];
            un += unsharp[t];
        }
        const bool ok = o > 0 && sm == 0 && tc > 0 && un == 0;
        std::printf(
            "the mirror box of mirror_box: out crossings %ld, with a smoothing event "
            "in the visit %ld, with a sharp one %ld, sharp count below the visit's "
            "%ld  %s\n",
            o, sm, tc, un, ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const long count = argc > 1 ? std::atol(argv[1]) : 20000;
    bool ok = partition("big_lamp", count);
    ok = partition("sphere", count) && ok;
    ok = empty_region(count) && ok;
    ok = ball_box(count) && ok;
    ok = mirror_box(count) && ok;
    return ok ? 0 : 1;
}
