// Check: two surfaces in one plane (docs/implementation.md 2, the last bullet). Each
// surface lies just behind its own plane, so of two events at one distance in one plane
// the one met from behind comes first and the ray is absorbed there. (1) Two coincident
// quads facing opposite ways, each in the face of its own slab region:
//     rays from above and from below, at many points and slopes, are every one absorbed
//     at the first plane they reach, by the control and through the cells.
// (2) Scene open_sky's environment particles: no flux leaves the box through its bottom
//     face (the light from below is absorbed at the floor's back).
// (3) The camera below the floor, looking up, on scenes box and open_sky: traced =
// control
//     path by path (walks cut after 32 events, 0 channels parted); the control's
//     decided ties are printed.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <omp.h>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/earlier/read/world.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    constexpr int CHECK_CUT = 32;

    // Two 2 x 2 quads at y = 0, one facing up in the top face of the lower slab, one
    // facing down in the bottom face of the upper slab.
    Scene two_quads() {
        Scene s;
        s.name = "two_quads";
        s.materials.push_back({{0.5, 0.5, 0.5}, {}});
        const Vec3 a{-1.0, 0.0, -1.0}, b{1.0, 0.0, -1.0}, c{1.0, 0.0, 1.0},
            d{-1.0, 0.0, 1.0};
        // Facing up: counter-clockwise seen from +y.
        s.triangles.push_back({{a, d, c}, 0, false, -1});
        s.triangles.push_back({{a, c, b}, 0, false, -1});
        // Facing down.
        s.triangles.push_back({{a, b, c}, 0, false, -1});
        s.triangles.push_back({{a, c, d}, 0, false, -1});
        const std::array<Vec3, 3> axes{Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
        s.regions.push_back({"lower", {0.0, -0.5, 0.0}, axes, {1.0, 0.5, 1.0}});
        s.regions.push_back({"upper", {0.0, 0.5, 0.0}, axes, {1.0, 0.5, 1.0}});
        s.camera = look_at({0.0, 3.0, 0.1}, {0.0, 0.0, 0.0}, 60.0, 8, 8);
        return s;
    }

    Real largest_difference(const Rendering& a, const Rendering& b, long* parted) {
        Real mean = 0.0, worst = 0.0;
        for (Real v : a.mean) {
            mean += v;
        }
        mean /= static_cast<Real>(a.mean.size());
        *parted = 0;
        for (std::size_t k = 0; k < a.mean.size(); ++k) {
            const Real d = std::abs(a.mean[k] - b.mean[k]);
            worst = std::max(worst, d);
            *parted += d > numerics().check_plane_ties * mean;
        }
        return mean > 0.0 ? worst / mean : worst;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    (void)argv;
    bool ok = true;

    // (1) Two coincident quads.
    {
        const Scene s = two_quads();
        const ControlTracer control(s);
        const World world(s, make_cells(s, own_scene(s)));
        long rays = 0, control_absorbed = 0, world_absorbed = 0;
        for (int k = 0; k < 20000; ++k) {
            const Real x = 1.8 * keyed_uniform(k, 0, 0, 1) - 0.9;
            const Real z = 1.8 * keyed_uniform(k, 0, 0, 2) - 0.9;
            const Real tx = 0.6 * keyed_uniform(k, 0, 0, 3) - 0.3;
            const Real tz = 0.6 * keyed_uniform(k, 0, 0, 4) - 0.3;
            for (const Real side : {1.0, -1.0}) {
                // From outside the slabs (|y| = 2), through the point (x, 0, z).
                const Vec3 d = normalize(Vec3{tx, -side, tz});
                const Vec3 o = Vec3{x, 0.0, z} - (2.0 / std::abs(d.y)) * d;
                ++rays;
                control_absorbed +=
                    control.trace_camera(o, d).kind == PathEvent::ABSORBED;
                world_absorbed += world.trace_camera(o, d).kind == PathEvent::ABSORBED;
            }
        }
        const bool good = control_absorbed == rays && world_absorbed == rays;
        std::printf(
            "two coincident quads, rays from both sides %ld: absorbed at the first: "
            "control %ld, cells %ld  %s\n",
            rays, control_absorbed, world_absorbed, good ? "ok" : "FAIL");
        ok = ok && good;
    }

    // (2) Light from below on open_sky: nothing leaves the box through its bottom face.
    {
        const Scene s = scene_open_sky(16, 9);
        int box = -1;
        for (std::size_t r = 0; r < s.regions.size(); ++r) {
            if (s.regions[r].name == "box") {
                box = static_cast<int>(r);
            }
        }
        // One tally a thread: as many as OpenMP may start.
        const std::size_t threads = static_cast<std::size_t>(omp_get_max_threads());
        std::vector<Real> out_bottom(threads, 0.0), out_all(threads, 0.0);
        const ParticleLedger led = trace_environment_particles(
            s, 200000, 0, [&](int thread, const Crossing& c) {
                if (c.region == box && !c.into) {
                    const Real f = c.flux.x + c.flux.y + c.flux.z;
                    out_all[static_cast<std::size_t>(thread)] += f;
                    if (c.face == 2) {  // the face of normal -y: the bottom
                        out_bottom[static_cast<std::size_t>(thread)] += f;
                    }
                }
            });
        Real bottom = 0.0, all = 0.0;
        for (std::size_t t = 0; t < out_bottom.size(); ++t) {
            bottom += out_bottom[t];
            all += out_all[t];
        }
        const Real entered = led.entered.x + led.entered.y + led.entered.z;
        const bool good = bottom == 0.0 && all > 0.0;
        std::printf(
            "open_sky, environment particles: flux out of the box %.6f, out of its "
            "bottom face %.6f (of %.3f entered)  %s\n",
            all, bottom, entered, good ? "ok" : "FAIL");
        ok = ok && good;
    }

    // (3) The camera below the floor, looking up.
    for (const char* name : {"box", "open_sky"}) {
        Scene s = scene_by_name(name, 48, 27);
        s.camera = look_at({2.0, -1.0, 2.2}, {1.4, 3.0, 2.0}, 100.0, 48, 27);
        const ControlTracer control(s);
        const World world(s, make_cells(s, own_scene(s)));
        long parted = 0;
        const Real d = largest_difference(
            render(control, s.camera, 4, Direct::NEXT_EVENT, CHECK_CUT),
            render(world, s.camera, 4, Direct::NEXT_EVENT, CHECK_CUT), &parted);
        const bool good = d <= numerics().check_plane_ties && parted == 0;
        std::printf(
            "%-8s camera below the floor: traced = control: largest difference "
            "%.3e of the mean, parted %ld, the control's decided ties %ld  %s\n",
            name, d, parted, control.plane_ties(), good ? "ok" : "FAIL");
        ok = ok && good;
    }
    // (4) Refused at load: an albedo of 1, a surface given twice (two coincident quads
    //     facing the same way); walk_cut refuses an albedo of 1 instead of never
    //     ending.
    {
        auto refused = [](auto f) {
            try {
                f();
            } catch (const std::invalid_argument& e) {
                std::printf("  refused: %s\n", e.what());
                return true;
            }
            return false;
        };
        Scene white = two_quads();
        white.materials[0].rho = {1.0, 1.0, 1.0};
        Scene twice = two_quads();
        twice.triangles.push_back(twice.triangles[0]);
        const bool a = refused([&] { own_scene(white); });
        const bool b = refused([&] { ControlTracer c(twice); });
        const bool c = refused([&] { walk_cut(1.0); });
        const bool good = a && b && c;
        std::printf(
            "refusals: albedo 1 %s, a surface given twice %s, walk_cut(1) %s  %s\n",
            a ? "refused" : "ACCEPTED", b ? "refused" : "ACCEPTED",
            c ? "refused" : "ACCEPTED", good ? "ok" : "FAIL");
        ok = ok && good;
    }
    return ok ? 0 : 1;
}
