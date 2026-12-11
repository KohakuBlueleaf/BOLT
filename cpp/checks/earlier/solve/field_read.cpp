// Check (docs/implementation.md 9, read): THE IDENTITY: the read's walk with e = 0,
// drawing the traced estimator's own keyed numbers (FieldReader::pixel_paths), equals the
// traced estimator (render over the World) path by path, every pixel to 1e-12 of the
// picture's mean (open_sky too: the environment is found where the walk's line reaches the
// sink, the same line the traced estimator follows); and the field read with e = 0 (path tracing with next-event
// estimation behind a g x g gather) agrees with the control within their noise; the
// segments and surface events a pixel do not fall as e falls, e = 0 the most: the
// pictures' means with their standard errors and the difference in standard errors, under
// 4 for a pass.
// Usage: check_field_read [SCENE WIDTH HEIGHT g SAMPLES]  (default: room and box, 48 x 27,
// g 4, 64 samples).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/field_read.hpp"
#include "bolt/earlier/read/world.hpp"
#include "bolt/earlier/solve/entry_errors.hpp"
#include "bolt/earlier/solve/solve.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    bool compare(const std::string& name, int width, int height, int g, int samples) {
        const Scene scene = scene_by_name(name, width, height);
        const ControlTracer control(scene);
        const Rendering r = render(control, scene.camera, samples);
        Real cm = 0.0, cv = 0.0;
        for (std::size_t k = 0; k < r.mean.size(); ++k) {
            cm += r.mean[k];
            cv += r.error[k] * r.error[k];
        }
        const Real N = static_cast<Real>(r.mean.size());
        cm /= N;
        const Real cse = std::sqrt(cv) / N;

        // e = 0 reads nothing: the field may be zero.
        const Interface itf = build_interface(scene, 2, 1);
        const std::vector<Colour> zero(static_cast<std::size_t>(itf.entry_count()));
        const Ownership own = own_scene(scene);
        const FieldReader reader(scene, itf, make_cells(scene, own), make_cells(scene, own),
                                 zero, zero, zero, zero, g, 0.0);
        const int pixels = width * height;
        Real fm = 0.0, fv = 0.0;
        long reads = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : fm, fv, reads)
        for (int p = 0; p < pixels; ++p) {
            FieldReadStats st;
            Colour e;
            const Colour c = reader.pixel(p % width, p / width, &e, st);
            fm += c.x + c.y + c.z;
            fv += e.x * e.x + e.y * e.y + e.z * e.z;
            reads += st.reads;
        }
        fm /= N;
        const Real fse = std::sqrt(fv) / N;
        const Real z = (fm - cm) / std::sqrt(cse * cse + fse * fse);
        std::printf("  %-4s %dx%d: control (%d spp) %.6f +- %.6f; field e 0 (g %d) "
                    "%.6f +- %.6f; difference %+.2f standard errors (%+.3f %%); reads %ld\n",
                    name.c_str(), width, height, samples, cm, cse, g, fm, fse, z,
                    100.0 * (fm / cm - 1.0), reads);
        return std::abs(z) < 4.0 && reads == 0;
    }

    bool identity(const std::string& name, int width, int height, int samples) {
        const Scene scene = scene_by_name(name, width, height);
        const Ownership own = own_scene(scene);
        const World world(scene, make_cells(scene, own));
        const Rendering r = render(world, scene.camera, samples);
        const Interface itf = build_interface(scene, 2, 1);
        const std::vector<Colour> zero(static_cast<std::size_t>(itf.entry_count()));
        const FieldReader reader(scene, itf, make_cells(scene, own), make_cells(scene, own),
                                 zero, zero, zero, zero, 1, 0.0);
        const int pixels = width * height;
        Real worst = 0.0, mean = 0.0;
        long parted = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(max : worst) reduction(+ : mean, parted)
        for (int p = 0; p < pixels; ++p) {
            FieldReadStats st;
            const Colour c = reader.pixel_paths(p % width, p / width, samples, st);
            Real d = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                d = std::max(d, std::abs(c[ch] - r.mean[static_cast<std::size_t>(3 * p + ch)]));
                mean += r.mean[static_cast<std::size_t>(3 * p + ch)];
            }
            worst = std::max(worst, d);
            parted += d > 0.0 ? 1 : 0;
        }
        mean /= 3.0 * pixels;
        std::printf("  %-9s %dx%d, %d paths a pixel: the read's walk on the traced numbers "
                    "against the traced estimator: largest pixel difference %.2e of the "
                    "mean pixel %.6f; pixels differing at all %ld of %d\n",
                    name.c_str(), width, height, samples, worst / mean, mean, parted, pixels);
        return worst <= numerics().check_field_read_same * mean;
    }

    // The boundary between field and rays: the segments and the surface events a pixel do
    // not fall when e falls, and e = 0 (path tracing through the cells) has the most (room,
    // box: the whole chain at small counts, 48 x 27).
    bool cost_rises(const std::string& name) {
        const Scene scene = scene_by_name(name, 48, 27);
        const Interface itf = build_interface(scene, 4, 2);
        const Ownership own = own_scene(scene);
        const auto cells = make_cells(scene, own);
        const FieldForm ff = field_form(itf, cells, 4, 2);
        const Transport tr = transport(itf, 4, 8);
        const LampEnd le = lamp_end(scene, itf, make_cells(scene, own), cells, 16, 16, 16, 16);
        const Solution sol = solve(itf, ff, tr, le.S, numerics().solve_stop);
        const EntryErrors ee = entry_errors(itf, ff, tr, le.S, sol);
        long last_seg = -1, last_ev = -1;
        bool ok = true;
        std::printf("  %-4s segments / surface events a pixel at e =", name.c_str());
        for (const Real e : {static_cast<Real>(INFINITY), 0.05, 0.02, 0.01, 0.0}) {
            const FieldReader reader(scene, itf, make_cells(scene, own), make_cells(scene, own),
                                     sol.u, sol.xu, ee.D_dir, ee.D_pos, 4, e);
            long seg = 0, ev = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : seg, ev)
            for (int p = 0; p < 48 * 27; ++p) {
                FieldReadStats st;
                reader.pixel(p % 48, p / 48, nullptr, st);
                seg += st.segments;
                ev += st.events;
            }
            std::printf(" %g: %.1f / %.1f", e, static_cast<Real>(seg) / (48 * 27),
                        static_cast<Real>(ev) / (48 * 27));
            ok = ok && seg >= last_seg && ev >= last_ev;
            last_seg = seg;
            last_ev = ev;
        }
        std::printf("\n");
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bool ok = true;
    if (argc == 1) {
        for (const char* s : {"room", "box", "two_rooms", "wall_box", "open_sky"}) {
            ok = identity(s, 48, 27, 4) && ok;
        }
        for (const char* s : {"room", "box"}) {
            ok = cost_rises(s) && ok;
        }
    }
    if (argc == 6) {
        ok = compare(argv[1], std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]),
                     std::atoi(argv[5]));
    } else {
        for (const char* s : {"room", "box"}) {
            ok = compare(s, 48, 27, 4, 64) && ok;
        }
    }
    return ok ? 0 : 1;
}
