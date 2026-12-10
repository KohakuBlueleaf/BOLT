// Check (docs/implementation.md 9, read): the field read with c_near = inf (it never reads:
// path tracing with next-event estimation behind a g x g gather) agrees with the control
// within their noise: the pictures' means with their standard errors and the difference
// in standard errors, under 4 for a pass.
// Usage: check_field_read [SCENE WIDTH HEIGHT g SAMPLES]  (default: room and box, 48 x 27,
// g 4, 64 samples).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/cells/make_cells.hpp"
#include "bolt/read/control.hpp"
#include "bolt/read/field_read.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    bool compare(const std::string& name, int width, int height, int g, int samples) {
        const Scene scene = scene_by_name(name, width, height);
        const ControlTracer control(scene);
        const Rendering r = render(control, scene.camera, samples);
        double cm = 0.0, cv = 0.0;
        for (std::size_t k = 0; k < r.mean.size(); ++k) {
            cm += r.mean[k];
            cv += r.error[k] * r.error[k];
        }
        const double N = static_cast<double>(r.mean.size());
        cm /= N;
        const double cse = std::sqrt(cv) / N;

        // c_near = inf reads nothing: the field may be zero.
        const Interface itf = build_interface(scene, 2, 1);
        const std::vector<Colour> zero(static_cast<std::size_t>(itf.entry_count()));
        const Ownership own = own_scene(scene);
        const FieldReader reader(scene, itf, make_cells(scene, own), make_cells(scene, own),
                                 zero, zero, g, INFINITY);
        const int pixels = width * height;
        double fm = 0.0, fv = 0.0;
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
        const double fse = std::sqrt(fv) / N;
        const double z = (fm - cm) / std::sqrt(cse * cse + fse * fse);
        std::printf("  %-4s %dx%d: control (%d spp) %.6f +- %.6f; field c_near inf (g %d) "
                    "%.6f +- %.6f; difference %+.2f standard errors (%+.3f %%); reads %ld\n",
                    name.c_str(), width, height, samples, cm, cse, g, fm, fse, z,
                    100.0 * (fm / cm - 1.0), reads);
        return std::abs(z) < 4.0 && reads == 0;
    }

}  // namespace

int main(int argc, char** argv) {
    bool ok = true;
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
