// The field read (docs/implementation.md 7): the picture from the solved field.
// Usage: render_field SCENE WIDTH HEIGHT g c_near n K l_p l_d m q lamp_p lamp_d env_p env_d
// (reads the solution written by solve_field; c_near "inf" never reads; writes
// out/SCENE_field_n<n>_K<K>_lp<l_p>_ld<l_d>_g<g>_c<c_near>.{npy,ppm} and _error.npy, each
// pixel's error from its gather lattice's spread).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/cells/guard.hpp"
#include "bolt/cells/make_cells.hpp"
#include "bolt/field/store.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/read/field_read.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/solve/solve.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    if (argc != 16) {
        std::fprintf(stderr,
                     "usage: %s SCENE WIDTH HEIGHT g c_near n K l_p l_d m q lamp_p lamp_d "
                     "env_p env_d\n",
                     argv[0]);
        return 2;
    }
    const int width = std::atoi(argv[2]), height = std::atoi(argv[3]);
    const int g = std::atoi(argv[4]);
    const std::string c_arg = argv[5];
    const double c_near = c_arg == "inf" ? INFINITY : std::atof(argv[5]);
    const int n = std::atoi(argv[6]), K = std::atoi(argv[7]);
    const int l_p = std::atoi(argv[8]), l_d = std::atoi(argv[9]);
    const int m = std::atoi(argv[10]), q = std::atoi(argv[11]);
    const int lamp_p = std::atoi(argv[12]), lamp_d = std::atoi(argv[13]);
    const int env_p = std::atoi(argv[14]), env_d = std::atoi(argv[15]);
    const Scene scene = scene_by_name(argv[1], width, height);
    const auto t0 = std::chrono::steady_clock::now();
    const Interface itf = build_interface(scene, n, K);
    const Solution s =
        load_solution(solve_dir(field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d), m, q,
                                lamp_p, lamp_d, env_p, env_d));
    const Ownership own = own_scene(scene);
    const FieldReader reader(scene, itf, make_cells(scene, own), make_cells(scene, own), s.u,
                             s.xu, g, c_near);
    guard::reset();
    const int pixels = width * height;
    std::vector<double> rgb(static_cast<std::size_t>(3 * pixels)), err(rgb.size());
    FieldReadStats total;
#pragma omp parallel
    {
        FieldReadStats st;
#pragma omp for schedule(dynamic, 8)
        for (int p = 0; p < pixels; ++p) {
            Colour e;
            const Colour c = reader.pixel(p % width, p / width, &e, st);
            for (int ch = 0; ch < 3; ++ch) {
                rgb[static_cast<std::size_t>(3 * p + ch)] = c[ch];
                err[static_cast<std::size_t>(3 * p + ch)] = e[ch];
            }
        }
        guard::flush();
#pragma omp critical
        {
            total.reads += st.reads;
            total.near_passes += st.near_passes;
            total.unreadable += st.unreadable;
            total.sinks += st.sinks;
            total.cuts += st.cuts;
            total.absorbed += st.absorbed;
            total.shadow_rays += st.shadow_rays;
            total.segments += st.segments;
            total.env_crossings += st.env_crossings;
        }
    }
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double mean = 0.0, var = 0.0;
    for (std::size_t k = 0; k < rgb.size(); ++k) {
        mean += rgb[k];
        var += err[k] * err[k];
    }
    mean /= static_cast<double>(rgb.size());
    const double se = std::sqrt(var) / static_cast<double>(rgb.size());
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_field_n" +
                             std::to_string(n) + "_K" + std::to_string(K) + "_lp" + std::to_string(l_p) + "_ld" +
                             std::to_string(l_d) + "_g" + std::to_string(g) + "_c" + c_arg;
    write_picture(base, width, height, rgb);
    write_npy(base + "_error.npy", err,
              {static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3});
    std::printf("field %s %dx%d g %d c_near %s (n %d K %d l_p %d l_d %d m %d q %d): mean pixel "
                "%.6f +- %.6f; %.1f s -> %s.ppm\n",
                scene.name.c_str(), width, height, g, c_arg.c_str(), n, K, l_p, l_d, m, q,
                mean, se, secs, base.c_str());
    std::printf("  a pixel: %.1f segments walked + %.1f shadow rays, %.2f reads, %.2f face "
                "crossings after a read for the environment; near passes %ld, unreadable %ld, "
                "sinks %ld, absorbed %ld, cuts %ld; content accesses from outside cells %llu\n",
                static_cast<double>(total.segments) / pixels,
                static_cast<double>(total.shadow_rays) / pixels,
                static_cast<double>(total.reads) / pixels,
                static_cast<double>(total.env_crossings) / pixels, total.near_passes,
                total.unreadable,
                total.sinks, total.absorbed, total.cuts,
                static_cast<unsigned long long>(guard::outside()));
    return guard::outside() == 0 ? 0 : 1;
}
