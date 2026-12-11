// The field read (docs/implementation.md 7): the picture from the solved field.
// Usage: render_field SCENE WIDTH HEIGHT g e n K l_p l_d m q lamp_p lamp_d env_p env_d
// (reads the solution and what each entry cannot hold, written by solve_field; e is the
// boundary between field and rays, section 7: 0 never reads, "inf" reads at the first face;
// writes out/SCENE_field_n<n>_K<K>_lp<l_p>_ld<l_d>_g<g>_e<e>.{npy,ppm} and _error.npy, each
// pixel's error from its gather lattice's spread). With --splits=FILE the refined interface
// and the products solve_field wrote with that option; the pictures' names end in
// _splits-<FILE's name>.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/earlier/field/store.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/earlier/read/field_read.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/earlier/solve/entry_errors.hpp"
#include "bolt/earlier/solve/solve.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const SplitsOption sp = take_splits_option(argc, argv);
    if (argc != 16) {
        std::fprintf(stderr,
                     "usage: %s SCENE WIDTH HEIGHT g e n K l_p l_d m q lamp_p lamp_d "
                     "env_p env_d [--splits=FILE]\n",
                     argv[0]);
        return 2;
    }
    const int width = std::atoi(argv[2]), height = std::atoi(argv[3]);
    const int g = std::atoi(argv[4]);
    const std::string e_arg = argv[5];
    const Real e = e_arg == "inf" ? INFINITY : std::atof(argv[5]);
    const int n = std::atoi(argv[6]), K = std::atoi(argv[7]);
    const int l_p = std::atoi(argv[8]), l_d = std::atoi(argv[9]);
    const int m = std::atoi(argv[10]), q = std::atoi(argv[11]);
    const int lamp_p = std::atoi(argv[12]), lamp_d = std::atoi(argv[13]);
    const int env_p = std::atoi(argv[14]), env_d = std::atoi(argv[15]);
    const Scene scene = scene_by_name(argv[1], width, height);
    const auto t0 = std::chrono::steady_clock::now();
    const Interface itf = build_interface(scene, n, K, {}, sp.splits);
    const std::string sdir = solve_dir(field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d) + sp.tag, m,
                                       q, lamp_p, lamp_d, env_p, env_d);
    const Solution s = load_solution(sdir);
    EntryErrors ee = load_entry_errors(sdir);
    const Ownership own = own_scene(scene);
    const FieldReader reader(scene, itf, make_cells(scene, own), make_cells(scene, own), s.u,
                             s.xu, std::move(ee.D_dir), std::move(ee.D_pos), g, e);
    guard::reset();
    const int pixels = width * height;
    std::vector<Real> rgb(static_cast<std::size_t>(3 * pixels)), err(rgb.size());
    FieldReadStats total;
#pragma omp parallel
    {
        FieldReadStats st;
#pragma omp for schedule(dynamic, 8)
        for (int p = 0; p < pixels; ++p) {
            Colour se;
            const Colour c = reader.pixel(p % width, p / width, &se, st);
            for (int ch = 0; ch < 3; ++ch) {
                rgb[static_cast<std::size_t>(3 * p + ch)] = c[ch];
                err[static_cast<std::size_t>(3 * p + ch)] = se[ch];
            }
        }
        guard::flush();
#pragma omp critical
        {
            total.reads += st.reads;
            total.events += st.events;
            total.bare_segments += st.bare_segments;
            total.bare_events += st.bare_events;
            total.bare_shadow_rays += st.bare_shadow_rays;
            if (total.refused_dir.empty()) {
                total.refused_dir.assign(scene.regions.size(), 0);
                total.refused_pos.assign(scene.regions.size(), 0);
            }
            for (std::size_t c = 0; c < st.refused_dir.size(); ++c) {
                total.refused_dir[c] += st.refused_dir[c];
                total.refused_pos[c] += st.refused_pos[c];
            }
            total.unreadable += st.unreadable;
            total.sinks += st.sinks;
            total.cuts += st.cuts;
            total.absorbed += st.absorbed;
            total.shadow_rays += st.shadow_rays;
            total.segments += st.segments;
            total.env_crossings += st.env_crossings;
        }
    }
    const Real secs =
        std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    Real mean = 0.0, var = 0.0;
    for (std::size_t k = 0; k < rgb.size(); ++k) {
        mean += rgb[k];
        var += err[k] * err[k];
    }
    mean /= static_cast<Real>(rgb.size());
    const Real se = std::sqrt(var) / static_cast<Real>(rgb.size());
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_field_n" +
                             std::to_string(n) + "_K" + std::to_string(K) + "_lp" + std::to_string(l_p) + "_ld" +
                             std::to_string(l_d) + "_g" + std::to_string(g) + "_e" + e_arg + sp.tag;
    write_picture(base, width, height, rgb);
    write_npy(base + "_error.npy", err,
              {static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3});
    std::printf("field %s %dx%d g %d e %s (n %d K %d l_p %d l_d %d m %d q %d): mean pixel "
                "%.6f +- %.6f; %.1f s -> %s.ppm\n",
                scene.name.c_str(), width, height, g, e_arg.c_str(), n, K, l_p, l_d, m, q,
                mean, se, secs, base.c_str());
    long refused_dir = 0, refused_pos = 0;
    for (std::size_t c = 0; c < total.refused_dir.size(); ++c) {
        refused_dir += total.refused_dir[c];
        refused_pos += total.refused_pos[c];
    }
    const Real candidates = static_cast<Real>(total.reads + refused_dir + refused_pos);
    std::printf("  a pixel: %.2f segments, %.2f surface events, %.2f shadow rays, %.2f reads; "
                "the pass for L(p): %.2f segments, %.2f surface events, %.2f shadow rays; "
                "%.2f face crossings after a read for the environment; candidate reads refused "
                "by the direction term %.1f %%, by the position term %.1f %%; unreadable %ld, "
                "sinks %ld, absorbed %ld, cuts %ld; content accesses from outside cells %llu\n",
                static_cast<Real>(total.segments) / pixels,
                static_cast<Real>(total.events) / pixels,
                static_cast<Real>(total.shadow_rays) / pixels,
                static_cast<Real>(total.reads) / pixels,
                static_cast<Real>(total.bare_segments) / pixels,
                static_cast<Real>(total.bare_events) / pixels,
                static_cast<Real>(total.bare_shadow_rays) / pixels,
                static_cast<Real>(total.env_crossings) / pixels,
                candidates > 0 ? 100.0 * refused_dir / candidates : 0.0,
                candidates > 0 ? 100.0 * refused_pos / candidates : 0.0, total.unreadable,
                total.sinks, total.absorbed, total.cuts,
                static_cast<unsigned long long>(guard::outside()));
    for (std::size_t c = 0; c < total.refused_dir.size(); ++c) {
        if (total.refused_dir[c] + total.refused_pos[c] > 0) {
            std::printf("    refused at %-14s by direction %ld, by position %ld\n",
                        scene.regions[c].name.c_str(), total.refused_dir[c],
                        total.refused_pos[c]);
        }
    }
    return guard::outside() == 0 ? 0 : 1;
}
