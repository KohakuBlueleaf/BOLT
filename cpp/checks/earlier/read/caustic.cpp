// Check: the caustic's truth by light tracing (docs/implementation.md 11,
// read/caustic.hpp). F is the family L S+ D E (light of a smoothing emitter through
// sharp surfaces only, lighting the camera's first smoothing vertex D, seen directly).
// (1) mirror_tilt_wide (a lamp wide enough that the estimator resolves the caustic): F
//     by the estimator alone (a sample's estimate counting all minus the same sample's
//     without F where D is seen directly: exactly F's terms) against F by the light
//     tracer, pixel by pixel, a pixel's three channels one sample: no more than one in
//     a thousand, plus one, beyond 4 standard errors; and the totals within 4. The
//     light tracer gives a pixel's area mean, the estimator its central line: the
//     estimator runs on a picture BLOCK times finer, and the mean of a block's lines (a
//     midpoint rule) is set against the coarse pixel.
// (2) mirror_tilt (the small lamp): the totals within 4 standard errors (pixels shown,
//     not judged: the estimator hardly ever meets the small lamp through the mirror).
// (3) glass_caustic (13.2): the same with a glass ball under a wide lamp, the lines
//     followed by the control (the cells of a smooth dielectric are not built), the
//     estimator's picture 12 times finer.
// (4) room (no sharp surface): F is empty: the light tracer finds no particle of F and
//     adds 0, and the estimator without F equals it with F to the bit.
// Arguments: [WIDTH HEIGHT SAMPLES PARTICLES] (16 9 16 100000; the estimator's picture is 6
// times finer, so a coarse pixel has 36 x SAMPLES lines; the small lamp (2) and the glass
// ball take a quarter of the samples (the glass ball of the particles too: its lines make
// thousands of events). The estimator is the noisy side: at these counts (1) judges F's
// total to about 6 percent and so catches a fault of 25 percent; (2) and (3) are there
// to run the small lamp and the glass and judge only a fault of the order of the total.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/caustic.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    struct Family {
        std::vector<Real> mean, error;  // per pixel, the three channels' sum
        // Over every sample of the picture: the sums of F's term and of its square, and
        // the number of lines a pixel's value is the mean of.
        Real m1 = 0.0, m2 = 0.0;
        long lines = 0;
    };

    // F by the estimator alone: per pixel, the samples of (all - without F direct).
    template <class Tracer>
    Family by_estimator(const Tracer& world, const Camera& cam, int samples) {
        const int n = cam.width * cam.height;
        Family f;
        f.mean.assign(static_cast<std::size_t>(n), 0.0);
        f.error.assign(static_cast<std::size_t>(n), 0.0);
#pragma omp parallel for schedule(dynamic, 4)
        for (int p = 0; p < n; ++p) {
            PathStats stats;
            Real sum = 0.0, sq = 0.0;
            for (int s = 0; s < samples; ++s) {
                const Colour a =
                    estimate_path(world, cam, p % cam.width, p / cam.width, s, stats,
                                  Direct::NEXT_EVENT, 0, Count::ALL);
                const Colour b =
                    estimate_path(world, cam, p % cam.width, p / cam.width, s, stats,
                                  Direct::NEXT_EVENT, 0, Count::WITHOUT_FAMILY_DIRECT);
                const Real x = (a.x - b.x) + (a.y - b.y) + (a.z - b.z);
                sum += x;
                sq += x * x;
            }
            const Real m = sum / samples;
#pragma omp critical
            {
                f.m1 += sum;
                f.m2 += sq;
            }
            f.mean[static_cast<std::size_t>(p)] = m;
            f.error[static_cast<std::size_t>(p)] =
                std::sqrt(std::max<Real>(0.0, sq / samples - m * m) / (samples - 1));
        }
        f.lines = samples;
        return f;
    }

    // The estimator's picture is BLOCK times finer (the faceted glass ball's caustic has
    // structure the 6 x 6 lines of a pixel miss: 12 x 12 for it).
    constexpr int MIRROR_BLOCK = 6, GLASS_BLOCK = 12;

    int block_of(bool glass) {
        return glass ? GLASS_BLOCK : MIRROR_BLOCK;
    }

    // F by the estimator on the picture BLOCK times finer, as block means of its lines.
    // `glass`: the scene has a smooth dielectric (13.2), whose cells are not built: the
    // control follows the lines.
    Family by_blocks(const char* name, int w, int h, int samples, bool glass) {
        const int BLOCK = block_of(glass);
        const Scene fine = scene_by_name(name, BLOCK * w, BLOCK * h);
        Family f;
        if (glass) {
            f = by_estimator(ControlTracer(fine), fine.camera, samples);
        } else {
            const World world(fine, make_cells(fine, own_scene(fine)));
            f = by_estimator(world, fine.camera, samples);
        }
        Family b;
        b.m1 = f.m1;
        b.m2 = f.m2;
        b.lines = f.lines * BLOCK * BLOCK;
        b.mean.assign(static_cast<std::size_t>(w * h), 0.0);
        b.error.assign(static_cast<std::size_t>(w * h), 0.0);
        for (int j = 0; j < BLOCK * h; ++j) {
            for (int i = 0; i < BLOCK * w; ++i) {
                const std::size_t p = static_cast<std::size_t>(j * BLOCK * w + i);
                const std::size_t q =
                    static_cast<std::size_t>((j / BLOCK) * w + i / BLOCK);
                b.mean[q] += f.mean[p] / (BLOCK * BLOCK);
                b.error[q] += f.error[p] * f.error[p] / (BLOCK * BLOCK * BLOCK * BLOCK);
            }
        }
        for (Real& v : b.error) {
            v = std::sqrt(v);
        }
        return b;
    }

    bool compare(const char* name, int w, int h, int samples, long particles,
                 bool per_pixel, bool glass = false) {
        const Scene s = scene_by_name(name, w, h);
        const ControlTracer control(s);
        const Family e = by_blocks(name, w, h, samples, glass);
        const CausticPicture c =
            glass ? trace_caustic(s, control, control, particles)
                  : trace_caustic(s, control, World(s, make_cells(s, own_scene(s))),
                                  particles);
        long beyond = 0, lit = 0;
        Real te = 0.0, tp = 0.0, ve = 0.0, vp = 0.0;
        for (std::size_t q = 0; q < e.mean.size(); ++q) {
            const Real fp = c.mean[3 * q] + c.mean[3 * q + 1] + c.mean[3 * q + 2];
            te += e.mean[q];
            tp += fp;
            ve += e.error[q] * e.error[q];
            vp += c.error_sum[q] * c.error_sum[q];
            // The estimator's variance: its sample variance, but never below what its
            // own hits imply at the particles' value (F's term is 0 or a hit, so E[x^2]
            // = E[x] m2 / m1 under the hypothesis E[x] = the particles' value): a pixel
            // whose few lines met no hit has a sample variance of 0.
            const Real null_var =
                e.m1 > 0.0 ? std::max<Real>(fp, 0.0) * (e.m2 / e.m1) / e.lines : 0.0;
            const Real var = std::max(e.error[q] * e.error[q], null_var) +
                             c.error_sum[q] * c.error_sum[q];
            if (var > 0.0) {
                ++lit;
                if (std::abs(e.mean[q] - fp) > 4.0 * std::sqrt(var)) {
                    ++beyond;
                    std::printf(
                        "  pixel (%zu, %zu): estimator %.5f +- %.5f, particles %.5f "
                        "+- %.5f\n",
                        q % static_cast<std::size_t>(w),
                        q / static_cast<std::size_t>(w), e.mean[q], e.error[q], fp,
                        c.error_sum[q]);
                }
            }
        }
        const Real z = (te - tp) / std::sqrt(ve + vp);
        const long allowed = static_cast<long>(e.mean.size()) / 1000 + 1;
        const bool ok = std::abs(z) < 4.0 && (!per_pixel || beyond <= allowed);
        std::printf(
            "%-16s %dx%d: F's total by the estimator (%d x %d spp) %.6f +- %.6f, by "
            "%ld particles %.6f +- %.6f (%ld of F, %ld connected): %+.2f standard "
            "errors; pixels with F %ld, beyond 4 standard errors %ld%s  %s\n",
            name, w, h, block_of(glass) * block_of(glass), samples, te, std::sqrt(ve), particles, tp,
            std::sqrt(vp), c.family, c.connected, z, lit, beyond,
            per_pixel ? "" : " (not judged)", ok ? "ok" : "FAIL");
        return ok;
    }

    bool empty(int w, int h, int samples, long particles) {
        const Scene s = scene_room(w, h);
        const World world(s, make_cells(s, own_scene(s)));
        const ControlTracer control(s);
        const CausticPicture c = trace_caustic(s, control, world, particles);
        Real added = 0.0;
        for (Real v : c.mean) {
            added = std::max(added, std::abs(v));
        }
        const Rendering a = render(world, s.camera, samples);
        const Rendering b = render(world, s.camera, samples, Direct::NEXT_EVENT, 0,
                                   Count::WITHOUT_FAMILY_DIRECT);
        long differ = 0;
        for (std::size_t k = 0; k < a.mean.size(); ++k) {
            differ += a.mean[k] != b.mean[k] || a.error[k] != b.error[k];
        }
        const bool ok = c.family == 0 && added == 0.0 && differ == 0;
        std::printf(
            "room (no sharp surface): particles of F %ld, largest value added "
            "%.1e; the estimator without F against with F: channels differing "
            "%ld of %zu  %s\n",
            c.family, added, differ, a.mean.size(), ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 4 ? std::atoi(argv[1]) : 16;
    const int h = argc > 4 ? std::atoi(argv[2]) : 9;
    const int samples = argc > 4 ? std::atoi(argv[3]) : 16;
    const long particles = argc > 4 ? std::atol(argv[4]) : 100000;
    const auto t0 = std::chrono::steady_clock::now();
    const auto lap = [&](const char* what) {
        std::printf("  (%s: %.1f s so far)\n", what,
                    std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count());
    };
    bool ok = compare("mirror_tilt_wide", w, h, samples, particles, true);
    lap("mirror_tilt_wide");
    ok = compare("mirror_tilt", w, h, std::max(1, samples / 4), particles, false) && ok;
    lap("mirror_tilt");
    ok = compare("glass_caustic", w, h, std::max(1, samples / 4), particles / 4, true, true) && ok;
    lap("glass_caustic");
    ok = empty(w, h, 4, particles / 10) && ok;
    lap("room");
    return ok ? 0 : 1;
}
