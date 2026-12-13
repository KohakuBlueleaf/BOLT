// Property: the radiance of a diffuse slab, by the rays-only walk on unified cells, against its closed forms
// (docs/implementation.md 6). A diffuse slab of albedo rho under a point light of intensity I at height h has, at a
// point x of its top face seen from above, the radiance L = rho I cos(theta) / (pi r^2) (r the distance to the
// light, theta the angle at the slab); under a constant environment of radiance Le every point of the slab shows
// rho Le and every direction that misses it Le. The pictures are compared with the closed form by blocks of
// 8 x 8 pixels in standard errors. Each line says the arrangement, what was measured, the theoretical value and the
// error; nothing is judged.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

    constexpr int BLOCK = 8;

    struct Picture {
        int width = 0, height = 0;
        std::vector<Real> mean, error;
    };

    struct Compared {
        Real z = 0.0, deviation = 0.0, relative = 0.0, worst = 0.0;
        int blocks = 0;
    };

    // a - b: a pixel is the mean of its channels, its error the mean of the channels' errors (an upper bound: the
    // channels of a sample are one sample); the mean of the picture and each block of BLOCK x BLOCK pixels, in
    // standard errors.
    Compared compare(const Picture& a, const Picture& b) {
        Compared c;
        const auto pixel = [](const Picture& p, int i, int j, Real* m, Real* e) {
            const std::size_t k = 3 * (static_cast<std::size_t>(j) * p.width + i);
            *m = (p.mean[k] + p.mean[k + 1] + p.mean[k + 2]) / 3.0;
            *e = (p.error[k] + p.error[k + 1] + p.error[k + 2]) / 3.0;
        };
        Real sum = 0.0, var = 0.0, mean_b = 0.0;
        for (int j = 0; j < a.height; ++j) {
            for (int i = 0; i < a.width; ++i) {
                Real ma, ea, mb, eb;
                pixel(a, i, j, &ma, &ea);
                pixel(b, i, j, &mb, &eb);
                sum += ma - mb;
                var += ea * ea + eb * eb;
                mean_b += mb;
            }
        }
        const Real n = static_cast<Real>(a.width) * a.height;
        c.deviation = sum / n;
        c.relative = sum / mean_b;
        c.z = var > 0.0 ? sum / std::sqrt(var) : 0.0;
        for (int j0 = 0; j0 < a.height; j0 += BLOCK) {
            for (int i0 = 0; i0 < a.width; i0 += BLOCK) {
                Real d = 0.0, v = 0.0;
                for (int j = j0; j < std::min(a.height, j0 + BLOCK); ++j) {
                    for (int i = i0; i < std::min(a.width, i0 + BLOCK); ++i) {
                        Real ma, ea, mb, eb;
                        pixel(a, i, j, &ma, &ea);
                        pixel(b, i, j, &mb, &eb);
                        d += ma - mb;
                        v += ea * ea + eb * eb;
                    }
                }
                c.blocks += 1;
                c.worst = std::max(c.worst, v > 0.0 ? std::fabs(d) / std::sqrt(v) : Real(0));
            }
        }
        return c;
    }

    ArrangementCounts counts() {
        ArrangementCounts c;
        c.n = 4;
        c.K = 2;
        c.passage = {2, 2, 16, 1};
        c.handover_m = 4;
        c.table_s = 4;
        return c;
    }

    WalkOptions walk_options() {
        WalkOptions w;
        w.max_events = 128;
        w.max_steps = 512;
        w.stream = 7;
        return w;
    }

    Picture carry(const std::string& name, int w, int h, int samples) {
        const BoundArrangement a = bind(make_arrangement(name, w, h, counts()), counts());
        const Carrier carrier(a.pointers());
        const CarryPicture r = carry_render(carrier, a.camera, samples, walk_options());
        return {r.width, r.height, r.mean, r.error};
    }

    void slab(const std::string& name, int w, int h, int samples) {
        const Picture got = carry(name, w, h, samples);
        const Arrangement a = make_arrangement(name, w, h, counts());
        const Colour rho{0.60, 0.55, 0.50};
        Picture truth{w, h, std::vector<Real>(3 * static_cast<std::size_t>(w) * h),
                      std::vector<Real>(3 * static_cast<std::size_t>(w) * h, 0.0)};
        for (int j = 0; j < h; ++j) {
            for (int i = 0; i < w; ++i) {
                const Vec3 d = a.camera.direction(i, j), o = a.camera.position;
                Colour value{};
                bool hit = false;
                if (d.y < 0.0) {
                    const Real t = -o.y / d.y;
                    const Vec3 x = o + t * d;
                    hit = std::fabs(x.x) <= 3.0 && std::fabs(x.z) <= 3.0;
                    if (hit && name == "slab_point") {
                        const Vec3 light{0.5, 1.5, 0.3};
                        const Colour I{4.0, 3.0, 2.0};
                        const Vec3 v = light - x;
                        const Real r2 = dot(v, v);
                        value = (v.y / std::sqrt(r2) / (PI * r2)) * (rho * I);
                    } else if (hit) {
                        value = 0.8 * rho;
                    }
                }
                if (!hit && name == "slab_env") {
                    value = {0.8, 0.8, 0.8};
                }
                for (int ch = 0; ch < 3; ++ch) {
                    truth.mean[3 * (static_cast<std::size_t>(j) * w + i) + ch] = value[ch];
                }
            }
        }
        const Compared c = compare(got, truth);
        const bool point = name == "slab_point";
        property_line(
            point
                ? "L = rho I cos(theta) / (pi r^2) at every pixel that sees the slab (r the distance to the point "
                  "light)"
                : "L = rho Le at every pixel that sees the slab and Le elsewhere (constant environment of radiance Le)",
            name + ", " + std::to_string(w) + " x " + std::to_string(h) + " pixels, " + std::to_string(samples) +
                " samples of the rays-only walk, blocks of " + std::to_string(BLOCK) + " x " + std::to_string(BLOCK),
            "mean over the pixels: picture minus closed form " + sci(c.deviation) + " (" + sci(c.relative) +
                " of the closed form, " + num(c.z) + " standard errors); worst of " + std::to_string(c.blocks) +
                " blocks " + num(c.worst) + " standard errors",
            "picture = closed form", sci(c.relative));
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const bool big = argc == 4;
    const int w = big ? std::atoi(argv[1]) : 32, h = big ? std::atoi(argv[2]) : 18;
    const int samples = big ? std::atoi(argv[3]) : 8;
    slab("slab_point", w, h, samples);
    slab("slab_env", w, h, samples);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
