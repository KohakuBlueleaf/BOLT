// Check: a mirror lying flush in a wall (docs/implementation.md 11, scene mirror_wall).
// In the control, the picture seen in the mirror equals the picture of the reflected
// room through the reflected camera times k: the reflected camera's line through a
// pixel is the camera's line reflected in the mirror's plane, which from the mirror
// point on is the reflected line. Picture B starts every camera line that meets the
// mirror at its mirror point, along the reflected direction, with no weight k.
// (1) With the same keyed numbers the paths are the same: on every pixel that sees the
//     mirror, A = k B channel by channel to rounding (1e-12 of the mean).
// (2) With other keys for B, within noise: per pixel, the three channels taken as ONE
//     sample (they share paths), z = (A - k B) / its standard error: the pooled z of
//     all mirror pixels below 4 and the share of pixels beyond 4 at most one in a
//     thousand, plus one.
// Arguments: [WIDTH HEIGHT SAMPLES] (48 27 64).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    // The mirror of scene mirror_wall: its triangles' plane, normal, bounds and weight.
    struct Flush {
        int plane = -1;
        Vec3 normal, lo, hi;
        Colour k;
    };

    Flush find_mirror(const Scene& s, const ControlTracer& c) {
        Flush f;
        f.lo = {std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max(),
                std::numeric_limits<Real>::max()};
        f.hi = {-std::numeric_limits<Real>::max(), -std::numeric_limits<Real>::max(),
                -std::numeric_limits<Real>::max()};
        for (std::size_t i = 0; i < s.triangles.size(); ++i) {
            const Triangle& t = s.triangles[i];
            const Material& m = s.materials[static_cast<std::size_t>(t.material)];
            if (!m.mirror) {
                continue;
            }
            f.plane = c.planes()[i];
            f.normal = c.frames()[i].m;
            f.k = m.rho;
            for (const Vec3& p : t.p) {
                f.lo = {std::min(f.lo.x, p.x), std::min(f.lo.y, p.y),
                        std::min(f.lo.z, p.z)};
                f.hi = {std::max(f.hi.x, p.x), std::max(f.hi.y, p.y),
                        std::max(f.hi.z, p.z)};
            }
        }
        return f;
    }

    // The point where the camera's line meets the mirror, if it does (inside its
    // bounds).
    bool meets(const Flush& f, Vec3 o, Vec3 d, Vec3* p) {
        const Real along = dot(f.normal, d);
        if (along >= 0.0) {
            return false;
        }
        const Real t = dot(f.normal, f.lo - o) / along;
        *p = o + t * d;
        const Real tol = numerics().check_mirror_bounds * length(f.hi - f.lo);
        for (int a = 0; a < 3; ++a) {
            if ((*p)[a] < f.lo[a] - tol || (*p)[a] > f.hi[a] + tol) {
                return false;
            }
        }
        return true;
    }

    // Picture B's tracer: the control, a camera line that meets the mirror started at
    // its mirror point along the reflected direction.
    struct Reflected {
        const ControlTracer& c;
        const Flush& f;
        PathEvent trace_camera(Vec3 o, Vec3 d, Real depth = TRANSMITTANCE) const {
            Vec3 p;
            if (meets(f, o, d, &p)) {
                return c.trace_ray(p, d - (2.0 * dot(d, f.normal)) * f.normal, f.plane,
                                   depth);
            }
            return c.trace_camera(o, d, depth);
        }
        PathEvent trace_from(const PathEvent& e, Vec3 d,
                             Real depth = TRANSMITTANCE) const {
            return c.trace_from(e, d, depth);
        }
        Vec3 sample(const PathEvent& e, Vec2 u) const { return c.sample(e, u); }
        Real response(const PathEvent& e, Vec3 toward) const {
            return c.response(e, toward);
        }
        LightPoint light(Real u, Vec2 uv, Vec3 x) const { return c.light(u, uv, x); }
        Real total_light_area() const { return c.total_light_area(); }
        int cut() const { return c.cut(); }
        bool is(const PathEvent& e, const LightPoint& l) const { return c.is(e, l); }
        Colour environment() const { return c.environment(); }
    };

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 48;
    const int h = argc > 3 ? std::atoi(argv[2]) : 27;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 64;
    const Scene s = scene_mirror_wall(w, h);
    const ControlTracer control(s);
    const Flush f = find_mirror(s, control);
    const Reflected reflected{control, f};
    const Camera& cam = s.camera;
    const int other = 1 << 28;  // B's keys for (2)
    long pixels = 0, beyond = 0;
    Real worst = 0.0, mean = 0.0, zsum = 0.0, z2 = 0.0;
    std::vector<Real> same_a, same_b;
    PathStats stats;
    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            Vec3 p;
            if (!meets(f, cam.eye, camera_direction(cam, i, j), &p)) {
                continue;
            }
            ++pixels;
            Real sa = 0.0, sa2 = 0.0, sb = 0.0, sb2 = 0.0;
            for (int n = 0; n < spp; ++n) {
                const Colour a = estimate_path(control, cam, i, j, n, stats);
                const Colour b = estimate_path(reflected, cam, i, j, n, stats);
                // (1) the same keys: A = k B channel by channel.
                worst = std::max({worst, std::abs(a.x - f.k.x * b.x),
                                  std::abs(a.y - f.k.y * b.y),
                                  std::abs(a.z - f.k.z * b.z)});
                mean += a.x + a.y + a.z;
                // (2) other keys for B, the three channels as one sample.
                const Colour c = estimate_path(reflected, cam, i, j, n + other, stats);
                const Real xa = a.x + a.y + a.z;
                const Real xb = f.k.x * c.x + f.k.y * c.y + f.k.z * c.z;
                sa += xa;
                sa2 += xa * xa;
                sb += xb;
                sb2 += xb * xb;
            }
            const Real ma = sa / spp, mb = sb / spp;
            const Real va = std::max<Real>(0.0, sa2 / spp - ma * ma) / (spp - 1);
            const Real vb = std::max<Real>(0.0, sb2 / spp - mb * mb) / (spp - 1);
            const Real z = (va + vb) > 0.0 ? (ma - mb) / std::sqrt(va + vb) : 0.0;
            zsum += ma - mb;
            z2 += va + vb;
            beyond += std::abs(z) > 4.0;
        }
    }
    mean /= 3.0 * static_cast<Real>(pixels) * spp;
    const Real pooled = z2 > 0.0 ? zsum / std::sqrt(z2) : 0.0;
    const bool one = pixels > 0 && worst <= numerics().check_mirror_same_keys * mean;
    const bool two = std::abs(pooled) < 4.0 && beyond <= pixels / 1000 + 1;
    std::printf(
        "mirror_wall, %ld pixels see the mirror (k %.2f %.2f %.2f), %d samples:\n",
        pixels, f.k.x, f.k.y, f.k.z, spp);
    std::printf("  same keys: largest |A - k B| of a channel %.3e of the mean  %s\n",
                worst / mean, one ? "ok" : "FAIL");
    std::printf(
        "  other keys: pooled %+.2f standard errors, pixels beyond 4: %ld of %ld  %s\n",
        pooled, beyond, pixels, two ? "ok" : "FAIL");
    return one && two ? 0 : 1;
}
