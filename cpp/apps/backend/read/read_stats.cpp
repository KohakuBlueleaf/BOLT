// The statistics of one configuration (docs/formulation.md 9.4, (Z)): R runs of read_scene with
// different `batch=` (different keys for everything keyed) and the reference's batches, read by
// pixel (a pixel is the mean of its three channels).
//   m  the mean of the R pictures, v their sample variance (R - 1 degrees of freedom),
//   r  the reference and sigma_r its standard error,
//   bias  the predicted centre (0, or the refinement's centre: `finer=`),
//   z  = (m - r - bias) / sqrt(v / R + sigma_r^2)        and z0 the same with the bias left out.
// If the prediction holds, z follows Student's distribution of R - 1 degrees of freedom: the
// shares of pixels with |z| below 1, 2 and 3 are printed beside that distribution's, for z and
// z0, for all pixels, for the pixels whose rows hold an entry with no estimate, and for the
// others; the slope and the correlation of (m - r) against the bias; the measured mean squared
// bias (the mean of (m - r)^2 less the mean of the variance of (m - r)) beside the mean of the
// predicted bias squared.
// With `finer=P2 finer_count=R2 [f=2]` the centre is the refinement's, in the place of the pictures' `_centre`:
// centre = f x (m - m2), m2 the mean of R2 runs of P2 (the same scene and size at bins twice as fine);
// f = 2 is the first-order factor (the bias halves with the bins), 4/3 the second-order one (it falls by
// four): the statistics are printed for both. m2's own variance is added to the pixel's variance by f^2 v2 / R2.
// Instruments of the acceptance (always printed, one line `SCALES ...`): (a) the error m - r split by scale: its
// low-pass part (a Gaussian of `lowpass` pixels, default 4; the part no filter repairs) and the rest, the rms of
// each over the mean of the reference, and their maps OUT_lowpass.npy, OUT_rest.npy; (b) with `other=P3
// other_count=R3` (the same scene at a slightly different discretisation, n + 1 or one pencil more, read with no
// reference): the low-pass rms of the difference of the two means over the mean, and its map OUT_moves.npy:
// structure of ours moves, the scene's does not.
// (b2) THE PERIODIC PART: with `band=Y0:Y1 cols=X0:X1` (rows and columns of a wall) and `other=`: the profile along the
// columns (the mean of the rows of the band, a quadratic trend removed, a Hann window) of the picture at n and at
// the other discretisation, its strongest periodic component (period in pixels, amplitude over the profile's mean) and
// each one's amplitude at the other's period: the structure of ours has the period of the elements, which moves with n
// (`PERIODIC`).
// Usage: read_stats WIDTH HEIGHT OUT_BASE prefix=P count=R [first=0] ref=BASE [tag=TEXT]
// (the run i is P_b<i>: P_b<i>.npy, and P_b0_cell.npy for the classes of (c)). Writes OUT_BASE_{z,z0,bias,diff,var}.npy
// (height x width), OUT_BASE_stats.txt (the table) and prints it and ONE line `STATS ...`.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "../../common/accum.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    constexpr Accum PI_VALUE = 3.14159265358979323846;

    // The thresholds of the continued fraction below (both in Accum, double): a term whose size is under
    // LENTZ_TINY is taken as LENTZ_TINY so that nothing is divided by zero, and the fraction has converged
    // when a factor of it differs from 1 by under LENTZ_CONVERGED, a few units of the last place of a double.
    constexpr Accum LENTZ_TINY = 1e-300;
    constexpr Accum LENTZ_CONVERGED = 1e-15;

    // The regularised incomplete beta function I_x(a, b) by the continued fraction (modified
    // Lentz).
    Accum incomplete_beta(Accum a, Accum b, Accum x) {
        if (x <= 0.0) {
            return 0.0;
        }
        if (x >= 1.0) {
            return 1.0;
        }
        const Accum ln_front =
            std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log1p(-x);
        const auto fraction = [&](Accum aa, Accum bb, Accum xx) {
            const Accum tiny = LENTZ_TINY;
            Accum c = 1.0, d = 1.0 - (aa + bb) * xx / (aa + 1.0);
            d = std::fabs(d) < tiny ? 1.0 / tiny : 1.0 / d;
            Accum h = d;
            for (int m = 1; m <= 500; ++m) {
                const Accum m2 = 2.0 * m;
                Accum num = m * (bb - m) * xx / ((aa + m2 - 1.0) * (aa + m2));
                d = 1.0 + num * d;
                d = std::fabs(d) < tiny ? 1.0 / tiny : 1.0 / d;
                c = 1.0 + num / c;
                c = std::fabs(c) < tiny ? tiny : c;
                h *= d * c;
                num = -(aa + m) * (aa + bb + m) * xx / ((aa + m2) * (aa + m2 + 1.0));
                d = 1.0 + num * d;
                d = std::fabs(d) < tiny ? 1.0 / tiny : 1.0 / d;
                c = 1.0 + num / c;
                c = std::fabs(c) < tiny ? tiny : c;
                const Accum delta = d * c;
                h *= delta;
                if (std::fabs(delta - 1.0) < LENTZ_CONVERGED) {
                    break;
                }
            }
            return h;
        };
        if (x < (a + 1.0) / (a + b + 2.0)) {
            return std::exp(ln_front) * fraction(a, b, x) / a;
        }
        return 1.0 - std::exp(ln_front) * fraction(b, a, 1.0 - x) / b;
    }

    // P(|T| < c) for Student's distribution of `dof` degrees of freedom.
    Accum student_inside(Accum dof, Accum c) {
        return 1.0 - incomplete_beta(0.5 * dof, 0.5, dof / (dof + c * c));
    }

    Real pixel_mean(const std::vector<Real>& v, std::size_t p) {
        return (v[3 * p] + v[3 * p + 1] + v[3 * p + 2]) / 3.0;
    }

    struct Shares {
        long n = 0, in1 = 0, in2 = 0, in3 = 0;
        void add(Accum z) {
            n += 1;
            in1 += std::fabs(z) < 1.0 ? 1 : 0;
            in2 += std::fabs(z) < 2.0 ? 1 : 0;
            in3 += std::fabs(z) < 3.0 ? 1 : 0;
        }
        Accum share(int k) const {
            const long c = k == 1 ? in1 : k == 2 ? in2 : in3;
            return n > 0 ? static_cast<Accum>(c) / static_cast<Accum>(n) : 0.0;
        }
    };

    struct Fit {
        Accum slope = 0.0, correlation = 0.0;
    };

    // The least-squares slope of y on x and their correlation over the selected pixels.
    Fit fit(const std::vector<Accum>& x, const std::vector<Accum>& y, const std::vector<char>& use) {
        Accum n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        for (std::size_t k = 0; k < x.size(); ++k) {
            if (!use[k]) {
                continue;
            }
            n += 1;
            sx += x[k];
            sy += y[k];
            sxx += x[k] * x[k];
            syy += y[k] * y[k];
            sxy += x[k] * y[k];
        }
        Fit f;
        const Accum vx = sxx - sx * sx / n, vy = syy - sy * sy / n, cxy = sxy - sx * sy / n;
        f.slope = vx > 0.0 ? cxy / vx : 0.0;
        f.correlation = vx > 0.0 && vy > 0.0 ? cxy / std::sqrt(vx * vy) : 0.0;
        return f;
    }

    // A Gaussian low-pass of a picture (one value a pixel), `sigma` pixels, the weights renormalised at the border.
    std::vector<Accum> low_pass(const std::vector<Accum>& v, int width, int height, Accum sigma) {
        const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
        std::vector<Accum> kernel(static_cast<std::size_t>(2 * radius + 1));
        for (int k = -radius; k <= radius; ++k) {
            kernel[static_cast<std::size_t>(k + radius)] = std::exp(-0.5 * k * k / (sigma * sigma));
        }
        std::vector<Accum> tmp(v.size()), out(v.size());
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                Accum sum = 0.0, norm = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    const int x = i + k;
                    if (x < 0 || x >= width) {
                        continue;
                    }
                    const Accum w = kernel[static_cast<std::size_t>(k + radius)];
                    sum += w * v[static_cast<std::size_t>(j * width + x)];
                    norm += w;
                }
                tmp[static_cast<std::size_t>(j * width + i)] = sum / norm;
            }
        }
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                Accum sum = 0.0, norm = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    const int y = j + k;
                    if (y < 0 || y >= height) {
                        continue;
                    }
                    const Accum w = kernel[static_cast<std::size_t>(k + radius)];
                    sum += w * tmp[static_cast<std::size_t>(y * width + i)];
                    norm += w;
                }
                out[static_cast<std::size_t>(j * width + i)] = sum / norm;
            }
        }
        return out;
    }

    struct Periodic {
        Accum period = 0.0, amplitude = 0.0;
        std::vector<Accum> profile;
    };

    // The profile of a picture along the columns x0..x1 averaged over the rows y0..y1, a quadratic trend removed.
    std::vector<Accum> wall_profile(const std::vector<Accum>& v, int width, int x0, int x1, int y0, int y1) {
        const int n = x1 - x0;
        std::vector<Accum> p(static_cast<std::size_t>(n), 0.0);
        for (int x = 0; x < n; ++x) {
            for (int y = y0; y < y1; ++y) {
                p[static_cast<std::size_t>(x)] += v[static_cast<std::size_t>(y * width + x0 + x)] / (y1 - y0);
            }
        }
        // The quadratic fit by the normal equations (on t in [-1, 1]).
        Accum s[5] = {0, 0, 0, 0, 0}, b[3] = {0, 0, 0};
        for (int x = 0; x < n; ++x) {
            const Accum t = 2.0 * x / std::max(1, n - 1) - 1.0;
            for (int k = 0; k < 5; ++k) {
                s[k] += std::pow(t, k);
            }
            for (int k = 0; k < 3; ++k) {
                b[k] += std::pow(t, k) * p[static_cast<std::size_t>(x)];
            }
        }
        Accum a[3][4] = {{s[0], s[1], s[2], b[0]}, {s[1], s[2], s[3], b[1]}, {s[2], s[3], s[4], b[2]}};
        for (int i = 0; i < 3; ++i) {
            for (int r = i + 1; r < 3; ++r) {
                const Accum f = a[r][i] / a[i][i];
                for (int c = i; c < 4; ++c) {
                    a[r][c] -= f * a[i][c];
                }
            }
        }
        Accum coef[3];
        for (int i = 2; i >= 0; --i) {
            Accum sum = a[i][3];
            for (int c = i + 1; c < 3; ++c) {
                sum -= a[i][c] * coef[c];
            }
            coef[i] = sum / a[i][i];
        }
        for (int x = 0; x < n; ++x) {
            const Accum t = 2.0 * x / std::max(1, n - 1) - 1.0;
            p[static_cast<std::size_t>(x)] -= coef[0] + coef[1] * t + coef[2] * t * t;
        }
        return p;
    }

    // The amplitude of the profile at one period (a Hann window).
    Accum amplitude_at(const std::vector<Accum>& p, Accum period) {
        const int n = static_cast<int>(p.size());
        Accum re = 0.0, im = 0.0, w_sum = 0.0;
        for (int x = 0; x < n; ++x) {
            const Accum w = 0.5 - 0.5 * std::cos(2.0 * PI_VALUE * (x + 0.5) / n);
            const Accum ph = 2.0 * PI_VALUE * x / period;
            re += w * p[static_cast<std::size_t>(x)] * std::cos(ph);
            im -= w * p[static_cast<std::size_t>(x)] * std::sin(ph);
            w_sum += w;
        }
        return 2.0 * std::sqrt(re * re + im * im) / w_sum;
    }

    Periodic strongest(const std::vector<Accum>& p) {
        Periodic out;
        out.profile = p;
        for (Accum period = 12.0; period <= 0.5 * static_cast<Accum>(p.size()); period += 0.5) {
            const Accum a = amplitude_at(p, period);
            if (a > out.amplitude) {
                out.amplitude = a;
                out.period = period;
            }
        }
        return out;
    }

    Accum rms(const std::vector<Accum>& v) {
        Accum s = 0.0;
        for (const Accum x : v) {
            s += x * x;
        }
        return std::sqrt(s / static_cast<Accum>(v.size()));
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv,
                                     {"WIDTH HEIGHT OUT_BASE prefix=P count=R [first=0] ref=BASE [tag=TEXT]",
                                      3,
                                      {"band", "cols", "count", "edge_px", "finer", "finer_count", "first", "lowpass",
                                       "other", "other_count", "prefix", "ref", "tag"}},
                                     &taken)) {
        return 2;
    }
    std::vector<std::string> positional = taken.positional;
    std::map<std::string, std::string> keys = taken.keys;
    if (positional.size() != 3 || !keys.count("prefix") || !keys.count("count") || !keys.count("ref")) {
        std::fprintf(stderr, "usage: %s WIDTH HEIGHT OUT_BASE prefix=P count=R [first=0] ref=BASE [tag=TEXT]\n",
                     argv[0]);
        return 2;
    }
    const int width = std::atoi(positional[0].c_str()), height = std::atoi(positional[1].c_str());
    const std::string out = positional[2], prefix = keys["prefix"];
    const int R = std::atoi(keys["count"].c_str());
    const int first = keys.count("first") ? std::atoi(keys["first"].c_str()) : 0;
    const std::string tag = keys.count("tag") ? keys["tag"] : prefix;
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (R < 1) {
        std::fprintf(stderr, "count is 1 or more (1: the instruments of scale and period only, no variance)\n");
        return 2;
    }
    std::vector<Accum> m(pixels, 0.0), m2(pixels, 0.0), bias(pixels, 0.0);
    std::vector<Accum> noest_share(pixels, 0.0);
    std::vector<char> noest(pixels, 0);
    for (int i = 0; i < R; ++i) {
        const std::string base = prefix + "_b" + std::to_string(first + i);
        const std::vector<Real> pic = read_npy_f8(base + ".npy");
        if (pic.size() != 3 * pixels) {
            std::fprintf(stderr, "run %s has another size\n", base.c_str());
            return 2;
        }
        for (std::size_t p = 0; p < pixels; ++p) {
            const Accum v = pixel_mean(pic, p);
            m[p] += v;
            m2[p] += v * v;
        }
    }
    long any_noest = 0;
    for (std::size_t p = 0; p < pixels; ++p) {
        noest[p] = noest_share[p] / R >= 0.5 ? 1 : 0;
        any_noest += noest_share[p] > 0.0 ? 1 : 0;
    }
    // The finer runs.
    const bool refine = keys.count("finer") && keys.count("finer_count");
    const int R2 = refine ? std::atoi(keys["finer_count"].c_str()) : 0;
    std::vector<Accum> mf(pixels, 0.0), mf2(pixels, 0.0);
    for (int i = 0; refine && i < R2; ++i) {
        const std::vector<Real> pic = read_npy_f8(keys["finer"] + "_b" + std::to_string(i) + ".npy");
        if (pic.size() != 3 * pixels) {
            std::fprintf(stderr, "a finer run has another size\n");
            return 2;
        }
        for (std::size_t p = 0; p < pixels; ++p) {
            const Accum v = pixel_mean(pic, p);
            mf[p] += v;
            mf2[p] += v * v;
        }
    }
    const std::vector<Real> ref = read_npy_f8(keys["ref"] + ".npy");
    // RGB from one path is correlated. Use the SE measured on each path's
    // channel mean. For legacy files only a bound is available: the triangle
    // inequality on centred errors gives SE(mean) <= mean(SE).
    const std::string path = keys["ref"] + "_pixel_error.npy";
    const bool have_pixel_se = std::ifstream(path).good();
    const auto ref_error = read_npy_f8(have_pixel_se ? path : keys["ref"] + "_error.npy");
    std::printf("reference pixel SE: %s\n", have_pixel_se ? "measured" : "upper bound (legacy RGB; z conservative)");
    if (ref.size() != 3 * pixels || ref_error.size() != (have_pixel_se ? pixels : 3 * pixels)) {
        std::fprintf(stderr, "the reference has another size\n");
        return 2;
    }
    const Accum dof = std::max(1, R - 1);
    // One analysis: the centre is the runs' `_centre` (f < 0) or f x (m - m_finer).
    const auto analyse = [&](const std::string& suffix, const std::string& label, Accum f) {
        std::vector<Accum> z(pixels), z0(pixels), diff(pixels), var(pixels), width_run(pixels), bias_mean(pixels);
        Shares all_z, all_z0, no_z, no_z0, est_z, est_z0;
        Accum mean_sq_diff = 0.0, mean_var = 0.0, mean_bias_sq = 0.0, mean_sq_diff_est = 0.0, mean_var_est = 0.0,
              mean_bias_sq_est = 0.0, mean_bias = 0.0, mean_diff = 0.0;
        long estimated = 0;
        for (std::size_t p = 0; p < pixels; ++p) {
            const Accum mean = m[p] / R;
            const Accum v = std::max(0.0, (m2[p] - R * mean * mean) / std::max(1, R - 1));
            const Accum r = pixel_mean(ref, p);
            const Accum sr = have_pixel_se ? ref_error[p] : pixel_mean(ref_error, p);
            const Accum sr2 = sr * sr;
            const Accum d = mean - r;
            Accum b = bias[p] / R, var_diff = v / R + sr2;
            const Accum s0 = std::sqrt(v / R + sr2);
            if (f >= 0.0) {
                // d - b = (1 - f) m + f m_finer - r: its variance.
                const Accum mean_f = mf[p] / R2;
                const Accum vf = std::max(0.0, (mf2[p] - R2 * mean_f * mean_f) / std::max(1, R2 - 1));
                b = f * (mean - mean_f);
                var_diff = (1.0 - f) * (1.0 - f) * v / R + f * f * vf / R2 + sr2;
            }
            const Accum s = std::sqrt(var_diff);
            z[p] = s > 0.0 ? (d - b) / s : 0.0;
            z0[p] = s0 > 0.0 ? d / s0 : 0.0;
            diff[p] = d;
            var[p] = v;
            bias_mean[p] = b;
            all_z.add(z[p]);
            all_z0.add(z0[p]);
            (noest[p] ? no_z : est_z).add(z[p]);
            (noest[p] ? no_z0 : est_z0).add(z0[p]);
            mean_sq_diff += d * d;
            mean_var += var_diff;
            mean_bias_sq += b * b;
            mean_bias += b;
            mean_diff += d;
            if (!noest[p]) {
                estimated += 1;
                mean_sq_diff_est += d * d;
                mean_var_est += var_diff;
                mean_bias_sq_est += b * b;
            }
        }
        const Accum n = static_cast<Accum>(pixels);
        const std::vector<char> every(pixels, 1);
        std::vector<char> only_est(pixels);
        for (std::size_t p = 0; p < pixels; ++p) {
            only_est[p] = !noest[p];
        }
        const Fit f_all = fit(bias_mean, diff, every), f_est = fit(bias_mean, diff, only_est);
        const Accum measured = mean_sq_diff / n - mean_var / n, predicted = mean_bias_sq / n;
        const Accum measured_est = estimated > 0 ? mean_sq_diff_est / estimated - mean_var_est / estimated : 0.0,
                    predicted_est = estimated > 0 ? mean_bias_sq_est / estimated : 0.0;

        const std::vector<std::size_t> shape{static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
        const auto save = [&](const char* name, const std::vector<Accum>& v) {
            std::vector<Real> r(v.begin(), v.end());
            write_npy(out + "_" + name + ".npy", r, shape);
        };
        save(("z" + suffix).c_str(), z);
        save(("z0" + suffix).c_str(), z0);
        save(("bias" + suffix).c_str(), bias_mean);
        save(("diff" + suffix).c_str(), diff);
        save(("var" + suffix).c_str(), var);

        std::ostringstream t;
        char line[400];
        t << "configuration " << label << ": R = " << R << " runs, " << width << " x " << height << " pixels, "
          << static_cast<long>(dof) << " degrees of freedom; reference SE in z: "
          << (have_pixel_se ? "measured" : "upper bound from RGB") << '\n';
        std::snprintf(line, sizeof line, "%-34s %10s %10s %10s | %10s %10s %10s\n", "share of pixels with |z| below",
                      "1", "2", "3", "t(1)", "t(2)", "t(3)");
        t << line;
        const auto row = [&](const char* label, const Shares& s) {
            std::snprintf(line, sizeof line, "%-34s %10.4f %10.4f %10.4f | %10.4f %10.4f %10.4f  (%ld pixels)\n", label,
                          s.share(1), s.share(2), s.share(3), student_inside(dof, 1.0), student_inside(dof, 2.0),
                          student_inside(dof, 3.0), s.n);
            t << line;
        };
        row("z, all pixels", all_z);
        row("z without the bias, all pixels", all_z0);
        row("z, pixels with no estimate", no_z);
        row("z without the bias, no estimate", no_z0);
        row("z, the others", est_z);
        row("z without the bias, the others", est_z0);
        std::snprintf(line, sizeof line,
                      "slope of (m - r) on the predicted bias: all pixels %.3f (correlation %.3f), pixels with an "
                      "estimate %.3f (%.3f)\n",
                      f_all.slope, f_all.correlation, f_est.slope, f_est.correlation);
        t << line;
        std::snprintf(line, sizeof line,
                      "mean squared bias: %s %.4e (mean of (m - r)^2 %.4e less variance term %.4e), "
                      "predicted %.4e (mean of bias^2); pixels with an estimate: %s %.4e, predicted %.4e\n",
                      have_pixel_se ? "measured" : "lower estimate", measured, mean_sq_diff / n, mean_var / n,
                      predicted, have_pixel_se ? "measured" : "lower estimate", measured_est, predicted_est);
        t << line;
        std::snprintf(line, sizeof line, "mean of m - r %+.4e, mean of the predicted bias %+.4e\n", mean_diff / n,
                      mean_bias / n);
        t << line;
        std::printf("%s", t.str().c_str());
        std::ofstream(out + suffix + "_stats.txt") << t.str();
        std::printf("STATS %s R=%d dof=%d inside1=%.4f(t %.4f) inside2=%.4f(t %.4f) inside3=%.4f(t %.4f) "
                    "z0_inside1=%.4f z0_inside2=%.4f z0_inside3=%.4f slope=%.3f corr=%.3f %s=%.4e "
                    "msb_predicted=%.4e noest_pixels=%ld\n",
                    label.c_str(), R, static_cast<int>(dof), all_z.share(1), student_inside(dof, 1.0), all_z.share(2),
                    student_inside(dof, 2.0), all_z.share(3), student_inside(dof, 3.0), all_z0.share(1),
                    all_z0.share(2), all_z0.share(3), f_all.slope, f_all.correlation,
                    have_pixel_se ? "msb_measured" : "msb_lower_estimate", measured, predicted, no_z.n);
    };
    if (refine) {
        analyse("_f2", tag + " refinement f=2", 2.0);
        analyse("_f43", tag + " refinement f=4/3", 4.0 / 3.0);
    } else {
        analyse("", tag, -1.0);
    }
    {
        // (a) the error by scale and (b) what moves with the discretisation.
        const Accum sigma = keys.count("lowpass") ? std::atof(keys["lowpass"].c_str()) : 4.0;
        std::vector<Accum> err(pixels), rf(pixels), mean_of(pixels);
        Accum mean_r = 0.0;
        for (std::size_t p = 0; p < pixels; ++p) {
            mean_of[p] = m[p] / R;
            rf[p] = pixel_mean(ref, p);
            err[p] = mean_of[p] - rf[p];
            mean_r += rf[p];
        }
        mean_r /= static_cast<Accum>(pixels);
        const std::vector<Accum> low = low_pass(err, width, height, sigma);
        std::vector<Accum> rest(pixels);
        for (std::size_t p = 0; p < pixels; ++p) {
            rest[p] = err[p] - low[p];
        }
        const std::vector<std::size_t> shape2{static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
        const auto save2 = [&](const char* name, const std::vector<Accum>& v) {
            std::vector<Real> r(v.begin(), v.end());
            write_npy(out + "_" + name + ".npy", r, shape2);
        };
        save2("lowpass", low);
        save2("rest", rest);
        Accum moves_rms = -1.0;
        if (keys.count("other") && keys.count("other_count")) {
            const int R3 = std::atoi(keys["other_count"].c_str());
            std::vector<Accum> mo(pixels, 0.0);
            for (int i = 0; i < R3; ++i) {
                const std::vector<Real> pic = read_npy_f8(keys["other"] + "_b" + std::to_string(i) + ".npy");
                for (std::size_t p = 0; p < pixels; ++p) {
                    mo[p] += pixel_mean(pic, p) / R3;
                }
            }
            std::vector<Accum> d(pixels);
            for (std::size_t p = 0; p < pixels; ++p) {
                d[p] = mean_of[p] - mo[p];
            }
            const std::vector<Accum> dl = low_pass(d, width, height, sigma);
            save2("moves", dl);
            moves_rms = rms(dl) / mean_r;
        }
        // (c) the order: with `finer=` (pictures at bins twice as fine) the low-pass error at n and at 2n and its ratio
        // (2 = first order, 4 = second), for all pixels, for those within `edge_px` pixels of a change of the cell met
        // first (a part's edge: a room's corner, an object's edge; needs P_b0_cell.npy) and for the rest.
        if (refine) {
            std::vector<Accum> err2(pixels);
            for (std::size_t p = 0; p < pixels; ++p) {
                err2[p] = mf[p] / R2 - rf[p];
            }
            const std::vector<Accum> low2 = low_pass(err2, width, height, sigma);
            std::vector<char> near(pixels, 0);
            const int reach = keys.count("edge_px") ? std::atoi(keys["edge_px"].c_str()) : 3;
            bool classes = false;
            {
                std::ifstream probe(prefix + "_b0_cell.npy");
                classes = probe.good();
            }
            if (classes) {
                const std::vector<Real> cell = read_npy_f8(prefix + "_b0_cell.npy");
                for (int j = 0; j < height; ++j) {
                    for (int i = 0; i < width; ++i) {
                        const std::size_t p = static_cast<std::size_t>(j * width + i);
                        for (int dj = -reach; dj <= reach && !near[p]; ++dj) {
                            for (int di = -reach; di <= reach; ++di) {
                                const int x = i + di, y = j + dj;
                                if (x >= 0 && x < width && y >= 0 && y < height &&
                                    cell[static_cast<std::size_t>(y * width + x)] != cell[p]) {
                                    near[p] = 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            const auto part = [&](const std::vector<Accum>& v, int which) {
                Accum sum = 0.0;
                long count = 0;
                for (std::size_t p = 0; p < pixels; ++p) {
                    if (which == 0 || (which == 1) == (near[p] != 0)) {
                        sum += v[p] * v[p];
                        count += 1;
                    }
                }
                return count > 0 ? std::sqrt(sum / static_cast<Accum>(count)) / mean_r : 0.0;
            };
            std::printf("ORDER %s lowpass_sigma=%g all: n %.4e 2n %.4e ratio %.2f", tag.c_str(), sigma, part(low, 0),
                        part(low2, 0), part(low2, 0) > 0.0 ? part(low, 0) / part(low2, 0) : 0.0);
            if (classes) {
                std::printf(
                    " | within %d px of a part's edge (%ld px): n %.4e 2n %.4e ratio %.2f | the rest: n %.4e 2n %.4e "
                    "ratio %.2f",
                    reach, static_cast<long>(std::count(near.begin(), near.end(), 1)), part(low, 1), part(low2, 1),
                    part(low2, 1) > 0.0 ? part(low, 1) / part(low2, 1) : 0.0, part(low, 2), part(low2, 2),
                    part(low2, 2) > 0.0 ? part(low, 2) / part(low2, 2) : 0.0);
            }
            std::printf("\n");
        }
        if (keys.count("band") && keys.count("cols") && keys.count("other") && keys.count("other_count")) {
            const auto range = [&](const std::string& text, int* a, int* b) {
                std::sscanf(text.c_str(), "%d:%d", a, b);
            };
            int y0, y1, x0, x1;
            range(keys["band"], &y0, &y1);
            range(keys["cols"], &x0, &x1);
            const int R3 = std::atoi(keys["other_count"].c_str());
            std::vector<Accum> mo(pixels, 0.0);
            for (int i = 0; i < R3; ++i) {
                const std::vector<Real> pic = read_npy_f8(keys["other"] + "_b" + std::to_string(i) + ".npy");
                for (std::size_t p = 0; p < pixels; ++p) {
                    mo[p] += pixel_mean(pic, p) / R3;
                }
            }
            const std::vector<Accum> pa = wall_profile(mean_of, width, x0, x1, y0, y1),
                                     pb = wall_profile(mo, width, x0, x1, y0, y1);
            const Periodic ta = strongest(pa), tb = strongest(pb);
            Accum level = 0.0;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    level += mean_of[static_cast<std::size_t>(y * width + x)] / ((y1 - y0) * (x1 - x0));
                }
            }
            std::printf(
                "PERIODIC %s wall rows %d..%d columns %d..%d (mean %.5f): this picture: strongest period %.1f px "
                "amplitude %.3e of the mean (%.3e at the other's period); the other (n + 1 or the next count): "
                "period %.1f px amplitude %.3e (%.3e at this one's period)\n",
                tag.c_str(), y0, y1, x0, x1, level, ta.period, ta.amplitude / level,
                amplitude_at(pa, tb.period) / level, tb.period, tb.amplitude / level,
                amplitude_at(pb, ta.period) / level);
            std::vector<Real> prof;
            for (std::size_t k = 0; k < pa.size(); ++k) {
                prof.push_back(pa[k]);
            }
            for (std::size_t k = 0; k < pb.size(); ++k) {
                prof.push_back(pb[k]);
            }
            write_npy(out + "_profiles.npy", prof, {2, pa.size()});
        }
        std::printf(
            "SCALES %s lowpass_sigma=%g err_lowpass_rms=%.4e err_rest_rms=%.4e err_total_rms=%.4e (over the mean "
            "of the reference %.5f) moves_lowpass_rms=%s%.4e\n",
            tag.c_str(), sigma, rms(low) / mean_r, rms(rest) / mean_r, rms(err) / mean_r, mean_r,
            moves_rms < 0.0 ? "none " : "", moves_rms < 0.0 ? 0.0 : moves_rms);
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
