// The statistics of one configuration (docs/formulation.md 9.4, (Z)): R runs of read_scene with
// different `batch=` (different keys for everything keyed) and the reference's batches, read by
// pixel (a pixel is the mean of its three channels).
//   m  the mean of the R pictures, v their sample variance (R - 1 degrees of freedom),
//   r  the reference and sigma_r its standard error,
//   bias  the predicted centre (the mean over the runs of `_centre`: the predicted bias, less the
//         read's share where the read is reconstructed),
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
// Usage: read_stats WIDTH HEIGHT OUT_BASE prefix=P count=R [first=0] ref=BASE [tag=TEXT]
// (the run i is P_b<i>: P_b<i>.npy, _centre.npy, _noest.npy). Writes OUT_BASE_{z,z0,bias,diff,var}.npy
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

using namespace bolt;

namespace {

    // The regularised incomplete beta function I_x(a, b) by the continued fraction (modified
    // Lentz).
    double incomplete_beta(double a, double b, double x) {
        if (x <= 0.0) {
            return 0.0;
        }
        if (x >= 1.0) {
            return 1.0;
        }
        const double ln_front = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) +
                                b * std::log1p(-x);
        const auto fraction = [&](double aa, double bb, double xx) {
            const double tiny = 1e-300;
            double c = 1.0, d = 1.0 - (aa + bb) * xx / (aa + 1.0);
            d = std::fabs(d) < tiny ? 1.0 / tiny : 1.0 / d;
            double h = d;
            for (int m = 1; m <= 500; ++m) {
                const double m2 = 2.0 * m;
                double num = m * (bb - m) * xx / ((aa + m2 - 1.0) * (aa + m2));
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
                const double delta = d * c;
                h *= delta;
                if (std::fabs(delta - 1.0) < 1e-15) {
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
    double student_inside(double dof, double c) {
        return 1.0 - incomplete_beta(0.5 * dof, 0.5, dof / (dof + c * c));
    }

    Real pixel_mean(const std::vector<Real>& v, std::size_t p) {
        return (v[3 * p] + v[3 * p + 1] + v[3 * p + 2]) / 3.0;
    }

    struct Shares {
        long n = 0, in1 = 0, in2 = 0, in3 = 0;
        void add(double z) {
            n += 1;
            in1 += std::fabs(z) < 1.0 ? 1 : 0;
            in2 += std::fabs(z) < 2.0 ? 1 : 0;
            in3 += std::fabs(z) < 3.0 ? 1 : 0;
        }
        double share(int k) const {
            const long c = k == 1 ? in1 : k == 2 ? in2 : in3;
            return n > 0 ? static_cast<double>(c) / static_cast<double>(n) : 0.0;
        }
    };

    struct Fit {
        double slope = 0.0, correlation = 0.0;
    };

    // The least-squares slope of y on x and their correlation over the selected pixels.
    Fit fit(const std::vector<double>& x, const std::vector<double>& y, const std::vector<char>& use) {
        double n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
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
        const double vx = sxx - sx * sx / n, vy = syy - sy * sy / n, cxy = sxy - sx * sy / n;
        f.slope = vx > 0.0 ? cxy / vx : 0.0;
        f.correlation = vx > 0.0 && vy > 0.0 ? cxy / std::sqrt(vx * vy) : 0.0;
        return f;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int k = 1; k < argc; ++k) {
        const char* eq = std::strchr(argv[k], '=');
        if (eq && std::strncmp(argv[k], "--", 2) != 0) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else if (std::strncmp(argv[k], "--", 2) != 0) {
            positional.push_back(argv[k]);
        }
    }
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
    if (R < 2) {
        std::fprintf(stderr, "count is 2 or more\n");
        return 2;
    }
    std::vector<double> m(pixels, 0.0), m2(pixels, 0.0), bias(pixels, 0.0);
    std::vector<double> noest_share(pixels, 0.0);
    std::vector<char> noest(pixels, 0);
    for (int i = 0; i < R; ++i) {
        const std::string base = prefix + "_b" + std::to_string(first + i);
        const std::vector<Real> pic = read_npy_f8(base + ".npy");
        const std::vector<Real> centre = read_npy_f8(base + "_centre.npy");
        const std::vector<Real> ne = read_npy_f8(base + "_noest.npy");
        if (pic.size() != 3 * pixels || centre.size() != 3 * pixels || ne.size() != pixels) {
            std::fprintf(stderr, "run %s has another size\n", base.c_str());
            return 2;
        }
        for (std::size_t p = 0; p < pixels; ++p) {
            const double v = pixel_mean(pic, p);
            m[p] += v;
            m2[p] += v * v;
            bias[p] += pixel_mean(centre, p);
            noest_share[p] += ne[p];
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
    std::vector<double> mf(pixels, 0.0), mf2(pixels, 0.0);
    for (int i = 0; refine && i < R2; ++i) {
        const std::vector<Real> pic = read_npy_f8(keys["finer"] + "_b" + std::to_string(i) + ".npy");
        if (pic.size() != 3 * pixels) {
            std::fprintf(stderr, "a finer run has another size\n");
            return 2;
        }
        for (std::size_t p = 0; p < pixels; ++p) {
            const double v = pixel_mean(pic, p);
            mf[p] += v;
            mf2[p] += v * v;
        }
    }
    const std::vector<Real> ref = read_npy_f8(keys["ref"] + ".npy");
    const std::vector<Real> ref_error = read_npy_f8(keys["ref"] + "_error.npy");
    if (ref.size() != 3 * pixels || ref_error.size() != 3 * pixels) {
        std::fprintf(stderr, "the reference has another size\n");
        return 2;
    }
    const double dof = R - 1;
    // One analysis: the centre is the runs' `_centre` (f < 0) or f x (m - m_finer).
    const auto analyse = [&](const std::string& suffix, const std::string& label, double f) {
    std::vector<double> z(pixels), z0(pixels), diff(pixels), var(pixels), width_run(pixels), bias_mean(pixels);
    Shares all_z, all_z0, no_z, no_z0, est_z, est_z0;
    double mean_sq_diff = 0.0, mean_var = 0.0, mean_bias_sq = 0.0, mean_sq_diff_est = 0.0, mean_var_est = 0.0,
           mean_bias_sq_est = 0.0, mean_bias = 0.0, mean_diff = 0.0;
    long estimated = 0;
    for (std::size_t p = 0; p < pixels; ++p) {
        const double mean = m[p] / R;
        const double v = std::max(0.0, (m2[p] - R * mean * mean) / (R - 1));
        const double r = pixel_mean(ref, p);
        const double sr2 = (ref_error[3 * p] * ref_error[3 * p] + ref_error[3 * p + 1] * ref_error[3 * p + 1] +
                            ref_error[3 * p + 2] * ref_error[3 * p + 2]) / 9.0;
        const double d = mean - r;
        double b = bias[p] / R, var_diff = v / R + sr2;
        const double s0 = std::sqrt(v / R + sr2);
        if (f >= 0.0) {
            // d - b = (1 - f) m + f m_finer - r: its variance.
            const double mean_f = mf[p] / R2;
            const double vf = std::max(0.0, (mf2[p] - R2 * mean_f * mean_f) / std::max(1, R2 - 1));
            b = f * (mean - mean_f);
            var_diff = (1.0 - f) * (1.0 - f) * v / R + f * f * vf / R2 + sr2;
        }
        const double s = std::sqrt(var_diff);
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
    const double n = static_cast<double>(pixels);
    const std::vector<char> every(pixels, 1);
    std::vector<char> only_est(pixels);
    for (std::size_t p = 0; p < pixels; ++p) {
        only_est[p] = !noest[p];
    }
    const Fit f_all = fit(bias_mean, diff, every), f_est = fit(bias_mean, diff, only_est);
    const double measured = mean_sq_diff / n - mean_var / n, predicted = mean_bias_sq / n;
    const double measured_est = estimated > 0 ? mean_sq_diff_est / estimated - mean_var_est / estimated : 0.0,
                 predicted_est = estimated > 0 ? mean_bias_sq_est / estimated : 0.0;

    const std::vector<std::size_t> shape{static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
    const auto save = [&](const char* name, const std::vector<double>& v) {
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
    t << "pixels are marked 'no estimate' when at least half of their reads of the field rest on an entry or unknown with no estimate (averaged over the runs); " << any_noest << " pixels have some such read\n";
    t << "configuration " << label << ": R = " << R << " runs, " << width << " x " << height << " pixels, "
      << static_cast<long>(dof) << " degrees of freedom; the reference's standard error is in every z\n";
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
                  "mean squared bias: measured %.4e (mean of (m - r)^2 %.4e less the mean variance of m - r %.4e), "
                  "predicted %.4e (mean of bias^2); pixels with an estimate: measured %.4e, predicted %.4e\n",
                  measured, mean_sq_diff / n, mean_var / n, predicted, measured_est, predicted_est);
    t << line;
    std::snprintf(line, sizeof line, "mean of m - r %+.4e, mean of the predicted bias %+.4e\n", mean_diff / n,
                  mean_bias / n);
    t << line;
    std::printf("%s", t.str().c_str());
    std::ofstream(out + suffix + "_stats.txt") << t.str();
    std::printf("STATS %s R=%d dof=%d inside1=%.4f(t %.4f) inside2=%.4f(t %.4f) inside3=%.4f(t %.4f) "
                "z0_inside1=%.4f z0_inside2=%.4f z0_inside3=%.4f slope=%.3f corr=%.3f msb_measured=%.4e "
                "msb_predicted=%.4e noest_pixels=%ld\n",
                label.c_str(), R, static_cast<int>(dof), all_z.share(1), student_inside(dof, 1.0), all_z.share(2),
                student_inside(dof, 2.0), all_z.share(3), student_inside(dof, 3.0), all_z0.share(1),
                all_z0.share(2), all_z0.share(3), f_all.slope, f_all.correlation, measured, predicted, no_z.n);
    };
    if (refine) {
        analyse("_f2", tag + " refinement f=2", 2.0);
        analyse("_f43", tag + " refinement f=4/3", 4.0 / 3.0);
    } else {
        analyse("", tag, -1.0);
    }
    return 0;
}
