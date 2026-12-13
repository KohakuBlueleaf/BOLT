// Error against cost, beside path tracing (docs/implementation.md 7.1): for a list of pictures, each with its
// cost (the BASE_cost.txt read_scene writes: the line segments of the frame and of the read, the geometric
// operations, the multiply-adds and their combined count) the error against the reference split by scale: the
// low-pass part (a Gaussian of `lowpass` pixels, default 4: what no filter repairs) and the rest (the noise), the
// rms of each over the mean of the reference. One table, one line a picture.
// Usage: read_table WIDTH HEIGHT ref=BASE [lowpass=4] pic=LABEL:BASE [pic=LABEL:BASE ...]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "../../common/accum.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    std::vector<Accum> low_pass(const std::vector<Accum>& v, int width, int height, Accum sigma) {
        const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
        std::vector<Accum> kernel(static_cast<std::size_t>(2 * radius + 1));
        for (int k = -radius; k <= radius; ++k) {
            kernel[static_cast<std::size_t>(k + radius)] = std::exp(-0.5 * k * k / (sigma * sigma));
        }
        std::vector<Accum> tmp(v.size()), out(v.size());
        for (int pass = 0; pass < 2; ++pass) {
            const std::vector<Accum>& from = pass == 0 ? v : tmp;
            std::vector<Accum>& to = pass == 0 ? tmp : out;
            for (int j = 0; j < height; ++j) {
                for (int i = 0; i < width; ++i) {
                    Accum sum = 0.0, norm = 0.0;
                    for (int k = -radius; k <= radius; ++k) {
                        const int x = pass == 0 ? i + k : i, y = pass == 0 ? j : j + k;
                        if (x < 0 || x >= width || y < 0 || y >= height) {
                            continue;
                        }
                        const Accum w = kernel[static_cast<std::size_t>(k + radius)];
                        sum += w * from[static_cast<std::size_t>(y * width + x)];
                        norm += w;
                    }
                    to[static_cast<std::size_t>(j * width + i)] = sum / norm;
                }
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

    std::vector<Accum> pixel_means(const std::vector<Real>& v) {
        std::vector<Accum> out(v.size() / 3);
        for (std::size_t p = 0; p < out.size(); ++p) {
            out[p] = (v[3 * p] + v[3 * p + 1] + v[3 * p + 2]) / 3.0;
        }
        return out;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(
            argc, argv, {"WIDTH HEIGHT ref=BASE [lowpass=4] pic=LABEL:BASE ...", 2, {"ref", "lowpass", "pic"}},
            &taken)) {
        return 2;
    }
    std::vector<std::string> positional = taken.positional, pictures;
    std::map<std::string, std::string> keys;
    for (const auto& given : taken.given) {
        if (given.first == "pic") {
            pictures.push_back(given.second);
        } else {
            keys[given.first] = given.second;
        }
    }
    if (positional.size() != 2 || !keys.count("ref") || pictures.empty()) {
        std::fprintf(stderr, "usage: %s WIDTH HEIGHT ref=BASE [lowpass=4] pic=LABEL:BASE ...\n", argv[0]);
        return 2;
    }
    const int width = std::atoi(positional[0].c_str()), height = std::atoi(positional[1].c_str());
    const Accum sigma = keys.count("lowpass") ? std::atof(keys["lowpass"].c_str()) : 4.0;
    const std::vector<Accum> ref = pixel_means(read_npy_f8(keys["ref"] + ".npy"));
    Accum mean_r = 0.0;
    for (const Accum v : ref) {
        mean_r += v;
    }
    mean_r /= static_cast<Accum>(ref.size());
    std::printf("error against cost (low-pass sigma %g px; rms over the reference's mean %.5f)\n", sigma, mean_r);
    std::printf("%-34s %16s %16s %12s %12s %10s\n", "picture", "combined count", "line segments", "low-pass",
                "rest (noise)", "mean dev");
    for (const std::string& entry : pictures) {
        const std::size_t colon = entry.find(':');
        const std::string label = entry.substr(0, colon), base = entry.substr(colon + 1);
        const std::vector<Accum> pic = pixel_means(read_npy_f8(base + ".npy"));
        if (pic.size() != ref.size()) {
            std::fprintf(stderr, "%s has another size\n", base.c_str());
            return 2;
        }
        std::map<std::string, Accum> cost;
        std::ifstream in(base + "_cost.txt");
        std::string name;
        Accum value;
        while (in >> name >> value) {
            cost[name] = value;
        }
        std::vector<Accum> err(pic.size());
        Accum dev = 0.0;
        for (std::size_t p = 0; p < pic.size(); ++p) {
            err[p] = pic[p] - ref[p];
            dev += err[p];
        }
        const std::vector<Accum> low = low_pass(err, width, height, sigma);
        std::vector<Accum> rest(pic.size());
        for (std::size_t p = 0; p < pic.size(); ++p) {
            rest[p] = err[p] - low[p];
        }
        std::printf("%-34s %16.4g %16.4g %12.4e %12.4e %+10.2e\n", label.c_str(), cost["combined"],
                    cost["segments_frame"] + cost["segments_read"], rms(low) / mean_r, rms(rest) / mean_r,
                    dev / static_cast<Accum>(pic.size()) / mean_r);
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
