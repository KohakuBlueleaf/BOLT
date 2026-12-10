#include "bolt/field/store.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "bolt/io/npy.hpp"

namespace bolt {

    namespace {

        void write_triplets(const std::string& path, const ColourTriplets& t) {
            std::vector<double> d;
            d.reserve(5 * t.vals.size());
            for (std::size_t k = 0; k < t.vals.size(); ++k) {
                d.insert(d.end(), {static_cast<double>(t.rows[k]),
                                   static_cast<double>(t.cols[k]), t.vals[k].x,
                                   t.vals[k].y, t.vals[k].z});
            }
            write_npy(path, d, {t.vals.size(), 5});
        }

        ColourTriplets read_triplets(const std::string& path) {
            const std::vector<double> d = read_npy_f8(path);
            ColourTriplets t;
            for (std::size_t k = 0; k + 5 <= d.size(); k += 5) {
                t.rows.push_back(static_cast<int>(d[k]));
                t.cols.push_back(static_cast<int>(d[k + 1]));
                t.vals.push_back({d[k + 2], d[k + 3], d[k + 4]});
            }
            return t;
        }

    }  // namespace

    void write_colours(const std::string& path, const std::vector<Colour>& v) {
        std::vector<double> d;
        d.reserve(3 * v.size());
        for (const Colour& c : v) {
            d.insert(d.end(), {c.x, c.y, c.z});
        }
        write_npy(path, d, {v.size(), 3});
    }

    std::vector<Colour> read_colours(const std::string& path) {
        const std::vector<double> d = read_npy_f8(path);
        std::vector<Colour> v(d.size() / 3);
        for (std::size_t k = 0; k < v.size(); ++k) {
            v[k] = {d[3 * k], d[3 * k + 1], d[3 * k + 2]};
        }
        return v;
    }

    void save_field_form(const std::string& dir, const FieldForm& ff, int entries) {
        std::filesystem::create_directories(dir);
        write_triplets(dir + "/F0.npy", ff.F0);
        write_triplets(dir + "/F1.npy", ff.F1);
        write_colours(dir + "/absorbed.npy", ff.absorbed);
        write_colours(dir + "/cut.npy", ff.cut);
        write_colours(dir + "/lost.npy", ff.lost);
        write_npy(dir + "/counts.npy",
                  std::vector<double>{static_cast<double>(ff.l_p), static_cast<double>(ff.l_d),
                                      static_cast<double>(ff.rays),
                                      static_cast<double>(ff.fewest_points),
                                      static_cast<double>(ff.most_points)});
        std::ofstream h(dir + "/header.json");
        h << "{\"entries\": " << entries << ", \"l_p\": " << ff.l_p << ", \"l_d\": " << ff.l_d
          << ", \"rays\": " << ff.rays
          << ", \"F0_values\": " << ff.F0.vals.size() << ", \"F1_values\": "
          << ff.F1.vals.size() << ",\n \"files\": {\"F0\": \"(row out-entry, column "
          << "in-entry, r, g, b)\", \"F1\": \"as F0\", \"absorbed cut lost\": \"by "
          << "in-entry\"}}\n";
    }

    FieldForm load_field_form(const std::string& dir) {
        FieldForm ff;
        ff.F0 = read_triplets(dir + "/F0.npy");
        ff.F1 = read_triplets(dir + "/F1.npy");
        ff.absorbed = read_colours(dir + "/absorbed.npy");
        ff.cut = read_colours(dir + "/cut.npy");
        ff.lost = read_colours(dir + "/lost.npy");
        const std::vector<double> counts = read_npy_f8(dir + "/counts.npy");
        ff.l_p = static_cast<int>(counts[0]);
        ff.l_d = static_cast<int>(counts[1]);
        ff.rays = static_cast<long>(counts[2]);
        ff.fewest_points = static_cast<int>(counts[3]);
        ff.most_points = static_cast<int>(counts[4]);
        return ff;
    }

    std::string field_dir(const std::string& out, const std::string& scene, int n, int K,
                          int l_p, int l_d) {
        return out + "/field/" + scene + "_n" + std::to_string(n) + "_K" + std::to_string(K) +
               "_lp" + std::to_string(l_p) + "_ld" + std::to_string(l_d);
    }

    void write_splits(const std::string& path, const std::vector<LeafSplit>& splits) {
        std::vector<std::int32_t> d;
        d.reserve(7 * splits.size());
        for (const LeafSplit& q : splits) {
            d.insert(d.end(), {q.cell, q.face, q.iu, q.iv, q.leaf.level, q.leaf.x, q.leaf.y});
        }
        write_npy(path, d, {splits.size(), 7});
    }

    std::vector<LeafSplit> read_splits(const std::string& path) {
        const std::vector<std::int32_t> d = read_npy_i4(path);
        if (d.size() % 7 != 0) {
            throw std::runtime_error("read_splits: " + path + " is not (splits, 7)");
        }
        std::vector<LeafSplit> out;
        for (std::size_t k = 0; k < d.size(); k += 7) {
            out.push_back({d[k], d[k + 1], d[k + 2], d[k + 3], {d[k + 4], d[k + 5], d[k + 6]}});
        }
        return out;
    }

    SplitsOption take_splits_option(int& argc, char** argv) {
        const std::string flag = "--splits=";
        SplitsOption out;
        int kept = 0;
        for (int i = 0; i < argc; ++i) {
            const std::string a = argv[i];
            if (i > 0 && a.rfind(flag, 0) == 0) {
                const std::string path = a.substr(flag.size());
                out.splits = read_splits(path);
                std::string stem = std::filesystem::path(path).filename().string();
                if (stem.size() > 4 && stem.substr(stem.size() - 4) == ".npy") {
                    stem = stem.substr(0, stem.size() - 4);
                }
                out.tag = "_splits-" + stem;
                continue;
            }
            argv[kept++] = argv[i];
        }
        argc = kept;
        return out;
    }

}  // namespace bolt
