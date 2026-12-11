// What the pencil's programs share: the command line, the colours of a hit's identity
// and distance, and the pictures (panels side by side, each beside its reference at the
// same scale).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/io/npy.hpp"

namespace bolt {

    struct PencilArgs {
        std::vector<std::string> positional;
        std::map<std::string, std::string> keys;

        PencilArgs(int argc, char** argv) {
            for (int k = 1; k < argc; ++k) {
                const char* eq = std::strchr(argv[k], '=');
                if (std::strncmp(argv[k], "--", 2) == 0) {
                    continue;
                }
                if (eq != nullptr) {
                    keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] =
                        eq + 1;
                } else {
                    positional.push_back(argv[k]);
                }
            }
        }
        int count(const std::string& key, int fallback) const {
            const auto it = keys.find(key);
            return it == keys.end() ? fallback : std::atoi(it->second.c_str());
        }
        Real real(const std::string& key, Real fallback) const {
            const auto it = keys.find(key);
            return it == keys.end() ? fallback
                                    : static_cast<Real>(std::atof(it->second.c_str()));
        }
        std::string text(const std::string& key, const std::string& fallback) const {
            const auto it = keys.find(key);
            return it == keys.end() ? fallback : it->second;
        }
        // x,y,z
        bool point(const std::string& key, Vec3* out) const {
            const auto it = keys.find(key);
            if (it == keys.end()) {
                return false;
            }
            double x = 0, y = 0, z = 0;
            std::sscanf(it->second.c_str(), "%lf,%lf,%lf", &x, &y, &z);
            *out = {static_cast<Real>(x), static_cast<Real>(y), static_cast<Real>(z)};
            return true;
        }
    };

    // A colour for what a hit met: the same piece the same colour (a hash of the cell
    // and the key), nothing black. A piece whose key is unknown is the cell's colour,
    // dimmed.
    inline Colour identity_colour(const PencilHit& h) {
        if (h.kind == PencilHit::Kind::NONE) {
            return {0.0, 0.0, 0.0};
        }
        const std::uint64_t id =
            mix64(static_cast<std::uint64_t>(h.cell + 1) * 0x9e3779b1ULL +
                  (h.key_known ? h.key + 1 : 0));
        const Real r = 0.25 + 0.75 * keyed_uniform(id, 1, 0, 1);
        const Real g = 0.25 + 0.75 * keyed_uniform(id, 2, 0, 1);
        const Real b = 0.25 + 0.75 * keyed_uniform(id, 3, 0, 1);
        const Real dim = h.key_known ? 1.0 : 0.6;
        return {dim * r, dim * g, dim * b};
    }

    // The panel of a view: width x height x 3 display values.
    using Panel = std::vector<Real>;

    inline Panel identity_panel(const PencilMap& map, std::size_t view) {
        const PencilView& v = map.pencil.views[view];
        Panel p(static_cast<std::size_t>(3 * v.width * v.height));
        for (int j = 0; j < v.height; ++j) {
            for (int i = 0; i < v.width; ++i) {
                const Colour c = identity_colour(map.at(view, i, j));
                const std::size_t k = static_cast<std::size_t>(3 * (j * v.width + i));
                p[k] = c.x;
                p[k + 1] = c.y;
                p[k + 2] = c.z;
            }
        }
        return p;
    }

    // Nearer is lighter; `far` is the distance of black.
    inline Panel distance_panel(const PencilMap& map, std::size_t view, Real far) {
        const PencilView& v = map.pencil.views[view];
        Panel p(static_cast<std::size_t>(3 * v.width * v.height));
        for (int j = 0; j < v.height; ++j) {
            for (int i = 0; i < v.width; ++i) {
                const PencilHit& h = map.at(view, i, j);
                const Real g = h.kind == PencilHit::Kind::NONE
                                   ? 0.0
                                   : std::clamp<Real>(1.0 - h.distance / far, 0.0, 1.0);
                const std::size_t k = static_cast<std::size_t>(3 * (j * v.width + i));
                p[k] = p[k + 1] = p[k + 2] = g;
            }
        }
        return p;
    }

    inline Real farthest(const PencilMap& map) {
        Real far = 0.0;
        for (const auto& hits : map.hits) {
            for (const PencilHit& h : hits) {
                if (h.kind != PencilHit::Kind::NONE) {
                    far = std::max(far, h.distance);
                }
            }
        }
        return far;
    }

    // Panels of one size laid in a grid of `columns` columns (display values in [0,
    // 1]), written as the picture `base` (npy of linear values, ppm of the display).
    inline void write_panels(const std::string& base, int width, int height,
                             const std::vector<Panel>& panels, int columns = 0) {
        const int cols = columns > 0 ? columns : static_cast<int>(panels.size());
        const int rows = (static_cast<int>(panels.size()) + cols - 1) / cols;
        const int total_w = width * cols, total_h = height * rows;
        std::vector<Real> rgb(static_cast<std::size_t>(3 * total_w * total_h), 0.0);
        for (std::size_t k = 0; k < panels.size(); ++k) {
            const int px = static_cast<int>(k) % cols, py = static_cast<int>(k) / cols;
            for (int j = 0; j < height; ++j) {
                for (int i = 0; i < width; ++i) {
                    for (int ch = 0; ch < 3; ++ch) {
                        const Real shown =
                            panels[k]
                                  [static_cast<std::size_t>(3 * (j * width + i) + ch)];
                        // write_picture displays linear values with gamma 2.2.
                        rgb[static_cast<std::size_t>(
                            3 * ((py * height + j) * total_w + px * width + i) + ch)] =
                            std::pow(shown, 2.2);
                    }
                }
            }
        }
        write_picture(base, total_w, total_h, rgb);
        std::printf("picture: %s.ppm (%zu panels of %d x %d, %d columns)\n",
                    base.c_str(), panels.size(), width, height, cols);
    }

    inline std::string out_base(const std::string& name) {
        return std::string(BOLT_OUT_DIR) + "/" + name;
    }

    inline void print_counts(const char* what, const PencilCounts& by_lines,
                             const PencilCounts& by_raster) {
        std::printf("counts %s:\n", what);
        std::printf(
            "  by lines : lines %ld, segments walked %ld (answers of cells %ld + "
            "stretches through the empty space %ld), cells crossed %ld\n",
            by_lines.lattice_points, by_lines.answers + by_lines.empty_stretches,
            by_lines.answers, by_lines.empty_stretches, by_lines.cells_crossed);
        std::printf(
            "  by raster: lattice points %ld, triangles submitted %ld (set aside "
            "%ld), lattice points tested %ld, covered %ld; cells that do not lend: "
            "lines that crossed them %ld, answers asked %ld\n",
            by_raster.lattice_points, by_raster.triangles_submitted,
            by_raster.triangles_set_aside, by_raster.points_tested,
            by_raster.points_covered, by_raster.merged_lines, by_raster.merged_answers);
        std::printf("  surfaces by raster: edges looked up for a neighbour %ld (once a "
                    "map), shared exactly with opposite directions %ld, same-facing "
                    "components found %ld (once a view)\n",
                    by_raster.edges_looked_up, by_raster.edges_shared,
                    by_raster.components);
    }

}  // namespace bolt
