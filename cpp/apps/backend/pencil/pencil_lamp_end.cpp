// Use (c): the light's lattice as the lamp end's first segment. The power that a
// light's regular lattice lays on each piece its lines meet first, by the map (the
// lattice points times the power a point carries) against the same by lines: a point
// light's lines carry the intensity times the exact solid angle of their lattice cell,
// a spot's the same times its law, a directional light's the irradiance times the
// lattice cell's area. The two tables differ only by the power of the lattice points on
// which the two realisations' hits differ (a seam shared by two pieces: the tie rule;
// the edge band), and that bound is checked.
//
// Usage: pencil_lamp_end [--numerics=FILE] SCENE WIDTH HEIGHT
//        [light=point|spot|directional] [size=N] [pos=x,y,z] [dir=x,y,z] [outer=DEG]
//        [glass=1] [tag=NAME]
//
// WIDTH and HEIGHT are the scene's camera (not used by the lattice). Writes
// out/pencil_lamp_end_SCENE_LIGHT[_TAG]_ids.{npy,ppm,numerics}: what the light's lines
// met first, by lines (first row) and by raster (second row), a column a view.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <vector>

#include "bolt/backend/pencil/compare.hpp"
#include "bolt/backend/pencil/power.hpp"
#include "bolt/core/numerics.hpp"
#include "pencil_lights.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    // The sum of the values of a map.
    template <class Map>
    Real sum_of(const Map& m) {
        Real t = 0.0;
        for (const auto& entry : m) {
            t += entry.second;
        }
        return t;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE WIDTH HEIGHT [glass=...] [size=...] [tag=...] [light=...] [pos=...] [dir=...] [outer=...]", 3, {"glass", "size", "tag", "light", "pos", "dir", "outer"}}, &taken)) {
        return 2;
    }
    const PencilArgs args(taken);
    if (args.positional.size() != 3) {
        std::fprintf(
            stderr,
            "usage: %s SCENE WIDTH HEIGHT [light=point|spot|directional] [size=N] "
            "[pos=x,y,z] [dir=x,y,z] [outer=DEG] [glass=1] [tag=NAME]\n",
            argv[0]);
        return 2;
    }
    const std::string name = args.positional[0];
    const int width = std::atoi(args.positional[1].c_str());
    const int height = std::atoi(args.positional[2].c_str());
    const bool glass = args.count("glass", 0) != 0;
    const int size = args.count("size", 128);
    const auto s = make_pencil_scene(name, width, height, glass);
    const PencilLight light = PencilLight::make(*s, args);
    const Carrier& carrier = *s->carrier;
    std::printf("scene %s: %zu regions, %zu triangles, %d cells in the carrier%s; the "
                "light: %s at (%.4g, %.4g, %.4g), lattice %d x %d\n",
                s->scene->name.c_str(), s->scene->regions.size(),
                s->scene->triangles.size(), carrier.count(),
                glass ? " (with a glass ball)" : "", light.name(), light.position.x,
                light.position.y, light.position.z, size, size);

    const Pencil pencil = light.pencil(size);
    PencilCounts by_lines, by_raster;
    const PencilMap lines = make_map(carrier, pencil, PencilMode::LINES, &by_lines);
    const PencilMap raster = make_map(carrier, pencil, PencilMode::RASTER, &by_raster);
    const MapComparison c = compare_maps(raster, lines, true);
    std::printf(
        "identity of the map, raster against lines: %ld points; agree %ld, tied %ld, "
        "band %ld, unexplained %ld\n",
        c.points, c.agree, c.tied, c.band, c.unexplained);
    print_counts("of the light's pencil", by_lines, by_raster);

    // The power a lattice point carries: intensity (or irradiance) 1 a channel.
    const auto weight = [&](std::size_t w, int i, int j) {
        const PencilView& v = pencil.views[w];
        return v.measure(i, j) * light.law(v.direction(i, j));
    };
    const PencilPower by_map = power_by_first_piece(raster, weight);
    const PencilPower by_line = power_by_first_piece(lines, weight);

    // The power of the lattice points at which the two realisations' hits differ.
    Real differing = 0.0;
    for (std::size_t w = 0; w < pencil.views.size(); ++w) {
        for (int j = 0; j < pencil.views[w].height; ++j) {
            for (int i = 0; i < pencil.views[w].width; ++i) {
                if (c.classes[w][static_cast<std::size_t>(j) * pencil.views[w].width +
                                 i] != PencilAgreement::AGREE) {
                    differing += weight(w, i, j);
                }
            }
        }
    }

    // The tables' difference: by piece, by cell where absorbed, escaped.
    Real diff = std::abs(by_map.escaped - by_line.escaped);
    for (const auto& [piece, p] : by_map.on_piece) {
        const auto it = by_line.on_piece.find(piece);
        diff += std::abs(p - (it == by_line.on_piece.end() ? 0.0 : it->second));
    }
    for (const auto& [piece, p] : by_line.on_piece) {
        diff += by_map.on_piece.count(piece) == 0 ? p : 0.0;
    }
    for (const auto& [cell, p] : by_map.absorbed) {
        const auto it = by_line.absorbed.find(cell);
        diff += std::abs(p - (it == by_line.absorbed.end() ? 0.0 : it->second));
    }
    for (const auto& [cell, p] : by_line.absorbed) {
        diff += by_map.absorbed.count(cell) == 0 ? p : 0.0;
    }
    for (const auto& [cell, p] : by_map.other) {
        const auto it = by_line.other.find(cell);
        diff += std::abs(p - (it == by_line.other.end() ? 0.0 : it->second));
    }

    Real expected = 0.0;
    if (light.kind == PencilLight::Kind::POINT) {
        expected = 4.0 * PI;
    } else if (light.kind == PencilLight::Kind::DIRECTIONAL) {
        expected = 4.0 * light.radius * light.radius;
    }
    std::printf(
        "power laid by the lattice (intensity or irradiance 1): by the map %.9g, by "
        "lines %.9g%s\n",
        by_map.total, by_line.total,
        light.kind == PencilLight::Kind::SPOT ? "" : "; the source's own power");
    if (expected > 0.0) {
        std::printf("  the source's power %.9g: lattice total over it %.3e\n", expected,
                    by_map.total / expected - 1.0);
    }
    std::printf("  by the map : on %zu pieces %.9g, absorbed (the back of a one-sided "
                "surface) %.9g, escaped %.9g, other %.3g\n",
                by_map.on_piece.size(), sum_of(by_map.on_piece),
                sum_of(by_map.absorbed), by_map.escaped, sum_of(by_map.other));
    std::printf(
        "  by lines   : on %zu pieces %.9g, absorbed %.9g, escaped %.9g, other %.3g\n",
        by_line.on_piece.size(), sum_of(by_line.on_piece), sum_of(by_line.absorbed),
        by_line.escaped, sum_of(by_line.other));

    // The largest pieces.
    std::vector<std::pair<Real, std::pair<int, std::uint64_t>>> order;
    for (const auto& [piece, p] : by_line.on_piece) {
        order.push_back({p, piece});
    }
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::printf(
        "  the eight pieces that take most (cell, key): power by lines, by the map\n");
    for (std::size_t k = 0; k < std::min<std::size_t>(8, order.size()); ++k) {
        const auto it = by_map.on_piece.find(order[k].second);
        std::printf("    (%d, %llu): %.9g, %.9g\n", order[k].second.first,
                    static_cast<unsigned long long>(order[k].second.second),
                    order[k].first, it == by_map.on_piece.end() ? 0.0 : it->second);
    }
    const bool bound =
        diff <= 2.0 * differing + numerics().pencil_distance_round * by_map.total;
    std::printf(
        "the tables differ by %.6e (sum of the absolute differences over pieces); "
        "the power of the lattice points whose hits differ is %.6e (its double is "
        "the bound): %s; as a share of the total power %.3e\n",
        diff, differing, bound ? "within" : "BEYOND", diff / by_map.total);
    const Real total_error = std::abs(by_map.total - by_line.total) / by_line.total;
    std::printf("the two totals agree to %.2e\n", total_error);

    const std::string stem = std::filesystem::path(name).stem().string() + "_" +
                             light.name() + (glass ? "_glass" : "") +
                             args.text("tag", "");
    std::vector<Panel> ids;
    const std::size_t views = pencil.views.size();
    for (std::size_t w = 0; w < views; ++w) {
        ids.push_back(identity_panel(lines, w));
    }
    for (std::size_t w = 0; w < views; ++w) {
        ids.push_back(identity_panel(raster, w));
    }
    write_panels(out_base("pencil_lamp_end_" + stem + "_ids"), size, size, ids,
                 static_cast<int>(views));
    return bound && c.unexplained == 0 &&
                   total_error <= numerics().pencil_distance_round
               ? 0
               : 1;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
