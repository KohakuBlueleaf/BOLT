// Use (b): a point light's, a spot's and a directional light's pencil. The map from the
// light by both realisations (the identity between them, the counts), and with it the
// picture of "lit or shadowed" at the camera's first hits: by look-up in the light's
// map against by the general path (the transmittance of the segment from the hit to the
// light through the cells), side by side, at three sizes of the light's lattice. The
// disagreements lie in a band along shadow edges whose width is the lattice's spacing
// there (a point of one is within a step of an edge in the lattice's own neighbours or
// in a lattice four times finer), or in the layer behind a surface thinner than the
// tolerance; their share falls with the lattice's size, up to how a few long edges fall
// between the lattice's rows.
//
// Usage: pencil_light [--numerics=FILE] SCENE WIDTH HEIGHT
//        [light=point|spot|directional] [size=N] [pos=x,y,z] [dir=x,y,z] [outer=DEG]
//        [glass=1] [tag=NAME]
//
// The light's lattice is size x size (a cube's face for the point light) and the sizes
// run are size / 2, size and 2 size; the pictures are of `size`. Writes
// out/pencil_light_SCENE_LIGHT[_TAG]_{lit,ids}.{npy,ppm,numerics}: lit: by look-up |
// by the general path | the two where they differ (red on the general path's
// picture); ids: the identities of what the light's lines met, by lines (first row)
// and by raster (second row), a column a view.
#include <cstdio>
#include <filesystem>

#include "bolt/backend/pencil/compare.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/core/numerics.hpp"
#include "pencil_lights.hpp"

using namespace bolt;

namespace {

    struct Shade {
        // The panels' pixels: lit by look-up, by the general path, and where they
        // differ.
        Panel lookup, general, differ;
    };

    Colour shaded(bool lit, Real lambert) {
        return lit ? Colour{1.0, 0.92, 0.75} * Colour{lambert, lambert, lambert}
                   : Colour{Real(0.05) + Real(0.08) * lambert,
                            Real(0.07) + Real(0.1) * lambert,
                            Real(0.16) + Real(0.2) * lambert};
    }

    void store(Panel* p, std::size_t k, Colour c) {
        (*p)[3 * k] = c.x;
        (*p)[3 * k + 1] = c.y;
        (*p)[3 * k + 2] = c.z;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const PencilArgs args(argc, argv);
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
                "light: %s at (%.4g, %.4g, %.4g)\n",
                s->scene->name.c_str(), s->scene->regions.size(),
                s->scene->triangles.size(), carrier.count(),
                glass ? " (with a glass ball)" : "", light.name(), light.position.x,
                light.position.y, light.position.z);

    // The camera's first hits.
    const CarryCamera& cam = s->unified.camera;
    const Pencil camera = camera_pencil(cam);
    const PencilMap first = make_map(carrier, camera, PencilMode::LINES, nullptr);

    const int sizes[3] = {std::max(2, size / 2), size, 2 * size};
    Shade picture;
    PencilMap picture_lines, picture_raster;
    int bad = 0;
    for (const int n : sizes) {
        const Pencil pencil = light.pencil(n);
        PencilCounts by_lines, by_raster;
        const PencilMap lines = make_map(carrier, pencil, PencilMode::LINES, &by_lines);
        const PencilMap raster =
            make_map(carrier, pencil, PencilMode::RASTER, &by_raster);
        const MapComparison c = compare_maps(raster, lines, false);
        // A finer lattice of the same pencil (4 times the points along each axis),
        // which sees the slivers and edges that the coarse lattice's own neighbours
        // miss.
        constexpr int FINER = 4;
        const PencilMap finer =
            make_map(carrier, light.pencil(FINER * n), PencilMode::RASTER, nullptr);
        std::printf("\nthe light's lattice %d x %d (%zu views)\n", n, n,
                    pencil.views.size());
        std::printf(
            "identity of the light's map, raster against lines: %ld points; agree "
            "%ld, tied %ld, band %ld, unexplained %ld; sides wrong %ld; worst "
            "relative difference of the distances %.2e\n",
            c.points, c.agree, c.tied, c.band, c.unexplained, c.side_wrong,
            c.worst_distance);
        print_counts("of the light's pencil", by_lines, by_raster);
        bad += c.unexplained > 0 ? 1 : 0;

        // The shadow of every first hit.
        const int target_cell_point = carrier.inside(light.position);
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        Shade shade{Panel(3 * pixels), Panel(3 * pixels), Panel(3 * pixels)};
        long queries = 0, by_lookup = 0, by_general = 0, differ = 0, in_band = 0,
             in_layer = 0, outside = 0, lit_general = 0, lit_lookup = 0,
             lines_map_differs = 0, skipped = 0, uncovered = 0;
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                const std::size_t k = static_cast<std::size_t>(j) * width + i;
                const PencilHit& h = first.at(0, i, j);
                if (h.kind != PencilHit::Kind::SURFACE) {
                    store(&shade.lookup, k, {0.0, 0.0, 0.0});
                    store(&shade.general, k, {0.0, 0.0, 0.0});
                    store(&shade.differ, k, {0.0, 0.0, 0.0});
                    skipped += 1;
                    continue;
                }
                const Vec3 P =
                    cam.position + h.distance * camera.views[0].direction(i, j);
                const Vec3 to_light = light.kind == PencilLight::Kind::DIRECTIONAL
                                          ? -1.0 * light.axis
                                          : normalize(light.position - P);
                const Real lambert = std::max<Real>(0.0, dot(h.normal, to_light));
                const bool reaches = light.reaches(P);
                const Visible v = visible(raster, carrier, P, h.cell, k);
                const Visible vl = visible(lines, carrier, P, h.cell, k);
                const Vec3 target = light.target(P);
                const int target_cell = light.kind == PencilLight::Kind::DIRECTIONAL
                                            ? carrier.inside(target)
                                            : target_cell_point;
                const Colour truth =
                    general_transmittance(carrier, h.cell, P, target, target_cell, k);
                const bool a = reaches && v.transmittance.x > 0.5;
                const bool b = reaches && truth.x > 0.5;
                lines_map_differs +=
                    (reaches && (vl.transmittance.x > 0.5) != (v.transmittance.x > 0.5))
                        ? 1
                        : 0;
                queries += 1;
                (v.how == Visible::How::LOOKUP ? by_lookup
                 : v.covered                   ? by_general
                                               : uncovered) += 1;
                lit_lookup += a ? 1 : 0;
                lit_general += b ? 1 : 0;
                store(&shade.lookup, k, shaded(a, lambert));
                store(&shade.general, k, shaded(b, lambert));
                if (a != b) {
                    differ += 1;
                    store(&shade.differ, k, {1.0, 0.0, 0.0});
                    const LookupResult r = lookup(raster, P);
                    // Seen only by the tolerance: the point lies behind a surface
                    // that shadows it, within what the lattice resolves.
                    const bool layer =
                        a && !b && r.decided && r.distance > r.map_distance;
                    const bool near_edge =
                        r.covered &&
                        (lattice_edge_near(raster, r.view, r.i, r.j) ||
                         finer_edge_near(raster, finer, r.view, r.i, r.j, FINER));
                    if (layer) {
                        in_layer += 1;
                    } else if (near_edge) {
                        in_band += 1;
                    } else {
                        outside += 1;
                    }
                } else {
                    store(&shade.differ, k, 0.35 * shaded(b, lambert));
                }
            }
        }
        const Real share = static_cast<Real>(differ) / static_cast<Real>(queries);
        std::printf(
            "lit or shadowed at %ld camera first hits (%ld pixels met nothing or "
            "were absorbed): lit by look-up %ld, by the general path %ld; answered "
            "by look-up %ld, by the general path %ld (a cell that does not lend lies "
            "across, or the look-up could not decide), outside the lattice %ld (not "
            "reached by the pencil: the spot's cone); disagreements %ld "
            "(share %.4e, times size %.4f), in the band %ld, in the layer behind a "
            "surface within the tolerance %ld, outside both %ld; the "
            "look-up in the map by lines differs from the one in the map by raster "
            "at %ld points\n",
            queries, skipped, lit_lookup, lit_general, by_lookup, by_general, uncovered,
            differ, share, share * n, in_band, in_layer, outside, lines_map_differs);
        bad += outside > 0 ? 1 : 0;
        if (n == size) {
            picture = shade;
            picture_lines = lines;
            picture_raster = raster;
        }
    }

    const std::string stem = std::filesystem::path(name).stem().string() + "_" +
                             light.name() + (glass ? "_glass" : "") +
                             args.text("tag", "");
    write_panels(out_base("pencil_light_" + stem + "_lit"), width, height,
                 {picture.lookup, picture.general, picture.differ});
    std::vector<Panel> ids;
    const std::size_t views = picture_lines.pencil.views.size();
    for (std::size_t w = 0; w < views; ++w) {
        ids.push_back(identity_panel(picture_lines, w));
    }
    for (std::size_t w = 0; w < views; ++w) {
        ids.push_back(identity_panel(picture_raster, w));
    }
    write_panels(out_base("pencil_light_" + stem + "_ids"), size, size, ids,
                 static_cast<int>(views));
    return bad == 0 ? 0 : 1;
}
