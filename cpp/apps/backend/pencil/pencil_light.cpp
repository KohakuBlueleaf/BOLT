// Use (b): a point light's, a spot's and a directional light's pencil. The map from the
// light by both realisations (the identity between them, the counts), and with it the
// picture of "lit or shadowed" at the camera's first hits: by the map's look-up with
// the resolve of what it is UNSURE of (one line of the general path a point) against by
// the general path alone (the transmittance of the segment from the hit to the light
// through the cells), side by side, at three sizes of the light's lattice. The look-up
// answers SEEN, HIDDEN or UNSURE; no answer that is not UNSURE may differ from the
// general path (printed: leaks), so the map with its resolve is exact and the lattice's
// size is a cost: the share resolved by a line falls as the lattice gets finer.
//
// Usage: pencil_light [--numerics=FILE] SCENE WIDTH HEIGHT
//        [light=point|spot|directional] [size=N] [pos=x,y,z] [dir=x,y,z] [outer=DEG]
//        [glass=1] [tag=NAME]
//
// The light's lattice is size x size (a cube's face for the point light) and the sizes
// run are size / 2, size and 2 size; the pictures are of `size`. Writes
// out/pencil_light_SCENE_LIGHT[_TAG]_{lit,ids}.{npy,ppm,numerics}: lit: by look-up and
// resolve | by the general path | the look-up's own answers (red: a point resolved by a
// line; the others dim); ids: the identities of what the light's lines met, by lines
// (first row) and by raster (second row), a column a view.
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
        PencilLookupCounts counts;
        long differ = 0, leaks = 0, lit_exact = 0, lit_general = 0, skipped = 0;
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
                const Vec3 target = light.target(P);
                const int target_cell = light.kind == PencilLight::Kind::DIRECTIONAL
                                            ? carrier.inside(target)
                                            : target_cell_point;
                const Colour truth =
                    general_transmittance(carrier, h.cell, P, target, target_cell, k);
                const bool b = reaches && truth.x > 0.5;
                // A point the spot does not reach is not asked of the map.
                bool a = false, resolved = false;
                if (reaches) {
                    const Visible v =
                        visible_exact(raster, carrier, P, h.cell, k, &counts);
                    a = v.transmittance.x > 0.5;
                    resolved = v.resolved;
                    leaks += (!v.resolved && a != b) ? 1 : 0;
                }
                lit_exact += a ? 1 : 0;
                lit_general += b ? 1 : 0;
                differ += a != b ? 1 : 0;
                store(&shade.lookup, k, shaded(a, lambert));
                store(&shade.general, k, shaded(b, lambert));
                store(&shade.differ, k,
                      resolved ? Colour{1.0, 0.0, 0.0} : 0.35 * shaded(a, lambert));
            }
        }
        const Real share = counts.asked > 0 ? static_cast<Real>(counts.unsure) /
                                                  static_cast<Real>(counts.asked)
                                            : 0.0;
        std::printf(
            "lit or shadowed at %ld camera first hits asked of the map (%ld pixels met "
            "nothing or were absorbed): lit by look-up with resolve %ld, by the "
            "general "
            "path %ld; the map answered SEEN %ld, HIDDEN %ld, UNSURE %ld (share %.4e, "
            "times size %.3f; uncovered %ld, too many planes %ld, partial cover %ld, a "
            "cell "
            "that does not lend across %ld, origin on the plane %ld); sure answers "
            "that "
            "differ from the general path (leaks) %ld; the look-up with resolve "
            "differs "
            "from the general path at %ld points\n",
            counts.asked, skipped, lit_exact, lit_general, counts.seen, counts.hidden,
            counts.unsure, share, share * n,
            counts.by_reason[static_cast<int>(Unsure::UNCOVERED)],
            counts.by_reason[static_cast<int>(Unsure::MANY_PLANES)],
            counts.by_reason[static_cast<int>(Unsure::PARTIAL)],
            counts.by_reason[static_cast<int>(Unsure::UNLENT)],
            counts.by_reason[static_cast<int>(Unsure::ON_PLANE)], leaks, differ);
        std::printf(
            "cost of the %ld look-ups: the map made once by raster (%ld triangles "
            "submitted, %ld lattice points tested, %ld covered) + %ld look-ups with no "
            "line + %ld lines of the resolve, against one line a point: %ld lines\n",
            counts.asked, by_raster.triangles_submitted, by_raster.points_tested,
            by_raster.points_covered, counts.asked - counts.unsure, counts.unsure,
            counts.asked);
        bad += (leaks > 0 || differ > 0) ? 1 : 0;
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
