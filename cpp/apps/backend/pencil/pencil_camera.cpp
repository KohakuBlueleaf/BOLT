// Use (a): the camera's pencil. The map of a scene from its camera by both realisations
// (by lines: the carrier's walk of each pixel's line; by raster: the lent triangles
// rasterised into the pixel lattice), the picture of identities and the picture of
// distances beside each other, the comparison of the two at every lattice point, and
// the counts.
//
// Usage: pencil_camera [--numerics=FILE] SCENE WIDTH HEIGHT [glass=1] [tag=NAME]
//
// SCENE: a name of the scene kit or scenes.hpp, or a glTF file. glass=1 stands a glass
// ball (a cell that does not lend) on the floor of the room scenes. Writes
// out/pencil_camera_SCENE[_TAG]_{ids,dist}.{npy,ppm,numerics}: ids: by lines | by
// raster | the comparison (dark: agree, yellow: tied, red: band, magenta: unexplained);
// dist: by lines | by raster (nearer is lighter).
#include <cstdio>
#include <filesystem>

#include "bolt/backend/pencil/compare.hpp"
#include "bolt/core/numerics.hpp"
#include "common/pencil_scenes.hpp"
#include "pencil_common.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE WIDTH HEIGHT [glass=...] [tag=...]", 3, {"glass", "tag"}}, &taken)) {
        return 2;
    }
    const PencilArgs args(taken);
    if (args.positional.size() != 3) {
        std::fprintf(stderr, "usage: %s SCENE WIDTH HEIGHT [glass=1] [tag=NAME]\n",
                     argv[0]);
        return 2;
    }
    const std::string name = args.positional[0];
    const int width = std::atoi(args.positional[1].c_str());
    const int height = std::atoi(args.positional[2].c_str());
    const bool glass = args.count("glass", 0) != 0;
    const auto s = make_pencil_scene(name, width, height, glass);
    std::printf("scene %s: %zu regions, %zu triangles, %d cells in the carrier%s\n",
                s->scene->name.c_str(), s->scene->regions.size(),
                s->scene->triangles.size(), s->carrier->count(),
                glass ? " (with a glass ball)" : "");

    const Pencil pencil = camera_pencil(s->unified.camera);
    PencilCounts by_lines, by_raster;
    const PencilMap lines = make_map(*s->carrier, pencil, PencilMode::LINES, &by_lines);
    const PencilMap raster =
        make_map(*s->carrier, pencil, PencilMode::RASTER, &by_raster);
    const MapComparison c = compare_maps(raster, lines, true);

    const Real edge = static_cast<Real>(c.tied + c.band) / static_cast<Real>(c.points);
    std::printf(
        "identity, raster against lines on the %d x %d lattice: %ld points; agree "
        "%ld, tied %ld, band %ld, unexplained %ld; sides wrong %ld; worst relative "
        "difference of the distances %.2e; share of tied + band %.3e\n",
        width, height, c.points, c.agree, c.tied, c.band, c.unexplained, c.side_wrong,
        c.worst_distance, edge);
    long hits = 0, none = 0, absorbed = 0;
    for (const PencilHit& h : lines.hits[0]) {
        hits += h.kind == PencilHit::Kind::SURFACE ? 1 : 0;
        none += h.kind == PencilHit::Kind::NONE ? 1 : 0;
        absorbed += h.kind == PencilHit::Kind::ABSORBED ? 1 : 0;
    }
    std::printf("what the lines met: surfaces %ld, absorbed %ld, nothing %ld\n", hits,
                absorbed, none);
    print_counts("of the camera's pencil", by_lines, by_raster);

    // The pictures.
    Panel grid(static_cast<std::size_t>(3 * width * height));
    for (std::size_t k = 0; k < c.classes[0].size(); ++k) {
        Colour col{0.12, 0.12, 0.12};
        switch (c.classes[0][k]) {
            case PencilAgreement::AGREE:
                break;
            case PencilAgreement::TIED:
                col = {1.0, 0.9, 0.1};
                break;
            case PencilAgreement::BAND:
                col = {1.0, 0.1, 0.1};
                break;
            case PencilAgreement::UNEXPLAINED:
                col = {1.0, 0.0, 1.0};
                break;
        }
        grid[3 * k] = col.x;
        grid[3 * k + 1] = col.y;
        grid[3 * k + 2] = col.z;
    }
    const std::string stem = std::filesystem::path(name).stem().string() +
                             (glass ? "_glass" : "") + args.text("tag", "");
    write_panels(out_base("pencil_camera_" + stem + "_ids"), width, height,
                 {identity_panel(lines, 0), identity_panel(raster, 0), grid});
    const Real far = farthest(lines);
    write_panels(out_base("pencil_camera_" + stem + "_dist"), width, height,
                 {distance_panel(lines, 0, far), distance_panel(raster, 0, far)});
    return c.unexplained == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
