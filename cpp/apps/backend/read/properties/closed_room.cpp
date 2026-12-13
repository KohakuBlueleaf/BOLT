// Property: the read of a closed room by lines (docs/implementation.md 7.1). A closed room of six diffuse slabs with no
// source and a constant radiance L0 on every in-entry (flux L0 x measure), d = 0: every pixel of a surface is the
// reflected radiance rho L0 of the surface it sees, whether the read reads the field (e = 0.02) or the lines run to
// the end (e = infinity). Each line says the configuration, what was measured, the theoretical value and the error;
// nothing is judged.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"
#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/read/rule.hpp"
#include "bolt/unified/locate.hpp"


using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

    constexpr Real INF = std::numeric_limits<Real>::infinity();

    // The counts of this check (arguments of the read, no default elsewhere).
    ArrangementCounts counts() {
        ArrangementCounts c;
        c.n = 6;
        c.K = 4;
        c.passage = {2, 2, 4, 1};
        return c;
    }

    ReadOptions read_options(Real e, int g) {
        ReadOptions o;
        o.e = e;
        o.g = g;
        o.g_direct = g;
        o.max_events = 128;
        o.max_steps = 512;
        o.stream = 11;
        return o;
    }

    // The room's six slabs (the arrangements' own numbers), closed, every surface a
    // diffuse slab of its own albedo; floor_parts for the floor's cell.
    constexpr Real W = 4.0, H = 3.0, D = 5.0, T = 0.2;
    constexpr int MINUS_X = 0, PLUS_X = 1, MINUS_Y = 2, PLUS_Y = 3, MINUS_Z = 4, PLUS_Z = 5;

    struct Room {
        std::vector<UnifiedCell> cells;
        CarryCamera camera;
        std::vector<const UnifiedCell*> pointers() const {
            std::vector<const UnifiedCell*> p;
            for (const UnifiedCell& c : cells) {
                p.push_back(&c);
            }
            return p;
        }
    };

    // The cells of a scene as the read gets them: assembled, then bound to the
    // assembly's entries by prepare_operators (before any line is drawn).
    struct Prepared {
        AssembledScene scene;
        Operators ops;
        explicit Prepared(std::vector<UnifiedCell>& cells)
            : scene(assemble(cells, 8, 8)), ops(prepare_operators(cells, scene, counts().passage)) {}
    };

    // product: the slabs are the plain slab with a product (diffuse_slab_with_product).
    Room closed_room(int width, int height, SlabParts floor_parts, bool product) {
        Room room;
        const ArrangementCounts k = counts();
        const auto slab = [&](Vec3 lo, Vec3 hi, int face, Colour rho, SlabParts parts) {
            const Vec3 half = 0.5 * (hi - lo);
            HandmadeCell h = product ? diffuse_slab_with_product(half, k.n, k.K, face, rho, k.passage)
                                     : diffuse_slab(half, k.n, k.K, face, rho, parts, k.passage);
            h.cell.placement.origin = 0.5 * (lo + hi);
            room.cells.push_back(std::move(h.cell));
        };
        const SlabParts both = SlabParts::BOTH;
        slab({-T, -T, -T}, {W + T, 0.0, D + T}, PLUS_Y, {0.60, 0.55, 0.50}, floor_parts);
        slab({-T, H, -T}, {W + T, H + T, D + T}, MINUS_Y, {0.70, 0.70, 0.70}, both);
        slab({-T, 0.0, -T}, {0.0, H, D + T}, PLUS_X, {0.65, 0.30, 0.25}, both);
        slab({W, 0.0, -T}, {W + T, H, D + T}, MINUS_X, {0.30, 0.60, 0.35}, both);
        slab({0.0, 0.0, D}, {W, H, D + T}, MINUS_Z, {0.55, 0.55, 0.62}, both);
        slab({0.0, 0.0, -T}, {W, H, 0.0}, PLUS_Z, {0.60, 0.60, 0.60}, both);
        room.camera.position = {2.0, 1.6, 4.85};
        room.camera.forward = {0.0, 0.9 - 1.6, 0.0 - 4.85};
        room.camera.up = {0.0, 1.0, 0.0};
        room.camera.fov_x_degrees = 70.0;
        room.camera.width = width;
        room.camera.height = height;
        return room;
    }

    // The solution a made-up field gives: every in-entry's flux is its measure times
    // the radiance (a function of the global entry); the rest zero or empty.
    template <class Radiance>
    FieldSolution made_field(const AssembledScene& scene, std::size_t cells, Radiance radiance) {
        FieldSolution s;
        const std::size_t n = static_cast<std::size_t>(scene.numbering.unknown_count);
        s.u.assign(n, Colour{});
        s.xu.assign(n, Colour{});
        for (const std::vector<int>& list : scene.numbering.in_global) {
            for (const int g : list) {
                s.xu[static_cast<std::size_t>(g)] = scene.measure(g) * radiance(g);
            }
        }
        s.in_field = s.xu;
        s.products.resize(cells);
        return s;
    }

    ReadInputs inputs_of(const AssembledScene& scene, const FieldSolution& s) {
        ReadInputs in;
        in.scene = &scene;
        in.solution = &s;
        return in;
    }

    // The cell a camera line from the room's camera through pixel (i, j) meets first.
    int first_cell(const Carrier& carrier, const CarryCamera& camera, int i, int j) {
        CarrierHit h;
        return carrier.first_region(camera.position, camera.direction(i, j), -1, 0, &h) ? h.cell : -1;
    }

    void closed_room_pixels() {
        const int width = 24, height = 14;
        const Colour L0{0.7, 0.4, 1.3};
        Room room = closed_room(width, height, SlabParts::BOTH, false);
        Prepared prep(room.cells);
        const AssembledScene& scene = prep.scene;
        const Carrier carrier(room.pointers());
        FieldSolution field = made_field(scene, room.cells.size(), [&](int) { return L0; });
        for (const Real e : {INF, Real(0.02)}) {
            const Reader reader(carrier, inputs_of(scene, field), read_options(e, 3));
            Real worst = 0.0, sum = 0.0;
            long pixels = 0;
            ReadStats stats;
            for (int j = 0; j < height; ++j) {
                for (int i = 0; i < width; ++i) {
                    const int c = first_cell(carrier, room.camera, i, j);
                    const Colour rho = carrier.cell(c).abilities.albedo(Handle{});
                    const Colour got = reader.sample(room.camera, i, j, 0, &stats);
                    for (int ch = 0; ch < 3; ++ch) {
                        const Real want = rho[ch] * L0[ch];
                        worst = std::max(worst, std::fabs(got[ch] - want) / want);
                        sum += (got[ch] - want) / want;
                    }
                    ++pixels;
                }
            }
            property_line("every pixel of a closed room with a constant in-field L0 and no source is rho L0 (rho the "
                          "albedo of the surface it sees)",
                          std::to_string(width) + " x " + std::to_string(height) +
                              " pixels, six diffuse slabs, L0 (0.7, 0.4, 1.3), read at e = " +
                              (e == INF ? std::string("infinity") : num(e)),
                          std::to_string(pixels) + " pixels, " + std::to_string(stats.reads) + " field reads, " +
                              std::to_string(stats.refused) + " refused; worst relative deviation from rho L0 " +
                              sci(worst) + ", mean relative deviation " + sci(sum / (3.0 * static_cast<Real>(pixels))),
                          "0", sci(worst));
        }
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    closed_room_pixels();
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
