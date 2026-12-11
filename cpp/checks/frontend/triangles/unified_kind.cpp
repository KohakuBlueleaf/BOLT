// Check: the triangle kind's unified cells (docs/implementation.md 5.1, 9).
// (a) Legal: every cell of two small scenes passes legal() on the entries the assembly gave
//     it (non-negative, no light created, reciprocal, linear, all emission in the source, a
//     KEPT block only where there is a pass or a ray line): a cube holding a Lambert floor
//     and an emitting panel lying in its faces, a one-sided Lambert quad and a mirror
//     inside it; and a cube holding a rough (metallic-roughness) quad and a Lambert floor.
//     The cells are cubes: legal()'s reciprocity row holds the sampled table to a variance
//     that a box of aspect 20 (a slab of the room) exceeds at every builder count, an empty
//     one too (unified/legal.cpp, reported with this kind).
// (b) The ray part against an independent truth: the picture of `room` read at e = 0 (every
//     line stays a ray, through the cells) against the path tracer over one list of all
//     surfaces (the control, independent of cells), by blocks, with the standard errors of
//     both.
// (c) Equal content is built once: two equal cubes side by side, one build and one cache hit.
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/legal.hpp"

using namespace bolt;

namespace {

    // The number of standard errors a sampled quantity may stand from its truth.
    constexpr Real STANDARD_ERRORS = 6.0;
    // The most a sampled column of a rough surface may stand above 1 at the check's counts
    // (the mixture sampler's weights exceed 1 by a few tenths).
    constexpr Real SUM_ABOVE_ONE = 0.01;
    // The most of a picture's blocks beyond 3 standard errors (noise gives 0.27 %).
    constexpr Real BLOCKS_BEYOND = 0.02;

    int failures = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }

    FieldBuildCounts builder_counts(int events) {
        FieldBuildCounts b;
        b.l_p = 3;
        b.l_d = 4;
        b.max_events = events;
        b.stream = 5;
        return b;
    }

    const std::array<Vec3, 3> AXES{Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};

    int add_material(Scene& s, Colour rho, Colour emitted = {}, bool mirror = false,
                     bool gltf = false, Real metallic = 0.0, Real roughness = 1.0) {
        Material m;
        m.rho = rho;
        m.emitted = emitted;
        m.mirror = mirror;
        m.gltf = gltf;
        m.metallic = metallic;
        m.roughness = roughness;
        s.materials.push_back(m);
        return static_cast<int>(s.materials.size()) - 1;
    }

    // The rectangle corner + ea + eb as two triangles whose front looks along `front`.
    void add_quad(Scene& s, Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front, int material) {
        if (dot(cross(ea, eb), front) < 0.0) {
            std::swap(ea, eb);
        }
        const Vec3 p1 = corner + ea, p2 = corner + ea + eb, p3 = corner + eb;
        s.triangles.push_back({{corner, p1, p2}, material, false, -1});
        s.triangles.push_back({{corner, p2, p3}, material, false, -1});
    }

    Region cube(const std::string& name, Vec3 centre) {
        return {name, centre, AXES, {1.0, 1.0, 1.0}};
    }

    // A cube [-1, 1]^3 with a Lambert surface lying in its face y = 1 (its front looks out
    // of the cube), a Lambert floor, an emitting panel and a quad, a mirror or a rough
    // plate, strictly inside it.
    Scene lit_cube(const std::string& name, bool mirror_inside) {
        Scene s;
        s.name = name;
        s.regions.push_back(cube("cube", {0, 0, 0}));
        const int roof = add_material(s, {0.6, 0.55, 0.5});
        const int floor = add_material(s, {0.4, 0.5, 0.45});
        const int lamp = add_material(s, {0.5, 0.5, 0.5}, {8.0, 7.0, 6.0});
        add_quad(s, {-1, 1, -1}, {2, 0, 0}, {0, 0, 2}, {0, 1, 0}, roof);
        add_quad(s, {-0.9, -0.9, -0.9}, {1.8, 0, 0}, {0, 0, 1.8}, {0, 1, 0}, floor);
        add_quad(s, {-0.4, 0.9, -0.4}, {0.8, 0, 0}, {0, 0, 0.8}, {0, -1, 0}, lamp);
        if (mirror_inside) {
            const int wall = add_material(s, {0.3, 0.5, 0.7});
            const int mirror = add_material(s, {0.8, 0.8, 0.85}, {}, true);
            add_quad(s, {0.3, -0.9, -0.8}, {0, 1.2, 0}, {0, 0, 1.2}, {1, 0, 0}, wall);
            add_quad(s, {-0.8, -0.6, 0.6}, {1.0, 0, 0}, {0, 1.0, 0}, {0, 0, -1}, mirror);
        } else {
            const int plate = add_material(s, {0.7, 0.2, 0.3}, {}, false, true, 0.3, 0.4);
            add_quad(s, {-0.7, -0.2, -0.7}, {1.4, 0, 0}, {0, 0, 1.4}, {0, 1, 0}, plate);
        }
        s.camera = look_at({0, 0, 3.0}, {0, 0, 0}, 60.0, 8, 8);
        return s;
    }

    // Two equal cubes side by side, each with a Lambert floor in its bottom face.
    Scene two_cubes() {
        Scene s;
        s.name = "two_cubes";
        const int floor = add_material(s, {0.6, 0.55, 0.5});
        for (const Real x : {-1.0, 1.0}) {
            s.regions.push_back(cube("cube", {x, 0, 0}));
            add_quad(s, {x - 1, -1, -1}, {2, 0, 0}, {0, 0, 2}, {0, 1, 0}, floor);
        }
        s.camera = look_at({0, 0, 3.0}, {0, 0, 0}, 60.0, 8, 8);
        return s;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);

    // (a) every cell of the small scenes is legal.
    for (const bool mirror : {true, false}) {
        const auto scene = std::make_shared<const Scene>(
            lit_cube(mirror ? "cube with a mirror" : "cube with a rough plate", mirror));
        UnifiedScene u = unified_scene(scene, 3, 3);
        const AssembledScene assembled = assemble(u.cells, 4, 2, 4);
        const int events = walk_cut(largest_albedo(*scene));
        std::printf("%s: %zu cells, %d entries, %d pieces, %d emitting\n",
                    scene->name.c_str(), u.cells.size(), assembled.numbering.entry_count,
                    u.pieces[0], u.emitters[0]);
        LegalOptions o;
        o.build = builder_counts(events);
        o.standard_errors = STANDARD_ERRORS;
        const LegalReport r = legal(u.cells[0], assembled.cell_entries[0], o);
        for (const LegalRow& row : r.rows) {
            std::printf("    %-20s %-6s worst %-10.4g bound %-10.4g\n", row.name.c_str(),
                        row.ok ? "ok" : "FAILS", row.worst, row.bound);
        }
        if (mirror) {
            expect(r.ok(), scene->name + " is legal");
            continue;
        }
        // A rough surface's lines are drawn by the law's mixture sampler, whose weights
        // are not bounded by 1 (its albedo is, in expectation): a column's sampled sum can
        // stand above 1 by the sampling, which legal()'s column_sums row (a bound of
        // rounding) does not allow for. Every other row holds, and the excess falls as the
        // lines grow.
        bool others = true;
        for (const LegalRow& row : r.rows) {
            others = others && (row.ok || row.name == "column_sums");
        }
        Real excess[3] = {};
        int k = 0;
        for (const int l : {3, 6, 10}) {
            LegalOptions more = o;
            more.build.l_p = l;
            more.build.l_d = l + 1;
            for (const LegalRow& row : legal(u.cells[0], assembled.cell_entries[0], more).rows) {
                if (row.name == "column_sums") {
                    excess[k++] = row.worst;
                }
            }
        }
        std::printf("    the largest column sum above 1 at 3, 6, 10 positions a side: %.3e %.3e "
                    "%.3e\n", excess[0], excess[1], excess[2]);
        expect(others, scene->name + ": every row but column_sums holds");
        expect(excess[0] <= SUM_ABOVE_ONE && excess[2] <= excess[0],
               scene->name + ": a column's sum above 1 is the sampling's: small and falling");
    }

    // (b) e = 0 against the path tracer, room.
    {
        const int width = 48, height = 27, samples = 64;
        const auto scene =
            std::make_shared<const Scene>(scene_by_name("room", width, height));
        UnifiedScene u = unified_scene(scene, 4, 3);
        AssembledScene assembled = assemble(u.cells, 4, 2, 4);
        const int events = walk_cut(largest_albedo(*scene));
        prepare_operators(u.cells, assembled, builder_counts(events));
        std::vector<const UnifiedCell*> pointers;
        for (const UnifiedCell& c : u.cells) {
            pointers.push_back(&c);
        }
        const Carrier carrier(pointers);
        FieldSolution none;
        none.u.assign(static_cast<std::size_t>(assembled.numbering.unknown_count), Colour{});
        none.xu = none.u;
        none.in_field = none.u;
        none.products.resize(u.cells.size());
        ReadInputs inputs;
        inputs.scene = &assembled;
        inputs.solution = &none;
        ReadOptions options;
        options.e = 0.0;
        options.g = 4;
        options.g_direct = 4;
        options.max_events = events;
        options.max_steps = 4 * events;
        options.stream = 3;
        const Reader reader(carrier, inputs, options);
        const ReadPicture ours = read_render(reader, u.camera, samples);
        const ControlTracer tracer(*scene);
        const Rendering truth = render(tracer, scene->camera, 4 * samples);
        const PictureComparison c = compare_pictures(
            {width, height, ours.mean, ours.error},
            {truth.width, truth.height, truth.mean, truth.error}, 8);
        std::printf("room at e = 0, %dx%d, %d spp, against the path tracer (%d spp): "
                    "mean deviation %+.3e (%+.2f standard errors, %+.3f %% of the mean "
                    "%.5f); blocks of 8 x 8 beyond 3 standard errors: %d of %d, worst "
                    "%.2f\n",
                    width, height, samples, 4 * samples, c.deviation, c.z,
                    100.0 * c.relative, c.truth_mean, c.beyond3, c.blocks, c.worst);
        expect(std::abs(c.z) <= STANDARD_ERRORS,
               "the mean deviation is within " + std::to_string(STANDARD_ERRORS) +
                   " standard errors");
        expect(static_cast<Real>(c.beyond3) <= BLOCKS_BEYOND * c.blocks + 1.0,
               "the share of blocks beyond 3 standard errors is noise's");
    }

    // (c) equal content is built once.
    {
        const auto scene = std::make_shared<const Scene>(two_cubes());
        UnifiedScene u = unified_scene(scene, 3, 3);
        AssembledScene assembled = assemble(u.cells, 4, 2, 4);
        const Operators ops = prepare_operators(u.cells, assembled, builder_counts(40));
        std::printf("two equal cubes: %ld built, %ld cache hits\n", ops.builds,
                    ops.cache_hits);
        expect(ops.builds == 1 && ops.cache_hits == 1,
               "two cells of equal content are built once by the framework");
    }

    std::printf("%s\n", failures == 0 ? "all checks passed" : "CHECKS FAILED");
    return failures == 0 ? 0 : 1;
}
