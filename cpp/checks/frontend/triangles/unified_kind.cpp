// Check: the triangle kind's unified cells (docs/implementation.md 5.1, 9).
// (a) Legal: every cell of four scenes passes legal() on the entries the assembly gave it
//     (non-negative, no light created, reciprocal, linear, all emission in the source, a
//     KEPT block only where there is a pass or a ray line): a cube holding Lambert
//     surfaces in a face and inside, an emitting panel and a mirror; a cube holding a
//     rough (metallic-roughness) plate; the room's slabs; two_boxes.
// (b) The ray part against an independent truth: the picture of `room` read at e = 0 (every
//     line stays a ray, through the cells) against the path tracer over one list of all
//     surfaces (the control, independent of cells), by blocks, with the standard errors of
//     both.
// (d) Opacity: the screen's events, kernel and transmittance, exactly.
// (e) Normal maps and shaded surfaces (13.4, 13.7): a plate with one tilted texel (a lossless
//     Lambert reflector, a tilt of the normal toward the tangent +x), a plate with four, and the
//     same at scale 0: every row of legal() holds, reciprocity included; the event's lines and
//     kernel are the shaded law's (material/shaded_surface) pointwise.
// (c) Equal content is built once: two equal cubes side by side, one build and one cache hit.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/material/shaded_surface.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/legal.hpp"
#include "common/triangle_scenes.hpp"

using namespace bolt;

namespace {

    // The number of standard errors a sampled quantity may stand from its truth.
    constexpr Real STANDARD_ERRORS = 6.0;
    // The most of a picture's blocks beyond 3 standard errors (noise gives 0.27 %).
    constexpr Real BLOCKS_BEYOND = 0.02;

    int failures = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }

    bool near(Real a, Real b, Real rel) {
        return std::abs(a - b) <= rel * (std::abs(a) + std::abs(b)) + rel;
    }
    bool near(Colour a, Colour b, Real rel) {
        return near(a.x, b.x, rel) && near(a.y, b.y, rel) && near(a.z, b.z, rel);
    }
    class Collect : public Receiver {
    public:
        void add(const Unknown&, Colour) override {}
    };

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

    // (a) every cell of the small scenes and of the room's is legal.
    std::vector<std::shared_ptr<const Scene>> scenes;
    scenes.push_back(std::make_shared<const Scene>(lit_cube("cube with a mirror", true)));
    scenes.push_back(std::make_shared<const Scene>(lit_cube("cube with a rough plate", false)));
    scenes.push_back(std::make_shared<const Scene>(scene_by_name("room", 32, 18)));
    scenes.push_back(std::make_shared<const Scene>(scene_by_name("two_boxes", 32, 18)));
    for (const auto& scene : scenes) {
        UnifiedScene u = unified_scene(scene, 3, 3);
        const AssembledScene assembled = assemble(u.cells, 4, 2, 4);
        const int events = walk_cut(largest_albedo(*scene));
        std::printf("%s: %zu cells, %d entries\n", scene->name.c_str(), u.cells.size(),
                    assembled.numbering.entry_count);
        for (std::size_t c = 0; c < u.cells.size(); ++c) {
            if (!u.cells[c].geometry.has_region()) {
                continue;
            }
            LegalOptions o;
            o.build = builder_counts(events);
            o.standard_errors = STANDARD_ERRORS;
            const LegalReport r = legal(u.cells[c], assembled.cell_entries[c], o);
            std::string failed;
            for (const LegalRow& row : r.rows) {
                if (!row.ok) {
                    failed += " " + row.name + " (worst " + std::to_string(row.worst) +
                              ", bound " + std::to_string(row.bound) + ")";
                }
            }
            expect(r.ok(), scene->name + " cell " + std::to_string(c) + " (" +
                               std::to_string(u.pieces[c]) + " pieces, " +
                               std::to_string(u.emitters[c]) + " emitting) is legal" + failed);
        }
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

    // (d) opacity (13.5): the screen of triangle_scenes under the room's lamp, alpha blended
    // (a = 0.5 everywhere) and masked by a texture's alpha (a = 1 and 0 by texel): legal, and
    // the event's lines, the kernel and the transmittance exactly the law's.
    for (const char* name : {"opacity_blend", "opacity_mask"}) {
        const bool mask = std::string(name) == "opacity_mask";
        const auto scene = std::make_shared<const Scene>(triangle_scenes::make(name, 32, 18));
        UnifiedScene u = unified_scene(scene, 4, 3);
        const AssembledScene assembled = assemble(u.cells, 4, 2, 4);
        const std::size_t screen = scene->regions.size() - 1;
        LegalOptions o;
        o.build = builder_counts(walk_cut(largest_albedo(*scene)));
        o.standard_errors = STANDARD_ERRORS;
        const LegalReport r = legal(u.cells[screen], assembled.cell_entries[screen], o);
        expect(r.ok(), std::string(name) + ": the screen's cell is legal");
        // A line from above the screen along -y, at the point (x, z) of the room, in the cell's
        // frame (the cell is at the screen's centre; the screen lies in its plane y = 0).
        const UnifiedCell& cell = u.cells[screen];
        const Vec3 centre = cell.placement.origin;
        const Colour rho = scene->materials[static_cast<std::size_t>(scene->triangles.back().material)].rho;
        const auto probe = [&](Real x, Real z) {
            Line l;
            l.start = Line::Start::INSIDE;
            l.origin = Vec3{x, 2.43, z} - centre;
            l.direction = {0.0, -1.0, 0.0};
            Collect row;
            return cell.rays.answer(l, row);
        };
        const Real tol = numerics().check_legal_round;
        const Vec2 covered{1.2, 1.6}, empty{1.3, 1.6};
        const Answer on = probe(covered.x, covered.y);
        if (!mask) {
            const Real a = 0.5;
            const LineDraw straight = cell.rays.line(on.handle, 0, {0.3, 0.6});
            const LineDraw own = cell.rays.line(on.handle, 1, {0.3, 0.6});
            const KernelValue k = cell.rays.kernel(on.handle, Toward{false, {0.0, 1.0, 0.0}});
            expect(on.kind == Answer::Kind::EVENT && on.lines == 1,
                   "BLEND: an event with one ray line (the pass)");
            expect(near(straight.weight, Colour{1.0 - a, 1.0 - a, 1.0 - a}, tol) &&
                       near(straight.direction, Vec3{0.0, -1.0, 0.0}, tol),
                   "BLEND: the pass goes on straight with weight 1 - a");
            expect(near(own.weight, a * rho, tol), "BLEND: the surface's own line has weight a rho");
            expect(near(k.value, (a / PI) * rho, tol), "BLEND: the kernel is a rho cos / pi");
        } else {
            const Answer off = probe(empty.x, empty.y);
            expect(on.kind == Answer::Kind::EVENT &&
                       near(cell.rays.line(on.handle, 0, {0.3, 0.6}).weight, Colour{}, tol) &&
                       near(cell.rays.line(on.handle, 1, {0.3, 0.6}).weight, rho, tol),
                   "MASK: a covered point is the surface's own event, the pass has weight 0");
            expect(off.kind == Answer::Kind::PASS && near(off.weight, Colour{1.0, 1.0, 1.0}, tol),
                   "MASK: where alpha is below the cutoff the line goes on as if nothing were there");
        }
        const auto crossing = [&](Real x, Real z) {
            LineSegment seg;
            seg.origin = Vec3{x, 2.37, z} - centre;
            seg.direction = {0.0, 1.0, 0.0};
            seg.length = 0.06;
            return cell.rays.transmit(seg);
        };
        if (!mask) {
            expect(near(crossing(covered.x, covered.y), Colour{0.5, 0.5, 0.5}, tol),
                   "BLEND: a segment across the screen keeps 1 - a");
        } else {
            expect(near(crossing(covered.x, covered.y), Colour{}, tol) &&
                       near(crossing(empty.x, empty.y), Colour{1.0, 1.0, 1.0}, tol),
                   "MASK: a segment across a covered texel is blocked, across an empty one it is not");
        }
    }


    // (e) normal maps (13.7) and the shaded law (13.4), the plates of triangle_scenes.
    {
        // The tilt the texel's bytes give (the quantised 30 degrees): the shading normal in the
        // frame (t, b, n) = (+x, -z, +y) of the plate is v / |v|, v = 2 rgb - 1.
        const auto probe_scene = std::make_shared<const Scene>(
            triangle_scenes::make("mapped_furnace", 32, 18));
        const Image& im = probe_scene->textures.back().image;
        const Vec3 v{2.0 * im.at(0, 0, 0) / 255.0 - 1.0, 2.0 * im.at(0, 0, 1) / 255.0 - 1.0,
                     2.0 * im.at(0, 0, 2) / 255.0 - 1.0};
        const Vec3 shading = normalize(Vec3{v.x, v.z, -v.y});
        const Vec3 geometric{0.0, 1.0, 0.0};
        for (const char* name : {"mapped_flat", "mapped_furnace", "mapped_plate"}) {
            const auto scene = std::make_shared<const Scene>(triangle_scenes::make(name, 32, 18));
            UnifiedScene u = unified_scene(scene, 4, 3);
            const AssembledScene assembled = assemble(u.cells, 4, 2, 4);
            const std::size_t screen = scene->regions.size() - 1;
            LegalOptions o;
            o.build = builder_counts(64);  // a lossless surface's walk is cut by count
            o.standard_errors = STANDARD_ERRORS;
            const LegalReport r = legal(u.cells[screen], assembled.cell_entries[screen], o);
            expect(r.ok(), std::string(name) + ": every row of legal() holds, reciprocity included");
            if (std::string(name) != "mapped_furnace") {
                continue;
            }
            const UnifiedCell& cell = u.cells[screen];
            const Vec3 centre = cell.placement.origin;
            const Real rho = scene->materials[static_cast<std::size_t>(
                                 scene->triangles.back().material)].rho.x;
            Line l;
            l.start = Line::Start::INSIDE;
            l.origin = Vec3{2.0, 2.43, 2.5} - centre;
            l.direction = {0.0, -1.0, 0.0};
            Collect row;
            const Answer on = cell.rays.answer(l, row);
            expect(on.kind == Answer::Kind::EVENT && on.lines == 0,
                   "the plate: an event with the field-law line alone (a Lambert surface)");
            Material lambert;
            lambert.rho = {rho, rho, rho};
            const Frame frame = frame_about_normal(shading);
            const Vec3 wo{0.0, 1.0, 0.0};
            // The kernel against the law's f cos_g over a grid of directions, and the flux.
            Real worst = 0.0, flux = 0.0;
            constexpr int P = 200;
            for (int i = 0; i < P; ++i) {
                const Real theta = 0.5 * PI * (i + 0.5) / P;
                for (int j = 0; j < P; ++j) {
                    const Real phi = 2.0 * PI * (j + 0.5) / P;
                    const Vec3 w{std::sin(theta) * std::cos(phi), std::cos(theta),
                                 std::sin(theta) * std::sin(phi)};
                    const Real k = cell.rays.kernel(on.handle, Toward{false, w}).value.x;
                    const Real want =
                        shaded_response(lambert, frame, geometric, wo, w).f.x * w.y;
                    worst = std::max(worst, std::abs(k - want));
                    flux += k * std::sin(theta) * (0.5 * PI / P) * (2.0 * PI / P);
                }
            }
            expect(worst <= 1e-12, "the kernel is the shaded law's f cos_g over 40000 directions");
            // The field-law line against the law's draw (the facet's number is the kind's own
            // keyed one), and its mean weight against the flux.
            constexpr int G = 128;
            Real line_error = 0.0, mean = 0.0;
            for (int i = 0; i < G; ++i) {
                for (int j = 0; j < G; ++j) {
                    const Vec2 uu{(i + 0.5) / G, (j + 0.5) / G};
                    const LineDraw d = cell.rays.line(on.handle, 0, uu);
                    const auto bits = [](Real r) {
                        std::uint64_t w = 0;
                        std::memcpy(&w, &r, sizeof(Real));
                        return w;
                    };
                    const Real u_path = keyed_uniform(on.handle.word[0], bits(uu.x), bits(uu.y), PURPOSE_BRANCH);
                    const LawSample s = shaded_sample(lambert, frame, geometric, wo, 0.5, uu, u_path);
                    line_error = std::max({line_error, std::abs(d.weight.x - s.weight.x),
                                           length(d.direction - s.direction)});
                    mean += d.weight.x / (G * G);
                }
            }
            expect(line_error <= 1e-12, "the field-law line is the shaded law's draw (direction, weight)");
            std::printf("    tilt %.3f degrees; the viewer along the normal: the draws' mean weight %.5f, the "
                        "kernel's flux %.5f (rho %.5f)\n",
                        std::acos(dot(shading, geometric)) * 180.0 / PI, mean, flux, rho);
            expect(std::abs(mean - flux) < 2e-2 && flux <= rho, "the lines and the kernel carry the same flux, at most rho");
            // A direction the shading normal opens and the geometric surface closes: 0.
            const Vec3 open = normalize(Vec3{0.99, -0.1, 0.0});
            expect(dot(open, shading) > 0.0 && cell.rays.kernel(on.handle, Toward{false, open}).value.x == 0.0,
                   "toward a direction the shading normal opens and the geometric surface closes: 0");
        }
    }

    std::printf("%s\n", failures == 0 ? "all checks passed" : "CHECKS FAILED");
    return failures == 0 ? 0 : 1;
}
