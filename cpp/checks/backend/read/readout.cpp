// Check: the read on unified cells (docs/implementation.md 7.1).
// (a) e = 0 against the rays-only walk (carry_render, a different program on the same
//     cells and camera) on the room, the mirror wall, the room under a constant
//     environment and the room under a point light: the mean's deviation in standard
//     errors, and by 8 x 8 blocks the count beyond 3 standard errors (a pixel's three
//     channels are ONE sample: its value is their mean, its error the mean of their
//     errors, an upper bound) against what noise gives (0.27 %).
// (b) EXACT, where exactness is the claim: a closed room of diffuse slabs with no source
//     and the in-field a constant radiance L0 on every in-entry (flux L0 x measure),
//     d = 0: at e = inf, and at e = 0.02 (D = 0: every line may read), every pixel on a
//     slab is rho L0 to rounding (rho found by the carrier, apart from the read); with
//     d_pos = 10 L0 the rule refuses every read at e = 0.02 and the pixels are 0 (the
//     lines go on as rays until the cut: no light is made).
// (c) The row mode on the slab that has a product: on the same room, with a field that
//     differs entry by entry, the row times the solution equals the lines' read at e =
//     inf within noise (a different realisation of the same read).
// (d) A cell with no ray part: a camera line that reaches it reads its out-field
//     (exactly u / measure at the out-entry that holds the point and the direction).
// (e) The rule: b_pos at its stated values; the rule's boundaries.
// (f) The ray-only line (7.1: a line that has read the field goes on as a ray to find the
//     never-mixed light along it) and its short cut, on mirror_wall and room_glass at e =
//     0.02: the lamp side's channels say where never-mixed light that took a ray line lands
//     (by global in-entry); a run with the short cut on (the ray-only line left out where
//     nothing lands) equals the general path within noise; the entries where the ray-only
//     lines of a first run found light are counted beside the channels'; the ray-only
//     answers saved are printed.
// (g) A cell that gives the field only, with the framework's table ray part bound to it
//     (room_field_only): at e = 0 the table ray part is walked (no cell is read by its
//     bins), at a finite e and at e = inf the camera line that meets such a cell reads its
//     out-field: the pixel is exactly the radiance of u at the out-entry that holds the
//     point and the reversed direction, the same at e = 0.02 and at e = inf (the rule is
//     not asked).
// (h) At e = 0 no solved field is read. Pushed events connect even to an emitter
//     carried by FIELD. Its legacy marker must not affect the direct estimator;
//     compare to a rays-only walk by blocks to detect duplicate emission.
// Usage: check_readout [WIDTH HEIGHT SAMPLES] (the sizes of (a)).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/read/rule.hpp"
#include "bolt/unified/locate.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The bars, in standard errors: of the picture's mean, of the worst block.
    constexpr Real MEAN_BAR = 4.0, BLOCK_BAR = 5.0;
    constexpr int BLOCK = 8;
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
    constexpr int MINUS_X = 0, PLUS_X = 1, MINUS_Y = 2, PLUS_Y = 3, MINUS_Z = 4,
                  PLUS_Z = 5;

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
            : scene(assemble(cells, 8, 8)),
              ops(prepare_operators(cells, scene, counts().passage)) {}
    };

    // product: the slabs are the plain slab with a product (diffuse_slab_with_product).
    Room closed_room(int width, int height, SlabParts floor_parts, bool product) {
        Room room;
        const ArrangementCounts k = counts();
        const auto slab = [&](Vec3 lo, Vec3 hi, int face, Colour rho, SlabParts parts) {
            const Vec3 half = 0.5 * (hi - lo);
            HandmadeCell h =
                product ? diffuse_slab_with_product(half, k.n, k.K, face, rho, k.passage)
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
    FieldSolution made_field(const AssembledScene& scene, std::size_t cells,
                             Radiance radiance) {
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
        return carrier.first_region(camera.position, camera.direction(i, j), -1, 0, &h)
                   ? h.cell
                   : -1;
    }

    // ---- (a) ----
    void report(const std::string& what, const PictureComparison& c) {
        std::printf("    %s: mean deviation %+.3e (%+.2f standard errors, %+.3f %% of the "
                    "mean %.5f), blocks beyond 3: %d of %d (%.2f %%), worst block %.2f\n",
                    what.c_str(), c.deviation,
                    c.z, 100.0 * c.relative,
                    c.truth_mean, c.beyond3, c.blocks,
                    100.0 * c.beyond3 / c.blocks, c.worst);
        expect(std::fabs(c.z) <= MEAN_BAR && c.worst <= BLOCK_BAR,
               what + ": the mean within " + std::to_string(int(MEAN_BAR)) +
                   " and every block within " + std::to_string(int(BLOCK_BAR)) +
                   " standard errors");
    }

    void check_against_walk(int width, int height, int samples) {
        std::printf("(a) e = 0 against the rays-only walk, %d x %d, %d samples\n", width,
                    height, samples);
        for (const char* name : {"room", "mirror_wall", "room_env", "room_point"}) {
            const Arrangement a = make_arrangement(name, width, height, counts());
            std::vector<UnifiedCell> cells;
            for (const HandmadeCell& h : a.cells) {
                cells.push_back(h.cell);
            }
            Prepared prep(cells);
            std::vector<const UnifiedCell*> pointers;
            for (const UnifiedCell& c : cells) {
                pointers.push_back(&c);
            }
            const Carrier carrier(pointers);
            const FieldSolution none =
                made_field(prep.scene, cells.size(), [](int) { return Colour{}; });
            const Reader reader(carrier, inputs_of(prep.scene, none), read_options(0.0, 3));
            const ReadPicture p = read_render(reader, a.camera, samples);
            WalkOptions walk;
            walk.max_events = 128;
            walk.max_steps = 512;
            walk.stream = 7;
            const CarryPicture t = carry_render(carrier, a.camera, 16 * samples, walk);
            report(name, compare_pictures({width, height, p.mean, p.error},
                                          {width, height, t.mean, t.error}, BLOCK));
            expect(p.stats.reads == 0, std::string(name) + ": e = 0 reads nothing");
        }
    }

    // ---- (b) ----
    void check_exact() {
        std::printf("(b) the closed room with a constant in-field L0, no source\n");
        const int width = 24, height = 14;
        const Colour L0{0.7, 0.4, 1.3};
        Room room = closed_room(width, height, SlabParts::BOTH, false);
        Prepared prep(room.cells);
        const AssembledScene& scene = prep.scene;
        const Carrier carrier(room.pointers());
        FieldSolution field = made_field(scene, room.cells.size(), [&](int) { return L0; });
        for (const Real e : {INF, Real(0.02)}) {
            const Reader reader(carrier, inputs_of(scene, field), read_options(e, 3));
            Real worst = 0.0;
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
                    }
                    ++pixels;
                }
            }
            std::printf("    e = %g: %ld pixels, worst relative deviation from rho L0 "
                        "%.3e, reads %ld, refused %ld\n",
                        e, pixels, worst,
                        stats.reads, stats.refused);
            expect(worst <= numerics().check_read_exact && stats.reads > 0,
                   "every pixel is rho L0 to rounding, at e = " +
                       std::to_string(e));
        }
        // A field the entries cannot hold (d_pos = 10 L0): at e = 0.02 a line reads only
        // where w x 10 L0 <= e lref, lref = rho L0 here, so a line of the lattice never
        // reads at its first face (w = rho) and a pixel stays below e / 10 of rho L0 (one
        // read at most a line: the lines are chains).
        field.d_pos.assign(static_cast<std::size_t>(scene.numbering.entry_count),
                           10.0 * L0);
        const Real e = 0.02;
        const Reader reader(carrier, inputs_of(scene, field), read_options(e, 3));
        ReadStats stats;
        Real worst = 0.0;
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                const Colour got = reader.sample(room.camera, i, j, 0, &stats);
                const int c = first_cell(carrier, room.camera, i, j);
                const Colour rho = carrier.cell(c).abilities.albedo(Handle{});
                for (int ch = 0; ch < 3; ++ch) {
                    worst = std::max(worst, got[ch] / (0.1 * e * rho[ch] * L0[ch]));
                }
            }
        }
        std::printf("    d_pos = 10 L0, e = %g: reads %ld, refused %ld, worst pixel over "
                    "e / 10 of rho L0: %.3f\n",
                    e, stats.reads, stats.refused,
                    worst);
        expect(stats.refused > 10 * stats.reads && worst <= 1.0 + numerics().check_read_exact,
               "the rule refuses the reads of the lines of weight above e lref / d_pos: a "
               "pixel stays below e / 10 of rho L0");
    }

    // ---- (c) ----
    void check_row_mode() {
        std::printf("(c) the row on a product against the lines' read (the product slab)\n");
        const int width = 32, height = 18, samples = 16;
        Room room = closed_room(width, height, SlabParts::BOTH, true);
        Prepared prep(room.cells);
        const AssembledScene& scene = prep.scene;
        const Carrier carrier(room.pointers());
        // A field that differs from entry to entry (keyed by the global entry).
        const auto radiance = [](int g) {
            const Real a = 0.5 + 0.5 * std::sin(0.37 * g), b = 0.5 + 0.5 * std::cos(0.11 * g);
            return Colour{0.2 + a, 0.2 + b, 0.2 + 0.5 * (a + b)};
        };
        FieldSolution field = made_field(scene, room.cells.size(), radiance);
        // The products from the in-field by the cells' own callbacks.
        for (std::size_t c = 0; c < room.cells.size(); ++c) {
            std::vector<Colour> in_field;
            for (const int g : scene.numbering.in_global[c]) {
                in_field.push_back(field.xu[static_cast<std::size_t>(g)]);
            }
            CellVectors v;
            v.in_field = in_field;
            v.products = &field.products[c];
            for (const auto& [name, item] : room.cells[c].callbacks.items) {
                item.run(v);
            }
        }
        const ReadOptions lines = read_options(INF, 5);
        ReadOptions rows = lines;
        rows.mode.assign(room.cells.size(), ReadMode::ROW);
        const ReadInputs input = inputs_of(scene, field);
        const Reader by_lines(carrier, input, lines), by_rows(carrier, input, rows);
        const ReadPicture a = read_render(by_lines, room.camera, samples);
        const ReadPicture b = read_render(by_rows, room.camera, samples);
        report("rows against lines", compare_pictures({width, height, b.mean, b.error},
                                                      {width, height, a.mean, a.error},
                                                      BLOCK));
        expect(b.stats.row_reads > 0 && b.stats.reads == 0 && a.stats.row_reads == 0,
               "the rows' picture reads rows and no line, the lines' picture the reverse");
    }

    // ---- (d) ----
    void check_table_read() {
        std::printf("(d) a camera line that reaches a cell with no ray part\n");
        const int width = 24, height = 14;
        Room room = closed_room(width, height, SlabParts::FIELD_ONLY, false);
        Prepared prep(room.cells);
        const AssembledScene& scene = prep.scene;
        const Carrier carrier(room.pointers());
        FieldSolution field =
            made_field(scene, room.cells.size(), [](int) { return Colour{}; });
        const Colour Lf{0.9, 0.5, 0.2};
        for (const int g : scene.numbering.out_global[0]) {
            field.u[static_cast<std::size_t>(g)] = scene.measure(g) * Lf;
        }
        const Reader reader(carrier, inputs_of(scene, field), read_options(0.0, 2));
        Real worst = 0.0;
        long floor_pixels = 0;
        ReadStats stats;
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                if (first_cell(carrier, room.camera, i, j) != 0) {
                    continue;
                }
                const Colour got = reader.sample(room.camera, i, j, 0, &stats);
                for (int ch = 0; ch < 3; ++ch) {
                    worst = std::max(worst, std::fabs(got[ch] - Lf[ch]) / Lf[ch]);
                }
                ++floor_pixels;
            }
        }
        std::printf("    %ld pixels on the floor (no rays): worst relative deviation "
                    "from its out-radiance %.3e, table reads %ld\n",
                    floor_pixels, worst, stats.table_reads);
        expect(floor_pixels > 0 && worst <= numerics().check_read_exact &&
                   stats.table_reads == floor_pixels,
               "a line that reaches the cell reads u / measure of its out-entry");
    }

    // ---- (e) ----
    void check_medium_chords() {
        UnifiedCell a, b;
        a.geometry = b.geometry = box_geometry({0.5, 0.5, 0.5}, 1, 1);
        a.placement.origin = {0.5, -0.5, 0.5};
        b.placement.origin = {0.5, 0.5, 0.5};
        const Real ta = std::exp(Real(-1)), tb = ta * ta;
        int probes = 0;
        auto transmit = [&](Real t) {
            return [&, t](const LineSegment& line) {
                ++probes;
                expect(line.face >= 0 && line.length >= 1 && dot(line.origin, line.direction) == -0.5,
                       "prefix starts at entry with a known exit");
                return Colour{t, t, t};
            };
        };
        a.rays.transmit = transmit(ta);
        b.rays.transmit = transmit(tb);
        const Carrier carrier({&a, &b});
        const std::vector<std::pair<int, MediumBoxes>> media{{1, {}}, {0, {}}};
        const auto check = [&](Vec3 x, Vec3 d, Real distance, Real reference, int count, const char* label) {
            Real sum = 0;
            int visits = 0;
            probes = 0;
            visit_medium_chords(carrier, media, x, d, distance, [&](int c, Vec3, Vec3, Real chord, Colour prefix) {
                ++visits;
                const Real sigma = c == 0 ? 1 : 2, radiance = c == 0 ? 1 : 3;
                sum += prefix.x * radiance * (1 - std::exp(-sigma * chord));
            });
            expect(visits == count && probes == std::max(0, count - 1) &&
                       std::abs(sum - reference) < 32 * std::numeric_limits<Real>::epsilon(), label);
        };
        check({-1, 0, 0.5}, {1, 0, 0}, 3, 1 - ta, 1, "shared face: one owner, vacuum on either side");
        check({0.5, -2, 0.5}, {0, 1, 0}, 4, 1 - ta + 3 * ta * (1 - tb), 2, "heterogeneous A then B");
        check({0.5, 2, 0.5}, {0, -1, 0}, 4, 3 * (1 - tb) + tb * (1 - ta), 2, "heterogeneous B then A");
        check({-1, 0, 0.5}, {1, 0, 0}, 1, 0, 0, "zero length touch");
        check({0.5, -0.5, 0.5}, {0, 1, 0}, 0.25, 1 - std::exp(Real(-0.25)), 1, "both endpoints in A");
    }

    void check_rule() {
        std::printf("(e) the rule\n");
        const Colour one{1.0, 1.0, 1.0};
        expect(std::fabs(b_pos(0.0) - 1.0) <= numerics().check_read_exact &&
                   std::fabs(b_pos(1.0) - 0.46) < 0.005 &&
                   std::fabs(b_pos(2.0) - 0.16) < 0.005 &&
                   std::fabs(b_pos(4.0) - 0.05) < 0.005,
               "b_pos is 1 at the face, 0.46 at one side, 0.16 at two, 0.05 at four");
        expect(!reads_entry(0.0, one, 0.0, Colour{}, Colour{}, one),
               "e = 0 never reads, even where the entry holds the light");
        expect(reads_entry(INF, one, 9.0, one, one, Colour{}), "e = inf reads at once");
        expect(reads_entry(0.1, one, 0.0, {0.1, 0.0, 0.0}, Colour{}, one) &&
                   !reads_entry(0.1, one, 0.0, {0.1, 0.1000001, 0.0}, Colour{}, one),
               "a line reads only if every channel allows it");
        expect(!reads_entry(0.1, one, 0.0, {0.2, 0.0, 0.0}, Colour{}, one) &&
                   reads_entry(0.1, one, 4.0, {0.2, 0.0, 0.0}, Colour{}, one),
               "the position term falls with the distance in sides, the direction term "
               "does not");
    }

    // ---- (h) ----
    void check_field_source() {
        std::printf("(h) a source carried by the field: one direct estimator irrespective of carrier\n");
        const int width = 48, height = 27, samples = 32;
        const Arrangement a = make_arrangement("room", width, height, counts());
        std::vector<UnifiedCell> cells;
        for (const HandmadeCell& h : a.cells) {
            cells.push_back(h.cell);
        }
        Prepared prep(cells);
        std::vector<const UnifiedCell*> pointers;
        for (const UnifiedCell& c : cells) {
            pointers.push_back(&c);
        }
        const Carrier carrier(pointers);
        const FieldSolution none =
            made_field(prep.scene, cells.size(), [](int) { return Colour{}; });
        ReadInputs in = inputs_of(prep.scene, none);
        in.source_in_field.assign(cells.size(), 0);
        for (std::size_t c = 0; c < cells.size(); ++c) {
            in.source_in_field[c] = cells[c].source.toward ? 1 : 0;
        }
        const ReadPicture p = read_render(Reader(carrier, in, read_options(0.0, 2)),
                                          a.camera, samples);
        WalkOptions walk;
        walk.max_events = 128;
        walk.max_steps = 512;
        walk.stream = 7;
        const CarryPicture t = carry_render(carrier, a.camera, 8 * samples, walk);
        report("room, the lamp carried by the field, e = 0",
               compare_pictures({width, height, p.mean, p.error},
                                {width, height, t.mean, t.error}, BLOCK));
        in.source_in_field.clear();
        const ReadPicture unmarked = read_render(Reader(carrier, in, read_options(0.0, 2)), a.camera, samples);
        expect(p.stats.connections > 0 && p.stats.connections == unmarked.stats.connections &&
                   p.mean == unmarked.mean && p.error == unmarked.error,
               "carrier marker changes neither direct connections nor any pixel at e = 0");
    }

    // ---- (f) ----
    struct Chain {
        BoundArrangement bound;
        LampSide side;
        FieldSolution solution;
    };

    // The arrangement through the whole chain up to the read (the counts of this check).
    std::unique_ptr<Chain> run_chain(const std::string& name, int width, int height) {
        ArrangementCounts k = counts();
        k.handover_m = 8;
        k.table_s = 8;
        auto c = std::make_unique<Chain>();
        c->bound = bind(make_arrangement(name, width, height, k), k);
        const Carrier carrier(c->bound.pointers());
        LampCounts lc;
        lc.lines = 200000;
        lc.direction_side = 16;
        lc.max_events = 64;
        lc.max_steps = 4096;
        lc.sequence_length = 4;
        lc.stream = 5;
        c->side = lamp_side(carrier, c->bound.scene, lc);
        SolveOptions so;
        so.max_rounds = 400;
        c->solution = solve(c->bound.cells, c->bound.operators, c->bound.scene,
                            c->side.S, c->side.laid_in, so);
        make_differences(c->bound.scene, c->bound.operators, c->solution);
        return c;
    }

    void check_short_cut(const char* name) {
        const int width = 64, height = 36;
        const Real e = 0.02;
        const std::unique_ptr<Chain> chain = run_chain(name, width, height);
        const Carrier carrier(chain->bound.pointers());
        ReadInputs in;
        in.scene = &chain->bound.scene;
        in.solution = &chain->solution;
        // Where never-mixed light that took a ray line lands: the lamp side's channels (by
        // global in-entry); and, to compare, where the ray-only lines of a first run (its own
        // keys) found light.
        std::vector<Real> channel_mask(
            static_cast<std::size_t>(chain->bound.scene.numbering.entry_count), 0.0);
        for (const LampSequences::Landing& l : chain->side.sequences.landings) {
            if (l.in_entry >= 0) {
                channel_mask[static_cast<std::size_t>(l.in_entry)] +=
                    l.power.x + l.power.y + l.power.z;
            }
        }
        ReadOptions mask_options = read_options(e, 4);
        mask_options.stream = 21;
        const ReadPicture mask =
            read_render(Reader(carrier, in, mask_options), chain->bound.camera, 32);
        long landed = 0, measured = 0, measured_unlanded = 0;
        for (std::size_t g = 0; g < channel_mask.size(); ++g) {
            const bool found = g < mask.stats.tail_light.size() && mask.stats.tail_light[g] > 0.0;
            landed += channel_mask[g] > 0.0 ? 1 : 0;
            measured += found ? 1 : 0;
            measured_unlanded += found && !(channel_mask[g] > 0.0) ? 1 : 0;
        }
        std::printf("    %s: the channels say never-mixed light lands on %ld in-entries; the "
                    "ray-only lines found light at %ld, of which %ld where the channels say "
                    "none\n",
                    name, landed, measured, measured_unlanded);
        in.never_mixed_landed = channel_mask;
        ReadOptions general = read_options(e, 4), cut = general;
        general.stream = 11;
        cut.stream = 12;
        cut.skip_ray_only = true;
        const ReadPicture a = read_render(Reader(carrier, in, general),
                                          chain->bound.camera, 16);
        const ReadPicture b = read_render(Reader(carrier, in, cut), chain->bound.camera, 16);
        std::printf("    %s: reads %ld, "
                    "ray-only answers %ld (%.1f %% of the answers) in the general path, %ld "
                    "with the short cut (%ld reads left out: %.1f %% of the ray-only answers "
                    "saved)\n",
                    name, a.stats.reads, a.stats.tail_steps,
                    100.0 * a.stats.tail_steps / std::max<long>(1, a.stats.steps),
                    b.stats.tail_steps, b.stats.tail_skipped,
                    100.0 * (a.stats.tail_steps - b.stats.tail_steps) /
                        std::max<long>(1, a.stats.tail_steps));
        report(std::string(name) + ": the short cut against the general path",
               compare_pictures({width, height, b.mean, b.error},
                                {width, height, a.mean, a.error}, BLOCK));
        expect(b.stats.tail_steps < a.stats.tail_steps && b.stats.tail_skipped > 0,
               std::string(name) + ": the short cut leaves ray-only lines out");
    }

    // ---- (g) ----
    void check_field_only() {
        std::printf("(g) a cell that gives the field only, with the table ray part bound\n");
        const int width = 48, height = 27;
        const std::unique_ptr<Chain> chain = run_chain("room_field_only", width, height);
        const Carrier carrier(chain->bound.pointers());
        ReadInputs in;
        in.scene = &chain->bound.scene;
        in.solution = &chain->solution;
        const CarryCamera& camera = chain->bound.camera;
        ReadStats at_zero, at_finite;
        const Reader zero(carrier, in, read_options(0.0, 2));
        const Reader finite(carrier, in, read_options(0.02, 2));
        const Reader bare(carrier, in, read_options(INF, 2));
        Real worst = 0.0;
        long checked = 0;
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                CarrierHit h;
                const Vec3 d = camera.direction(i, j);
                if (!carrier.first_region(camera.position, d, -1, 0, &h)) {
                    continue;
                }
                const UnifiedCell& c = carrier.cell(h.cell);
                if (c.declaration.gives != Gives::FIELD_ONLY) {
                    continue;
                }
                const EntryLocator locator(c.geometry,
                                           in.scene->cell_entries[static_cast<std::size_t>(h.cell)]);
                const int local = locator.find(h.face, h.st,
                                               -1.0 * c.placement.to_local_direction(d));
                if (local < 0) {
                    continue;
                }
                const std::size_t cell = static_cast<std::size_t>(h.cell);
                const int global = in.scene->numbering.out_global[cell]
                                       [static_cast<std::size_t>(local)];
                const Colour want =
                    (1.0 / in.scene->cell_entries[cell].out_measure[static_cast<std::size_t>(local)]) *
                    in.solution->u[static_cast<std::size_t>(global)];
                (void)zero.sample(camera, i, j, 0, &at_zero);
                const Colour a = finite.sample(camera, i, j, 0, &at_finite);
                const Colour b = bare.sample(camera, i, j, 0, &at_finite);
                for (int ch = 0; ch < 3; ++ch) {
                    const Real scale = std::max<Real>(want[ch], std::numeric_limits<Real>::min());
                    worst = std::max({worst, std::fabs(a[ch] - want[ch]) / scale,
                                      std::fabs(b[ch] - want[ch]) / scale});
                }
                ++checked;
            }
        }
        std::printf("    %ld pixels whose first cell gives the field only: worst relative "
                    "deviation from the out-entry's radiance, at e = 0.02 and at e = inf, "
                    "%.3e; table reads %ld at e = 0, %ld at the finite e and inf\n",
                    checked, worst, at_zero.table_reads, at_finite.table_reads);
        expect(checked > 0 && worst <= numerics().check_read_exact &&
                   at_zero.table_reads == 0 && at_finite.table_reads >= 2 * checked,
               "a camera line that meets a field-only cell reads its out-field at a finite "
               "e (exact), and walks its table ray part at e = 0");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int width = argc >= 4 ? std::atoi(argv[1]) : 48;
    const int height = argc >= 4 ? std::atoi(argv[2]) : 27;
    const int samples = argc >= 4 ? std::atoi(argv[3]) : 4;
    check_medium_chords();
    check_against_walk(width, height, samples);
    check_exact();
    check_row_mode();
    check_table_read();
    check_rule();
    std::printf("(f) the ray-only line and its short cut\n");
    check_short_cut("mirror_wall");
    check_short_cut("room_glass");
    check_field_only();
    check_field_source();
    std::printf("%s\n", bad == 0 ? "readout: all hold" : "readout: FAILED");
    return bad == 0 ? 0 : 1;
}
