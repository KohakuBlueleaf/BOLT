// Check: the lamp end's first segment by a pencil's visibility map (docs/implementation.md
// 6.6, 7.2). A source whose lines are a pencil (a point light, a spot, a directional light)
// has its lines laid on the pencil's lattice (one line a lattice point, its power the lattice
// point's solid angle or area times the strength and the law), and the first meeting of
// every line comes from the map; from the first meeting on everything is as without it.
//
// For every scene and light, compare the same shifted and bordered lattice:
//   today   the lattice's lines as the cell's own lines, walked from the origin (the
//           ordinary lamp side: the cell given a source whose `emit` is the lattice);
//   LINES   pencil_first = LINES (the map by lines, then the walk from the first meeting);
//   RASTER  pencil_first = RASTER.
// (a) THE IDENTITY: LINES against today: S, laid_in, the ledger's weights and the channels
//     bit for bit with point deposits on both sides. The separate RASTER/LINES
//     comparison retains full pencil footprints.
// (b) RASTER against LINES: S, laid_in and the ledger equal to the bit when the map reports
//     no lattice point as tied or in the band of an edge; otherwise the sum of |dS| over the
//     entries is within twice the power of the lattice points that differ (the two maps
//     differ there), counted, and S's difference by entry printed.
// (c) The counts: the first segment by lines (the answers of the cells, the stretches through
//     the empty space, the cells crossed) against by raster (the triangles submitted, the
//     lattice points tested and covered, the lines merged for the cells that do not lend);
//     the walk after the first meeting is the same.
// (d) The lattice's power against the source's own (the analytic power of the cell).
// Scenes: the hand-written room with a point light under its ceiling (room_point), the
// corner room with each of the empty space's point, spot and directional sources, and the
// triangle scene `steps` with a point light.
// (e) The frame: the lamp end's stage with the pencil in each mode (room_point): its row of the
//     cost table gains the map's counts, product::LAMP_MAPS is made, and its S is the direct
//     call's, bit for bit.
// Usage: check_lamp_pencil
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/pencil/compare.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/empty/empty_space.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "../../../apps/backend/pencil/pencil_scenes.hpp"
#include "../../../apps/common/empty_scenes.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-110s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Real tot(Colour c) {
        return c.x + c.y + c.z;
    }

    // Cells bound to the assembly's entries and a carrier over them.
    struct Bound {
        std::vector<UnifiedCell> cells;
        AssembledScene scene;
        Operators ops;
        int light = -1;
    };

    Bound bind_cells(std::vector<UnifiedCell> cells, int light) {
        Bound b;
        b.cells = std::move(cells);
        b.light = light;
        b.scene = assemble(b.cells, 8, 8);
        FieldBuildCounts build;
        build.l_p = 2;
        build.l_d = 2;
        build.max_events = 4;
        build.stream = 1;
        b.ops = prepare_operators(b.cells, b.scene, build);
        return b;
    }

    // The cell `light` given, as its lines, the lattice of the description (the ordinary lamp
    // side then walks them: "today"). Lines beyond the lattice carry no power.
    std::vector<UnifiedCell> with_lattice_lines(const std::vector<UnifiedCell>& cells, int light,
                                                const PencilDescription& d, const Pencil& pencil,
                                                Real* power) {
        std::vector<UnifiedCell> out = cells;
        const Colour scale = pencil_power_scale(d, pencil);
        struct Ln {
            Vec3 o, d;
            Colour w;
        };
        auto lines = std::make_shared<std::vector<Ln>>();
        Colour sum{};
        for (const PencilView& v : pencil.views) {
            for (int j = 0; j < v.height; ++j) {
                for (int i = 0; i < v.width; ++i) {
                    const Colour raw = pencil_point_power(d, v, i, j);
                    const Colour w{raw.x * scale.x, raw.y * scale.y, raw.z * scale.z};
                    lines->push_back({v.start(i, j), v.direction(i, j), w});
                    sum = sum + w;
                }
            }
        }
        *power = tot(sum);
        UnifiedCell& c = out[static_cast<std::size_t>(light)];
        c.source.emit = [lines](int k, int, Vec2, Vec2) {
            Line l;
            l.start = Line::Start::INSIDE;
            l.carries = Line::Carries::LIGHT;
            if (static_cast<std::size_t>(k) < lines->size()) {
                l.origin = (*lines)[static_cast<std::size_t>(k)].o;
                l.direction = (*lines)[static_cast<std::size_t>(k)].d;
                l.weight = (*lines)[static_cast<std::size_t>(k)].w;
            } else {
                l.origin = {0.0, 0.0, 0.0};
                l.direction = {0.0, 1.0, 0.0};
                l.weight = Colour{};
            }
            return l;
        };
        return out;
    }

    bool same_bits(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        return a.size() == b.size() &&
               (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Colour)) == 0);
    }

    bool same_ledger(const LampLedger& a, const LampLedger& b) {
        const auto eq = [](Colour x, Colour y) { return std::memcmp(&x, &y, sizeof(Colour)) == 0; };
        return eq(a.emitted, b.emitted) && eq(a.sink, b.sink) && eq(a.absorbed, b.absorbed) &&
               eq(a.cut, b.cut) && eq(a.lost, b.lost) && eq(a.s_rows, b.s_rows) &&
               eq(a.s_exits, b.s_exits) && eq(a.laid_in, b.laid_in) && a.events == b.events;
    }

    bool same_sequences(const LampSequences& a, const LampSequences& b) {
        return a.sequences == b.sequences && a.landings.size() == b.landings.size() &&
               (a.landings.empty() ||
                std::memcmp(a.landings.data(), b.landings.data(),
                            a.landings.size() * sizeof(LampSequences::Landing)) == 0);
    }

    LampCounts counts_for(long lattice, PencilFirst first) {
        LampCounts c;
        c.lines = lattice;
        c.direction_side = 16;
        c.max_events = 64;
        c.max_steps = 4096;
        c.sequence_length = 4;
        c.stream = 5;
        c.pencil_first = first;
        return c;
    }

    // One scene with one light: the three lamp sides and what they hold.
    void run_scene(const std::string& name, const Bound& bound, const PencilDescription& d) {
        std::printf("%s: lattice %s %d x %d x %zu views\n", name.c_str(),
                    d.shape == PencilDescription::Shape::SPHERE
                        ? "sphere"
                        : d.shape == PencilDescription::Shape::CONE ? "cone" : "parallel",
                    d.size, d.size, make_pencil(d).views.size());
        Real lattice_power = 0.0;
        const auto carrier_of = [](const std::vector<UnifiedCell>& cells) {
            std::vector<const UnifiedCell*> p;
            for (const UnifiedCell& c : cells) {
                p.push_back(&c);
            }
            return Carrier(p);
        };
        const Carrier pencil_carrier = carrier_of(bound.cells);
        // The lines of the run: the cell's share of them (by power) holds the lattice, so
        // that today's lines are all of its points.
        PencilDescription bordered = d;
        bordered.border = true;
        const long lattice = static_cast<long>(make_pencil(bordered).lattice_points());
        Real all_power = 0.0;
        for (const UnifiedCell& c : bound.cells) {
            all_power += tot(c.source.bounds.power);
        }
        const Real own_power = tot(bound.cells[static_cast<std::size_t>(bound.light)].source.bounds.power);
        const long points = static_cast<long>(std::ceil(static_cast<Real>(lattice) * all_power /
                                                         own_power)) + 1;
        const LampPencil lp{bound.light, d};

        const LampSide lines =
            lamp_side(pencil_carrier, bound.scene, counts_for(points, PencilFirst::LINES), {lp});
        // Replay the same keyed, shifted lattice as ordinary emitted lines. The
        // reference walk uses neither map hits nor precomputed crossings.
        const Pencil& emitted = lines.light_maps.at(0).map.pencil;
        expect(static_cast<long>(emitted.lattice_points()) == lattice, name + ": bordered lattice size");
        const std::vector<UnifiedCell> today_cells =
            with_lattice_lines(bound.cells, bound.light, d, emitted, &lattice_power);
        const Carrier today_carrier = carrier_of(today_cells);
        const LampSide today =
            lamp_side(today_carrier, bound.scene, counts_for(points, PencilFirst::OFF));
        const LampSide raster =
            lamp_side(pencil_carrier, bound.scene, counts_for(points, PencilFirst::RASTER), {lp});

        // (a) The OFF source emits points, not pencil cells. A grid may
        // legitimately distribute a finite beam across several row entries.
        // Run a second LINES walk with point receivers for this comparison.
        auto point_cells = bound.cells;
        for (UnifiedCell& cell : point_cells) {
            if (cell.rays.answer) {
                cell.rays.answer = [answer = cell.rays.answer](Line l, Receiver& row) {
                    l.beam_u = l.beam_v = l.beam_growth_u = l.beam_growth_v = Vec3{};
                    return answer(l, row);
                };
            }
        }
        const Carrier point_carrier = carrier_of(point_cells);
        const LampSide point = lamp_side(point_carrier, bound.scene, counts_for(points, PencilFirst::LINES), {lp});
        expect(same_bits(point.S, today.S) && same_bits(point.laid_in, today.laid_in) &&
                   same_ledger(point.ledger, today.ledger) && same_sequences(point.sequences, today.sequences),
               name + ": LINES with point receivers matches the ordinary walk bit for bit");
        // A footprint may redistribute rows, not change which lines landed or their power.
        expect(same_bits(lines.laid_in, today.laid_in) &&
                   same_ledger(lines.ledger, today.ledger) &&
                   same_sequences(lines.sequences, today.sequences),
               name + ": finite beams preserve laid_in, ledger and channels bit for bit");
        Real worst = 0.0;
        long s_differs = 0;
        for (std::size_t u = 0; u < lines.S.size(); ++u) {
            const Real dd = std::fabs(tot(lines.S[u]) - tot(today.S[u]));
            worst = std::max(worst, dd);
            s_differs += dd > 0.0 ? 1 : 0;
        }
        std::printf("    finite beam against point: S differs at %ld entries (worst %.3e of %.4e), laid_in %s, "
                    "ledger %s, channels %s; events %ld and %ld, steps %ld and %ld, cut %.3e and %.3e, "
                    "absorbed %.6g and %.6g, sink %.6g and %.6g\n",
                    s_differs, worst, tot(today.ledger.s_power()),
                    same_bits(lines.laid_in, today.laid_in) ? "same" : "differs",
                    same_ledger(lines.ledger, today.ledger) ? "same" : "differs",
                    same_sequences(lines.sequences, today.sequences) ? "same" : "differs",
                    lines.ledger.events, today.ledger.events, lines.ledger.steps, today.ledger.steps,
                    tot(lines.ledger.cut), tot(today.ledger.cut), tot(lines.ledger.absorbed),
                    tot(today.ledger.absorbed), tot(lines.ledger.sink), tot(today.ledger.sink));

        // (b) RASTER against LINES
        const MapComparison cmp =
            compare_maps(raster.light_maps[0].map, lines.light_maps[0].map, true);
        Real differing_power = 0.0;
        const Pencil& pencil = lines.light_maps[0].map.pencil;
        for (std::size_t w = 0; w < pencil.views.size(); ++w) {
            for (int j = 0; j < pencil.views[w].height; ++j) {
                for (int i = 0; i < pencil.views[w].width; ++i) {
                    if (cmp.classes[w][static_cast<std::size_t>(j) * pencil.views[w].width + i] !=
                        PencilAgreement::AGREE) {
                        differing_power += tot(pencil_point_power(d, pencil.views[w], i, j));
                    }
                }
            }
        }
        Real diff = 0.0;
        long entries_differ = 0;
        for (std::size_t u = 0; u < raster.S.size(); ++u) {
            const Real dd = std::fabs(tot(raster.S[u]) - tot(lines.S[u])) +
                            std::fabs(tot(raster.laid_in[u]) - tot(lines.laid_in[u]));
            diff += dd;
            entries_differ += dd > 0.0 ? 1 : 0;
        }
        std::printf("    the map's lattice points %ld: agree %ld, tied %ld, band %ld, unexplained %ld; "
                    "S differs at %ld entries, sum |dS| %.4e of S's %.4e (%.2e); the power of the "
                    "lattice points that differ %.4e\n",
                    cmp.points, cmp.agree, cmp.tied, cmp.band, cmp.unexplained, entries_differ, diff,
                    tot(lines.ledger.s_power()), diff / std::max<Real>(1e-300, tot(lines.ledger.s_power())),
                    differing_power);
        const bool exact = cmp.tied + cmp.band == 0;
        expect(cmp.unexplained == 0 &&
                   (exact ? (same_bits(raster.S, lines.S) && same_bits(raster.laid_in, lines.laid_in))
                          : diff <= 2.0 * differing_power + 1e-9 * tot(lines.ledger.emitted)),
               name + (exact ? ": the map by raster: nothing tied, S and laid_in are the map by lines', bit for bit"
                             : ": the map by raster: S differs only by the lattice points the maps differ on "
                               "(sum |dS| within twice their power)"));

        // the ledger of each closes, and the lattice's power is the source's own
        for (const LampSide* s : {&today, &lines, &raster}) {
            const Colour dlt = s->ledger.emitted - s->ledger.out();
            const Real rel = std::max({std::fabs(dlt.x), std::fabs(dlt.y), std::fabs(dlt.z)}) /
                             std::max<Real>(1e-300, std::max({s->ledger.emitted.x, s->ledger.emitted.y,
                                                              s->ledger.emitted.z}));
            expect(rel <= numerics().check_lamp_ledger,
                   name + ": the ledger closes (" + std::to_string(rel) + ")");
        }
        const Real source_power = tot(bound.cells[static_cast<std::size_t>(bound.light)].source.bounds.power);
        std::printf("    (d) the lattice's power %.6g, the source's own %.6g (%+.2e)\n", lattice_power,
                    source_power, lattice_power / source_power - 1.0);
        expect(std::fabs(lattice_power / source_power - 1.0) <= 5e-3,
               name + ": the lattice's power is the source's own within the lattice's resolution (5e-3)");

        // (c) the counts
        const PencilCounts& l = lines.map_counts;
        const PencilCounts& r = raster.map_counts;
        std::printf("    (c) first segment, %ld lattice points. BY LINES: answers %ld + empty stretches %ld "
                    "(cells crossed %ld). BY RASTER: triangles submitted %ld (set aside %ld), points tested "
                    "%ld, covered %ld; lines merged %ld (answers %ld). After the first meeting the walk is "
                    "the same: steps %ld (today's whole walk %ld)\n",
                    lattice, l.answers, l.empty_stretches, l.cells_crossed, r.triangles_submitted,
                    r.triangles_set_aside, r.points_tested, r.points_covered, r.merged_lines,
                    r.merged_answers, raster.ledger.steps, today.ledger.steps);
        std::printf("    lines walked from their origin because the map named a cell they do not enter: "
                    "by lines %ld, by raster %ld (the lattice points tied or in the band: %ld)\n",
                    lines.ledger.pencil_fallbacks, raster.ledger.pencil_fallbacks, cmp.tied + cmp.band);
        expect(lines.ledger.pencil_fallbacks == 0 &&
                   raster.ledger.pencil_fallbacks <= cmp.tied + cmp.band,
               name + ": by lines every line resumes at the cell its map named; by raster a line walks from its "
                      "origin only at a lattice point where the maps differ");
        (void)worst;
    }

    // The empty space's checks' layouts: the corner room with one source.
    void corner_room(const std::string& which) {
        empty_check::EmptySpace dummy(empty_check::CENTRE, empty_check::RADIUS);
        (void)dummy;
        EmptySpace space = empty_check::make_sources(which);
        ArrangementCounts counts;
        counts.n = 6;
        counts.K = 4;
        counts.passage = {2, 2, 4, 1};
        counts.handover_m = 8;
        counts.table_s = 8;
        Arrangement a = empty_check::make_layout("corner", space, 8, 8, counts, 0.0);
        BoundArrangement b = bind(std::move(a), counts);
        Bound bound;
        bound.cells = std::move(b.cells);
        bound.scene = std::move(b.scene);
        bound.ops = std::move(b.operators);
        bound.light = static_cast<int>(bound.cells.size()) - 1;
        PencilDescription d;
        d.size = 64;
        d.centre = empty_check::CENTRE;
        d.radius = empty_check::RADIUS;
        if (which == "point") {
            d.shape = PencilDescription::Shape::SPHERE;
            d.origin = empty_check::POINT.position;
            d.strength = empty_check::POINT.intensity;
        } else if (which == "spot") {
            const SpotSource s = empty_check::make_spot();
            d.shape = PencilDescription::Shape::CONE;
            d.origin = s.position;
            d.axis = s.axis;
            d.cone_angle = s.outer_angle;
            d.law = [s](Real c) { return spot_attenuation(s, c); };
            d.strength = s.intensity;
        } else {
            const DirectionalSource s = empty_check::make_directional();
            d.shape = PencilDescription::Shape::PARALLEL;
            d.axis = s.direction;
            d.strength = s.irradiance;
        }
        run_scene("corner room, " + which, bound, d);
    }

    // The hand-written room with a point light under its ceiling.
    void room_point() {
        ArrangementCounts counts;
        counts.n = 6;
        counts.K = 4;
        counts.passage = {2, 2, 4, 1};
        counts.handover_m = 8;
        counts.table_s = 8;
        BoundArrangement b = bind(make_arrangement("room_point", 8, 8, counts), counts);
        Bound bound;
        bound.cells = std::move(b.cells);
        bound.scene = std::move(b.scene);
        bound.ops = std::move(b.operators);
        bound.light = static_cast<int>(bound.cells.size()) - 1;
        PencilDescription d;
        d.shape = PencilDescription::Shape::SPHERE;
        d.origin = {2.0, 2.9, 2.5};
        d.strength = 0.25 * Colour{12.0, 11.0, 9.5};
        d.size = 64;
        run_scene("room_point", bound, d);
    }

    // The triangle scene `steps` with a point light of the empty space.
    void triangle_scene(const std::string& scene_name) {
        auto s = make_pencil_scene(scene_name, 16, 16, false, 4, 2);
        const Vec3 place = default_light_position(*s);
        EmptySpace space(s->centre, s->radius);
        PointSource light;
        light.position = place;
        light.intensity = {4.0, 3.0, 2.0};
        space.add(light);
        std::vector<UnifiedCell> cells = s->unified.cells;
        cells.back() = space.unified();
        if (std::getenv("LAMP_PENCIL_ALONE")) {
            for (std::size_t c = 0; c + 1 < cells.size(); ++c) {
                cells[c].source = Source{};
            }
        }
        Bound bound = bind_cells(std::move(cells), static_cast<int>(s->unified.cells.size()) - 1);
        PencilDescription d;
        d.shape = PencilDescription::Shape::SPHERE;
        d.origin = place;
        d.strength = light.intensity;
        d.size = 64;
        run_scene("triangle scene " + scene_name + ", point light", bound, d);
    }

    // (e) the frame's stage
    void frame_stage() {
        std::printf("the frame's lamp end with the pencil (room_point)\n");
        ArrangementCounts counts;
        counts.n = 6;
        counts.K = 4;
        counts.passage = {2, 2, 4, 1};
        counts.handover_m = 8;
        counts.table_s = 8;
        PencilDescription d;
        d.shape = PencilDescription::Shape::SPHERE;
        d.origin = {2.0, 2.9, 2.5};
        d.strength = 0.25 * Colour{12.0, 11.0, 9.5};
        d.size = 48;
        for (const PencilFirst first : {PencilFirst::OFF, PencilFirst::LINES, PencilFirst::RASTER}) {
            const char* name = first == PencilFirst::OFF ? "OFF" : first == PencilFirst::LINES ? "LINES" : "RASTER";
            // The direct call.
            BoundArrangement b = bind(make_arrangement("room_point", 8, 8, counts), counts);
            const Carrier carrier(b.pointers());
            const int light = static_cast<int>(b.cells.size()) - 1;
            const LampCounts lamp = counts_for(300000, first);
            const LampSide direct = lamp_side(carrier, b.scene, lamp, {LampPencil{light, d}},
                                              nullptr, &b.operators.spread, &b.operators.fine);
            // The frame.
            Arrangement a = make_arrangement("room_point", 8, 8, counts);
            std::vector<UnifiedCell> cells;
            for (HandmadeCell& h : a.cells) {
                cells.push_back(std::move(h.cell));
            }
            FrameCounts fc;
            fc.handover_m = counts.handover_m;
            fc.table_s = counts.table_s;
            fc.builder = counts.passage;
            fc.solve.max_rounds = 400;
            std::vector<Stage> stages = {lamp_end_stage(lamp, {LampPencil{light, d}})};
            FrameResult frame = run_frame(std::move(cells), fc, stages);
            const std::vector<Colour>& S = frame.products.get<std::vector<Colour>>(product::S);
            for (const StageCost& c : frame.costs) {
                if (c.name == "lamp end") {
                    std::printf("    %-7s lamp end: lines %ld, segments %ld, note: %s\n", name, c.lines,
                                c.segments, c.note.c_str());
                }
            }
            expect(same_bits(S, direct.S), std::string("the frame's S is the direct call's, bit for bit (") + name + ")");
            expect(frame.products.has(product::LAMP_MAPS) == (first != PencilFirst::OFF),
                   std::string("the lamp stage produces maps exactly when the pencil is asked (") + name + ")");
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    room_point();
    corner_room("point");
    corner_room("spot");
    corner_room("directional");
    triangle_scene("steps");
    triangle_scene("two_boxes");
    frame_stage();
    std::printf("%s\n", bad == 0 ? "all ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
