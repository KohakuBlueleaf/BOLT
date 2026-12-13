// Check: the lamp side on unified cells (docs/implementation.md 6.5, 6.6).
// (a) Closed forms (an independent truth, with the lattice's own noise bound): one diffuse
//     slab under a point light, S at every out-entry = rho I Omega / K^2 (Omega the
//     solid angle of the piece, integrated here); under a constant environment, S at every
//     piece = rho L pi A (the piece's total, within the binomial noise bound of its
//     lines); by pieces, the count beyond 3 of the bound.
// (b) The ledger: emitted = sink + absorbed + cut + lost + S's power + laid_in's power, to
//     rounding, on every arrangement; emitted = the sources' power.
// (c) The thread count: 1 thread against 8, bit for bit (S, laid_in, the ledger).
// (d) The room with every slab BOTH (rows) against the room with every slab RAYS_ONLY (no
//     row: the exits of its lines): S by entry within the bound of the sampled one.
// (e) The room whose slabs have no ray part: the lines land in in-entries (laid_in only on
//     the cells that have no ray part), and the field part (the solve's apply) applied to
//     laid_in at the surface out-entries equals the room's S there.
// (f) mirror_wall: the lamp's light that crosses the mirror stays a ray across cells (6.6):
//     no S on the mirror cell's out-entries; the channels name the mirror, the share of the
//     landed power that came through it.
// (g) A source with a field form (SOURCE_FIELD): its field form is S and its lines are not
//     drawn.
// (h) A glass ball and a scattering box in the room: the ledger closes; the ball's light
//     (its ray lines) goes on across cells (no S on its out-entries) and the box's scattered
//     light (its field-law lines) is S on the box's out-entries.
// (i) The truth by particles (docs/implementation.md 8): on the arrangements, S by out-entry
//     and by blocks (pieces, faces, one square over a face) against the particle tally's
//     first exit from the cell of the first field-law line, with the tally's own standard
//     errors from its batches: the count of items beyond 3 standard errors, the worst, the
//     mean deviation and the power ratio; and the slabs with no ray part (S + F laid_in)
//     against the room's tally.
// (j) The tally's own ledger and its independence of the thread count.
// (k) The solved field against the particles (docs/implementation.md 6, 8): on the room and
//     the mirror wall, S from the lamp side through the solve, u at the out-entries and xu
//     at the in-entries against the tally's `after` flux, by faces and by pieces, with the
//     tally's standard errors; the bars are the measured ones: the field holds the energy
//     (the total within 1 %), the mean deviation of a block is the tally's own error and
//     the field's smoothing of what a bin cannot hold.
// (l) The channels (6.6): their summary on the arrangements (the room has none).
// Usage: check_lamp_side [LINES [PARTICLES BATCHES]]
#include <omp.h>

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
#include "bolt/core/numerics.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/handmade_empty_space.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The assembly's rules of this check (counts of the run, no default elsewhere).
    constexpr int HANDOVER = 2, TABLE_S = 1;

    // The counts of the framework's builder for the cells that give no operator of their
    // own (a glass ball, a scattering box).
    FieldBuildCounts default_build() {
        FieldBuildCounts build;
        build.l_p = 2;
        build.l_d = 2;
        build.max_events = 4;
        build.stream = 1;
        return build;
    }

    // A list of cells assembled, bound to their entries and ready to carry lines.
    struct World {
        std::vector<UnifiedCell> cells;
        AssembledScene scene;
        Operators ops;
        std::unique_ptr<Carrier> carrier;

        explicit World(const std::vector<HandmadeCell>& hs, int handover = HANDOVER,
                       int table_s = TABLE_S,
                       const FieldBuildCounts& build_counts = default_build()) {
            for (const HandmadeCell& h : hs) {
                cells.push_back(h.cell);
            }
            scene = assemble(cells, handover, table_s);
            // The stage that puts every cell on the assembly's entries.
            ops = prepare_operators(cells, scene, build_counts);
            rebuild();
        }
        void rebuild() {
            std::vector<const UnifiedCell*> p;
            for (const UnifiedCell& c : cells) {
                p.push_back(&c);
            }
            carrier = std::make_unique<Carrier>(p);
        }
        LampSide run(const LampCounts& counts) const {
            return lamp_side(*carrier, scene, counts);
        }
        Real power(const std::vector<Colour>& v) const {
            Real s = 0.0;
            for (const Colour& c : v) {
                s += c.x + c.y + c.z;
            }
            return s;
        }
    };

    LampCounts counts_of(long lines, int d) {
        LampCounts c;
        c.lines = lines;
        c.direction_side = d;
        c.max_events = 64;
        c.max_steps = 4096;
        c.sequence_length = 4;
        c.stream = 7;
        return c;
    }

    ArrangementCounts arrangement_counts() {
        ArrangementCounts c;
        c.n = 4;
        c.K = 2;
        c.passage = {2, 2, 4, 1};
        return c;
    }

    // The sum of the three channels (a quantity's size).
    Real tot(Colour c) {
        return c.x + c.y + c.z;
    }

    // The ledger's identity per channel: emitted = out, relative to the emitted power.
    bool ledger_closes(const LampLedger& l, Real* worst) {
        const Colour d = l.emitted - l.out();
        *worst = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            *worst = std::max(*worst, std::fabs(d[ch]) / std::max<Real>(1e-300, l.emitted[ch]));
        }
        return *worst <= numerics().check_lamp_ledger;
    }

    void print_ledger(const char* name, const LampLedger& l) {
        const Real e = tot(l.emitted);
        std::printf("    %-18s emitted %.6g  sink %.4f  absorbed %.4f  cut %.2e  lost %.2e | "
                    "S: field %.4f rows %.4f exits %.4f | laid_in %.4f   "
                    "(lines %ld, events %ld, passes %ld)\n",
                    name, e, tot(l.sink) / e, tot(l.absorbed) / e, tot(l.cut) / e,
                    tot(l.lost) / e, tot(l.s_field) / e, tot(l.s_rows) / e,
                    tot(l.s_exits) / e, tot(l.laid_in) / e, l.lines,
                    l.events, l.passes);
    }

    struct Zs {
        int n = 0, beyond3 = 0;
        Real worst = 0.0;
        void add(Real z) {
            n += 1;
            beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
            worst = std::max(worst, std::fabs(z));
        }
    };

    // --- (a) the closed forms ---

    // The solid angle of the rectangle of a face (face coordinates [lo, hi]) seen from a
    // point, and the area of the rectangle in the world.
    struct Rect {
        Real omega = 0.0, area = 0.0;
    };
    Rect rect_seen(const UnifiedCell& cell, int face, Vec2 lo, Vec2 hi, Vec3 from) {
        const FaceGeometry& f = cell.geometry.faces[static_cast<std::size_t>(face)];
        const int m = 48;
        Rect r;
        const Real da = f.scale() * (hi.x - lo.x) * (hi.y - lo.y) / (m * m);
        const Vec3 n = cell.placement.to_world_direction(f.normal());
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j) {
                const Vec2 st{lo.x + (hi.x - lo.x) * (i + 0.5) / m,
                              lo.y + (hi.y - lo.y) * (j + 0.5) / m};
                const Vec3 x = cell.placement.to_world(f.point(st));
                const Vec3 d = x - from;
                const Real r2 = dot(d, d);
                const Real c = std::fabs(dot(d, n)) / std::sqrt(r2);
                r.omega += c / r2 * da;
                r.area += da;
            }
        }
        return r;
    }

    // One diffuse slab (its top face the surface) with the empty space of a point light
    // or an environment, as the arrangements slab_point and slab_env but in this check's
    // own radius (a sphere that holds the slab: the environment's lines then reach it with a share that the
    // lines' count resolves).
    std::vector<HandmadeCell> slab_scene(bool point, Real radius) {
        const ArrangementCounts k = arrangement_counts();
        std::vector<HandmadeCell> hs;
        HandmadeCell slab = diffuse_slab({3.0, 0.1, 3.0}, k.n, k.K, 3, {0.60, 0.55, 0.50},
                                         SlabParts::BOTH, k.passage);
        slab.cell.placement.origin = {0.0, -0.1, 0.0};
        hs.push_back(std::move(slab));
        if (point) {
            hs.push_back(empty_space({0.0, 0.0, 0.0}, radius,
                                     PointLight{{0.5, 1.5, 0.3}, {4.0, 3.0, 2.0}},
                                     std::nullopt));
        } else {
            hs.push_back(empty_space({0.0, 0.0, 0.0}, radius, std::nullopt,
                                     Colour{0.8, 0.7, 0.6}));
        }
        return hs;
    }

    void closed_forms(long lines, int d) {
        std::printf("(a) closed forms: S of a diffuse slab under a point light and under an "
                    "environment\n");
        const Colour rho{0.60, 0.55, 0.50};
        for (const bool point : {true, false}) {
            const World w(slab_scene(point, point ? 10.0 : 8.0));
            const LampSide ls = w.run(counts_of(lines, d));
            const UnifiedCell& slab = w.cells[0];
            const CellEntries& e = w.scene.cell_entries[0];
            const int KK = slab.geometry.K * slab.geometry.K;
            const Colour I = point ? Colour{4.0, 3.0, 2.0} : Colour{0.8, 0.7, 0.6};
            const Real R = point ? 10.0 : 8.0;
            const Real total_env = PI * 4.0 * PI * R * R;
            Zs z_piece, z_entry;
            Real worst_spread = 0.0;
            long of = 0;
            {
                // The number of the empty space's lines.
                const Real e_tot = tot(ls.ledger.emitted);
                (void)e_tot;
                of = ls.ledger.lines;
            }
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const EntryPiece& pc = e.pieces[p];
                if (pc.face != 3) {
                    continue;
                }
                Vec2 lo, hi;
                bounds(pc.polygons[0], lo, hi);
                const Rect r = rect_seen(slab, 3, lo, hi, {0.5, 1.5, 0.3});
                const EntryGroup g = e.out_group[p];
                Colour sum{}, first{};
                for (int k = 0; k < KK; ++k) {
                    const int u = w.scene.numbering.out_global[0][static_cast<std::size_t>(g.first + k)];
                    sum = sum + ls.S[static_cast<std::size_t>(u)];
                    if (k == 0) {
                        first = ls.S[static_cast<std::size_t>(u)];
                    }
                    for (int ch = 0; ch < 3; ++ch) {
                        worst_spread = std::max(
                            worst_spread,
                            std::fabs(ls.S[static_cast<std::size_t>(u)][ch] - first[ch]) /
                                std::max<Real>(1e-300, first[ch]));
                    }
                }
                // The truth of the piece's S, a channel each, and the binomial bound of
                // its lines.
                Real z_sum = 0.0;
                for (int ch = 0; ch < 3; ++ch) {
                    Real truth = 0.0, bound = 0.0;
                    if (point) {
                        truth = rho[ch] * I[ch] * r.omega;
                        const Real p_hit = r.omega / (4.0 * PI);
                        bound = rho[ch] * 4.0 * PI * I[ch] *
                                std::sqrt(p_hit * (1.0 - p_hit) / static_cast<Real>(of));
                    } else {
                        truth = rho[ch] * I[ch] * PI * r.area;
                        const Real p_hit = PI * r.area / total_env;
                        bound = rho[ch] * I[ch] * total_env *
                                std::sqrt(p_hit * (1.0 - p_hit) / static_cast<Real>(of));
                    }
                    z_sum += (sum[ch] - truth) / bound;
                }
                // The three channels of a piece are the same lines: one sample.
                z_piece.add(z_sum / 3.0);
            }
            std::printf("    %-12s pieces %d, beyond 3 of the lines' binomial bound: "
                        "%d, worst %.2f; the K^2 entries of a piece differ by at most %.2e "
                        "(relative)\n",
                        point ? "point light" : "environment", z_piece.n, z_piece.beyond3,
                        z_piece.worst, worst_spread);
            expect(z_piece.worst <= 4.0 && z_piece.beyond3 <= 1 + z_piece.n / 100,
                   std::string(point ? "point light" : "environment") +
                       ": S per piece = the closed form within the bound (worst 4, at most 1 % "
                       "beyond 3)");
            expect(worst_spread <= numerics().check_lamp_ledger,
                   "the row is the same on every square of a piece (rho / K^2 on each)");
            (void)z_entry;
        }
    }

    // --- the arrangements ---

    struct Named {
        std::string name;
        std::vector<HandmadeCell> cells;
    };

    std::vector<HandmadeCell> arrangement_cells(const std::string& name) {
        return make_arrangement(name, 8, 8, arrangement_counts()).cells;
    }

    // The room with a glass ball and a scattering box standing on its floor (this
    // check's own arrangement: boxes touching the floor's top face).
    std::vector<HandmadeCell> room_with_ball_and_fog() {
        std::vector<HandmadeCell> hs = arrangement_cells("room");
        const ArrangementCounts k = arrangement_counts();
        HandmadeCell ball = glass_ball({0.4, 0.4, 0.4}, k.n, k.K, 0.3, 1.5);
        ball.cell.placement.origin = {2.0, 0.4, 2.6};
        hs.push_back(std::move(ball));
        HandmadeCell fog = scattering_box({0.4, 0.4, 0.4}, k.n, k.K, 3.0, {0.8, 0.8, 0.8});
        fog.cell.placement.origin = {0.8, 0.4, 1.6};
        hs.push_back(std::move(fog));
        return hs;
    }

    void ledgers(long lines, int d) {
        std::printf("(b) the ledger on the arrangements (shares of the emitted power)\n");
        const std::vector<std::string> names = {"room",        "room_rays_only", "room_field_only",
                                                "mirror_wall", "room_point",     "room_env",
                                                "room_glass",  "room_glossy",    "room_fog"};
        std::vector<Named> all;
        for (const std::string& n : names) {
            all.push_back({n, arrangement_cells(n)});
        }
        all.push_back({"ball_and_fog", room_with_ball_and_fog()});
        for (const Named& a : all) {
            const World w(a.cells);
            const LampSide ls = w.run(counts_of(lines, d));
            print_ledger(a.name.c_str(), ls.ledger);
            Real worst = 0.0;
            const bool closes = ledger_closes(ls.ledger, &worst);
            Colour sources{};
            for (const UnifiedCell& c : w.cells) {
                if (c.source.emit) {
                    sources = sources + c.source.bounds.power;
                }
            }
            Real lattice = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                lattice = std::max(lattice, std::fabs(ls.ledger.emitted[ch] - sources[ch]) /
                                                std::max<Real>(1e-300, sources[ch]));
            }
            // The S vector's power is what the ledger says it is.
            const Real s_power = tot(ls.ledger.s_power()), laid = tot(ls.ledger.laid_in);
            const Real s_sum = w.power(ls.S), laid_sum = w.power(ls.laid_in);
            expect(closes && lattice <= numerics().check_lamp_ledger &&
                       std::fabs(s_sum - s_power) <= numerics().check_lamp_ledger * tot(ls.ledger.emitted) &&
                       std::fabs(laid_sum - laid) <= numerics().check_lamp_ledger * tot(ls.ledger.emitted),
                   a.name + ": ledger closes (" + std::to_string(worst) +
                       "), emitted = the sources' power, S and laid_in sum to their booked power");
        }
    }

    // --- (c) the thread count ---

    bool same_bits(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(Colour)) == 0;
    }

    void threads(long lines, int d) {
        std::printf("(c) the thread count\n");
        for (const std::string& name : {std::string("room_rays_only"), std::string("mirror_wall"),
                                         std::string("room_glossy")}) {
            const World w(arrangement_cells(name));
            omp_set_num_threads(1);
            const LampSide one = w.run(counts_of(lines, d));
            omp_set_num_threads(8);
            const LampSide eight = w.run(counts_of(lines, d));
            const bool same = same_bits(one.S, eight.S) && same_bits(one.laid_in, eight.laid_in) &&
                              std::memcmp(&one.ledger.emitted, &eight.ledger.emitted, sizeof(Colour)) == 0 &&
                              std::memcmp(&one.ledger.s_rows, &eight.ledger.s_rows, sizeof(Colour)) == 0 &&
                              std::memcmp(&one.ledger.s_exits, &eight.ledger.s_exits, sizeof(Colour)) == 0 &&
                              one.sequences.landings.size() == eight.sequences.landings.size() &&
                              (one.sequences.landings.empty() ||
                               std::memcmp(one.sequences.landings.data(), eight.sequences.landings.data(),
                                           one.sequences.landings.size() * sizeof(LampSequences::Landing)) == 0) &&
                              one.sequences.sequences == eight.sequences.sequences &&
                              std::memcmp(&one.ledger.sink, &eight.ledger.sink, sizeof(Colour)) == 0 &&
                              std::memcmp(&one.ledger.absorbed, &eight.ledger.absorbed, sizeof(Colour)) == 0 &&
                              one.ledger.events == eight.ledger.events;
            expect(same, name + ": 1 thread and 8 threads, S, laid_in and the ledger bit for bit");
        }
    }

    // --- (d) rows against exits ---

    // The unknowns of S whose entries lie on the faces of cell `c`.
    void rows_against_exits(long lines, int d) {
        std::printf("(d) the room with every slab BOTH (rows) against RAYS_ONLY (the exits of "
                    "the lines the row stood for)\n");
        const World both(arrangement_cells("room"));
        const World rays(arrangement_cells("room_rays_only"));
        const LampSide a = both.run(counts_of(lines, d)), b = rays.run(counts_of(lines, d));
        // The sampled one's bound: Poisson with its largest line weight at the entry.
        const Real w_line = tot(b.ledger.emitted) / 3.0 / static_cast<Real>(b.ledger.lines);
        Zs entries, pieces;
        Real both_rows = tot(a.ledger.s_rows) / tot(a.ledger.emitted),
             rays_exits = tot(b.ledger.s_exits) / tot(b.ledger.emitted);
        const EntryNumbering& num = both.scene.numbering;
        for (std::size_t c = 0; c < both.cells.size(); ++c) {
            const CellEntries& e = both.scene.cell_entries[c];
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const EntryGroup g = e.out_group[p];
                Real sa = 0.0, sb = 0.0;
                for (int k = 0; k < g.count; ++k) {
                    const std::size_t u = static_cast<std::size_t>(
                        num.out_global[c][static_cast<std::size_t>(g.first + k)]);
                    const Real va = tot(a.S[u]) / 3.0, vb = tot(b.S[u]) / 3.0;
                    sa += va;
                    sb += vb;
                    if (va > 0.0 || vb > 0.0) {
                        entries.add((vb - va) / std::sqrt(std::max(va, vb) * w_line));
                    }
                }
                if (sa > 0.0 || sb > 0.0) {
                    pieces.add((sb - sa) / std::sqrt(std::max(sa, sb) * w_line));
                }
            }
        }
        std::printf("    S by rows %.4f of the emitted power, by exits %.4f; entries with light %d "
                    "(beyond 3: %d, worst %.2f), pieces %d (beyond 3: %d, worst %.2f)\n",
                    both_rows, rays_exits, entries.n, entries.beyond3, entries.worst, pieces.n,
                    pieces.beyond3, pieces.worst);
        // (A piece's total is the same lines' weights in both: the pieces are listed for the
        // squares' sake; the claim is the entries': how the exits spread over the squares.)
        expect(entries.worst <= 4.5 && entries.beyond3 <= 1 + entries.n / 100,
               "S by rows = S by exits by entry within the sampled one's Poisson bound (worst "
               "4.5, at most 1 % beyond 3)");
        expect(tot(a.ledger.s_exits) == 0.0 && tot(b.ledger.s_rows) == 0.0,
               "BOTH slabs give rows and no exits; RAYS_ONLY slabs give no row, only exits");
    }

    // --- (e) the slabs with no ray part ---

    void no_ray_part(long lines, int d) {
        std::printf("(e) slabs with no ray part: the lines land in in-entries\n");
        std::vector<HandmadeCell> hs = arrangement_cells("room_field_only");
        // The panel keeps its rays (it is the one cell that emits); the others give none.
        for (HandmadeCell& h : hs) {
            if (!h.cell.source.emit) {
                h.cell.rays = RayPart{};
            }
        }
        const World none(hs);
        const World both(arrangement_cells("room"));
        const LampSide n = none.run(counts_of(lines, d)), b = both.run(counts_of(lines, d));
        print_ledger("no ray part", n.ledger);
        // laid_in lies on in-entries of cells with no ray part only.
        bool on_in = true;
        long entries_laid = 0;
        for (std::size_t u = 0; u < n.laid_in.size(); ++u) {
            if (tot(n.laid_in[u]) > 0.0) {
                entries_laid += 1;
                on_in = on_in && none.scene.numbering.side_of[u] == SIDE_IN &&
                        !none.cells[static_cast<std::size_t>(none.scene.numbering.cell_of[u])].rays.present();
            }
        }
        // The field part of every cell applied to laid_in (the solve's own operator).
        const std::vector<Colour> applied = apply(none.ops, none.scene, n.laid_in);
        // At the surface out-entries (where the room's S is): F laid_in + S against the
        // room's S, within the bound of the sampled laid_in (Poisson).
        const Real w_line = tot(n.ledger.emitted) / 3.0 / static_cast<Real>(n.ledger.lines);
        Zs pieces;
        const EntryNumbering& num = both.scene.numbering;
        for (std::size_t c = 0; c < both.cells.size(); ++c) {
            const CellEntries& e = both.scene.cell_entries[c];
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const EntryGroup g = e.out_group[p];
                Real sb = 0.0, sn = 0.0;
                for (int k = 0; k < g.count; ++k) {
                    const std::size_t u = static_cast<std::size_t>(
                        num.out_global[c][static_cast<std::size_t>(g.first + k)]);
                    sb += tot(b.S[u]) / 3.0;
                    sn += tot(n.S[u] + applied[u]) / 3.0;
                }
                if (sb > 0.0) {
                    pieces.add((sn - sb) / std::sqrt(sb * w_line * 2.0));
                }
            }
        }
        std::printf("    in-entries with laid light: %ld; pieces where the room has S: %d (beyond 3: "
                    "%d, worst %.2f)\n",
                    entries_laid, pieces.n, pieces.beyond3, pieces.worst);
        expect(on_in && entries_laid > 0 && tot(n.ledger.s_power()) == 0.0,
               "laid_in is on in-entries of cells with no ray part only; S is empty (the panel's lines leave at once)");
        // The same lines in both (the same keyed numbers): F laid_in is the room's rows
        // summed over the piece's squares; an identity of the bookkeeping, not a truth.
        expect(pieces.worst <= 4.5 && pieces.beyond3 <= 1 + pieces.n / 100,
               "S + F laid_in at the surface out-entries = the room's S (the same lines)");
        Real worst = 0.0;
        expect(ledger_closes(n.ledger, &worst), "the ledger closes with laid_in");
    }

    // --- (f) the mirror wall ---

    void mirror_wall(long lines, int d) {
        std::printf("(f) mirror_wall: the lamp's light across the mirror stays a ray\n");
        const World w(arrangement_cells("mirror_wall"));
        const LampSide ls = w.run(counts_of(lines, d));
        print_ledger("mirror_wall", ls.ledger);
        const std::size_t mirror = w.cells.size() - 1;
        Real on_mirror = 0.0;
        for (const int u : w.scene.numbering.out_global[mirror]) {
            on_mirror += tot(ls.S[static_cast<std::size_t>(u)]);
        }
        const SequenceSummary sm = summarize(ls.sequences);
        bool through_mirror = sm.sequences > 0;
        for (const std::vector<int>& q : ls.sequences.sequences) {
            bool has = false;
            for (std::size_t i = 1; i < q.size(); ++i) {
                has = has || q[i] == static_cast<int>(mirror);
            }
            through_mirror = through_mirror && has;
        }
        std::printf("    the lamp's light that lands after the mirror: %.4f of the landed power "
                    "(%d sequences)\n", sm.share, sm.sequences);
        expect(on_mirror == 0.0 && through_mirror && sm.share > 0.0,
               "nothing is binned in the mirror cell (S is 0 on its out-entries) and every channel "
               "goes through the mirror");
    }

    // --- (g) a source's field form ---

    void field_form(long lines, int d) {
        std::printf("(g) a source with both forms, and with a field form only: one carrier a source\n");
        World w(arrangement_cells("room"));
        std::size_t panel = w.cells.size();
        for (std::size_t c = 0; c < w.cells.size(); ++c) {
            if (w.cells[c].source.emit) {
                panel = c;
            }
        }
        UnifiedCell& cell = w.cells[panel];
        const CellEntries& e = w.scene.cell_entries[panel];
        SourceVector v;
        v.set = {SetKind::OUT, 0};
        v.values.assign(static_cast<std::size_t>(e.out_count()), Colour{});
        Colour total{};
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            if (e.pieces[p].face != 2) {
                continue;
            }
            const EntryGroup g = e.out_group[p];
            for (int k = 0; k < g.count; ++k) {
                const Colour value =
                    e.out_measure[static_cast<std::size_t>(g.first + k)] * Colour{12.0, 11.0, 9.5};
                v.values[static_cast<std::size_t>(g.first + k)] = value;
                total = total + value;
            }
        }
        cell.source.field.push_back(v);
        cell.abilities.set(Ability::SOURCE_FIELD);
        Real worst = 0.0;
        // Ask explicitly for the comparison carrier; AS_DECLARED is not RAYS.
        LampCounts by_lines = counts_of(lines, d);
        by_lines.field_sources = SOURCES_RAYS;
        const LampSide rays = w.run(by_lines);
        print_ledger("both: RAYS", rays.ledger);
        bool others_none = true;
        for (std::size_t c = 0; c < w.cells.size(); ++c) {
            others_none = others_none && (c == panel || rays.carriers[c] == SourceCarrier::NONE);
        }
        expect(rays.carriers[panel] == SourceCarrier::RAYS && others_none && rays.ledger.lines > 0 &&
                   tot(rays.ledger.s_field) == 0.0 && ledger_closes(rays.ledger, &worst),
               "both forms: the carrier is RAYS (lines drawn, no field form laid), a cell with no "
               "source has none, the ledger closes");
        // Both forms, FIELD asked: the field form is S, no line is drawn.
        LampCounts ask = counts_of(lines, d);
        ask.field_sources = SOURCES_FIELD;
        const LampSide field = w.run(ask);
        print_ledger("both: FIELD asked", field.ledger);
        Real diff = 0.0;
        for (std::size_t i = 0; i < v.values.size(); ++i) {
            const std::size_t u = static_cast<std::size_t>(w.scene.numbering.out_global[panel][i]);
            diff += std::fabs(tot(field.S[u]) - tot(v.values[i]));
        }
        expect(field.carriers[panel] == SourceCarrier::FIELD && field.ledger.lines == 0 &&
                   diff <= numerics().check_lamp_ledger * tot(total) &&
                   std::fabs(tot(field.ledger.emitted) - tot(total)) <=
                       numerics().check_lamp_ledger * tot(total) &&
                   ledger_closes(field.ledger, &worst),
               "FIELD asked: the field form is S, no line is drawn (the light is counted once), the "
               "ledger closes");
        // The same light in each: the emitted power.
        expect(std::fabs(tot(field.ledger.emitted) - tot(rays.ledger.emitted)) <=
                   numerics().check_lamp_ledger * tot(rays.ledger.emitted),
               "the two carriers carry the same power");
        // A source with a field form only is in the FIELD carrier by itself.
        cell.source.emit = nullptr;
        cell.source.toward = nullptr;
        const LampSide only = w.run(counts_of(lines, d));
        expect(only.carriers[panel] == SourceCarrier::FIELD && only.ledger.lines == 0 &&
                   std::fabs(tot(only.ledger.s_field) - tot(total)) <=
                       numerics().check_lamp_ledger * tot(total),
               "a source with a field form and no ray form is in the FIELD carrier (the default)");
    }

    // --- (h) the glass ball and the fog ---

    void ball_and_fog(long lines, int d) {
        std::printf("(h) a glass ball and a scattering box in the room\n");
        const World w(room_with_ball_and_fog());
        const LampSide ls = w.run(counts_of(lines, d));
        print_ledger("ball_and_fog", ls.ledger);
        const std::size_t ball = w.cells.size() - 2, fog = w.cells.size() - 1;
        for (const std::size_t c : {ball, fog}) {
            Real s = 0.0;
            for (const int u : w.scene.numbering.out_global[c]) {
                s += tot(ls.S[static_cast<std::size_t>(u)]);
            }
            std::printf("    %-14s S on its out-entries: %.4f of the emitted power\n",
                        c == ball ? "glass ball" : "scattering box", s / tot(ls.ledger.emitted));
            // The ball has ray lines only (its field-law line has no weight): its light goes on
            // across cells; the box scatters (its field-law lines are the field's).
            expect(c == ball ? s == 0.0 : s > 0.0,
                   c == ball ? "the glass ball bins nothing: its light goes on as rays"
                             : "the scattering box sends light into the field (S on its out-entries)");
        }
    }

    // --- (i) the truth by particles ---

    // The blocks of a world's out-entries: the pieces' squares, the faces' pieces and one
    // square over a face (global entries).
    struct Blocks {
        std::vector<std::vector<int>> list;
        // 0 a piece, 1 a face, 2 one square over a face.
        std::vector<int> level;
    };

    Blocks blocks_of(const World& w) {
        Blocks b;
        const EntryNumbering& num = w.scene.numbering;
        for (std::size_t c = 0; c < w.cells.size(); ++c) {
            if (!w.cells[c].geometry.has_region()) {
                continue;
            }
            const CellEntries& e = w.scene.cell_entries[c];
            const int KK = w.cells[c].geometry.K * w.cells[c].geometry.K;
            for (std::size_t f = 0; f < w.cells[c].geometry.faces.size(); ++f) {
                std::vector<int> face;
                std::vector<std::vector<int>> squares(static_cast<std::size_t>(KK));
                for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                    if (e.pieces[p].face != static_cast<int>(f)) {
                        continue;
                    }
                    const EntryGroup g = e.out_group[p];
                    std::vector<int> piece;
                    for (int k = 0; k < g.count; ++k) {
                        const int u = num.out_global[c][static_cast<std::size_t>(g.first + k)];
                        piece.push_back(u);
                        face.push_back(u);
                        squares[static_cast<std::size_t>(k)].push_back(u);
                    }
                    b.list.push_back(piece);
                    b.level.push_back(0);
                }
                b.list.push_back(face);
                b.level.push_back(1);
                for (std::vector<int>& q : squares) {
                    b.list.push_back(q);
                    b.level.push_back(2);
                }
            }
        }
        return b;
    }

    // The channels' mean of a colour (the three channels are the same particles: one
    // sample).
    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    // The particles an item needs to be held to the tally.
    constexpr Real MIN_HITS = 30.0;

    struct Item {
        Real s = 0.0, s2 = 0.0, t = 0.0, err = 0.0;
    };

    // The items of a level whose tally is known (its error is positive and its mean is at
    // least 5 errors); the others are sparse.
    struct Level {
        std::vector<Item> items;
        int sparse = 0;
        // An item is held to the tally when S says the particles reach it enough times
        // (hits = S x hit_scale >= MIN_HITS: the choice is S's, which carries none of the
        // tally's noise; choosing by the tally's own value would favour the entries whose
        // noise went up and bias the mean down).
        void add(Real s, Real s2, Real t, Real err, Real hit_scale) {
            if (!(err > 0.0 && s * hit_scale >= MIN_HITS)) {
                sparse += (s > 0.0 || t > 0.0) ? 1 : 0;
                return;
            }
            items.push_back({s, s2, t, err});
        }
    };

    // An item that fewer lines than this reach has the scatter of a count of lines
    // (Poisson, one line's weight a step), not of the lattice: a point light's lines are a
    // lattice of direction cells only (its position number pair is unused), and the pieces
    // of a room that a few hundred of them reach scatter as counts (measured: S and S2
    // differ by 10 to 15 % there at 190 lines).
    constexpr Real FEW_LINES = 300.0;

    // S (a vector by unknown, made by two lamp sides with different streams, S and S2)
    // against the tally's first exit at every level. S is a lattice, not an exact value:
    // its own scatter R (the rms of (S - S2) / (sqrt 2 T) over the level's items that
    // many lines reach) adds to the tally's error, sigma^2 = err^2 + (R T)^2, and an item
    // that fewer than FEW_LINES lines of weight `w_line` reach has the Poisson scatter T
    // w_line instead of (R T)^2: so a deviation beyond both is a fault of the stage. Prints the table's rows and holds the bars: the worst below 5.5
    // (entries) or 4.5 (blocks), at most 1.5 % + 2 beyond 3, the mean deviation within 4
    // standard errors of a mean of n unit variables, the rms of z within three of its own
    // standard errors (1 / sqrt(2 n)) of 1.1.
    void against(const std::string& name, const World& w, const std::vector<Colour>& S,
                 const std::vector<Colour>& S2, const ParticleTally& t, const Blocks& bs,
                 Real w_line, Real hit_scale) {
        Level levels[4];
        const EntryNumbering& num = w.scene.numbering;
        for (int e = 0; e < num.entry_count; ++e) {
            if (num.side_of[static_cast<std::size_t>(e)] != SIDE_OUT) {
                continue;
            }
            const std::size_t u = static_cast<std::size_t>(e);
            levels[3].add(mean3(S[u]), mean3(S2[u]), mean3(t.first_exit.mean[u]),
                          mean3(t.first_exit.error[u]), hit_scale);
        }
        for (std::size_t j = 0; j < bs.list.size(); ++j) {
            Colour sum{}, sum2{};
            for (const int e : bs.list[j]) {
                sum = sum + S[static_cast<std::size_t>(e)];
                sum2 = sum2 + S2[static_cast<std::size_t>(e)];
            }
            levels[bs.level[j]].add(mean3(sum), mean3(sum2), mean3(t.block_first_exit.mean[j]),
                                    mean3(t.block_first_exit.error[j]), hit_scale);
        }
        const char* names[4] = {"pieces", "faces", "squares of a face", "entries"};
        const int order[4] = {3, 0, 2, 1};
        for (const int i : order) {
            const Level& l = levels[i];
            Real r2 = 0.0, s_power = 0.0, t_power = 0.0;
            int many = 0;
            for (const Item& it : l.items) {
                s_power += it.s;
                t_power += it.t;
                if (it.t >= FEW_LINES * w_line) {
                    const Real r = (it.s - it.s2) / (std::sqrt(2.0) * it.t);
                    r2 += r * r;
                    many += 1;
                }
            }
            const int n = static_cast<int>(l.items.size());
            const Real R = many > 0 ? std::sqrt(r2 / many) : 0.0;
            Zs z;
            Real z_sum = 0.0, z_sq = 0.0, err_ratio = 0.0;
            for (const Item& it : l.items) {
                const Real scatter2 = it.t >= FEW_LINES * w_line ? R * R * it.t * it.t
                                                                 : it.t * w_line;
                const Real sigma = std::sqrt(it.err * it.err + scatter2);
                const Real v = (it.s - it.t) / sigma;
                z.add(v);
                z_sum += v;
                z_sq += v * v;
                err_ratio += it.err / it.t;
            }
            const Real rms = n > 0 ? std::sqrt(z_sq / n) : 0.0;
            std::printf("    %-14s %-18s compared %6d (sparse %5d) tally error %.3f of the value, S's scatter %.3f"
                        " of it | beyond 3: %4d (%.2f %%) worst %5.2f mean z %+.2f rms z %.2f | sum S / sum tally %.4f\n",
                        name.c_str(), names[i], n, l.sparse, n ? err_ratio / n : 0.0, R,
                        z.beyond3, n ? 100.0 * z.beyond3 / n : 0.0, z.worst, n ? z_sum / n : 0.0, rms,
                        t_power > 0.0 ? s_power / t_power : 0.0);
            const Real bar = i == 3 ? 5.5 : 4.5;
            const bool ok = z.worst <= bar && z.beyond3 <= 2 + n * 3 / 200 && rms <= 1.1 + 3.0 / std::sqrt(2.0 * std::max(1, n)) &&
                            std::fabs(z_sum) <= 4.0 * std::sqrt(static_cast<Real>(std::max(1, n)));
            expect(ok, name + ": S against the tally's first exit, by " + names[i]);
        }
    }

    void against_tally(long lines, int d, long particles, int batches) {
        std::printf("(i) S against the particles' first exit from the cell of the first field-law line "
                    "(%d batches of %ld particles)\n", batches, particles);
        TallyCounts tc;
        tc.batches = batches;
        tc.particles = particles;
        tc.max_events = 64;
        tc.max_steps = 4096;
        tc.stream = 11;
        const std::vector<std::string> names = {"room",       "room_rays_only", "mirror_wall",
                                                "room_point", "room_env",       "room_glass",
                                                "room_glossy", "room_gallery", "ball_and_fog"};
        for (const std::string& n : names) {
            const double t0 = omp_get_wtime();
            const World w(n == "ball_and_fog" ? room_with_ball_and_fog() : arrangement_cells(n));
            const Blocks bs = blocks_of(w);
            const double t1 = omp_get_wtime();
            const LampSide ls = w.run(counts_of(lines, d));
            // S's scatter: the same lamp side with another stream.
            LampCounts other = counts_of(lines, d);
            other.stream = 99;
            const LampSide two = w.run(other);
            const double t2 = omp_get_wtime();
            // An environment sends 92 % of its lines to the sink: more particles.
            TallyCounts mine = tc;
            if (n == "room_env") {
                mine.particles *= 16;
            }
            // The gallery's rays walk through many kinds of cells: a quarter of the particles
            // keeps the check short.
            if (n == "room_gallery") {
                mine.particles /= 4;
            }
            const ParticleTally t = particle_tally(*w.carrier, w.scene, mine, bs.list);
            std::printf("    %s: build %.1f s, lamp side %.1f s, tally %.1f s\n", n.c_str(),
                        t1 - t0, t2 - t1, omp_get_wtime() - t2);
            against(n, w, ls.S, two.S, t, bs, tot(ls.ledger.emitted) / 3.0 / static_cast<Real>(ls.ledger.lines),
                    static_cast<Real>(tc.batches) * static_cast<Real>(mine.particles) / (tot(ls.ledger.emitted) / 3.0));
            // The tally's own ledger: every particle's weight ends somewhere.
            Real worst = 0.0;
            expect(ledger_closes(t.ledger, &worst), n + ": the tally's ledger closes");
            if (n == "room") {
                // The tally's thread independence, bit for bit.
                omp_set_num_threads(1);
                const ParticleTally t1 = particle_tally(*w.carrier, w.scene, mine, bs.list);
                omp_set_num_threads(8);
                expect(same_bits(t1.first_exit.mean, t.first_exit.mean) &&
                           same_bits(t1.after.error, t.after.error) &&
                           same_bits(t1.block_first_exit.mean, t.block_first_exit.mean),
                       "room: the tally with 1 thread and with 8, bit for bit");
            }
        }
        // The slabs with no ray part: S + F laid_in against the room's tally.
        {
            std::vector<HandmadeCell> hs = arrangement_cells("room_field_only");
            for (HandmadeCell& h : hs) {
                if (!h.cell.source.emit) {
                    h.cell.rays = RayPart{};
                }
            }
            const World none(hs);
            LampLedger n_ledger;
            const auto total_of = [&](std::uint64_t stream) {
                LampCounts c = counts_of(lines, d);
                c.stream = stream;
                const LampSide n = none.run(c);
                n_ledger = n.ledger;
                const std::vector<Colour> applied = apply(none.ops, none.scene, n.laid_in);
                std::vector<Colour> total(applied.size());
                for (std::size_t u = 0; u < total.size(); ++u) {
                    total[u] = n.S[u] + applied[u];
                }
                return total;
            };
            const std::vector<Colour> total = total_of(7), total2 = total_of(99);
            // Restricted to what the room's first exit holds (the surface out-entries): the
            // other columns of a table are free passage, which the room keeps as lines.
            Blocks bs = blocks_of(none);
            const World room(arrangement_cells("room"));
            const ParticleTally t = particle_tally(*room.carrier, room.scene, tc, bs.list);
            std::vector<Colour> kept(total.size(), Colour{}), kept2(total.size(), Colour{});
            for (std::size_t u = 0; u < total.size(); ++u) {
                if (tot(t.first_exit.mean[u]) > 0.0) {
                    kept[u] = total[u];
                    kept2[u] = total2[u];
                }
            }
            against("no_ray_part", none, kept, kept2, t, bs,
                    tot(n_ledger.emitted) / 3.0 / static_cast<Real>(n_ledger.lines),
                    static_cast<Real>(tc.batches) * static_cast<Real>(tc.particles) / (tot(n_ledger.emitted) / 3.0));
        }
    }

    // --- (k) the solved field against the particles ---

    // The blocks of the in-entries and out-entries of every face and piece, with the side
    // of each (a block's entries are all in or all out).
    struct SideBlocks {
        std::vector<std::vector<int>> list;
        // 0 a face's out-entries, 1 a face's in-entries, 2 a piece's out-entries, 3 a
        // piece's in-entries.
        std::vector<int> kind;
        std::vector<int> cell;
    };

    SideBlocks side_blocks_of(const World& w) {
        SideBlocks b;
        const EntryNumbering& num = w.scene.numbering;
        for (std::size_t c = 0; c < w.cells.size(); ++c) {
            if (!w.cells[c].geometry.has_region()) {
                continue;
            }
            const CellEntries& e = w.scene.cell_entries[c];
            for (std::size_t f = 0; f < w.cells[c].geometry.faces.size(); ++f) {
                std::vector<int> face_out, face_in;
                for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                    if (e.pieces[p].face != static_cast<int>(f)) {
                        continue;
                    }
                    std::vector<int> out, in;
                    for (int k = 0; k < e.out_group[p].count; ++k) {
                        out.push_back(num.out_global[c][static_cast<std::size_t>(e.out_group[p].first + k)]);
                    }
                    for (int k = 0; k < e.in_group[p].count; ++k) {
                        in.push_back(num.in_global[c][static_cast<std::size_t>(e.in_group[p].first + k)]);
                    }
                    face_out.insert(face_out.end(), out.begin(), out.end());
                    face_in.insert(face_in.end(), in.begin(), in.end());
                    b.list.push_back(out);
                    b.kind.push_back(2);
                    b.cell.push_back(static_cast<int>(c));
                    b.list.push_back(in);
                    b.kind.push_back(3);
                    b.cell.push_back(static_cast<int>(c));
                }
                b.list.push_back(face_out);
                b.kind.push_back(0);
                b.cell.push_back(static_cast<int>(c));
                b.list.push_back(face_in);
                b.kind.push_back(1);
                b.cell.push_back(static_cast<int>(c));
            }
        }
        return b;
    }

    void solved_field(long lines, int d, long particles, int batches) {
        std::printf("(k) the solved field against the particles' mixed flux (after a field-law line) "
                    "surface (%d batches of 4 x %ld particles; the field at handover 4, table q 2, s 4)\n",
                    batches, particles);
        TallyCounts tc;
        tc.batches = batches;
        // The bars on the field's total and mean deviation are the tally's own noise: the
        // field is solved once, so the tally here has four times the particles.
        tc.particles = 4 * particles;
        tc.max_events = 64;
        tc.max_steps = 4096;
        tc.stream = 21;
        for (const std::string& n : {std::string("room"), std::string("mirror_wall")}) {
            const World w(arrangement_cells(n), 4, 4);
            const SideBlocks bs = side_blocks_of(w);
            const LampSide ls = w.run(counts_of(lines, d));
            SolveOptions so;
            so.max_rounds = 2000;
            const FieldSolution sol = solve(w.cells, w.ops, w.scene, ls.S, ls.laid_in, so);
            const ParticleTally t = particle_tally(*w.carrier, w.scene, tc, bs.list);
            const char* kinds[4] = {"faces, u at out-entries", "faces, xu at in-entries",
                                    "pieces, u at out-entries", "pieces, xu at in-entries"};
            for (int k = 0; k < 4; ++k) {
                const std::vector<Colour>& field = k % 2 == 0 ? sol.u : sol.xu;
                Zs z;
                int sparse = 0;
                Real sum_f = 0.0, sum_t = 0.0, z_sum = 0.0, z_sq = 0.0, rel = 0.0;
                for (std::size_t j = 0; j < bs.list.size(); ++j) {
                    if (bs.kind[j] != k) {
                        continue;
                    }
                    Colour f{};
                    for (const int e : bs.list[j]) {
                        f = f + field[static_cast<std::size_t>(e)];
                    }
                    const Real tv = mean3(t.block_after.mean[j]), err = mean3(t.block_after.error[j]);
                    if (!(err > 0.0 && tv >= 5.0 * err)) {
                        sparse += 1;
                        continue;
                    }
                    const Real v = (mean3(f) - tv) / err;
                    z.add(v);
                    z_sum += v;
                    z_sq += v * v;
                    sum_f += mean3(f);
                    sum_t += tv;
                    rel += std::fabs(mean3(f) - tv) / tv;
                }
                const bool faces = k < 2;
                const Real bar_rel = n == "room" ? (faces ? 0.02 : 0.08) : (faces ? 0.05 : 0.10);
                const Real ratio = sum_t > 0.0 ? sum_f / sum_t : 0.0;
                expect(z.n > 0 && std::fabs(ratio - 1.0) <= 0.01 && rel / std::max(1, z.n) <= bar_rel,
                       n + ": " + kinds[k] + ": the field's total within 1 % of the particles', "
                       "the mean deviation within " + std::to_string(bar_rel));
                std::printf("    %-12s %-26s compared %4d (sparse %3d) beyond 3: %3d worst %6.2f mean z %+.2f rms z %5.2f "
                            "| mean |field - tally| / tally %.4f, sum field / sum tally %.4f\n",
                            n.c_str(), kinds[k], z.n, sparse, z.beyond3, z.worst,
                            z.n ? z_sum / z.n : 0.0, z.n ? std::sqrt(z_sq / z.n) : 0.0,
                            z.n ? rel / z.n : 0.0, sum_t > 0.0 ? sum_f / sum_t : 0.0);
            }
        }
    }

    // --- (l) the channels ---

    void channels(long lines, int d) {
        std::printf("(l) the channels of the never-mixed light (sequences: the source's cell, then the "
                    "cells of the ray lines or turning passes)\n");
        for (const std::string& n : {std::string("room"), std::string("mirror_wall"),
                                     std::string("room_glass"), std::string("room_glossy"),
                                     std::string("ball_and_fog")}) {
            const World w(n == "ball_and_fog" ? room_with_ball_and_fog() : arrangement_cells(n));
            const LampSide ls = w.run(counts_of(lines, d));
            const SequenceSummary sm = summarize(ls.sequences);
            std::printf("    %-13s %d sequences, %zu landings, the share of the landed power that took at "
                        "least one ray line or turn: %.4f of %.5g\n",
                        n.c_str(), sm.sequences, ls.sequences.landings.size(), sm.share, sm.landed);
            for (int k = 0; k < sm.sequences; ++k) {
                std::string q;
                for (const int c : ls.sequences.sequences[static_cast<std::size_t>(k)]) {
                    q += std::to_string(c) + " ";
                }
                std::printf("        sequence [ %s] carries %.4f of the landed power, reaches %d in-entries\n",
                            q.c_str(), sm.power[static_cast<std::size_t>(k)] / sm.landed,
                            sm.entries[static_cast<std::size_t>(k)]);
            }
            if (n == "room") {
                expect(sm.sequences == 0 && ls.sequences.landings.empty() && sm.landed > 0.0,
                       "room: no ray line and no turn: no channel, all the landed power is the field's");
            } else {
                // The landed power is S's and laid_in's: the field-law lines' entry (the exits are
                // booked at the cell's out-entries, less what the cell's walk absorbed).
                expect(sm.sequences > 0 && sm.share > 0.0 && sm.share <= 1.0 + numerics().check_lamp_ledger,
                       n + ": the light that took a ray line is a share of what landed");
            }
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const long lines = argc > 1 ? std::atol(argv[1]) : 1L << 18;
    const long particles = argc > 2 ? std::atol(argv[2]) : 1L << 9;
    const int batches = argc > 3 ? std::atoi(argv[3]) : 16;
    const int d = 16;
    omp_set_num_threads(8);
    {
        const double t0 = omp_get_wtime();
        closed_forms(lines * 4, d);
        std::printf("    [%s: %.1f s]\n", "closed_forms", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        ledgers(lines / 4, d);
        std::printf("    [%s: %.1f s]\n", "ledgers", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        threads(lines / 4, d);
        std::printf("    [%s: %.1f s]\n", "threads", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        rows_against_exits(lines, d);
        std::printf("    [%s: %.1f s]\n", "rows_against_exits", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        no_ray_part(lines, d);
        std::printf("    [%s: %.1f s]\n", "no_ray_part", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        mirror_wall(lines, d);
        std::printf("    [%s: %.1f s]\n", "mirror_wall", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        field_form(lines, d);
        std::printf("    [%s: %.1f s]\n", "field_form", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        ball_and_fog(lines, d);
        std::printf("    [%s: %.1f s]\n", "ball_and_fog", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        against_tally(lines, d, particles, batches);
        std::printf("    [%s: %.1f s]\n", "against_tally", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        solved_field(lines, d, particles, batches);
        std::printf("    [%s: %.1f s]\n", "solved_field", omp_get_wtime() - t0);
    }
    {
        const double t0 = omp_get_wtime();
        channels(lines / 4, d);
        std::printf("    [%s: %.1f s]\n", "channels", omp_get_wtime() - t0);
    }
    std::printf("%s\n", bad == 0 ? "all ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
