// Check: the lamp side on unified cells (docs/implementation.md 6.5).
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
// (f) mirror_wall: the share of S that is the mirror's turning passes; the mirror cell's
//     out-entries hold exactly that power.
// (g) A source with a field form (SOURCE_FIELD): its field form is S and its lines are not
//     drawn.
// (h) A glass ball and a scattering box in the room: the ledger closes; the light that
//     leaves each is S on its out-entries.
// Usage: check_lamp_side [LINES]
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
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/empty_space.hpp"
#include "bolt/frontend/handmade/more_cells.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The assembly's rules of this check (counts of the run, no default elsewhere).
    constexpr int HANDOVER = 2, TABLE_Q = 2, TABLE_S = 1;

    // A list of cells assembled, bound to their entries and ready to carry lines.
    struct World {
        std::vector<UnifiedCell> cells;
        AssembledScene scene;
        Operators ops;
        std::unique_ptr<Carrier> carrier;

        explicit World(const std::vector<HandmadeCell>& hs) {
            for (const HandmadeCell& h : hs) {
                cells.push_back(h.cell);
            }
            scene = assemble(cells, HANDOVER, TABLE_Q, TABLE_S);
            // The stage that puts every cell on the assembly's entries.
            FieldBuildCounts build;
            build.l_p = 2;
            build.l_d = 2;
            build.max_events = 4;
            build.stream = 1;
            ops = prepare_operators(cells, scene, build);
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
        c.stream = 7;
        return c;
    }

    ArrangementCounts arrangement_counts() {
        ArrangementCounts c;
        c.n = 6;
        c.K = 4;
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
                    "S: field %.4f rows %.4f exits %.4f turning %.4f | laid_in %.4f   "
                    "(lines %ld, events %ld, passes %ld)\n",
                    name, e, tot(l.sink) / e, tot(l.absorbed) / e, tot(l.cut) / e,
                    tot(l.lost) / e, tot(l.s_field) / e, tot(l.s_rows) / e,
                    tot(l.s_exits) / e, tot(l.s_turning) / e, tot(l.laid_in) / e, l.lines,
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
                                                "mirror_wall", "room_point",     "room_env"};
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
        for (const std::string& name : {std::string("room_rays_only"), std::string("mirror_wall")}) {
            const World w(arrangement_cells(name));
            omp_set_num_threads(1);
            const LampSide one = w.run(counts_of(lines, d));
            omp_set_num_threads(8);
            const LampSide eight = w.run(counts_of(lines, d));
            const bool same = same_bits(one.S, eight.S) && same_bits(one.laid_in, eight.laid_in) &&
                              std::memcmp(&one.ledger.emitted, &eight.ledger.emitted, sizeof(Colour)) == 0 &&
                              std::memcmp(&one.ledger.s_rows, &eight.ledger.s_rows, sizeof(Colour)) == 0 &&
                              std::memcmp(&one.ledger.s_exits, &eight.ledger.s_exits, sizeof(Colour)) == 0 &&
                              std::memcmp(&one.ledger.s_turning, &eight.ledger.s_turning, sizeof(Colour)) == 0 &&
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
        std::printf("(f) mirror_wall: the mirror's turning passes\n");
        const World w(arrangement_cells("mirror_wall"));
        const LampSide ls = w.run(counts_of(lines, d));
        print_ledger("mirror_wall", ls.ledger);
        const std::size_t mirror = w.cells.size() - 1;
        Real on_mirror = 0.0;
        for (const int u : w.scene.numbering.out_global[mirror]) {
            on_mirror += tot(ls.S[static_cast<std::size_t>(u)]);
        }
        const Real share = tot(ls.ledger.s_turning) / tot(ls.ledger.s_power());
        std::printf("    the lamp's light that first meets a surface by the mirror: %.4f of S's power "
                    "(%.4f of the emitted)\n",
                    share, tot(ls.ledger.s_turning) / tot(ls.ledger.emitted));
        expect(tot(ls.ledger.s_turning) > 0.0 &&
                   std::fabs(on_mirror - tot(ls.ledger.s_turning)) <=
                       numerics().check_lamp_ledger * tot(ls.ledger.emitted),
               "the mirror cell's out-entries hold exactly the turning passes' power");
    }

    // --- (g) a source's field form ---

    void field_form(long lines, int d) {
        std::printf("(g) a source with a field form\n");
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
        // With the flag, the field form is the light and no line of the panel is drawn.
        cell.abilities.set(Ability::SOURCE_FIELD);
        const LampSide with = w.run(counts_of(lines, d));
        Real field_power = 0.0;
        for (std::size_t i = 0; i < v.values.size(); ++i) {
            const std::size_t u = static_cast<std::size_t>(
                w.scene.numbering.out_global[panel][i]);
            field_power += std::fabs(tot(with.S[u]) - tot(v.values[i]));
        }
        std::printf("    lines drawn %ld, emitted %.6g (the field form's %.6g), S's field share %.6g\n",
                    with.ledger.lines, tot(with.ledger.emitted), tot(total),
                    tot(with.ledger.s_field));
        Real worst = 0.0;
        expect(with.ledger.lines == 0 && field_power <= numerics().check_lamp_ledger * tot(total) &&
                   std::fabs(tot(with.ledger.emitted) - tot(total)) <=
                       numerics().check_lamp_ledger * tot(total) &&
                   ledger_closes(with.ledger, &worst),
               "the field form is S, its lines are not drawn (the light counted once), the ledger closes");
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
            expect(s > 0.0, std::string(c == ball ? "the glass ball" : "the scattering box") +
                                " sends light into the field (S on its out-entries)");
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const long lines = argc > 1 ? std::atol(argv[1]) : 1L << 20;
    const int d = 16;
    omp_set_num_threads(8);
    closed_forms(lines * 4, d);
    ledgers(lines, d);
    threads(lines, d);
    rows_against_exits(lines, d);
    no_ray_part(lines, d);
    mirror_wall(lines, d);
    field_form(lines, d);
    ball_and_fog(lines, d);
    std::printf("%s\n", bad == 0 ? "all ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
