// Property: the lamp side on unified cells (docs/implementation.md 6.5, 6.6): the right-hand side S of the field
// equation that the sources' lines make. Each line below says the arrangement, what was measured, the theoretical
// value and the error; nothing is judged.
//   (a) closed forms: a diffuse slab under a point light has, at every piece of its top face, S = rho I Omega (Omega
//   the
//       solid angle of the piece seen from the light); under a constant environment, S = rho L pi A; the lines'
//       own scatter (the binomial bound of the piece's lines) is printed beside the error;
//   (b) the ledger: emitted = sink + absorbed + cut + lost + unresolved + S's power + laid_in's power, and
//       emitted = the sources' power.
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


#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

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

        explicit World(const std::vector<HandmadeCell>& hs, int handover = HANDOVER, int table_s = TABLE_S,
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
        LampSide run(const LampCounts& counts) const { return lamp_side(*carrier, scene, counts); }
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
                const Vec2 st{lo.x + (hi.x - lo.x) * (i + 0.5) / m, lo.y + (hi.y - lo.y) * (j + 0.5) / m};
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
        HandmadeCell slab = diffuse_slab({3.0, 0.1, 3.0}, k.n, k.K, 3, {0.60, 0.55, 0.50}, SlabParts::BOTH, k.passage);
        slab.cell.placement.origin = {0.0, -0.1, 0.0};
        hs.push_back(std::move(slab));
        if (point) {
            hs.push_back(
                empty_space({0.0, 0.0, 0.0}, radius, PointLight{{0.5, 1.5, 0.3}, {4.0, 3.0, 2.0}}, std::nullopt));
        } else {
            hs.push_back(empty_space({0.0, 0.0, 0.0}, radius, std::nullopt, Colour{0.8, 0.7, 0.6}));
        }
        return hs;
    }

    void closed_forms(long lines, int d) {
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
            const long of = ls.ledger.lines;
            int pieces = 0;
            Real worst_relative = 0.0, worst_bound = 0.0, worst_spread = 0.0, sum_error = 0.0, sum_truth = 0.0;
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
                        worst_spread =
                            std::max(worst_spread, std::fabs(ls.S[static_cast<std::size_t>(u)][ch] - first[ch]) /
                                                       std::max<Real>(1e-300, first[ch]));
                    }
                }
                // The theoretical S of the piece, and the binomial bound of its lines, a channel each.
                Real truth_total = 0.0, bound_total = 0.0, got_total = 0.0;
                for (int ch = 0; ch < 3; ++ch) {
                    Real truth = 0.0, bound = 0.0;
                    if (point) {
                        truth = rho[ch] * I[ch] * r.omega;
                        const Real p_hit = r.omega / (4.0 * PI);
                        bound = rho[ch] * 4.0 * PI * I[ch] * std::sqrt(p_hit * (1.0 - p_hit) / static_cast<Real>(of));
                    } else {
                        truth = rho[ch] * I[ch] * PI * r.area;
                        const Real p_hit = PI * r.area / total_env;
                        bound = rho[ch] * I[ch] * total_env * std::sqrt(p_hit * (1.0 - p_hit) / static_cast<Real>(of));
                    }
                    truth_total += truth;
                    bound_total += bound;
                    got_total += sum[ch];
                }
                ++pieces;
                worst_relative = std::max(worst_relative, std::fabs(got_total - truth_total) / truth_total);
                worst_bound = std::max(worst_bound, bound_total / truth_total);
                sum_error += got_total - truth_total;
                sum_truth += truth_total;
            }
            property_line(point ? "S at every piece of the slab's top face = rho I Omega (Omega the piece's solid "
                                  "angle seen from the point light)"
                                : "S at every piece of the slab's top face = rho L pi A (A the piece's area) under a "
                                  "constant environment",
                          std::string("diffuse slab, ") + (point ? "point light" : "constant environment") + ", " +
                              std::to_string(of) + " lines of the empty space, " + std::to_string(pieces) + " pieces",
                          "worst piece |S - theory| / theory " + sci(worst_relative) +
                              " (the lines' binomial bound, worst piece: " + sci(worst_bound) +
                              "), all pieces together " + sci(sum_error / sum_truth) +
                              "; the K^2 entries of a piece differ by at most " + sci(worst_spread) + " (relative)",
                          "S = theory", sci(worst_relative));
        }
    }

    // --- (b) the ledger ---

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
            const LampLedger& l = ls.ledger;
            const Real e = tot(l.emitted);
            Colour sources{};
            for (const UnifiedCell& c : w.cells) {
                if (c.source.emit) {
                    sources = sources + c.source.bounds.power;
                }
            }
            Real worst_ledger = 0.0, worst_sources = 0.0;
            const Colour residual = l.emitted - l.out();
            for (int ch = 0; ch < 3; ++ch) {
                worst_ledger = std::max(worst_ledger, std::fabs(residual[ch]) / std::max<Real>(1e-300, l.emitted[ch]));
                worst_sources = std::max(worst_sources,
                                         std::fabs(l.emitted[ch] - sources[ch]) / std::max<Real>(1e-300, sources[ch]));
            }
            property_line(
                "the emitted power is the sum of its fates: sink, absorbed, cut, lost, unresolved, S and laid_in",
                a.name + ", " + std::to_string(lines) + " lines of the empty space (" + std::to_string(l.lines) +
                    " lines in all)",
                "of the emitted " + num(e) + ": sink " + num(tot(l.sink) / e) + ", absorbed " +
                    num(tot(l.absorbed) / e) + ", cut " + sci(tot(l.cut) / e) + ", lost " + sci(tot(l.lost) / e) +
                    ", unresolved " + sci(tot(l.unresolved) / e) + ", S " + num(tot(l.s_power()) / e) + " (field " +
                    num(tot(l.s_field) / e) + ", rows " + num(tot(l.s_rows) / e) + ", exits " +
                    num(tot(l.s_exits) / e) + "), laid_in " + num(tot(l.laid_in) / e),
                "the shares add to 1", sci(worst_ledger));
            const Real s_sum = w.power(ls.S), laid_sum = w.power(ls.laid_in);
            property_line(
                "the emitted power is the sources' power, and the vectors S and laid_in sum to their booked power",
                a.name + ", " + std::to_string(lines) + " lines of the empty space",
                "emitted against the sources' power " + sci(worst_sources) + "; |sum S - booked| / emitted " +
                    sci(std::fabs(s_sum - tot(l.s_power())) / e) + ", |sum laid_in - booked| / emitted " +
                    sci(std::fabs(laid_sum - tot(l.laid_in)) / e),
                "0", sci(worst_sources));
        }
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const long lines = argc > 1 ? std::atol(argv[1]) : 1L << 18;
    omp_set_num_threads(8);
    const int d = 16;
    closed_forms(lines * 4, d);
    ledgers(lines / 4, d);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
