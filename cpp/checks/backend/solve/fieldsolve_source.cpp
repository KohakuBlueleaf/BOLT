// Check (docs/implementation.md 5.1 the source, 6.4): the source's field form at binding.
// prepare_operators calls a cell's `express_source` once, with the entries the cell is
// bound to, in the step of `express`, and stores the vectors as `source.field`; a cell
// without it keeps its lines.
// (a) The room whose panel is the hand-written lamp's source in both forms: the field
//     form on the panel's out-entries against a tally of the lamp's own lines laid where
//     they leave (batches of lines of different keys: the mean and the standard error of
//     each out-entry), by out-entry and by pieces; the totals: the field form's sum is
//     the lamp's power to rounding.
// (b) The right-hand side the lamp side makes from the field form (its lines not drawn)
//     is the vectors on the panel's out-entries, and its ledger closes; the same room
//     with the lamp side made by lines (the panel as made): both solved, the ledger of
//     section 6 closes in both, and the field form's solution less its source against
//     the lines' by face blocks, in standard errors of the lines' own scatter (two keys)
//     and with the bins' count: the difference is the binned first step of the
//     unreflected light, which falls with finer bins.
// (c) A cell whose source vectors lie on an OUT set and on a private set: the lamp side
//     puts them on those unknowns, and the solve gives its BEFORE_SOLVE callback the
//     private set's right-hand side. (No cell of the first kinds has both a source and a
//     private set but this one.)
// (d) A vector of the wrong length or on an undeclared private set is refused.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/unified/locate.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/lamp.hpp"
#include "fieldsolve_cells.hpp"

using namespace bolt;
using namespace bolt::fieldsolve_cells;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    // The room as the arrangements make it, the panel given its source's field form
    // (the lamp's `express_source`) when `field_form`; bound (assembled, operators).
    constexpr int PANEL_FACE = 2;
    const Colour PANEL_LE{12.0, 11.0, 9.5};

    BoundArrangement bound_room(int n, int K, int q, bool field_form) {
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {3, 3, 64, 1};
        counts.handover_m = 4;
        counts.table_q = q;
        counts.table_s = 4;
        Arrangement a = make_arrangement("room", 8, 8, counts);
        if (field_form) {
            // The lamp of the panel's box and face, the whole face emitting.
            const HandmadeCell lamp_cell =
                lamp({0.5, 0.1, 0.5}, n, K, PANEL_FACE, {0.0, 0.0}, {1.0, 1.0}, PANEL_LE);
            for (HandmadeCell& h : a.cells) {
                if (h.cell.abilities.has(Ability::ANALYTIC_SOURCE)) {
                    h.cell.abilities.set(Ability::SOURCE_FIELD);
                    h.cell.callbacks.express_source = lamp_cell.cell.callbacks.express_source;
                }
            }
        }
        return bind(std::move(a), counts);
    }

    std::size_t panel_of(const BoundArrangement& b) {
        for (std::size_t u = 0; u < b.cells.size(); ++u) {
            if (b.cells[u].abilities.has(Ability::ANALYTIC_SOURCE)) {
                return u;
            }
        }
        throw std::runtime_error("no panel");
    }

    // `field_sources`: a source that has both forms is laid by its field form (its lines
    // not drawn); the default of the lamp side is its lines.
    LampSide lamp_of(const BoundArrangement& b, const Carrier& carrier, long lines,
                     std::uint64_t stream, bool field_sources = false) {
        LampCounts c;
        c.lines = lines;
        c.direction_side = 8;
        c.max_events = 64;
        c.max_steps = 4096;
        c.stream = stream;
        c.field_sources = field_sources;
        return lamp_side(carrier, b.scene, c);
    }

    FieldSolution solved(const BoundArrangement& b, const LampSide& lamp) {
        SolveOptions options;
        options.max_rounds = 400;
        return solve(b.cells, b.operators, b.scene, lamp.S, lamp.laid_in, options);
    }

    // The face blocks of u: the sum over the out-entries of a cell's face.
    std::map<std::pair<int, int>, Colour> face_blocks(const BoundArrangement& b,
                                                      const std::vector<Colour>& u) {
        std::map<std::pair<int, int>, Colour> m;
        for (std::size_t c = 0; c < b.cells.size(); ++c) {
            const CellEntries& e = b.scene.cell_entries[c];
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                Colour& blk = m[{static_cast<int>(c), e.pieces[p].face}];
                for (int k = 0; k < e.out_group[p].count; ++k) {
                    blk = blk + u[static_cast<std::size_t>(b.scene.numbering.out_global[c]
                                      [static_cast<std::size_t>(e.out_group[p].first + k)])];
                }
            }
        }
        return m;
    }

    // (a) and (b)
    void check_room(int n, int K, int q) {
        std::printf("the room (n %d, K %d, the table's q %d): the panel's source in both forms\n", n, K, q);
        BoundArrangement field = bound_room(n, K, q, true);
        const std::size_t panel = panel_of(field);
        const UnifiedCell& cell = field.cells[panel];
        const CellEntries& entries = field.scene.cell_entries[panel];
        expect(!cell.source.field.empty() && cell.source.field[0].set.kind == SetKind::OUT &&
                   cell.source.field[0].values.size() ==
                       static_cast<std::size_t>(entries.out_count()),
               "prepare_operators stored the lamp's field form on the panel's out-entries");
        // (a) the tally of the lamp's lines laid where they leave.
        const EntryLocator locator(cell.geometry, entries);
        constexpr int BATCHES = 32;
        // A lattice of positions (the lines' own stratification): SIDE x SIDE cells.
        constexpr int SIDE = 141, LINES = SIDE * SIDE;
        std::vector<std::vector<Colour>> tally(
            BATCHES, std::vector<Colour>(static_cast<std::size_t>(entries.out_count())));
        for (int b = 0; b < BATCHES; ++b) {
            for (int k = 0; k < LINES; ++k) {
                const std::uint64_t key = static_cast<std::uint64_t>(b) * LINES + k;
                const Line l = cell.source.emit(
                    k, LINES,
                    {(k % SIDE + keyed_uniform(11 + b, key, 0, 1)) / SIDE,
                     (k / SIDE + keyed_uniform(11 + b, key, 0, 2)) / SIDE},
                    {keyed_uniform(11 + b, key, 0, 3), keyed_uniform(11 + b, key, 0, 4)});
                const int o = locator.find(l.face, l.st, l.direction);
                if (o >= 0) {
                    tally[static_cast<std::size_t>(b)][static_cast<std::size_t>(o)] =
                        tally[static_cast<std::size_t>(b)][static_cast<std::size_t>(o)] + l.weight;
                }
            }
        }
        long compared = 0, beyond3 = 0;
        Real worst = 0.0, field_sum = 0.0, lines_sum = 0.0;
        const std::vector<Colour>& values = cell.source.field[0].values;
        for (std::size_t o = 0; o < values.size(); ++o) {
            field_sum += mean3(values[o]);
            for (int ch = 0; ch < 3; ++ch) {
                Real mean = 0.0, var = 0.0;
                for (int b = 0; b < BATCHES; ++b) {
                    mean += tally[static_cast<std::size_t>(b)][o][ch];
                }
                mean /= BATCHES;
                for (int b = 0; b < BATCHES; ++b) {
                    const Real d = tally[static_cast<std::size_t>(b)][o][ch] - mean;
                    var += d * d;
                }
                const Real se = std::sqrt(var / (BATCHES - 1) / BATCHES);
                if (ch == 0) {
                    lines_sum += mean3(Colour{mean, mean, mean});
                }
                if (values[o][ch] == 0.0 && mean == 0.0) {
                    continue;
                }
                // The lattice is stratified: an entry's tally can have no spread at all.
                const Real z = se > 0.0 ? (values[o][ch] - mean) / se
                                        : (std::fabs(values[o][ch] - mean) <=
                                                   numerics().check_same_values * values[o][ch]
                                               ? 0.0 : 1e30);
                ++compared;
                beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
                worst = std::max(worst, std::fabs(z));
            }
        }
        const Real power = mean3(cell.source.bounds.power);
        std::printf("  field form against the lines laid where they leave (%d batches of %d lines): "
                    "%ld channel values compared, %ld beyond 3 standard errors, worst %.2f; sum of "
                    "the field form %.8g, the lamp's power %.8g\n", BATCHES, LINES, compared,
                    beyond3, worst, field_sum, power);
        expect(compared > 0 && static_cast<Real>(beyond3) <= 0.02 * static_cast<Real>(compared) &&
                   worst <= 5.0,
               "the field form equals the lines' tally by out-entry within their standard errors");
        expect(std::fabs(field_sum - power) <= numerics().check_same_values * power,
               "the field form's sum is the lamp's power, to rounding");
        (void)lines_sum;

        // (b) the lamp side from the field form, and from the lines.
        const Carrier carrier_field(field.pointers());
        const LampSide lamp_f = lamp_of(field, carrier_field, 100000, 1, true);
        bool same = true;
        for (std::size_t o = 0; o < values.size(); ++o) {
            const Colour s = lamp_f.S[static_cast<std::size_t>(
                field.scene.numbering.out_global[panel][o])];
            same = same && s.x == values[o].x && s.y == values[o].y && s.z == values[o].z;
        }
        const Colour e = lamp_f.ledger.emitted;
        std::printf("  lamp side from the field form: lines drawn %ld, emitted %.8g, S's field share "
                    "%.8g\n", lamp_f.ledger.lines, mean3(e), mean3(lamp_f.ledger.s_field));
        expect(same && lamp_f.ledger.lines == 0 &&
                   std::fabs(mean3(e) - field_sum) <= numerics().check_same_values * field_sum,
               "the lamp side's S on the panel's out-entries is the field form; no line is drawn");
        BoundArrangement lines = bound_room(n, K, q, false);
        const Carrier carrier_lines(lines.pointers());
        const LampSide lamp_la = lamp_of(lines, carrier_lines, 800000, 1);
        const LampSide lamp_lb = lamp_of(lines, carrier_lines, 800000, 2);
        const FieldSolution u_field = solved(field, lamp_f);
        const FieldSolution u_la = solved(lines, lamp_la);
        const FieldSolution u_lb = solved(lines, lamp_lb);
        // The ledger of section 6 in both.
        const auto closes = [](const LampLedger& l, const FieldSolution& f) {
            const FieldLedger& g = f.ledger;
            const Colour out = l.sink + l.absorbed + l.cut + l.lost + g.absorbed + g.cut +
                               g.lost_in_cell + g.taken + g.sink + g.lost_in_transport;
            Real w = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                w = std::max(w, std::fabs(l.emitted[ch] - out[ch]) / l.emitted[ch]);
            }
            return w;
        };
        const Real gap_f = closes(lamp_f.ledger, u_field), gap_l = closes(lamp_la.ledger, u_la);
        std::printf("  ledger of section 6, emitted against everything that left: field form %.2e, "
                    "lines %.2e\n", gap_f, gap_l);
        expect(gap_f <= numerics().check_field_ledger && gap_l <= numerics().check_field_ledger,
               "the ledger closes in both forms");
        // The field form's solution less its source, against the lines'.
        std::vector<Colour> shifted = u_field.u;
        for (std::size_t k = 0; k < shifted.size(); ++k) {
            shifted[k] = shifted[k] - lamp_f.S[k];
        }
        const auto mf = face_blocks(field, shifted);
        const auto ma = face_blocks(lines, u_la.u), mb = face_blocks(lines, u_lb.u);
        Real total = 0.0, diff_fl = 0.0, diff_ab = 0.0, signed_fl = 0.0;
        for (const auto& [key, v] : ma) {
            for (int ch = 0; ch < 3; ++ch) {
                total += v[ch];
                diff_fl += std::fabs(v[ch] - mf.at(key)[ch]);
                signed_fl += mf.at(key)[ch] - v[ch];
                diff_ab += std::fabs(v[ch] - mb.at(key)[ch]);
            }
        }
        std::printf("  face blocks: |field form - lines| / sum %.2e (signed %+.2e); the lines' own "
                    "scatter (two keys) %.2e\n", diff_fl / total, signed_fl / total, diff_ab / total);
        // The premise: the binned first step falls with finer bins (its direction count K, in the
        // successive calls).
        // The premise: the difference is the binned first step of the unreflected light
        // (the empty space's table, a q x q rule of directions a square: its error is a
        // function of q K that changes sign as it falls: section 4); it is within the lines' own
        // scatter once q K is large, and below it before.
        static Real first = -1.0;
        const Real scatter = diff_ab / total;
        if (first < 0.0) {
            first = diff_fl / total;
        } else if (q * K >= 32) {
            expect(diff_fl / total < first,
                   "the field form's difference from the lines is below its value at the coarsest rule");
        }
        if (q * K >= 32) {
            expect(diff_fl / total <= 3.0 * scatter,
                   "at q K 32 the field form's solution is the lines' within the lines' own scatter");
        }
        expect(diff_fl / total <= 0.02, "the field form's solution is the lines' to the bins' size");
    }

    // (c) and (d)
    void check_private_source() {
        std::printf("a source on a private set and on out-entries\n");
        const int n = 2, K = 2;
        const auto make = [&](std::size_t private_values, bool declared_set) {
            UnifiedCell c = box_cell({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0},
                                     [K](const CellEntries& e) { return toy_part(e, K, false); });
            c.abilities.set(Ability::SOURCE_FIELD);
            c.callbacks.express_source = [private_values, declared_set](const CellEntries& e) {
                SourceVector priv;
                priv.set = {SetKind::PRIVATE, declared_set ? 0 : 7};
                priv.values.assign(private_values, Colour{});
                for (std::size_t i = 0; i < private_values; ++i) {
                    priv.values[i] = {1.0 + i, 2.0 + i, 3.0 + i};
                }
                SourceVector out;
                out.set = {SetKind::OUT, 0};
                out.values.assign(static_cast<std::size_t>(e.out_count()), Colour{0.5, 0.25, 0.125});
                return std::vector<SourceVector>{priv, out};
            };
            return c;
        };
        std::vector<UnifiedCell> cells{make(3, true)};
        auto seen = std::make_shared<std::vector<Colour>>();
        Callback before;
        before.when = CallbackWhen::BEFORE_SOLVE;
        before.takes = {CallbackTakes::RIGHT_HAND_SIDES};
        before.products = {"rhs"};
        before.run = [seen](CellVectors& v) {
            seen->assign(v.right_hand_sides[0].begin(), v.right_hand_sides[0].end());
            (*v.products)["rhs"] = *seen;
        };
        cells[0].callbacks.add("before", before);
        AssembledScene scene = assemble(cells, 4, 4, 4);
        const Operators ops = prepare_operators(cells, scene, FieldBuildCounts{});
        const Carrier carrier({&cells[0]});
        LampCounts lc;
        lc.lines = 1000;
        lc.direction_side = 2;
        lc.max_events = 8;
        lc.max_steps = 64;
        lc.stream = 1;
        const LampSide lamp = lamp_side(carrier, scene, lc);
        const EntryNumbering& num = scene.numbering;
        bool on_private = true;
        for (int i = 0; i < 3; ++i) {
            const Colour s = lamp.S[static_cast<std::size_t>(num.private_first[0][0] + i)];
            on_private = on_private && s.x == 1.0 + i && s.y == 2.0 + i && s.z == 3.0 + i;
        }
        SolveOptions options;
        options.max_rounds = 400;
        const FieldSolution f = solve(cells, ops, scene, lamp.S, lamp.laid_in, options);
        bool reached = seen->size() == 3;
        for (std::size_t i = 0; reached && i < 3; ++i) {
            reached = (*seen)[i].x == 1.0 + i && (*seen)[i].z == 3.0 + i;
        }
        std::printf("  lamp side: S on the private set %.0f, %.0f, %.0f (first channel), emitted %.6g; "
                    "the callback's right-hand side %.0f, %.0f, %.0f\n", lamp.S[static_cast<std::size_t>(num.private_first[0][0])].x,
                    lamp.S[static_cast<std::size_t>(num.private_first[0][0] + 1)].x,
                    lamp.S[static_cast<std::size_t>(num.private_first[0][0] + 2)].x,
                    mean3(lamp.ledger.emitted), (*seen)[0].x, (*seen)[1].x, (*seen)[2].x);
        expect(on_private && reached && f.rounds > 0,
               "a source vector on a private set reaches that unknown's right-hand side");
        // (d)
        for (const auto& [count, declared, what] :
             {std::tuple<std::size_t, bool, const char*>{2, true, "a vector of the wrong length"},
              {3, false, "a vector on a private set the cell does not declare"}}) {
            std::vector<UnifiedCell> bad_cells{make(count, declared)};
            AssembledScene bad_scene = assemble(bad_cells, 4, 4, 4);
            std::string said;
            try {
                prepare_operators(bad_cells, bad_scene, FieldBuildCounts{});
            } catch (const std::invalid_argument& error) {
                said = error.what();
            }
            expect(!said.empty(), std::string(what) + " is refused: " + said);
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check_room(4, 2, 4);
    check_room(4, 2, 8);
    check_room(4, 2, 16);
    check_room(8, 4, 8);
    check_private_source();
    std::printf("fieldsolve_source: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
