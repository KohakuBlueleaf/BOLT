// Check: the entry relation G of the cells chosen, by lines (docs/implementation.md 6, 6.6).
// (i) THE IDENTITY with the builder's own KEPT block: with the walk CUT at the first exit
//     from the chosen cell (an option for this check) and binned there, the rows of G equal the
//     cell's KEPT block's columns within noise: the sum over entries of (G1 - K)^2 over the sum
//     of (G1 - G2)^2 (two streams of G; K the builder's, with the same counts) is 1 when the
//     two noises are the same: at the entries, at the in-entries' totals and at the (in-piece,
//     out-piece) pairs.
// (ii) THE LEDGER by in-entry: emitted = dropped + absorbed + cut + sink + lost + landed +
//     laid in, to rounding; kept = landed + lost.
// (iii) the relation is the same for 1 and 8 threads, to the bit.
// Then, uncut: where the unmixed light of the chosen cell goes (the share of the weight that left
// the cell that lands, and where it is lost; the cells whose out-entries it lands on).
// Usage: check_lamp_kept
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <array>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-112s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    struct Setup {
        BoundArrangement bound;
        std::unique_ptr<Carrier> carrier;
    };

    std::unique_ptr<Setup> make_setup(const std::string& name) {
        ArrangementCounts counts;
        counts.n = 6;
        counts.K = 4;
        counts.passage = {3, 6, 64, 1};
        counts.handover_m = 8;
        counts.table_q = 4;
        counts.table_s = 8;
        auto s = std::make_unique<Setup>();
        s->bound = bind(make_arrangement(name, 8, 8, counts), counts);
        s->carrier = std::make_unique<Carrier>(s->bound.pointers());
        return s;
    }

    KeptCounts kept_counts(std::uint64_t stream, bool cut) {
        KeptCounts k;
        k.l_p = 3;
        k.l_d = 6;
        k.max_events = 64;
        k.max_steps = 4096;
        k.stream = stream;
        k.cut_at_exit = cut;
        return k;
    }

    std::vector<std::pair<int, Real>> row_of(const EntryRelation& r, int in) {
        std::vector<std::pair<int, Real>> out;
        for (int i = r.row_start[static_cast<std::size_t>(in)];
             i < r.row_start[static_cast<std::size_t>(in) + 1]; ++i) {
            out.push_back({r.row_out[static_cast<std::size_t>(i)],
                           mean3(r.row_weight[static_cast<std::size_t>(i)])});
        }
        return out;
    }

    // The KEPT block's column of a chosen cell's local in-entry, by global out-entry.
    std::map<int, Real> kept_column(const Setup& s, int cell, int local_in) {
        std::map<int, Real> out;
        const FieldPart& part = *s.bound.operators.parts[static_cast<std::size_t>(cell)];
        for (const Block& b : part.blocks) {
            if (b.arrival != Arrival::KEPT || b.from.kind != SetKind::IN || b.to.kind != SetKind::OUT) {
                continue;
            }
            const BlockColumn col = column_of(b, local_in);
            for (std::size_t i = 0; i < col.rows.size(); ++i) {
                out[s.bound.scene.numbering.out_global[static_cast<std::size_t>(cell)]
                                                      [static_cast<std::size_t>(col.rows[i])]] +=
                    mean3(col.values[i]);
            }
        }
        return out;
    }

    bool same_relation(const EntryRelation& a, const EntryRelation& b) {
        return a.row_start == b.row_start && a.row_out == b.row_out &&
               a.row_weight.size() == b.row_weight.size() &&
               (a.row_weight.empty() ||
                std::memcmp(a.row_weight.data(), b.row_weight.data(),
                            a.row_weight.size() * sizeof(Colour)) == 0) &&
               a.kept.size() == b.kept.size() &&
               (a.kept.empty() ||
                std::memcmp(a.kept.data(), b.kept.data(), a.kept.size() * sizeof(Colour)) == 0);
    }

    void run(const std::string& name, int chosen_from_end) {
        const std::unique_ptr<Setup> s = make_setup(name);
        const int cells = static_cast<int>(s->bound.cells.size());
        const int chosen = cells - chosen_from_end;
        const AssembledScene& scene = s->bound.scene;
        const EntryNumbering& num = scene.numbering;
        const CellEntries& ce = scene.cell_entries[static_cast<std::size_t>(chosen)];
        std::vector<char> by_lines(static_cast<std::size_t>(cells), 0);
        by_lines[static_cast<std::size_t>(chosen)] = 1;
        std::printf("%s: cell %d chosen (%d in-entries, %zu pieces)\n", name.c_str(), chosen,
                    ce.in_count(), ce.pieces.size());

        // (i) the identity with the cell's KEPT block, the walk cut at the cell's own exit
        KeptLedger cut_ledger;
        const EntryRelation g1 = kept_relation(*s->carrier, scene, by_lines, kept_counts(1, true), &cut_ledger);
        const EntryRelation g2 = kept_relation(*s->carrier, scene, by_lines, kept_counts(2, true), nullptr);
        Real d1k_e = 0.0, d12_e = 0.0, d1k_t = 0.0, d12_t = 0.0, d1k_p = 0.0, d12_p = 0.0;
        Real total_k = 0.0;
        std::map<std::pair<int, int>, std::array<Real, 3>> pairs;  // (in-piece, out-piece): G1, G2, K
        for (int e = 0; e < ce.in_count(); ++e) {
            const int ge = num.in_global[static_cast<std::size_t>(chosen)][static_cast<std::size_t>(e)];
            const std::vector<std::pair<int, Real>> r1 = row_of(g1, ge), r2 = row_of(g2, ge);
            const std::map<int, Real> k = kept_column(*s, chosen, e);
            std::map<int, std::array<Real, 3>> un;
            for (const auto& [o, v] : r1) un[o][0] += v;
            for (const auto& [o, v] : r2) un[o][1] += v;
            for (const auto& [o, v] : k) un[o][2] += v;
            Real t1 = 0, t2 = 0, tk = 0;
            for (const auto& [o, a] : un) {
                d1k_e += (a[0] - a[2]) * (a[0] - a[2]);
                d12_e += (a[0] - a[1]) * (a[0] - a[1]);
                t1 += a[0];
                t2 += a[1];
                tk += a[2];
                const int out_piece = num.cell_of[static_cast<std::size_t>(o)] == chosen
                                          ? ce.out_ref[static_cast<std::size_t>(num.local_of[static_cast<std::size_t>(o)])].piece
                                          : -1;
                auto& pr = pairs[{ce.in_ref[static_cast<std::size_t>(e)].piece, out_piece}];
                pr[0] += a[0];
                pr[1] += a[1];
                pr[2] += a[2];
            }
            d1k_t += (t1 - tk) * (t1 - tk);
            d12_t += (t1 - t2) * (t1 - t2);
            total_k += tk;
        }
        for (const auto& [key, a] : pairs) {
            d1k_p += (a[0] - a[2]) * (a[0] - a[2]);
            d12_p += (a[0] - a[1]) * (a[0] - a[1]);
        }
        const Real re = d12_e > 0.0 ? d1k_e / d12_e : 0.0, rt = d12_t > 0.0 ? d1k_t / d12_t : 0.0,
                   rp = d12_p > 0.0 ? d1k_p / d12_p : 0.0;
        std::printf("    (i) cut at the cell's exit, against its KEPT block (total kept weight %.5g per %d in-entries): "
                    "R = sum (G1 - K)^2 / sum (G1 - G2)^2: entries %.3f, in-entries' totals %.3f, "
                    "(in-piece, out-piece) pairs %.3f\n",
                    total_k, ce.in_count(), re, rt, rp);
        const bool vacuous = !(total_k > 0.0);
        expect(vacuous || (re >= 0.6 && re <= 1.5 && rt >= 0.5 && rt <= 1.6 && rp >= 0.5 && rp <= 1.6),
               name + ": the rows of G (cut at the exit) are the KEPT block's columns within noise (R in [0.6, 1.5])");

        // (ii) and where the light goes, not cut
        KeptLedger ledger;
        const EntryRelation g = kept_relation(*s->carrier, scene, by_lines, kept_counts(1, false), &ledger);
        Real worst = 0.0, kept = 0.0, landed = 0.0, lost = 0.0, dropped = 0.0, absorbed = 0.0,
             sink = 0.0, cut = 0.0, laid = 0.0, emitted = 0.0;
        for (int e = 0; e < ce.in_count(); ++e) {
            const std::size_t ge = static_cast<std::size_t>(
                num.in_global[static_cast<std::size_t>(chosen)][static_cast<std::size_t>(e)]);
            const Colour sum = ledger.dropped[ge] + ledger.absorbed[ge] + ledger.cut[ge] + ledger.sink[ge] +
                               ledger.lost[ge] + ledger.landed[ge] + ledger.laid_in[ge];
            const Colour dlt = ledger.emitted[ge] - sum;
            worst = std::max({worst, std::fabs(dlt.x), std::fabs(dlt.y), std::fabs(dlt.z)});
            kept += mean3(g.kept[ge]);
            landed += mean3(ledger.landed[ge]);
            lost += mean3(g.lost[ge]);
            dropped += mean3(ledger.dropped[ge]);
            absorbed += mean3(ledger.absorbed[ge]);
            sink += mean3(ledger.sink[ge]);
            cut += mean3(ledger.cut[ge]);
            laid += mean3(ledger.laid_in[ge]);
            emitted += mean3(ledger.emitted[ge]);
        }
        const Real n_in = static_cast<Real>(ce.in_count());
        std::printf("    (ii) per unit flux of an in-entry (mean over %d): kept %.5f = landed %.5f + lost %.5f; "
                    "the rest of the unit: dropped (field-law lines, taken in the cell) %.5f, absorbed %.5f, sink %.5f, cut %.2e, "
                    "laid on no-ray cells %.2e; lines %ld, answers %ld\n",
                    ce.in_count(), kept / n_in, landed / n_in, lost / n_in, dropped / n_in,
                    absorbed / n_in, sink / n_in, cut / n_in, laid / n_in, ledger.lines, ledger.answers);
        expect(worst <= numerics().check_lamp_ledger * std::max<Real>(1.0, emitted / n_in),
               name + ": the ledger by in-entry closes (worst " + std::to_string(worst) + ")");

        // where the landed light is: by cell of the out-entry
        std::map<int, Real> by_cell;
        for (int e = 0; e < ce.in_count(); ++e) {
            const int ge = num.in_global[static_cast<std::size_t>(chosen)][static_cast<std::size_t>(e)];
            for (const auto& [o, v] : row_of(g, ge)) {
                by_cell[num.cell_of[static_cast<std::size_t>(o)]] += v;
            }
        }
        std::printf("    the light lands on the out-entries of cell (share of the landed):");
        for (const auto& [c, v] : by_cell) {
            std::printf(" %d: %.3f;", c, landed > 0.0 ? v / landed : 0.0);
        }
        std::printf("\n");

        // (iii) the threads
        omp_set_num_threads(1);
        const EntryRelation g_one = kept_relation(*s->carrier, scene, by_lines, kept_counts(1, false), nullptr);
        omp_set_num_threads(8);
        expect(same_relation(g_one, g), name + ": the relation is the same for 1 and 8 threads, to the bit");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    omp_set_num_threads(8);
    run("mirror_wall", 1);
    run("room_glass", 1);
    std::printf("%s\n", bad == 0 ? "all ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
