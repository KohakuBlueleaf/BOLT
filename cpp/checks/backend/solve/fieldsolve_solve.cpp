// Check (docs/implementation.md 6.1, 6.4): the solve on unified cells, on hand-written
// operators.
// (1) Two-level equals plain to check_two_level (summed difference over the solution's
//     sum), the applications of T and the coarse level's counts printed for both, on the
//     room, on the room with a glossy floor, a scattering box and a glass ball standing
//     on it, and on two stacked boxes of private unknowns in the SPARSE form, in the
//     APPLY form and mixed (the APPLY rule of the coarse rows: 6.4); the APPLY form's
//     solution is the SPARSE form's.
// (2) The ledger: S + laid_in = absorbed in cells + sunk + lost, to check_field_ledger
//     of what was put in; the builders' columns book what they take (builder_gap).
// (3) The truth of the solve itself: a random walk on the discrete system (a particle
//     starts at an unknown drawn from the right-hand side, goes through H's and F's
//     columns as probabilities, its weight carrying the ratio of the channel to the
//     probability's channel, absorbed with the column's missing share), tallied by
//     unknown, in batches; u against the tally by entry and by blocks of a cell's face,
//     in standard errors of the batches. The walk reads the operators' triplets and the
//     hand-over's and the table's, not the solve's code.
// (4) The room built as BOTH, RAYS_ONLY and FIELD_ONLY: the three solutions by face
//     blocks. BOTH and FIELD_ONLY are one express: equal to rounding; RAYS_ONLY is the
//     builder's, held against BOTH at two line counts and against itself at two keys.
// (5) The product slab: the AFTER_SOLVE product equals the irradiance computed from xu
//     directly; BEFORE and AFTER callbacks run once with the vectors they declared, and
//     a product a callback does not make is refused.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <limits>
#include "bolt/unified/storage.hpp"
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/frame/correction.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/frontend/handmade/mirror_slab.hpp"
#include "fieldsolve_cells.hpp"

using namespace bolt;
using namespace bolt::fieldsolve_cells;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The counts of the assembly of this check (arguments, no default elsewhere).
    constexpr int HANDOVER_M = 4, TABLE_S = 4;

    struct Built {
        std::vector<UnifiedCell> cells;
        AssembledScene scene;
        Operators ops;
        // The carrier of the cells bound to the assembly's entries (the lamp side's).
        std::unique_ptr<Carrier> carrier;
    };

    std::unique_ptr<Built> build(std::vector<UnifiedCell> cells, const FieldBuildCounts& counts) {
        auto b = std::make_unique<Built>();
        b->cells = std::move(cells);
        b->scene = assemble(b->cells, HANDOVER_M, TABLE_S);
        b->ops = prepare_operators(b->cells, b->scene, counts);
        std::vector<const UnifiedCell*> pointers;
        for (const UnifiedCell& c : b->cells) {
            pointers.push_back(&c);
        }
        b->carrier = std::make_unique<Carrier>(pointers);
        return b;
    }

    // The lamp side of a scene: lines of the sources to their first meeting of a surface
    // (the counts of this run, arguments).
    LampSide lamp_of(const Built& b, long lines, std::uint64_t stream) {
        LampCounts c;
        c.lines = lines;
        c.direction_side = 8;
        c.max_events = 64;
        c.max_steps = 4096;
        c.stream = stream;
        return lamp_side(*b.carrier, b.scene, c);
    }

    std::vector<UnifiedCell> cells_of(const Arrangement& a) {
        std::vector<UnifiedCell> cells;
        for (const HandmadeCell& h : a.cells) {
            cells.push_back(h.cell);
        }
        return cells;
    }

    // The lamp slab's face lit: radiance L on every out-entry of the pieces of face
    // `face` of cell `cell`, as a flux (a made-up right-hand side).
    std::vector<Colour> lit(const Built& b, std::size_t cell, int face, Colour L) {
        std::vector<Colour> S(static_cast<std::size_t>(b.scene.numbering.unknown_count));
        const CellEntries& e = b.scene.cell_entries[cell];
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            if (e.pieces[p].face != face) {
                continue;
            }
            for (int k = 0; k < e.out_group[p].count; ++k) {
                const int local = e.out_group[p].first + k;
                S[static_cast<std::size_t>(b.scene.numbering.out_global[cell][static_cast<std::size_t>(local)])] =
                    e.out_measure[static_cast<std::size_t>(local)] * L;
            }
        }
        return S;
    }

    // Summed difference of two vectors over the first's sum, the worst channel.
    Real relative_difference(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        Real worst = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            Real diff = 0.0, total = 0.0;
            for (std::size_t k = 0; k < a.size(); ++k) {
                diff += std::fabs(a[k][ch] - b[k][ch]);
                total += std::fabs(a[k][ch]);
            }
            worst = std::max(worst, total > 0.0 ? diff / total : Real(0));
        }
        return worst;
    }

    Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    }

    FieldSolution run(const Built& b, const std::vector<Colour>& S, int coarse,
                      const std::vector<Colour>& laid = {}) {
        SolveOptions o;
        o.max_rounds = 400;
        o.coarse_block = coarse;
        return solve(b.cells, b.ops, b.scene, S, laid, o);
    }

    void print_counts(const char* what, const FieldSolution& f) {
        std::printf("    %-22s rounds %3d, applications of T %3ld, corrections %3ld, APPLY passes "
                    "%ld, coarse block %d (%d unknowns), set-up %ld values, a correction %ld, "
                    "T %ld values, last change %.1e\n",
                    what, f.rounds, f.t_applications, f.corrections, f.apply_passes,
                    f.coarse_block, f.coarse_unknowns, f.coarse_build_count,
                    f.coarse_correction_count, f.t_count, f.last_change);
    }

    // (2) The ledger against what was put in.
    void check_ledger(const std::string& name, const FieldSolution& f) {
        const FieldLedger& l = f.ledger;
        const Colour in = l.S + l.laid_in;
        Real worst = 0.0, gap = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::fabs(l.residual[ch]) / in[ch]);
            gap = std::max(gap, std::fabs(l.builder_gap[ch]) / in[ch]);
        }
        std::printf("    ledger %s: in (S %.5g, laid %.3g), absorbed %.5g, cut %.2e, lost in cells "
                    "%.2e, taken (express) %.5g, sink %.5g, lost in transport %.2e; residual "
                    "%.2e, builders' gap %.2e (of the input, worst channel)\n",
                    name.c_str(), (l.S.x + l.S.y + l.S.z) / 3.0,
                    (l.laid_in.x + l.laid_in.y + l.laid_in.z) / 3.0,
                    (l.absorbed.x + l.absorbed.y + l.absorbed.z) / 3.0,
                    (l.cut.x + l.cut.y + l.cut.z) / 3.0,
                    (l.lost_in_cell.x + l.lost_in_cell.y + l.lost_in_cell.z) / 3.0,
                    (l.taken.x + l.taken.y + l.taken.z) / 3.0, (l.sink.x + l.sink.y + l.sink.z) / 3.0,
                    (l.lost_in_transport.x + l.lost_in_transport.y + l.lost_in_transport.z) / 3.0,
                    worst, gap);
        expect(worst <= numerics().check_field_ledger && gap <= numerics().check_field_ledger,
               name + ": put in = absorbed + sunk + lost, to rounding");
    }

    // The whole ledger of section 6: what the sources emitted is what the lamp side sent
    // to the sink, absorbed, cut or lost before the field, plus what the field absorbed
    // in cells (by the builders' losses, or by the cell's own sum), sent to the sink or
    // lost. The field's input is the lamp side's S and laid_in.
    void check_total(const std::string& name, const LampLedger& lamp, const FieldSolution& f) {
        const FieldLedger& l = f.ledger;
        const Colour before = lamp.sink + lamp.absorbed + lamp.cut + lamp.lost;
        const Colour inside = l.absorbed + l.cut + l.lost_in_cell + l.taken + l.sink +
                              l.lost_in_transport;
        const Colour out = before + inside;
        Real worst = 0.0, link = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::fabs(lamp.emitted[ch] - out[ch]) / lamp.emitted[ch]);
            link = std::max(link, std::fabs(l.S[ch] - lamp.s_power()[ch]) / lamp.emitted[ch]);
            link = std::max(link, std::fabs(l.laid_in[ch] - lamp.laid_in[ch]) / lamp.emitted[ch]);
        }
        std::printf("    total %s: emitted %.6g = lamp side (sink %.4g, absorbed %.4g, cut %.2e, "
                    "lost %.2e) + field (absorbed in cells %.4g, taken %.4g, sink %.4g, lost %.2e); "
                    "gap %.2e; field's input against the lamp side's S and laid_in %.2e (of "
                    "emitted, worst channel)\n",
                    name.c_str(), (lamp.emitted.x + lamp.emitted.y + lamp.emitted.z) / 3.0,
                    (lamp.sink.x + lamp.sink.y + lamp.sink.z) / 3.0,
                    (lamp.absorbed.x + lamp.absorbed.y + lamp.absorbed.z) / 3.0,
                    (lamp.cut.x + lamp.cut.y + lamp.cut.z) / 3.0,
                    (lamp.lost.x + lamp.lost.y + lamp.lost.z) / 3.0,
                    (l.absorbed.x + l.absorbed.y + l.absorbed.z) / 3.0,
                    (l.taken.x + l.taken.y + l.taken.z) / 3.0, (l.sink.x + l.sink.y + l.sink.z) / 3.0,
                    (l.lost_in_transport.x + l.lost_in_transport.y + l.lost_in_transport.z) / 3.0,
                    worst, link);
        expect(worst <= numerics().check_field_ledger && link <= numerics().check_field_ledger,
               name + ": emitted = lamp side's sink, absorbed, cut, lost + field's absorbed, sunk, lost");
    }

    // ---- (3) the walk ----
    struct Column {
        std::vector<int> to;
        std::vector<Colour> value;
        std::vector<Real> cdf;  // cumulative mean-channel values
        Real total = 0.0;       // mean-channel column sum
    };

    // The discrete system's columns, from the operators' triplets and the hand-over's
    // and the table's.
    struct System {
        std::vector<Column> F;  // by source unknown (in-entry or private)
        std::vector<Column> H;  // by out-entry: to in-entries
        int entries = 0;
    };

    System system_of(const Built& b) {
        const EntryNumbering& num = b.scene.numbering;
        System s;
        s.entries = num.entry_count;
        s.F.resize(static_cast<std::size_t>(num.unknown_count));
        s.H.resize(static_cast<std::size_t>(num.entry_count));
        const auto unknown = [&](std::size_t cell, SetId set, int i) {
            switch (set.kind) {
            case SetKind::IN:
                return num.in_global[cell][static_cast<std::size_t>(i)];
            case SetKind::OUT:
                return num.out_global[cell][static_cast<std::size_t>(i)];
            default:
                return num.private_first[cell][static_cast<std::size_t>(set.index)] + i;
            }
        };
        for (std::size_t u = 0; u < b.ops.parts.size(); ++u) {
            if (!b.ops.parts[u]) {
                continue;
            }
            for (const Block& blk : b.ops.parts[u]->blocks) {
                if (blk.from.kind == SetKind::PRODUCT || blk.to.kind == SetKind::PRODUCT) {
                    continue;
                }
                const SparseBlock& sp = std::get<SparseBlock>(blk.payload);
                for (std::size_t k = 0; k < sp.vals.size(); ++k) {
                    Column& c = s.F[static_cast<std::size_t>(unknown(u, blk.from, sp.cols[k]))];
                    c.to.push_back(unknown(u, blk.to, sp.rows[k]));
                    c.value.push_back(sp.vals[k]);
                }
            }
        }
        const auto add_h = [&](const Triplets& t) {
            for (std::size_t k = 0; k < t.vals.size(); ++k) {
                Column& c = s.H[static_cast<std::size_t>(t.cols[k])];
                c.to.push_back(t.rows[k]);
                c.value.push_back(Colour{t.vals[k], t.vals[k], t.vals[k]});
            }
        };
        add_h(b.scene.handover);
        add_h(b.scene.table.G);
        const auto finish = [](Column& c) {
            Real run = 0.0;
            for (const Colour& v : c.value) {
                run += (v.x + v.y + v.z) / 3.0;
                c.cdf.push_back(run);
            }
            c.total = run;
        };
        for (Column& c : s.F) {
            finish(c);
        }
        for (Column& c : s.H) {
            finish(c);
        }
        return s;
    }

    struct Rng {
        std::uint64_t s;
        std::uint64_t next() {
            s += 0x9E3779B97F4A7C15ull;
            std::uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            return z ^ (z >> 31);
        }
        Real uniform() {
            return static_cast<Real>(next() >> 11) * (Real(1) / Real(9007199254740992));
        }
    };

    // Picks a target of the column by its mean-channel share; its channel ratio to that
    // share multiplies the weight.
    int pick(const Column& c, Rng& rng, Colour* weight) {
        const Real r = rng.uniform() * c.total;
        std::size_t k = static_cast<std::size_t>(
            std::upper_bound(c.cdf.begin(), c.cdf.end(), r) - c.cdf.begin());
        k = std::min(k, c.cdf.size() - 1);
        const Colour v = c.value[k];
        const Real mean = (v.x + v.y + v.z) / 3.0;
        *weight = Colour{weight->x * v.x / mean, weight->y * v.y / mean, weight->z * v.z / mean};
        return c.to[k];
    }

    struct Tally {
        // By batch, by unknown.
        std::vector<std::vector<Colour>> batch;
        long particles_a_batch = 0;
        long steps = 0;
    };

    Tally walk(const System& sys, const std::vector<Colour>& rhs, int batches,
               long particles_a_batch, std::uint64_t key) {
        const std::size_t N = rhs.size();
        std::vector<Real> cdf;
        std::vector<int> start;
        Real total = 0.0;
        for (std::size_t k = 0; k < N; ++k) {
            const Real m = (rhs[k].x + rhs[k].y + rhs[k].z) / 3.0;
            if (m > 0.0) {
                total += m;
                cdf.push_back(total);
                start.push_back(static_cast<int>(k));
            }
        }
        Tally t;
        t.batch.assign(static_cast<std::size_t>(batches), std::vector<Colour>(N));
        t.particles_a_batch = particles_a_batch;
        long steps = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : steps)
        for (int bt = 0; bt < batches; ++bt) {
            Rng rng{key * 1000003ull + static_cast<std::uint64_t>(bt) * 7919ull + 1};
            std::vector<Colour>& tally = t.batch[static_cast<std::size_t>(bt)];
            for (long p = 0; p < particles_a_batch; ++p) {
                const Real r = rng.uniform() * total;
                std::size_t k = static_cast<std::size_t>(
                    std::upper_bound(cdf.begin(), cdf.end(), r) - cdf.begin());
                k = std::min(k, cdf.size() - 1);
                int at = start[k];
                const Real share = (k == 0 ? cdf[0] : cdf[k] - cdf[k - 1]) / total;
                Colour w = (Real(1) / share) * rhs[static_cast<std::size_t>(at)];
                tally[static_cast<std::size_t>(at)] = tally[static_cast<std::size_t>(at)] + w;
                for (;;) {
                    int source = at;
                    if (at < sys.entries) {
                        // An out-entry: the hand-over and the table to an in-entry.
                        const Column& h = sys.H[static_cast<std::size_t>(at)];
                        if (h.cdf.empty() || rng.uniform() >= h.total) {
                            break;
                        }
                        Colour same{1.0, 1.0, 1.0};
                        source = pick(h, rng, &same);
                        ++steps;
                    }
                    const Column& f = sys.F[static_cast<std::size_t>(source)];
                    if (f.cdf.empty() || rng.uniform() >= f.total) {
                        break;
                    }
                    at = pick(f, rng, &w);
                    ++steps;
                    tally[static_cast<std::size_t>(at)] = tally[static_cast<std::size_t>(at)] + w;
                }
            }
        }
        t.steps = steps;
        return t;
    }

    // The mean and the standard error of the mean of a quantity over batches.
    struct Estimate {
        Real mean = 0.0, error = 0.0;
    };
    Estimate estimate(const std::vector<Real>& v, long particles_a_batch) {
        const Real n = static_cast<Real>(v.size());
        Real mean = 0.0;
        for (const Real x : v) {
            mean += x;
        }
        mean /= n;
        Real var = 0.0;
        for (const Real x : v) {
            var += (x - mean) * (x - mean);
        }
        var /= (n - 1.0);
        const Real per = static_cast<Real>(particles_a_batch);
        return {mean / per, std::sqrt(var / n) / per};
    }

    // u against the tally, by entry and by blocks (a cell's face).
    void compare_with_walk(const std::string& name, const Built& b, const FieldSolution& f,
                           const std::vector<Colour>& S_given,
                           const std::vector<Colour>& laid_in, int batches,
                           long particles_a_batch) {
        const System sys = system_of(b);
        // The right-hand side S + F laid_in, by the system's own columns.
        std::vector<Colour> S = S_given;
        for (std::size_t j = 0; j < laid_in.size(); ++j) {
            const Column& c = sys.F[j];
            for (std::size_t k = 0; k < c.to.size(); ++k) {
                S[static_cast<std::size_t>(c.to[k])] = S[static_cast<std::size_t>(c.to[k])] +
                                                       c.value[k] * laid_in[j];
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        const Tally t = walk(sys, S, batches, particles_a_batch, 11);
        const EntryNumbering& num = b.scene.numbering;
        const std::size_t N = S.size();
        // By entry (out-entries and private unknowns): the channel-mean.
        long resolved = 0, beyond3 = 0, unresolved = 0;
        Real worst_entry = 0.0;
        for (std::size_t k = 0; k < N; ++k) {
            if (static_cast<int>(k) < num.entry_count && b.scene.faces.entry_side(static_cast<int>(k)) != SIDE_OUT) {
                continue;
            }
            for (int ch = 0; ch < 3; ++ch) {
                std::vector<Real> v;
                int nonzero = 0;
                for (const auto& bt : t.batch) {
                    v.push_back(bt[k][ch]);
                    nonzero += bt[k][ch] != 0.0 ? 1 : 0;
                }
                if (nonzero * 2 < batches) {
                    ++unresolved;
                    continue;
                }
                const Estimate e = estimate(v, t.particles_a_batch);
                const Real z = (f.u[k][ch] - e.mean) / e.error;
                ++resolved;
                beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
                worst_entry = std::max(worst_entry, std::fabs(z));
            }
        }
        // Blocks: the out-entries of one face of one cell, and each private set.
        struct Block3 {
            std::string name;
            std::vector<std::size_t> unknowns;
        };
        std::vector<Block3> blocks;
        for (std::size_t c = 0; c < b.cells.size(); ++c) {
            if (!b.ops.parts[c]) {
                continue;
            }
            const CellEntries& e = b.scene.cell_entries[c];
            std::map<int, Block3> by_face;
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                Block3& blk = by_face[e.pieces[p].face];
                blk.name = "cell " + std::to_string(c) + " face " + std::to_string(e.pieces[p].face);
                for (int k = 0; k < e.out_group[p].count; ++k) {
                    blk.unknowns.push_back(static_cast<std::size_t>(
                        num.out_global[c][static_cast<std::size_t>(e.out_group[p].first + k)]));
                }
            }
            for (auto& [face, blk] : by_face) {
                blocks.push_back(blk);
            }
            for (std::size_t s = 0; s < b.ops.parts[c]->sets.size(); ++s) {
                Block3 blk;
                blk.name = "cell " + std::to_string(c) + " private set " + std::to_string(s);
                for (int i = 0; i < b.ops.parts[c]->sets[s].count; ++i) {
                    blk.unknowns.push_back(static_cast<std::size_t>(num.private_first[c][s] + i));
                }
                blocks.push_back(blk);
            }
        }
        Real worst_block = 0.0, worst_relative = 0.0, z_sum = 0.0;
        std::string worst_name;
        long compared = 0, tiny = 0;
        for (const Block3& blk : blocks) {
            for (int ch = 0; ch < 3; ++ch) {
                Real mine = 0.0;
                std::vector<Real> v(t.batch.size(), 0.0);
                for (const std::size_t k : blk.unknowns) {
                    mine += f.u[k][ch];
                    for (std::size_t bt = 0; bt < t.batch.size(); ++bt) {
                        v[bt] += t.batch[bt][k][ch];
                    }
                }
                const Estimate e = estimate(v, t.particles_a_batch);
                if (e.error == 0.0) {
                    ++tiny;
                    continue;
                }
                const Real z = (mine - e.mean) / e.error;
                ++compared;
                z_sum += z;
                if (std::fabs(z) > worst_block) {
                    worst_block = std::fabs(z);
                    worst_name = blk.name + " channel " + std::to_string(ch);
                }
                worst_relative = std::max(worst_relative, std::fabs(mine - e.mean) / mine);
            }
        }
        std::printf("    walk %s: %d batches of %ld particles, %.3g steps, %.1f s; entries: %ld "
                    "channel values compared (%ld too rarely visited), %ld beyond 3 standard "
                    "errors, worst %.2f; blocks: %ld compared, worst %.2f standard errors (%s), "
                    "mean z %.2f, worst relative difference %.2e\n",
                    name.c_str(), batches, particles_a_batch, static_cast<Real>(t.steps),
                    seconds_since(t0), resolved, unresolved, beyond3, worst_entry, compared,
                    worst_block, worst_name.c_str(), z_sum / static_cast<Real>(std::max<long>(compared, 1)),
                    worst_relative);
        expect(compared > 0 && worst_block <= 4.5,
               name + ": every block of the solve within 4.5 standard errors of the walk");
        expect(resolved > 0 && static_cast<Real>(beyond3) <= 0.02 * static_cast<Real>(resolved),
               name + ": entries beyond 3 standard errors at most 2% of those compared");
        (void)tiny;
    }

    // ---- scenes ----
    ArrangementCounts room_counts(int n, int K, int l) {
        ArrangementCounts c;
        c.n = n;
        c.K = K;
        c.passage = {l, l, 64, 1};
        return c;
    }

    const Colour PANEL_L{12.0, 11.0, 9.5};

    // The room with a glossy floor, a scattering box and a glass ball standing on it.
    std::vector<UnifiedCell> mixed_room(const ArrangementCounts& c) {
        const Arrangement a = make_arrangement("room", 8, 8, c);
        std::vector<UnifiedCell> cells = cells_of(a);
        HandmadeCell floor_cell = glossy_slab({2.2, 0.1, 2.6}, c.n, c.K, 3, {0.40, 0.36, 0.32},
                                              {0.15, 0.15, 0.15}, 50.0, c.passage);
        floor_cell.cell.placement.origin = {2.0, -0.1, 2.5};
        cells[0] = floor_cell.cell;
        HandmadeCell fog = scattering_box({0.5, 0.4, 0.5}, c.n, c.K, 2.0, {0.8, 0.8, 0.8});
        fog.cell.placement.origin = {1.0, 0.4, 1.2};
        cells.push_back(fog.cell);
        HandmadeCell ball = glass_ball({0.5, 0.5, 0.5}, c.n, c.K, 0.4, 1.5);
        ball.cell.placement.origin = {3.0, 0.5, 3.0};
        cells.push_back(ball.cell);
        return cells;
    }

    FieldBuildCounts build_counts(int l, std::uint64_t stream) {
        FieldBuildCounts f;
        f.l_p = l;
        f.l_d = l;
        f.max_events = 64;
        f.stream = stream;
        return f;
    }

    // (1), (2), (3) on one scene.
    void check_scene(const std::string& name, const Built& b, const LampSide& lamp,
                     bool with_walk) {
        const std::vector<Colour>& S = lamp.S;
        const std::vector<Colour>& laid = lamp.laid_in;
        std::printf("%s: %zu cells, %d entries, %d unknowns\n", name.c_str(), b.cells.size(),
                    b.scene.numbering.entry_count, b.scene.numbering.unknown_count);
        const auto t0 = std::chrono::steady_clock::now();
        const FieldSolution plain = run(b, S, COARSE_NONE, laid);
        const Real t_plain = seconds_since(t0);
        const auto t1 = std::chrono::steady_clock::now();
        const FieldSolution two = run(b, S, COARSE_BY_COUNTS, laid);
        const Real t_two = seconds_since(t1);
        print_counts("plain", plain);
        print_counts("two-level (counts)", two);
        const FieldSolution face = run(b, S, COARSE_FACE, laid);
        print_counts("two-level (face parts)", face);
        const Real d_two = relative_difference(plain.u, two.u);
        const Real d_face = relative_difference(plain.u, face.u);
        const Real d_xu = relative_difference(plain.xu, two.xu);
        std::printf("    plain %.2f s, two-level %.2f s; |two - plain| / sum %.2e (xu %.2e), face "
                    "parts %.2e\n", t_plain, t_two, d_two, d_xu, d_face);
        expect(d_two <= numerics().check_two_level && d_face <= numerics().check_two_level &&
                   d_xu <= numerics().check_two_level,
               name + ": the two-level iteration equals the plain one");
        expect(two.t_applications < plain.t_applications,
               name + ": the two-level iteration takes fewer applications of T");
        check_ledger(name + " plain", plain);
        check_ledger(name + " two-level", two);
        check_total(name, lamp.ledger, two);
        if (with_walk) {
            compare_with_walk(name, b, two, S, laid, 40, 1000000);
        }
    }

    // ---- (1) stacked boxes with private unknowns, SPARSE / APPLY / mixed ----
    std::unique_ptr<Built> stack(bool lower_apply, bool upper_apply,
                                 std::vector<std::shared_ptr<int>>* counters = nullptr) {
        std::vector<UnifiedCell> cells;
        const int K = 2;
        cells.push_back(box_cell({1.0, 1.0, 1.0}, 2, K, {0.0, 0.0, 0.0},
                                 [=](const CellEntries& e) { return toy_part(e, K, lower_apply); }));
        cells.push_back(box_cell({1.0, 1.0, 1.0}, 2, K, {0.0, 2.0, 0.0},
                                 [=](const CellEntries& e) { return toy_part(e, K, upper_apply); }));
        if (counters) {
            // Callbacks on the lower box: before the solve it takes its right-hand sides,
            // after it its out-field, its in-field and its private solutions.
            auto pre = std::make_shared<int>(0), post = std::make_shared<int>(0);
            counters->push_back(pre);
            counters->push_back(post);
            Callback before;
            before.when = CallbackWhen::BEFORE_SOLVE;
            before.takes = {CallbackTakes::RIGHT_HAND_SIDES};
            before.products = {"rhs_a"};
            before.run = [pre](CellVectors& v) {
                ++*pre;
                Colour s{};
                for (const Colour& c : v.right_hand_sides[0]) {
                    s = s + c;
                }
                (*v.products)["rhs_a"] = {s};
            };
            cells[0].callbacks.add("before", before);
            Callback after;
            after.when = CallbackWhen::AFTER_SOLVE;
            after.takes = {CallbackTakes::OUT_FIELD, CallbackTakes::IN_FIELD,
                           CallbackTakes::PRIVATE_SOLUTIONS};
            after.products = {"out_sum", "in_sum", "b_values"};
            after.run = [post](CellVectors& v) {
                ++*post;
                Colour o{}, i{};
                for (const Colour& c : v.out_field) {
                    o = o + c;
                }
                for (const Colour& c : v.in_field) {
                    i = i + c;
                }
                (*v.products)["out_sum"] = {o};
                (*v.products)["in_sum"] = {i};
                (*v.products)["b_values"] =
                    std::vector<Colour>(v.private_solutions[1].begin(), v.private_solutions[1].end());
            };
            cells[0].callbacks.add("after", after);
        }
        return build(std::move(cells), FieldBuildCounts{});
    }

    void check_boundary_moment() {
        std::vector<UnifiedCell> cells;
        cells.push_back(box_cell({1, 1, 1}, 1, 3, {}, [](const CellEntries& e) {
            return kept_part(e, 3, 1, {1, 1, 1}, false);
        }));
        const auto b = build(std::move(cells), FieldBuildCounts{});
        const auto& f = b->scene.faces;
        const int out = f.entry(0, SIDE_OUT, 4), in = f.entry(0, SIDE_IN, 4);
        const std::size_t n = static_cast<std::size_t>(f.entry_count());
        EmptyTable t;
        t.retained.assign(n, 1);
        t.retained[out] = Real(0.5);
        t.lines_moment.resize(n);
        t.sink_moment.resize(n);
        t.lost_moment.resize(n);
        t.sink.assign(n, 1);
        t.lost.assign(n, 0);
        t.sink[out] = t.lost[out] = Real(0.25);
        t.G.rows = {in};
        t.G.cols = {out};
        t.G.vals = {Real(0.5)};
        // Raw moments sum to -1/32. The conditional centroid adds +1/32
        // distributed by target probability. Result: +1/64, -3/128, +1/128.
        t.lines_moment[out][2] = Real(1.0 / 32);
        t.sink_moment[out][2] = Real(-1.0 / 32);
        t.M.resize(1);
        std::vector<std::array<Real, 3>> flux(n);
        for (int k = 0; k < 9; ++k) {
            const int o = f.entry(0, SIDE_OUT, k);
            const Real v = f.measure(o) * t.retained[o] * (1 + k % 3);
            flux[o] = {v, 2 * v, 3 * v};
        }
        BoundaryCorrection edge;
        const auto deposited = second_order_correction(f, t, flux, nullptr, &edge);
        bool ok = true;
        for (int ch = 0; ch < 3; ++ch) {
            const double q = f.measure(out) * 0.5 * (ch + 1) * 3 / 128;
            ok = ok && std::abs(deposited[in][ch] - 2 * q) < 1e-10 &&
                 std::abs(edge.sink[ch] + 3 * q) < 1e-10 && std::abs(edge.lost[ch] - q) < 1e-10;
        }
        expect(ok, "conditional moment closes across deposited, escaped and lost flux in each channel");
    }

    void check_first_budget() {
        FieldPart p;
        const SetId in{SetKind::IN, 0}, out{SetKind::OUT, 0}, priv{SetKind::PRIVATE, 0};
        p.blocks.push_back(make_block(in, out, {{0, 0, {0.25, 0.25, 0.5}}}, 1, false, Arrival::KEPT));
        p.blocks.push_back(make_block(in, priv, {{0, 0, {0.5, 0.25, 0.25}}}, 1, false));
        const auto valid = [&](Colour v) {
            p.first_rays.emplace(1, v);
            try {
                check_first_rays(p, 1);
                return true;
            } catch (const std::invalid_argument&) {
                return false;
            }
        };
        expect(valid({0.25, 0.5, 0.25}) && !valid({0.25, 0.5, 0.5}) && !valid({0, -0.01, 0}) &&
               !valid({0, 0, std::numeric_limits<Real>::quiet_NaN()}) &&
               !valid({std::numeric_limits<Real>::infinity(), 0, 0}),
               "first rays: reject excess in one channel, negative and nonfinite");
    }

    void check_first_event() {
        // No PASS; the first event has an RB ray, then half of its light
        // lands back in the same cell. Missing G support must not enter RB.
        const Colour mass{0.25, 0.5, 0.75};
        auto cell = box_cell({1, 1, 1}, 1, 1, {}, [=](const CellEntries& e) {
            FieldPart part = kept_part(e, 1, 1, {}, false);
            part.sets.push_back({"landing", 1, 1});
            part.first_rays.emplace(static_cast<std::size_t>(e.in_count()), mass);
            return part;
        });
        cell.declaration.gives = Gives::BOTH;
        cell.rays = mirror_slab({1, 1, 1}, 1, 1, 0, {1, 0, 1}).cell.rays;
        cell.rays.answer = [](const Line& l, Receiver& row) {
            Answer a;
            a.kind = Answer::Kind::EVENT;
            const bool first = l.start == Line::Start::ENTER;
            a.lines = first ? 1 : 0;
            row.add({{SetKind::PRIVATE, 0}, 0}, (first ? 0.125 : 0.5) * l.weight);
            return a;
        };
        cell.rays.line = [](const Handle&, int, Vec2) {
            LineDraw d;
            d.origin = {0.5, 0.5, 0.5};
            d.direction = {0, 0, 1};
            d.weight = {0.25, 0, 0.5};
            return d;
        };
        auto b = build({cell}, FieldBuildCounts{});
        KeptCounts k;
        k.l_p = k.l_d = 1;
        k.max_steps = k.max_events = 8;
        k.event_share = 0;
        KeptLedger ledger;
        const auto rel = exit_relation(*b->carrier, b->scene, b->ops, {1}, k, &ledger);
        bool ok = !b->scene.numbering.in_global[0].empty();
        for (const int in : b->scene.numbering.in_global[0]) {
            Colour landed{};
            for (int j = rel.row_start[in]; j < rel.row_start[in + 1]; ++j) {
                ok = ok && rel.row_out[j] == b->scene.numbering.private_first[0][0];
                landed = landed + rel.row_weight[j];
            }
            const auto same = [](Colour a, Colour b) {
                const Colour d = a - b;
                return std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)}) < numerics().check_same_values;
            };
            ok = ok && same(rel.kept[in], mass) && same(landed, {0.125, 0, 0.375}) &&
                 same(ledger.unresolved[in], {0, 0.5, 0}) && same(ledger.absorbed[in], landed) &&
                 same(rel.lost[in], mass - landed);
        }
        expect(ok, "first-event rays: second-event row once, absorption and missing channel separate");
        for (const auto format : {BlockFormat::DENSE, BlockFormat::LOW_RANK}) {
            StorageMode mode;
            mode.format = format;
            const auto p = convert_field_part(*b->ops.parts[0], b->scene.cell_entries[0], mode);
            expect(p.first_rays && p.first_rays->at(0).y == mass.y, "first rays: storage conversion retains R");
        }
    }

    void check_home_pass() {
        // Deliberately let the independent PASS miss one colour of the local
        // operator. Only that colour should land on the local OUT as field.
        for (int mode : {0, 1, 2}) {
            const Colour mass = mode == 0 ? Colour{0.25, 0.5, 0.75} : Colour{};
            auto cell = box_cell({1, 1, 1}, 1, 1, {}, [=](const CellEntries& e) {
                if (mode == 2) {
                    return FieldPart{};
                }
                FieldPart part = kept_part(e, 1, 1, mass, false);
                if (mode == 1) {
                    part.blocks.front() = make_block({SetKind::IN, 0}, {SetKind::OUT, 0}, {},
                                                     e.in_count(), false, Arrival::KEPT);
                }
                return part;
            });
            cell.declaration.gives = Gives::BOTH;
            cell.rays = mirror_slab({1, 1, 1}, 1, 1, 0, {1, 0, 1}).cell.rays;
            auto b = build({cell}, FieldBuildCounts{});
            KeptCounts k;
            k.l_p = k.l_d = 1;
            k.max_steps = k.max_events = 8;
            k.event_share = 0;
            KeptLedger ledger;
            const auto rel = exit_relation(*b->carrier, b->scene, b->ops, {1}, k, &ledger);
            const auto& e = b->scene.cell_entries[0];
            bool found = false, ok = !b->ops.built[0] && rel.chosen(0);
            for (std::size_t i = 0; i < e.pieces.size(); ++i) {
                if (e.pieces[i].face != 0) {
                    continue;
                }
                found = true;
                const auto& num = b->scene.numbering;
                const auto in = static_cast<std::size_t>(num.in_global[0][e.in_group[i].first]);
                const int out = num.out_global[0][e.out_group[i].first];
                Colour landed{}, crossed{};
                for (int j = rel.row_start[in]; j < rel.row_start[in + 1]; ++j) {
                    ok = ok && rel.row_out[j] == out;
                    landed = landed + rel.row_weight[j];
                }
                for (int j = rel.cross_start[in]; j < rel.cross_start[in + 1]; ++j) {
                    crossed = crossed + rel.cross_weight[j];
                }
                const auto same = [](Colour a, Colour b) {
                    const Colour d = a - b;
                    return std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)}) < numerics().check_same_values;
                };
                ok = ok && same(rel.kept[in], mass) && same(landed, {0, mass.y, 0}) &&
                     same(crossed, {mass.x, 0, mass.z}) && same(rel.lost[in], crossed) &&
                     same(ledger.dropped[in], Colour{1, 1, 1} - mass);
            }
            expect(found && ok, std::string("home KEPT: ") + (mode == 0 ? "missing green uses local OUT, RB resume" :
                   mode == 1 ? "empty block suppresses PASS" : "omitted block suppresses PASS"));
        }
    }

    void check_dark_prolongation() {
        auto cell = box_cell({1, 1, 1}, 1, 1, {}, [](const CellEntries& e) {
            FieldPart part = kept_part(e, 1, 1, {}, false);
            part.sets.push_back({"isolated", 2, 1});
            const SetId p{SetKind::PRIVATE, 0};
            part.blocks.push_back(make_block(p, p, {{0, 0, {0.5, 0.5, 0.5}},
                                                     {1, 1, {0.5, 0.5, 0.5}}}, 2, false));
            return part;
        });
        const auto b = build({cell}, FieldBuildCounts{});
        const auto& num = b->scene.numbering;
        std::vector<Colour> source(static_cast<std::size_t>(num.unknown_count));
        const std::size_t i = static_cast<std::size_t>(num.private_first[0][0]);
        source[i] = {1, 1, 1};
        const auto f = run(*b, source, COARSE_FACE);
        expect(f.corrections > 0 && f.dark[i + 1] && f.u[i + 1].x == 0 &&
               std::abs(f.u[i].x - 2) < numerics().check_same_values,
               "coarse prolongation never feeds an unreachable member of a lit private set");
    }

    // Synthetic relation: replace the sender's KEPT column and deposit all of
    // it on an IN of a field-only receiver. That IN must not become an OUT.
    void check_relation_in() {
        const Colour unit{1, 1, 1}, half{0.5, 0.5, 0.5};
        for (bool apply : {false, true}) {
            std::vector<UnifiedCell> cells;
            cells.push_back(box_cell({1, 1, 1}, 1, 1, {0, 0, 0}, [=](const CellEntries& e) {
                return kept_part(e, 1, 1, unit, false);
            }));
            cells.push_back(box_cell({1, 1, 1}, 1, 1, {0, 4, 0}, [=](const CellEntries& e) {
                return kept_part(e, 1, 1, half, apply);
            }));
            cells[1].declaration.gives = Gives::FIELD_ONLY;
            const auto b = build(std::move(cells), FieldBuildCounts{});
            const auto& n = b->scene.numbering;
            const int sender = n.in_global[0][0], receiver = n.in_global[1][0];
            const std::size_t N = static_cast<std::size_t>(n.unknown_count);
            std::vector<Colour> source(N), laid(N), kept(N), lost(N);
            kept[sender] = laid[sender] = unit;
            const auto rel = make_relation(n.entry_count, n.unknown_count, {{sender, receiver, unit}},
                                           kept, lost, {1, 0}, {});
            for (const int coarse : {COARSE_NONE, COARSE_FACE}) {
                SolveOptions o;
                o.max_rounds = 100;
                o.coarse_block = coarse;
                const auto f = solve(b->cells, b->ops, b->scene, source, laid, o, &rel);
                const auto close = [](Colour x, Colour y) { return length(x - y) < 1e-10; };
                const auto& l = f.ledger;
                expect(close(f.in_field[receiver], unit) && close(f.u[receiver], {}) &&
                           close(f.xu[receiver], {}) && close(f.u[n.out_global[1][0]], half) &&
                           close(f.u[n.out_global[0][0]], {}) && close(l.relation_in, unit) &&
                           close(l.taken, half) && close(l.sink, half) && close(l.lost_by_lines, {}) &&
                           close(l.residual, {}),
                       std::string("relation to FIELD_ONLY IN: ") + (apply ? "APPLY" : "SPARSE") +
                           (coarse == COARSE_NONE ? " plain" : " coarse"));
                if (!apply && coarse == COARSE_NONE) {
                    const auto exits = n.out_global[0].size();
                    const int g = n.out_global[0][0];
                    auto trial = f;
                    auto& products = trial.products[0];
                    const auto put = [&](const char* name, Real amount) {
                        products[name].assign(exits, Colour{});
                        products[name][0] = amount * unit;
                    };
                    put(product::CORRECTION_OUT, 7);
                    put(product::CORRECTION_OUT_PRIVATE, 2);
                    auto split = rel;
                    StageCost work;
                    const auto run = [&] {
                        return corrected_solution(b->cells, b->ops, b->scene, source, laid, o, &split, trial, 1, &work);
                    };
                    bool rejected = false;
                    try { (void)run(); } catch (const std::invalid_argument&) { rejected = true; }
                    expect(rejected, "chosen exit without unaffected component is ambiguous");
                    put(product::CORRECTION_OUT_OTHER, 1);
                    for (Real scale : {Real(0), Real(0.25), Real(1)}) {
                        split.exit_scale.assign(N, 1);
                        split.exit_scale[g] = scale;
                        expect(close(run().u[g], (1 + 2 * scale) * unit),
                               "keep mixed, replace KEPT and scale only private exit: " + std::to_string(scale));
                    }
                    put(product::CORRECTION_OUT_OTHER, -3);
                    const auto fallback = run();
                    expect(close(fallback.u[g], {}) && close(fallback.ledger.correction, {}) && work.rounds > 0 &&
                               work.note.find("0/1 corrections accepted") != std::string::npos,
                           "reject negative trial with its ledger, keep its work");
                    products[product::CORRECTION_OUT].pop_back();
                    rejected = false;
                    try { (void)run(); } catch (const std::invalid_argument&) { rejected = true; }
                    expect(rejected, "wrong exit count is rejected");
                }
            }
        }
    }

    void check_stack() {
        std::printf("two boxes of private unknowns touching, SPARSE, APPLY and mixed forms\n");
        std::vector<std::shared_ptr<int>> counters;
        const std::unique_ptr<Built> sparse = stack(false, false, &counters);
        // The lit face: the lower box's face 3 (+y) is the shared one; light face 2.
        const std::vector<Colour> S = [&] {
            std::vector<Colour> s = lit(*sparse, 0, 4, {5.0, 4.0, 3.0});
            // And a right-hand side on a private unknown of the upper box.
            s[static_cast<std::size_t>(sparse->scene.numbering.private_first[1][1])] = {0.3, 0.2, 0.1};
            return s;
        }();
        const FieldSolution plain = run(*sparse, S, COARSE_NONE);
        const FieldSolution two = run(*sparse, S, COARSE_BY_COUNTS);
        const FieldSolution face = run(*sparse, S, COARSE_FACE);
        const FieldSolution fine = run(*sparse, S, 1);
        print_counts("SPARSE plain", plain);
        print_counts("SPARSE counts", two);
        print_counts("SPARSE face", face);
        print_counts("SPARSE b = 1", fine);
        expect(relative_difference(plain.u, two.u) <= numerics().check_two_level &&
                   relative_difference(plain.u, face.u) <= numerics().check_two_level &&
                   relative_difference(plain.u, fine.u) <= numerics().check_two_level,
               "SPARSE boxes: two-level (counts, face parts, one unknown a piece) equals plain");
        check_ledger("stack plain", plain);
        check_ledger("stack two-level", two);
        // The callbacks ran once each, with the vectors they declared.
        {
            const EntryNumbering& num = sparse->scene.numbering;
            // Four solves ran: plain, counts, face, b = 1: each ran each callback once.
            expect(*counters[0] == 4 && *counters[1] == 4,
                   "BEFORE and AFTER callbacks run once a solve (" +
                       std::to_string(*counters[0]) + ", " + std::to_string(*counters[1]) +
                       " in four solves)");
            Colour rhs_a{}, o{}, i{};
            for (int j = 0; j < 3; ++j) {
                rhs_a = rhs_a + S[static_cast<std::size_t>(num.private_first[0][0] + j)];
            }
            for (const int g : num.out_global[0]) {
                o = o + two.u[static_cast<std::size_t>(g)];
            }
            for (const int g : num.in_global[0]) {
                i = i + two.in_field[static_cast<std::size_t>(g)];
            }
            const auto& pr = two.products[0];
            const std::vector<Colour>& b = pr.at("b_values");
            bool same = pr.at("rhs_a")[0].x == rhs_a.x && pr.at("out_sum")[0].x == o.x &&
                        pr.at("in_sum")[0].x == i.x && b.size() == 2 &&
                        b[0].x == two.u[static_cast<std::size_t>(num.private_first[0][1])].x &&
                        b[1].z == two.u[static_cast<std::size_t>(num.private_first[0][1] + 1)].z;
            expect(same, "the callbacks' products are the vectors they were given, by name");
        }
        // The APPLY forms.
        for (const int mode : {1, 2, 3}) {
            const bool lower = mode & 1, upper = mode & 2;
            const std::unique_ptr<Built> mixed = stack(lower, upper);
            const FieldSolution p = run(*mixed, S, COARSE_NONE);
            const FieldSolution t = run(*mixed, S, COARSE_BY_COUNTS);
            const FieldSolution f = run(*mixed, S, 1);
            const std::string what = std::string(lower && upper ? "both APPLY" : lower ? "lower APPLY"
                                                                                       : "upper APPLY");
            print_counts((what + " plain").c_str(), p);
            print_counts((what + " counts").c_str(), t);
            print_counts((what + " b = 1").c_str(), f);
            const Real d_pt = relative_difference(p.u, t.u), d_pf = relative_difference(p.u, f.u);
            const Real d_sparse = relative_difference(plain.u, t.u);
            const Real d_sparse_x = relative_difference(plain.xu, t.xu);
            std::printf("    %s: |two - plain| %.2e, |b=1 - plain| %.2e, |APPLY two - SPARSE plain| "
                        "%.2e (xu %.2e)\n", what.c_str(), d_pt, d_pf, d_sparse, d_sparse_x);
            expect(d_pt <= numerics().check_two_level && d_pf <= numerics().check_two_level,
                   what + ": the two-level iteration (the APPLY rule) equals the plain one");
            expect(d_sparse <= numerics().check_two_level && d_sparse_x <= numerics().check_two_level,
                   what + ": the solution is the SPARSE form's");
            expect(t.rounds == two.rounds,
                   what + ": the same rounds as the SPARSE form (" + std::to_string(t.rounds) +
                       " and " + std::to_string(two.rounds) + ")");
            check_ledger(what, t);
        }
    }

    // The room's ten boxes with the toy operator on each (every face reflects with the
    // toy's colour, private unknowns inside): slow to converge, so that the coarse level
    // matters. `apply_of(u)`: whether cell u's blocks are APPLY blocks.
    std::unique_ptr<Built> toy_room(const std::function<bool(std::size_t)>& apply_of) {
        const Arrangement a = make_arrangement("room", 8, 8, room_counts(4, 2, 2));
        std::vector<UnifiedCell> cells = cells_of(a);
        for (std::size_t u = 0; u < cells.size(); ++u) {
            const int K = cells[u].geometry.K;
            const bool as_apply = apply_of(u);
            cells[u].rays = RayPart{};
            cells[u].callbacks.express = [K, as_apply](const CellEntries& e) {
                return toy_part(e, K, as_apply);
            };
        }
        return build(std::move(cells), FieldBuildCounts{});
    }

    void check_toy_room() {
        std::printf("the room's ten boxes with the toy operator (SPARSE, APPLY, alternating)\n");
        const std::unique_ptr<Built> sparse = toy_room([](std::size_t) { return false; });
        // The lamp side's own right-hand side: the toy cells have no ray part, so the
        // lines that reach them are laid on their in-entries (laid_in).
        const LampSide lamp = lamp_of(*sparse, 200000, 3);
        const std::vector<Colour>& S = lamp.S;
        const std::vector<Colour>& laid = lamp.laid_in;
        const FieldSolution plain = run(*sparse, S, COARSE_NONE, laid);
        const FieldSolution two = run(*sparse, S, COARSE_BY_COUNTS, laid);
        const FieldSolution fine = run(*sparse, S, 1, laid);
        {
            Colour l{};
            for (const Colour& c : laid) {
                l = l + c;
            }
            std::printf("    lamp side: S power %.5g, laid_in power %.5g (of emitted %.5g)\n",
                        (lamp.ledger.s_power().x + lamp.ledger.s_power().y + lamp.ledger.s_power().z) / 3.0,
                        (l.x + l.y + l.z) / 3.0,
                        (lamp.ledger.emitted.x + lamp.ledger.emitted.y + lamp.ledger.emitted.z) / 3.0);
        }
        print_counts("SPARSE plain", plain);
        print_counts("SPARSE counts", two);
        print_counts("SPARSE b = 1", fine);
        expect(relative_difference(plain.u, two.u) <= numerics().check_two_level &&
                   relative_difference(plain.u, fine.u) <= numerics().check_two_level &&
                   fine.t_applications < plain.t_applications,
               "toy room, SPARSE: two-level equals plain and takes fewer applications of T");
        check_total("toy room", lamp.ledger, two);
        compare_with_walk("toy room", *sparse, two, S, laid, 40, 200000);
        const std::vector<std::pair<std::string, std::function<bool(std::size_t)>>> forms = {
            {"all APPLY", [](std::size_t) { return true; }},
            {"alternating", [](std::size_t u) { return u % 2 == 0; }}};
        for (const auto& [name, which] : forms) {
            const std::unique_ptr<Built> mixed = toy_room(which);
            const FieldSolution p = run(*mixed, S, COARSE_NONE, laid);
            const FieldSolution t = run(*mixed, S, COARSE_BY_COUNTS, laid);
            const FieldSolution f = run(*mixed, S, 1, laid);
            print_counts((name + " plain").c_str(), p);
            print_counts((name + " counts").c_str(), t);
            print_counts((name + " b = 1").c_str(), f);
            const Real d_pt = relative_difference(p.u, t.u), d_pf = relative_difference(p.u, f.u);
            const Real d_sparse = relative_difference(plain.u, f.u);
            std::printf("    %s: |two - plain| %.2e, |b=1 - plain| %.2e, |APPLY b=1 - SPARSE plain| "
                        "%.2e; rounds %d against the SPARSE form's %d\n",
                        name.c_str(), d_pt, d_pf, d_sparse, f.rounds, fine.rounds);
            expect(d_pt <= numerics().check_two_level && d_pf <= numerics().check_two_level &&
                       f.t_applications < p.t_applications,
                   "toy room, " + name + ": the APPLY rule: two-level equals plain, fewer applications");
            expect(d_sparse <= numerics().check_two_level && f.rounds == fine.rounds,
                   "toy room, " + name + ": the solution and the rounds are the SPARSE form's");
            check_ledger("toy room " + name, f);
            check_total("toy room " + name, lamp.ledger, f);
        }
    }

    // ---- (4) the room built three ways ----
    // The face blocks of a solution: the sum of u over the out-entries of a cell's face.
    std::map<std::pair<int, int>, Colour> face_blocks(const Built& b, const FieldSolution& f) {
        std::map<std::pair<int, int>, Colour> m;
        for (std::size_t c = 0; c < b.cells.size(); ++c) {
            const CellEntries& e = b.scene.cell_entries[c];
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                Colour& blk = m[{static_cast<int>(c), e.pieces[p].face}];
                for (int k = 0; k < e.out_group[p].count; ++k) {
                    blk = blk + f.u[static_cast<std::size_t>(b.scene.numbering.out_global[c]
                                       [static_cast<std::size_t>(e.out_group[p].first + k)])];
                }
            }
        }
        return m;
    }

    struct BlockGap {
        Real worst = 0.0;  // the largest relative difference of a block, a channel
        Real total = 0.0;  // the summed difference over the summed blocks
        Real signed_mean = 0.0;  // the signed total of the differences over the total
    };

    BlockGap block_gap(const Built& b, const FieldSolution& x, const FieldSolution& y) {
        const auto mx = face_blocks(b, x), my = face_blocks(b, y);
        BlockGap g;
        Real sum = 0.0, diff = 0.0, signed_diff = 0.0;
        for (const auto& [key, v] : mx) {
            const Colour w = my.at(key);
            for (int ch = 0; ch < 3; ++ch) {
                if (v[ch] > 0.0) {
                    g.worst = std::max(g.worst, std::fabs(v[ch] - w[ch]) / v[ch]);
                }
                sum += v[ch];
                diff += std::fabs(v[ch] - w[ch]);
                signed_diff += w[ch] - v[ch];
            }
        }
        g.total = diff / sum;
        g.signed_mean = signed_diff / sum;
        return g;
    }

    void check_three_ways() {
        std::printf("the room built as BOTH, FIELD_ONLY and RAYS_ONLY (n 4, K 2), each with its own "
                    "lamp side\n");
        const ArrangementCounts counts = room_counts(4, 2, 2);
        constexpr long LINES = 400000;
        struct Variant {
            std::unique_ptr<Built> built;
            LampSide lamp;
            FieldSolution own;   // with its own lamp side
            FieldSolution same;  // with the first variant's lamp side
        };
        const auto make = [&](const std::string& arrangement, int l, std::uint64_t stream,
                              std::uint64_t lamp_stream, bool rebind_tables = false) {
            Variant v;
            const Arrangement a = make_arrangement(arrangement, 8, 8, counts);
            v.built = build(cells_of(a), build_counts(l, stream));
            if (rebind_tables) {
                // The table ray part of a FIELD_ONLY cell holds the entries it was made
                // on (the arrangement's: a plain box's); made again on the assembly's
                // entries and the field part prepare_operators stored, it names them.
                for (std::size_t u = 0; u < v.built->cells.size(); ++u) {
                    UnifiedCell& cell = v.built->cells[u];
                    if (cell.declaration.gives == Gives::FIELD_ONLY) {
                        cell.rays = rays_from_field(cell, v.built->scene.cell_entries[u]);
                    }
                }
            }
            v.lamp = lamp_of(*v.built, LINES, lamp_stream);
            v.own = run(*v.built, v.lamp.S, COARSE_BY_COUNTS, v.lamp.laid_in);
            return v;
        };
        Variant both = make("room", 3, 1, 1);
        const Variant both_other_lamp = make("room", 3, 1, 2);
        Variant field = make("room_field_only", 3, 1, 1);
        Variant field_bound = make("room_field_only", 3, 1, 1, true);
        Variant rays3a = make("room_rays_only", 3, 1, 1);
        Variant rays3b = make("room_rays_only", 3, 2, 2);
        Variant rays6a = make("room_rays_only", 6, 1, 1);
        Variant rays6b = make("room_rays_only", 6, 2, 2);
        // The operators alone: every variant solved with BOTH's lamp side.
        for (Variant* v : {&both, &field, &rays3a, &rays3b, &rays6a, &rays6b}) {
            v->same = run(*v->built, both.lamp.S, COARSE_BY_COUNTS, both.lamp.laid_in);
        }
        const Real uf = relative_difference(both.same.u, field.same.u);
        const BlockGap bf = block_gap(*both.built, both.same, field.same);
        std::printf("    operators, one lamp side: BOTH against FIELD_ONLY: |u| %.2e, blocks worst "
                    "%.2e\n", uf, bf.worst);
        expect(uf <= numerics().check_same_values && bf.worst <= numerics().check_same_values,
               "BOTH equals FIELD_ONLY (one express) to rounding, on one right-hand side");
        const BlockGap r3 = block_gap(*both.built, both.same, rays3a.same);
        const BlockGap r3s = block_gap(*both.built, rays3a.same, rays3b.same);
        const BlockGap r6 = block_gap(*both.built, both.same, rays6a.same);
        const BlockGap r6s = block_gap(*both.built, rays6a.same, rays6b.same);
        std::printf("    RAYS_ONLY against BOTH on one lamp side, face blocks (worst block, summed, "
                    "signed mean):\n"
                    "      l 3 (key 1): %.2e %.2e %+.2e; builder against itself (key 1 vs 2): %.2e "
                    "%.2e %+.2e\n"
                    "      l 6 (key 1): %.2e %.2e %+.2e; builder against itself (key 1 vs 2): %.2e "
                    "%.2e %+.2e\n",
                    r3.worst, r3.total, r3.signed_mean, r3s.worst, r3s.total, r3s.signed_mean,
                    r6.worst, r6.total, r6.signed_mean, r6s.worst, r6s.total, r6s.signed_mean);
        expect(r3.total <= 3.0 * r3s.total && r6.total <= 3.0 * r6s.total,
               "RAYS_ONLY is within the builder's own scatter of BOTH at both counts");
        expect(r6.total < r3.total && r6s.total < r3s.total,
               "the difference falls as the builder's lines rise");
        // Each with its own lamp side: the whole difference, against the lamp side's own
        // scatter (BOTH with two keys of the lamp side).
        const BlockGap lamp_scatter = block_gap(*both.built, both.own, both_other_lamp.own);
        const BlockGap field_own = block_gap(*both.built, both.own, field_bound.own);
        const BlockGap field_plain_tables = block_gap(*both.built, both.own, field.own);
        const BlockGap rays_own = block_gap(*both.built, both.own, rays3a.own);
        const BlockGap rays6_own = block_gap(*both.built, both.own, rays6a.own);
        const BlockGap rays_scatter = block_gap(*both.built, rays3a.own, rays3b.own);
        const BlockGap rays6_scatter = block_gap(*both.built, rays6a.own, rays6b.own);
        std::printf("    each with its own lamp side (%ld lines), face blocks (worst block, summed, "
                    "signed mean):\n"
                    "      BOTH against BOTH at another lamp key (the lamp side's scatter): %.2e %.2e "
                    "%+.2e\n"
                    "      BOTH against FIELD_ONLY, table ray parts on the assembly's entries: %.2e "
                    "%.2e %+.2e\n"
                    "      BOTH against FIELD_ONLY as the arrangement makes it (table ray parts on "
                    "the plain boxes' entries; no bar, a fault of the arrangement): %.2e %.2e %+.2e\n"
                    "      BOTH against RAYS_ONLY l 3: %.2e %.2e %+.2e (RAYS_ONLY at two keys: %.2e "
                    "%.2e %+.2e)\n"
                    "      BOTH against RAYS_ONLY l 6: %.2e %.2e %+.2e (RAYS_ONLY at two keys: %.2e "
                    "%.2e %+.2e)\n",
                    LINES, lamp_scatter.worst, lamp_scatter.total, lamp_scatter.signed_mean,
                    field_own.worst, field_own.total, field_own.signed_mean,
                    field_plain_tables.worst, field_plain_tables.total,
                    field_plain_tables.signed_mean, rays_own.worst,
                    rays_own.total, rays_own.signed_mean, rays_scatter.worst, rays_scatter.total,
                    rays_scatter.signed_mean, rays6_own.worst, rays6_own.total,
                    rays6_own.signed_mean, rays6_scatter.worst, rays6_scatter.total,
                    rays6_scatter.signed_mean);
        expect(field_own.total <= 3.0 * lamp_scatter.total &&
                   rays_own.total <= 3.0 * (lamp_scatter.total + rays_scatter.total) &&
                   rays6_own.total <= 3.0 * (lamp_scatter.total + rays6_scatter.total),
               "each variant with its own lamp side is within the scatters of the lamp side and the builder");
        check_ledger("BOTH", both.own);
        check_total("BOTH", both.lamp.ledger, both.own);
        check_total("FIELD_ONLY", field_bound.lamp.ledger, field_bound.own);
        check_total("FIELD_ONLY as the arrangement makes it", field.lamp.ledger, field.own);
        check_total("RAYS_ONLY l 3", rays3a.lamp.ledger, rays3a.own);
    }

    // ---- (5) the product slab ----
    void check_product() {
        std::printf("the product slab: AFTER_SOLVE irradiance against xu\n");
        const ArrangementCounts counts = room_counts(4, 2, 2);
        const Arrangement a = make_arrangement("room", 8, 8, counts);
        std::vector<UnifiedCell> cells = cells_of(a);
        HandmadeCell floor_cell = diffuse_slab_with_product({2.2, 0.1, 2.6}, counts.n, counts.K, 3,
                                                           {0.60, 0.55, 0.50}, counts.passage);
        floor_cell.cell.placement.origin = {2.0, -0.1, 2.5};
        cells[0] = floor_cell.cell;
        const std::unique_ptr<Built> b = build(std::move(cells), build_counts(3, 1));
        const LampSide lamp = lamp_of(*b, 200000, 5);
        const FieldSolution f = run(*b, lamp.S, COARSE_BY_COUNTS, lamp.laid_in);
        check_total("product slab room", lamp.ledger, f);
        const std::vector<Colour>& E = f.products[0].at("irradiance");
        const CellEntries& e = b->scene.cell_entries[0];
        Real worst = 0.0, largest = 0.0;
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            Colour sum{};
            for (int k = 0; k < e.in_group[p].count; ++k) {
                sum = sum + f.xu[static_cast<std::size_t>(
                                b->scene.numbering.in_global[0][static_cast<std::size_t>(e.in_group[p].first + k)])];
            }
            const Colour direct = (1.0 / e.pieces[p].area) * sum;
            for (int ch = 0; ch < 3; ++ch) {
                worst = std::max(worst, std::fabs(E[p][ch] - direct[ch]));
                largest = std::max(largest, direct[ch]);
            }
        }
        std::printf("    %zu pieces, largest irradiance %.4g, worst |product - from xu| %.2e\n",
                    e.pieces.size(), largest, worst);
        expect(E.size() == e.pieces.size() && largest > 0.0 &&
                   worst <= numerics().check_same_values * largest,
               "the product slab's irradiance equals the one computed from xu directly");
        // A product a callback declares and does not make is refused.
        std::vector<UnifiedCell> two;
        two.push_back(box_cell({1.0, 1.0, 1.0}, 2, 2, {0.0, 0.0, 0.0},
                               [](const CellEntries& en) { return toy_part(en, 2, false); }));
        Callback lazy;
        lazy.when = CallbackWhen::AFTER_SOLVE;
        lazy.products = {"promised"};
        lazy.run = [](CellVectors&) {};
        two[0].callbacks.add("lazy", lazy);
        const std::unique_ptr<Built> c = build(std::move(two), FieldBuildCounts{});
        std::string said;
        try {
            run(*c, lit(*c, 0, 4, {1.0, 1.0, 1.0}), COARSE_NONE);
        } catch (const std::runtime_error& error) {
            said = error.what();
        }
        expect(said.find("promised") != std::string::npos,
               "a declared product that is not made is refused: " + said);
        // S on an in-entry is refused.
        std::vector<Colour> wrong(static_cast<std::size_t>(c->scene.numbering.unknown_count));
        wrong[static_cast<std::size_t>(c->scene.numbering.in_global[0][0])] = {1.0, 1.0, 1.0};
        said.clear();
        try {
            run(*c, wrong, COARSE_NONE);
        } catch (const std::invalid_argument& error) {
            said = error.what();
        }
        expect(!said.empty(), "S on an in-entry is refused: " + said);
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check_home_pass();
    check_first_budget();
    check_first_event();
    check_boundary_moment();
    check_relation_in();
    check_dark_prolongation();
    {
        const ArrangementCounts counts = room_counts(6, 2, 2);
        const Arrangement a = make_arrangement("room", 8, 8, counts);
        const std::unique_ptr<Built> b = build(cells_of(a), build_counts(3, 1));
        check_scene("room (n 6, K 2)", *b, lamp_of(*b, 400000, 1), true);
    }
    {
        const ArrangementCounts counts = room_counts(4, 2, 2);
        const Arrangement a = make_arrangement("mirror_wall", 8, 8, counts);
        const std::unique_ptr<Built> b = build(cells_of(a), build_counts(3, 1));
        check_scene("mirror_wall (n 4, K 2)", *b, lamp_of(*b, 400000, 1), true);
    }
    {
        const ArrangementCounts counts = room_counts(4, 2, 2);
        const std::unique_ptr<Built> b = build(mixed_room(counts), build_counts(3, 1));
        check_scene("room with a glossy floor, a scattering box and a glass ball (n 4, K 2)", *b,
                    lamp_of(*b, 400000, 1), true);
    }
    check_stack();
    check_toy_room();
    check_three_ways();
    check_product();
    std::printf("fieldsolve_solve: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
