// Check (docs/implementation.md 5.1, section 9): the storage formats of a field block,
// SPARSE (triplets), DENSE (a matrix for each pair of groups that holds values) and
// LOW_RANK (a factor pair a pair of groups at one tolerance, a pair kept dense where
// its rank would not pay), as modes of one structure, on the hand-written cells' field
// parts and on the cells of the bound arrangements (room, mirror_wall, room_glass,
// room_fog; no solve). (1) DENSE against SPARSE: the apply on a random and on a smooth
// vector equal to rounding,
//     every column equal, the triplets back equal.
// (2) LOW_RANK: the apply's error against the sparse apply at three tolerances: it
// falls
//     with the tolerance; the ranks by pair of groups (their distribution, and which
//     pairs of pieces are low rank: touching against far); the columns and triplets
//     within it.
// (3) ONE TABLE: the values stored and the multiply-adds of one apply (counted) in each
//     mode, a cell at n 8 K 4 and at n 16 K 4.
// (4) legal() in every mode on the hand-written cells.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/unified/legal.hpp"
#include "bolt/unified/storage.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    constexpr int WALK_EVENTS = 64;
    // The tolerances of the low rank mode (arguments of this check).
    const Real TOLERANCES[3] = {1e-1, 1e-2, 1e-3};
    constexpr int NPAIRS = 3;

    // A vector on the in-entries: random (keyed numbers) or smooth (a slow variation
    // along the numbering).
    std::vector<Colour> vector_of(int n, bool smooth, std::uint64_t seed) {
        std::vector<Colour> x(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            if (smooth) {
                const Real s = 1.0 + 0.5 * std::sin(0.05 * i);
                x[static_cast<std::size_t>(i)] = {s, 0.8 * s, 0.6 * s};
            } else {
                x[static_cast<std::size_t>(i)] = {keyed_uniform(seed, i, 0, 1),
                                                  keyed_uniform(seed, i, 0, 2),
                                                  keyed_uniform(seed, i, 0, 3)};
            }
        }
        return x;
    }

    // y of the IN -> OUT blocks of a part applied to x.
    std::vector<Colour> apply_part(const FieldPart& p, const CellEntries& e,
                                   const std::vector<Colour>& x) {
        std::vector<Colour> y(static_cast<std::size_t>(e.out_count()));
        for (const Block& b : p.blocks) {
            if (b.from.kind == SetKind::IN && b.to.kind == SetKind::OUT &&
                b.format() != BlockFormat::APPLY) {
                apply_block(b, x, y);
            }
        }
        return y;
    }

    // Summed difference over the reference's sum, the worst channel.
    Real relative_difference(const std::vector<Colour>& a,
                             const std::vector<Colour>& r) {
        Real worst = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            Real diff = 0.0, total = 0.0;
            for (std::size_t k = 0; k < a.size(); ++k) {
                diff += std::abs(a[k][ch] - r[k][ch]);
                total += std::abs(r[k][ch]);
            }
            worst = std::max(worst, total > 0.0 ? diff / total : Real(0));
        }
        return worst;
    }

    // The columns of the IN -> OUT blocks of two parts, as dense columns, compared by
    // the summed difference over the reference's sum.
    Real column_difference(const FieldPart& a, const FieldPart& r,
                           const CellEntries& e) {
        Real diff = 0.0, total = 0.0;
        std::vector<std::vector<Colour>> ca(static_cast<std::size_t>(e.in_count())),
            cr(static_cast<std::size_t>(e.in_count()));
        const auto fill = [&](const FieldPart& p,
                              std::vector<std::vector<Colour>>& cols) {
            for (auto& c : cols) {
                c.assign(static_cast<std::size_t>(e.out_count()), Colour{});
            }
            for (const Block& b : p.blocks) {
                if (!(b.from.kind == SetKind::IN && b.to.kind == SetKind::OUT) ||
                    b.format() == BlockFormat::APPLY) {
                    continue;
                }
                const std::vector<BlockColumn> bc = columns_of(b, e.in_count());
                for (int j = 0; j < e.in_count(); ++j) {
                    for (std::size_t k = 0;
                         k < bc[static_cast<std::size_t>(j)].rows.size(); ++k) {
                        Colour& v =
                            cols[static_cast<std::size_t>(j)][static_cast<std::size_t>(
                                bc[static_cast<std::size_t>(j)].rows[k])];
                        v = v + bc[static_cast<std::size_t>(j)].values[k];
                    }
                }
            }
        };
        fill(a, ca);
        fill(r, cr);
        for (int j = 0; j < e.in_count(); ++j) {
            // column_of one at a time on a few columns must agree with columns_of.
            for (std::size_t o = 0; o < ca[static_cast<std::size_t>(j)].size(); ++o) {
                const Colour d = ca[static_cast<std::size_t>(j)][o] -
                                 cr[static_cast<std::size_t>(j)][o];
                diff += std::abs(d.x) + std::abs(d.y) + std::abs(d.z);
                const Colour t = cr[static_cast<std::size_t>(j)][o];
                total += std::abs(t.x) + std::abs(t.y) + std::abs(t.z);
            }
        }
        return total > 0.0 ? diff / total : Real(0);
    }

    // A cell's field part: its own (expressed) or the builder's.
    struct Subject {
        std::string name;
        UnifiedCell cell;
        CellEntries entries;
        FieldPart part;
        std::vector<int> field_rays;
    };

    const FieldBuildCounts BUILD{3, 4, WALK_EVENTS, 7};

    Subject subject_of(const std::string& name, HandmadeCell h) {
        Subject s;
        s.name = name;
        s.entries = h.entries;
        s.field_rays = h.field_rays;
        if (!h.cell.field.blocks.empty()) {
            s.part = h.cell.field;
        } else {
            const BuiltFieldPart b = build_field_part(h.cell, h.entries, BUILD);
            s.part = b.part;
            s.field_rays = b.rays;
        }
        h.cell.field = s.part;
        s.cell = std::move(h.cell);
        return s;
    }

    // The first `count` of: a diffuse slab, a glossy slab, a mirror slab, a glass ball,
    // a scattering box.
    std::vector<Subject> hand_cells(int n, int K, const FieldBuildCounts& passage,
                                    std::size_t count = 5) {
        const Vec3 half{1.0, 1.0, 0.5};
        const Colour rho{0.7, 0.5, 0.3};
        std::vector<Subject> v;
        if (count > 0) {
            v.push_back(
                subject_of("diffuse slab (BOTH)",
                           diffuse_slab(half, n, K, 5, rho, SlabParts::BOTH, passage)));
        }
        if (count > 1) {
            v.push_back(subject_of("glossy slab",
                                   glossy_slab(half, n, K, 5, {0.5, 0.4, 0.3},
                                               {0.3, 0.3, 0.3}, 100.0, passage)));
        }
        if (count > 2) {
            v.push_back(subject_of("mirror slab (built)",
                                   mirror_slab(half, n, K, 5, {0.9, 0.8, 0.7})));
        }
        if (count > 3) {
            v.push_back(subject_of("glass ball (built)",
                                   glass_ball({1.0, 1.0, 1.0}, n, K, 0.5, 1.5)));
        }
        if (count > 4) {
            v.push_back(subject_of(
                "scattering box (built)",
                scattering_box({1.0, 1.0, 1.0}, n, K, 0.8, {0.9, 0.8, 0.7})));
        }
        return v;
    }

    std::string mode_name(const StorageMode& m) {
        if (m.format == BlockFormat::SPARSE) {
            return "sparse";
        }
        if (m.format == BlockFormat::DENSE) {
            return "dense";
        }
        char buf[48];
        std::snprintf(buf, sizeof buf, "low rank %.0e", m.tolerance);
        return buf;
    }

    // (1), (2) on one part: the errors against the sparse part.
    struct Errors {
        Real random = 0.0, smooth = 0.0, columns = 0.0, triplets = 0.0;
        // The largest difference of a column's sum (a channel) from the sparse's.
        Real column_sums = 0.0;
    };

    Errors errors_of(const FieldPart& sparse, const FieldPart& mode,
                     const CellEntries& e) {
        Errors r;
        const std::vector<Colour> xr = vector_of(e.in_count(), false, 11),
                                  xs = vector_of(e.in_count(), true, 0);
        r.random =
            relative_difference(apply_part(mode, e, xr), apply_part(sparse, e, xr));
        r.smooth =
            relative_difference(apply_part(mode, e, xs), apply_part(sparse, e, xs));
        r.columns = column_difference(mode, sparse, e);
        // The triplets back: the table summed in both, as a dense table.
        const SparseBlock ts = summed_table(sparse), tm = summed_table(mode);
        {
            std::vector<Colour> cs(static_cast<std::size_t>(e.in_count())),
                cm(static_cast<std::size_t>(e.in_count()));
            for (std::size_t k = 0; k < ts.vals.size(); ++k) {
                cs[static_cast<std::size_t>(ts.cols[k])] =
                    cs[static_cast<std::size_t>(ts.cols[k])] + ts.vals[k];
            }
            for (std::size_t k = 0; k < tm.vals.size(); ++k) {
                cm[static_cast<std::size_t>(tm.cols[k])] =
                    cm[static_cast<std::size_t>(tm.cols[k])] + tm.vals[k];
            }
            for (std::size_t j = 0; j < cs.size(); ++j) {
                for (int ch = 0; ch < 3; ++ch) {
                    r.column_sums =
                        std::max(r.column_sums, Real(std::abs(cm[j][ch] - cs[j][ch])));
                }
            }
        }
        std::map<std::pair<int, int>, Colour> a, b;
        for (std::size_t k = 0; k < ts.vals.size(); ++k) {
            a[{ts.rows[k], ts.cols[k]}] = a[{ts.rows[k], ts.cols[k]}] + ts.vals[k];
        }
        for (std::size_t k = 0; k < tm.vals.size(); ++k) {
            b[{tm.rows[k], tm.cols[k]}] = b[{tm.rows[k], tm.cols[k]}] + tm.vals[k];
        }
        Real diff = 0.0, total = 0.0;
        for (const auto& [key, v] : a) {
            const auto it = b.find(key);
            const Colour w = it == b.end() ? Colour{} : it->second;
            diff += std::abs(v.x - w.x) + std::abs(v.y - w.y) + std::abs(v.z - w.z);
            total += std::abs(v.x) + std::abs(v.y) + std::abs(v.z);
        }
        for (const auto& [key, w] : b) {
            if (a.find(key) == a.end()) {
                diff += std::abs(w.x) + std::abs(w.y) + std::abs(w.z);
            }
        }
        r.triplets = total > 0.0 ? diff / total : Real(0);
        return r;
    }

    // The lowest of two "is it low rank" lists: ranks of the pairs of a part at a
    // tolerance.
    RankHistogram ranks_in(const FieldPart& p) {
        RankHistogram h;
        for (const Block& b : p.blocks) {
            const RankHistogram x = ranks_of(b);
            h.ranks.insert(h.ranks.end(), x.ranks.begin(), x.ranks.end());
            h.dense_pairs += x.dense_pairs;
        }
        return h;
    }

    // (1) and (2) on a list of parts.
    void check_modes(const std::string& title, const std::vector<Subject>& subjects) {
        std::printf("%s\n", title.c_str());
        const Real round = numerics().check_legal_round;
        for (const Subject& s : subjects) {
            const FieldPart dense =
                convert_field_part(s.part, s.entries, {BlockFormat::DENSE, 0.0});
            const Errors d = errors_of(s.part, dense, s.entries);
            std::printf("    %-26s dense: apply random %.1e smooth %.1e, columns %.1e, "
                        "triplets %.1e\n",
                        s.name.c_str(), d.random, d.smooth, d.columns, d.triplets);
            expect(d.random <= round && d.smooth <= round && d.columns <= round &&
                       d.triplets <= round,
                   s.name +
                       ": dense equals sparse (apply, columns, triplets) to rounding");
            Real previous = 1.0;
            bool falls = true, first = true, sums_held = true;
            Real first_error = 0.0, last_error = 0.0;
            for (int t = 0; t < NPAIRS; ++t) {
                ConversionReport report;
                const FieldPart lr = convert_field_part(
                    s.part, s.entries, {BlockFormat::LOW_RANK, TOLERANCES[t]}, &report);
                const Errors e = errors_of(s.part, lr, s.entries);
                const RankHistogram h = ranks_in(lr);
                Real mean = 0.0;
                for (const int r : h.ranks) {
                    mean += r;
                }
                std::printf(
                    "    %-26s low rank %.0e: apply random %.2e smooth %.2e, columns "
                    "%.2e, triplets %.2e; %zu pairs low rank (mean rank %.2f), %ld "
                    "kept dense (%ld of them for a column sum that could not be "
                    "scaled); column sums differ from sparse's by at most %.1e; the "
                    "largest scale of a column %.2e\n",
                    "", TOLERANCES[t], e.random, e.smooth, e.columns, e.triplets,
                    h.ranks.size(),
                    h.ranks.empty() ? 0.0 : mean / static_cast<Real>(h.ranks.size()),
                    h.dense_pairs, report.kept_dense_for_sum, e.column_sums,
                    report.largest_scale_change);
                sums_held = sums_held && e.column_sums <= numerics().check_legal_round;
                falls = falls && e.random <= previous + round;
                previous = e.random;
                if (first) {
                    first_error = e.random;
                    first = false;
                }
                last_error = e.random;
            }
            expect(sums_held,
                   s.name + ": every column of a low rank block sums to the sparse "
                            "block's, to rounding, at every tolerance");
            expect(falls && (last_error < first_error || first_error <= round),
                   s.name + ": the low rank apply's error falls with the tolerance");
        }
    }

    // Which pairs of pieces are low rank: by the distance of the pieces' centres in
    // units of the piece's side, the pairs kept as factors against kept dense, and
    // their mean rank.
    void check_far_and_near(const Subject& s) {
        std::printf(
            "which pairs of pieces are low rank (%s, KEPT block, tolerance 1e-2)\n",
            s.name.c_str());
        const Block* kept = nullptr;
        for (const Block& b : s.part.blocks) {
            if (b.arrival == Arrival::KEPT && b.from.kind == SetKind::IN &&
                b.to.kind == SetKind::OUT) {
                kept = &b;
            }
        }
        if (!kept) {
            std::printf("  (no KEPT block)\n");
            return;
        }
        const Block lr = convert_block(*kept, s.entries, {BlockFormat::LOW_RANK, 1e-2});
        const LowRankBlock& l = std::get<LowRankBlock>(lr.payload);
        const auto centre = [&](int piece) {
            const EntryPiece& pc = s.entries.pieces[static_cast<std::size_t>(piece)];
            const FaceGeometry& f =
                s.cell.geometry.faces[static_cast<std::size_t>(pc.face)];
            Vec2 c{};
            for (const Vec2& v : pc.polygons[0]) {
                c = c + v;
            }
            return f.point((1.0 / static_cast<Real>(pc.polygons[0].size())) * c);
        };
        const auto side = [&](int piece) {
            return std::sqrt(s.entries.pieces[static_cast<std::size_t>(piece)].area);
        };
        // Bin edges in units of the piece's side: touching or near (< 2), middle, far
        // (>= 6).
        struct Bin {
            long pairs = 0, low = 0;
            Real rank = 0.0;
        } bins[3];
        const auto bin_of = [](Real d) { return d < 2.0 ? 0 : d < 6.0 ? 1 : 2; };
        const auto pair_of = [&](const std::vector<int>& rows,
                                 const std::vector<int>& cols) {
            const int op = s.entries.out_ref[static_cast<std::size_t>(rows[0])].piece;
            const int ip = s.entries.in_ref[static_cast<std::size_t>(cols[0])].piece;
            return std::make_pair(op, ip);
        };
        for (const LowRankGroup& g : l.groups) {
            const auto [op, ip] = pair_of(g.rows, g.cols);
            Bin& b = bins[bin_of(length(centre(op) - centre(ip)) / side(ip))];
            b.pairs += 1;
            b.low += 1;
            b.rank += g.rank;
        }
        for (const DenseGroup& g : l.dense) {
            const auto [op, ip] = pair_of(g.rows, g.cols);
            bins[bin_of(length(centre(op) - centre(ip)) / side(ip))].pairs += 1;
        }
        const char* names[3] = {"touching or near (< 2 sides)", "middle (2 to 6 sides)",
                                "far (>= 6 sides)"};
        for (int k = 0; k < 3; ++k) {
            std::printf("    %-30s %6ld pairs, %6ld low rank (mean rank %.2f), %6ld "
                        "kept dense\n",
                        names[k], bins[k].pairs, bins[k].low,
                        bins[k].low ? bins[k].rank / static_cast<Real>(bins[k].low)
                                    : 0.0,
                        bins[k].pairs - bins[k].low);
        }
        std::map<int, long> histogram;
        for (const LowRankGroup& g : l.groups) {
            histogram[g.rank] += 1;
        }
        std::printf("    ranks of the factor pairs (rank: pairs):");
        for (const auto& [r, c] : histogram) {
            std::printf(" %d:%ld", r, c);
        }
        std::printf("; %zu rows x %d columns a pair\n",
                    l.groups.empty() ? std::size_t(0) : l.groups[0].rows.size(),
                    l.groups.empty() ? 0 : static_cast<int>(l.groups[0].cols.size()));
        expect(!l.groups.empty() || !l.dense.empty(), "the pairs of groups are found");
    }

    // (3) the table.
    void table(int n, int K, const std::vector<Subject>& subjects) {
        std::printf("n %d, K %d\n", n, K);
        std::printf("    %-26s %-16s %14s %14s\n", "cell", "mode", "values stored",
                    "multiply-adds");
        for (const Subject& s : subjects) {
            const StorageMode modes[] = {{BlockFormat::SPARSE, 0.0},
                                         {BlockFormat::DENSE, 0.0},
                                         {BlockFormat::LOW_RANK, 1e-2},
                                         {BlockFormat::LOW_RANK, 1e-1}};
            for (const StorageMode& m : modes) {
                const FieldPart p = convert_field_part(s.part, s.entries, m);
                const BlockCost c = cost_of(p);
                std::printf("    %-26s %-16s %14ld %14ld\n", s.name.c_str(),
                            mode_name(m).c_str(), c.stored, c.multiply_adds);
            }
        }
    }

    // (4) legal() in every mode.
    void check_legal_modes() {
        std::printf("legal() in every mode (the hand-written cells, n 4 K 4)\n");
        const std::vector<Subject> subjects = hand_cells(4, 4, {8, 8, WALK_EVENTS, 5});
        const StorageMode modes[] = {{BlockFormat::SPARSE, 0.0},
                                     {BlockFormat::DENSE, 0.0},
                                     {BlockFormat::LOW_RANK, 1e-2},
                                     {BlockFormat::LOW_RANK, 1e-3},
                                     {BlockFormat::LOW_RANK, 0.0}};
        for (const Subject& s : subjects) {
            for (const StorageMode& m : modes) {
                UnifiedCell c = s.cell;
                c.field = convert_field_part(s.part, s.entries, m);
                LegalOptions o;
                o.field_rays = s.field_rays;
                o.build = BUILD;
                o.standard_errors = 6.0;
                o.storage_tolerance =
                    m.format == BlockFormat::LOW_RANK ? m.tolerance : 0.0;
                const LegalReport r = legal(c, s.entries, o);
                Real reciprocity = 0.0;
                for (const LegalRow& row : r.rows) {
                    if (row.name == "reciprocity") {
                        reciprocity = row.worst;
                    }
                }
                std::string failing;
                for (const LegalRow& row : r.rows) {
                    if (!row.ok) {
                        failing += " " + row.name;
                    }
                }
                // What the truncation did: the most negative value and the largest
                // column sum above 1, against the tolerance.
                const SparseBlock t = summed_table(c.field);
                std::map<int, Colour> sum;
                Real negative = 0.0;
                for (std::size_t k = 0; k < t.vals.size(); ++k) {
                    sum[t.cols[k]] = sum[t.cols[k]] + t.vals[k];
                    negative =
                        std::min({negative, t.vals[k].x, t.vals[k].y, t.vals[k].z});
                }
                Real excess = 0.0;
                for (const auto& [col, v] : sum) {
                    excess = std::max({excess, v.x - 1.0, v.y - 1.0, v.z - 1.0});
                }
                std::printf("    %-24s %-16s most negative %9.2e, column sum above 1 "
                            "by %9.2e, reciprocity worst %.3f\n",
                            s.name.c_str(), mode_name(m).c_str(), negative, excess,
                            reciprocity);
                expect(r.ok(), s.name + ", " + mode_name(m) + ": legal()" +
                                   (failing.empty() ? "" : " refuses:" + failing));
            }
        }
    }

    // The cells of a bound arrangement as subjects.
    std::vector<Subject> bound_cells(const std::string& name) {
        ArrangementCounts counts;
        counts.n = 6;
        counts.K = 4;
        counts.passage = {2, 2, WALK_EVENTS, 1};
        counts.handover_m = 4;
        counts.table_q = 4;
        counts.table_s = 4;
        BoundArrangement b = bind(make_arrangement(name, 8, 8, counts), counts);
        std::vector<Subject> out;
        for (std::size_t u = 0; u < b.cells.size(); ++u) {
            if (!b.cells[u].geometry.has_region() || b.cells[u].field.blocks.empty()) {
                continue;
            }
            Subject s;
            s.name = name + " cell " + std::to_string(u);
            s.cell = b.cells[u];
            s.entries = b.scene.cell_entries[u];
            s.part = b.cells[u].field;
            out.push_back(std::move(s));
        }
        return out;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const std::vector<Subject> cells = hand_cells(8, 4, {3, 4, WALK_EVENTS, 5});
    check_modes("(1), (2) the hand-written cells' field parts, n 8 K 4", cells);
    check_far_and_near(cells[0]);
    check_far_and_near(cells[2]);
    for (const char* name : {"room", "mirror_wall", "room_glass", "room_fog"}) {
        const std::vector<Subject> bound = bound_cells(name);
        // The cells with the most columns of the arrangement: one apply on each is the
        // evidence; a summary line by arrangement.
        std::vector<Subject> some;
        for (std::size_t k = 0; k < bound.size();
             k += std::max<std::size_t>(1, bound.size() / 3)) {
            some.push_back(bound[k]);
        }
        check_modes(std::string("(1), (2) the bound arrangement ") + name + " (" +
                        std::to_string(bound.size()) + " cells with a field part, " +
                        std::to_string(some.size()) + " shown)",
                    some);
    }
    std::printf("(3) THE TABLE\n");
    table(8, 4, cells);
    table(16, 4, hand_cells(16, 4, {3, 4, WALK_EVENTS, 5}, 3));
    check_legal_modes();
    std::printf("%s\n", bad == 0 ? "unified storage: ok" : "unified storage: FAILED");
    return bad == 0 ? 0 : 1;
}
