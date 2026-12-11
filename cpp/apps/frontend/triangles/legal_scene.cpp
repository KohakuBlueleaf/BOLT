// Every cell of a scene as an operator alone: the scene's unified cells made exactly as
// render_scene makes them (frontend/triangles/scene_unified.hpp), assembled, and legal()
// (unified/legal.hpp) run on every cell on the entries the assembly gave it: all rows
// (non-negative, column sums, reciprocity, linearity, the field part against the ray part,
// all emission in the source, a KEPT block only where there is a pass or a ray line, the
// premise). No picture, no read, no solve.
// Usage: legal_scene [--numerics=FILE] SCENE [key=value ...]
// Keys (every count is an argument; those not given take the value printed in the first
// line): n, K (the cells' bins), hm, q, s (the assembly's lattices), lp, ld (the builder's
// positions and directions), events (the builder's cut; 0 takes the scene's walk cut), se
// (the standard errors a sampled quantity may stand from its truth), only (a cell number:
// only that cell), recheck (1: a failing cell is run again with the builder's lines
// quadrupled, to say whether a row falls with them), finer (1: also the part against a build
// at 4x the lines, the noise measured, and the sampled column sums at both), width, height
// (the scene's picture).
// Prints, by cell: its pieces and entries, the builder's lines and the answers asked of the
// ray part, each row's worst value against its bound, pass or fail, the time; the cells of
// equal content and entries are built and run once and say which cell they equal.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <unordered_map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/scenes.hpp"
#include "common/triangle_scenes.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/legal.hpp"

using namespace bolt;

namespace {

    Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    }

    // The cell with its ray part's `answer` counted (every call, from every thread).
    UnifiedCell counted(const UnifiedCell& cell, std::shared_ptr<std::atomic<long>> n) {
        UnifiedCell c = cell;
        const auto inner = cell.rays.answer;
        c.rays.answer = [inner, n](const Line& line, Receiver& row) {
            n->fetch_add(1, std::memory_order_relaxed);
            return inner(line, row);
        };
        return c;
    }

    // The table of a built field part as (row, column) -> value, a channel each.
    using Table = std::unordered_map<std::uint64_t, Colour>;

    Table table_of(const BuiltFieldPart& built) {
        Table t;
        const SparseBlock s = summed_table(built.part);
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            const std::uint64_t key = (static_cast<std::uint64_t>(s.rows[k]) << 32) |
                                      static_cast<std::uint32_t>(s.cols[k]);
            Colour& v = t[key];
            v = v + s.vals[k];
        }
        return t;
    }

    // The sum over the union of the two tables' entries, and over the three channels, of the
    // squared difference.
    Real squared_difference(const Table& a, const Table& b) {
        Real sum = 0.0;
        for (const auto& [k, v] : a) {
            const auto it = b.find(k);
            const Colour d = it == b.end() ? v : v - it->second;
            sum += d.x * d.x + d.y * d.y + d.z * d.z;
        }
        for (const auto& [k, v] : b) {
            if (a.find(k) == a.end()) {
                sum += v.x * v.x + v.y * v.y + v.z * v.z;
            }
        }
        return sum;
    }

    // The columns of a built part: the largest column sum (of any channel) and how many
    // columns exceed 1 in some channel.
    // `over` counts the columns above 1; `beyond` those above 1 plus the metallic-roughness
    // law's own table allowance (numerics' check_rough_tables: the law's albedo may stand that
    // far above 1, so a column of the true operator may), which is the excess that must fall
    // with the lines.
    struct Columns {
        Real largest = 0.0;
        long over = 0, beyond = 0, count = 0;
    };

    Columns columns_of(const BuiltFieldPart& built, int in_count) {
        std::vector<Colour> sum(static_cast<std::size_t>(in_count));
        const SparseBlock s = summed_table(built.part);
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            Colour& c = sum[static_cast<std::size_t>(s.cols[k])];
            c = c + s.vals[k];
        }
        Columns out;
        out.count = in_count;
        for (const Colour& c : sum) {
            const Real m = std::max({c.x, c.y, c.z});
            out.largest = std::max(out.largest, m);
            out.over += m > 1.0 ? 1 : 0;
            out.beyond += m > 1.0 + numerics().check_rough_tables ? 1 : 0;
        }
        return out;
    }

    // What the field part is held to besides legal()'s rows (the program's own): the part
    // against a build at MORE lines. The difference of the two is the builder's noise and
    // nothing else if the part is converged, and the noise is MEASURED, not assumed: the sum of
    // squares of (this part - a build at k times the lines) over the sum of squares of (two
    // independent builds at this part's counts). Pure noise gives (1 + 1/k) / 2 (the part's
    // variance and the finer build's over twice one build's); `excess` is the measured ratio
    // over that: near 1, the difference is the builder's own noise; above, something in the
    // part that more lines change.
    struct Convergence {
        Real ratio = 0.0, expected = 0.0, excess = 0.0;
        Columns base, fine;
        bool ok = false;
    };

    bool falling(const Convergence& v) {
        return v.fine.beyond <= v.base.beyond &&
               v.fine.largest <= v.base.largest + numerics().check_legal_round;
    }

    struct Run {
        LegalReport report;
        Convergence convergence;
        bool has_convergence = false;
        long lines = 0, answers = 0;
        Real seconds = 0.0;
    };

    // The excess above which the part is not held converged: the ratio of two sums of squares
    // over many thousands of entries is within a few percent of its noise value.
    constexpr Real MOST_EXCESS = 1.15;

    Run run_legal(const UnifiedCell& cell, const CellEntries& entries,
                  const FieldBuildCounts& build, Real standard_errors, bool finer) {
        Run r;
        const auto n = std::make_shared<std::atomic<long>>(0);
        const UnifiedCell wrapped = counted(cell, n);
        const auto t0 = std::chrono::steady_clock::now();
        LegalOptions o;
        o.build = build;
        o.standard_errors = standard_errors;
        r.report = legal(wrapped, entries, o);
        r.seconds = seconds_since(t0);
        r.answers = n->load();
        const BuiltFieldPart part = build_field_part(cell, entries, build);
        r.lines = part.total_rays;
        if (finer) {
            FieldBuildCounts more = build, other = build, third = build;
            more.l_p = 2 * build.l_p;
            more.l_d = 2 * build.l_d;
            more.stream = build.stream + 1000;
            other.stream = build.stream + 2000;
            third.stream = build.stream + 3000;
            const BuiltFieldPart fine = build_field_part(cell, entries, more);
            const Table a = table_of(part), b = table_of(fine);
            const Table c = table_of(build_field_part(cell, entries, other));
            const Table d = table_of(build_field_part(cell, entries, third));
            Convergence& v = r.convergence;
            const Real two_builds = squared_difference(c, d);
            v.ratio = two_builds > 0.0 ? squared_difference(a, b) / two_builds : 0.0;
            const Real k = static_cast<Real>(more.l_p) * more.l_p * more.l_d * more.l_d /
                           (static_cast<Real>(build.l_p) * build.l_p * build.l_d * build.l_d);
            v.expected = 0.5 * (1.0 + 1.0 / k);
            v.excess = v.ratio / v.expected;
            v.base = columns_of(part, entries.in_count());
            v.fine = columns_of(fine, entries.in_count());
            v.ok = v.excess <= MOST_EXCESS;
            r.has_convergence = true;
        }
        return r;
    }

    void print_rows(const char* indent, const Run& r) {
        for (const LegalRow& row : r.report.rows) {
            std::printf("%s%-20s %-5s worst %-11.4g bound %-11.4g\n", indent,
                        row.name.c_str(), row.ok ? "ok" : "FAILS", row.worst, row.bound);
            if (row.name == "kept_block") {
                std::printf("%s    %s\n", indent, row.note.c_str());
            }
        }
        if (r.has_convergence) {
            const Convergence& v = r.convergence;
            std::printf("%s%-20s %-5s ratio %-8.4g noise-only %-8.4g excess %-8.4g (the part "
                        "against a build at 4x the lines, over two builds at its counts, "
                        "measured)\n",
                        indent, "converged", v.ok ? "ok" : "FAILS", v.ratio, v.expected,
                        v.excess);
            const bool falls = falling(v);
            std::printf("%s%-20s %-5s largest %.4f, %ld of %ld above 1, %ld above 1 + the law's "
                        "table allowance; at 4x the lines largest %.4f, %ld above 1, %ld beyond%s\n",
                        indent, "column_sums_sampled", falls ? "ok" : "NOT FALLING",
                        v.base.largest, v.base.over, v.base.count, v.base.beyond,
                        v.fine.largest, v.fine.over, v.fine.beyond,
                        falls ? "" : " (a sampled column above 1 must fall)");
        }
    }
    bool legal_all(const Run& r) {
        return r.report.ok() &&
               (!r.has_convergence ||
                (r.convergence.ok && falling(r.convergence)));
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int k = 1; k < argc; ++k) {
        if (std::strncmp(argv[k], "--", 2) == 0) {
            continue;
        }
        const char* eq = std::strchr(argv[k], '=');
        if (eq) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else {
            positional.push_back(argv[k]);
        }
    }
    if (positional.size() != 1) {
        std::fprintf(stderr, "usage: %s SCENE [key=value ...]\n", argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, int fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atoi(it->second.c_str());
    };
    const std::string name = positional[0];
    const int n = key("n", 8), K = key("K", 4), hm = key("hm", 8), q = key("q", 4),
              s = key("s", 8), lp = key("lp", 3), ld = key("ld", 6);
    const int only = key("only", -1), recheck = key("recheck", 1), finer = key("finer", 1);
    const Real standard_errors = static_cast<Real>(key("se", 6));

    const std::vector<std::string> own = triangle_scenes::names();
    const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(
        std::find(own.begin(), own.end(), name) != own.end()
            ? triangle_scenes::make(name, key("width", 64), key("height", 36))
            : scene_by_name(name, key("width", 64), key("height", 36)));
    const int events = key("events", 0) > 0 ? key("events", 0)
                                            : walk_cut(largest_albedo(*scene));
    std::printf("counts: n %d, K %d, assembly m %d q %d s %d, builder lp %d ld %d cut %d "
                "events, standard errors %g\n",
                n, K, hm, q, s, lp, ld, events, static_cast<double>(standard_errors));
    UnifiedScene u = unified_scene(scene, n, K);
    const AssembledScene assembled = assemble(u.cells, hm, q, s);
    std::printf("scene %s: %zu cells, %d entries\n", scene->name.c_str(), u.cells.size(),
                assembled.numbering.entry_count);

    FieldBuildCounts build;
    build.l_p = lp;
    build.l_d = ld;
    build.max_events = events;
    build.stream = 5;

    // Cells of equal content and entries (the framework's cache key) are one build.
    std::vector<std::pair<FieldKey, int>> first_of;
    int failing = 0, run = 0, shared = 0;
    std::map<std::string, Real> worst_by_row;
    std::printf("%5s %8s %8s %8s %12s %12s %8s  %s\n", "cell", "pieces", "in", "out", "lines",
                "answers", "time s", "result");
    for (std::size_t c = 0; c < u.cells.size(); ++c) {
        const UnifiedCell& cell = u.cells[c];
        if (!cell.geometry.has_region() || (only >= 0 && static_cast<int>(c) != only)) {
            continue;
        }
        const CellEntries& e = assembled.cell_entries[c];
        const FieldKey fk = field_key(cell, e, build);
        const auto seen = std::find_if(first_of.begin(), first_of.end(),
                                       [&](const auto& p) { return p.first == fk; });
        if (seen != first_of.end()) {
            ++shared;
            std::printf("%5zu %8d %8d %8d  built once with cell %d (equal content and "
                        "entries): the same operator\n",
                        c, u.pieces[c], e.in_count(), e.out_count(), seen->second);
            continue;
        }
        first_of.emplace_back(fk, static_cast<int>(c));
        ++run;
        Run r;
        try {
            r = run_legal(cell, e, build, standard_errors, finer != 0);
        } catch (const std::exception& ex) {
            std::printf("%5zu %8d %8d %8d  legal() threw: %s\n", c, u.pieces[c], e.in_count(),
                        e.out_count(), ex.what());
            ++failing;
            continue;
        }
        std::printf("%5zu %8d %8d %8d %12ld %12ld %8.1f  %s\n", c, u.pieces[c], e.in_count(),
                    e.out_count(), r.lines, r.answers, r.seconds,
                    legal_all(r) ? "legal" : "FAILS");
        print_rows("        ", r);
        for (const LegalRow& row : r.report.rows) {
            worst_by_row[row.name] = std::max(worst_by_row[row.name], row.worst);
        }
        if (!legal_all(r)) {
            ++failing;
            if (recheck) {
                FieldBuildCounts more = build;
                more.l_p = 2 * lp;
                more.l_d = 2 * ld;
                const Run again = run_legal(cell, e, more, standard_errors, finer != 0);
                std::printf("        again with the builder's lines quadrupled (%ld lines):\n",
                            again.lines);
                print_rows("          ", again);
            }
        }
        std::fflush(stdout);
    }
    std::printf("worst of each row over the cells run:");
    for (const auto& [row, worst] : worst_by_row) {
        std::printf(" %s %.4g;", row.c_str(), worst);
    }
    std::printf("\n%d cells run, %d of equal content shared, %d failing\n", run, shared, failing);
    return failing == 0 ? 0 : 1;
}
