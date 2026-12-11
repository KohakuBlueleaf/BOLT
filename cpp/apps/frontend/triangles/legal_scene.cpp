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
// quadrupled, to say whether a row falls with them), finer (1: also a field part built at
// twice the lines held to the builder), width, height (the scene's picture).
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
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/scenes.hpp"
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

    struct Run {
        LegalReport report;
        // The cell given a field part built at twice the positions and directions (another
        // stream) and held to the builder at the run's counts: the field part against the
        // ray part, both parts together (the row both_parts, on a cell that gives both).
        LegalRow against_finer;
        bool has_finer = false;
        long lines = 0, answers = 0;
        Real seconds = 0.0;
    };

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
        // The lines the builder walks for this cell (the same counts and stream).
        r.lines = build_field_part(cell, entries, build).total_rays;
        if (finer) {
            FieldBuildCounts fine = build;
            fine.l_p = 2 * build.l_p;
            fine.l_d = 2 * build.l_d;
            fine.stream = build.stream + 1000;
            const BuiltFieldPart built = build_field_part(cell, entries, fine);
            UnifiedCell both = cell;
            both.field = built.part;
            both.declaration.gives = Gives::BOTH;
            LegalOptions b;
            b.build = build;
            b.standard_errors = standard_errors;
            b.field_rays = built.rays;
            b.column_se = built.column_se;
            for (const LegalRow& row : legal(both, entries, b).rows) {
                if (row.name == "both_parts") {
                    r.against_finer = row;
                    r.has_finer = true;
                }
            }
        }
        return r;
    }

    void print_rows(const char* indent, const Run& r) {
        for (const LegalRow& row : r.report.rows) {
            std::printf("%s%-20s %-5s worst %-11.4g bound %-11.4g\n", indent,
                        row.name.c_str(), row.ok ? "ok" : "FAILS", row.worst, row.bound);
        }
        if (r.has_finer) {
            std::printf("%s%-20s %-5s worst %-11.4g bound %-11.4g (a field part built at "
                        "twice the lines, held to the builder)\n",
                        indent, "field_vs_builder", r.against_finer.ok ? "ok" : "FAILS",
                        r.against_finer.worst, r.against_finer.bound);
        }
    }
    bool legal_all(const Run& r) {
        return r.report.ok() && (!r.has_finer || r.against_finer.ok);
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

    const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(
        scene_by_name(name, key("width", 64), key("height", 36)));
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
