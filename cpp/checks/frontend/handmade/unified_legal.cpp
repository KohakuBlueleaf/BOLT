// Check: the framework's builder of a field part and the legality of a unified cell
// (docs/implementation.md 5.1), on hand-written cells.
// (1) The builder's table and its losses make every column 1 (identity); two builds
// with one
//     stream are identical, with two streams they differ by the sampling only (the
//     scatter is printed); the lines are keyed by the cell's own indices, so one
//     operator placed twice has one key and one build (the cache), and a different
//     content, count or entry has another.
// (2) legal() passes the legal hand-written cells (a diffuse slab with both, with the
// rays
//     only and with the field only, a mirror slab, a lamp), row by row.
// (3) legal() refuses the cells made illegal on purpose, each by the row of its fault.
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/unified/legal.hpp"
#include "bolt/unified/locate.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-70s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The counts every row of this check uses: a count a program takes.
    constexpr int PASSAGE_LP = 6, PASSAGE_LD = 6, WALK_EVENTS = 64;
    constexpr int BUILD_LP = 4, BUILD_LD = 4;
    constexpr Real STANDARD_ERRORS = 6.0;

    FieldBuildCounts counts(int lp, int ld, std::uint64_t stream) {
        return {lp, ld, WALK_EVENTS, stream};
    }

    void print_report(const char* name, const LegalReport& r) {
        std::printf("%s\n", name);
        for (const LegalRow& row : r.rows) {
            std::printf("    %-20s %-6s worst %-12.4g bound %-10.4g %s\n",
                        row.name.c_str(), row.ok ? "ok" : "FAILS", row.worst, row.bound,
                        row.note.c_str());
        }
    }

    LegalOptions options_of(const HandmadeCell& h) {
        LegalOptions o;
        o.field_rays = h.field_rays;
        o.build = counts(BUILD_LP, BUILD_LD, 17);
        o.standard_errors = STANDARD_ERRORS;
        return o;
    }

    bool row_ok(const LegalReport& r, const char* name) {
        for (const LegalRow& row : r.rows) {
            if (row.name == name) {
                return row.ok;
            }
        }
        return false;
    }

    // A SPARSE block's values, to be changed in place.
    SparseBlock& sparse_of(FieldPart& f) {
        return std::get<SparseBlock>(f.blocks[0].payload);
    }

    Real max_difference(const SparseBlock& a, const SparseBlock& b, int n_out,
                        int n_in) {
        std::vector<Colour> ta(static_cast<std::size_t>(n_out) * n_in),
            tb(static_cast<std::size_t>(n_out) * n_in);
        for (std::size_t k = 0; k < a.vals.size(); ++k) {
            ta[static_cast<std::size_t>(a.rows[k]) * n_in + a.cols[k]] = a.vals[k];
        }
        for (std::size_t k = 0; k < b.vals.size(); ++k) {
            tb[static_cast<std::size_t>(b.rows[k]) * n_in + b.cols[k]] = b.vals[k];
        }
        Real worst = 0.0;
        for (std::size_t k = 0; k < ta.size(); ++k) {
            worst =
                std::max({worst, std::abs(ta[k].x - tb[k].x),
                          std::abs(ta[k].y - tb[k].y), std::abs(ta[k].z - tb[k].z)});
        }
        return worst;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const Vec3 half{1.0, 1.0, 0.25};
    const Colour rho{0.7, 0.5, 0.3};
    const int n = 3, K = 4, surface = 5;
    const FieldBuildCounts passage = counts(PASSAGE_LP, PASSAGE_LD, 5);

    // --- (1) the builder ---
    std::printf("the builder (rays-only diffuse slab, n %d, K %d)\n", n, K);
    HandmadeCell rays =
        diffuse_slab(half, n, K, surface, rho, SlabParts::RAYS_ONLY, passage);
    const BuiltFieldPart a =
        build_field_part(rays.cell, rays.entries, counts(BUILD_LP, BUILD_LD, 1));
    const BuiltFieldPart a2 =
        build_field_part(rays.cell, rays.entries, counts(BUILD_LP, BUILD_LD, 1));
    const BuiltFieldPart b =
        build_field_part(rays.cell, rays.entries, counts(BUILD_LP, BUILD_LD, 2));
    {
        // Column sums with the losses.
        const SparseBlock& s = std::get<SparseBlock>(a.part.blocks[0].payload);
        std::vector<Colour> sum(static_cast<std::size_t>(rays.entries.in_count()));
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            sum[static_cast<std::size_t>(s.cols[k])] =
                sum[static_cast<std::size_t>(s.cols[k])] + s.vals[k];
        }
        Real worst = 0.0, absorbed = 0.0;
        for (std::size_t e = 0; e < sum.size(); ++e) {
            const Colour t =
                sum[e] + a.losses.absorbed[e] + a.losses.cut[e] + a.losses.lost[e];
            worst = std::max(
                {worst, std::abs(t.x - 1.0), std::abs(t.y - 1.0), std::abs(t.z - 1.0)});
            absorbed = std::max(absorbed, a.losses.absorbed[e].x);
        }
        std::printf("  %ld lines, %d in-entries; worst |column + losses - 1| %.3e\n",
                    a.total_rays, rays.entries.in_count(), worst);
        expect(worst <= numerics().check_field_columns,
               "every column and its losses sum to 1");
    }
    {
        const Real same =
            max_difference(std::get<SparseBlock>(a.part.blocks[0].payload),
                           std::get<SparseBlock>(a2.part.blocks[0].payload),
                           rays.entries.out_count(), rays.entries.in_count());
        const Real other =
            max_difference(std::get<SparseBlock>(a.part.blocks[0].payload),
                           std::get<SparseBlock>(b.part.blocks[0].payload),
                           rays.entries.out_count(), rays.entries.in_count());
        std::printf(
            "  same stream: largest difference of an entry %.3e; other stream %.3e\n",
            same, other);
        expect(same == 0.0, "two builds with one stream are identical");
        expect(other > 0.0, "a build with another stream samples other lines");
    }

    // --- the cache, by the key ---
    {
        HandmadeCell twin =
            diffuse_slab(half, n, K, surface, rho, SlabParts::RAYS_ONLY, passage);
        HandmadeCell other =
            diffuse_slab(half, n, K, surface, 0.5 * rho, SlabParts::RAYS_ONLY, passage);
        HandmadeCell finer =
            diffuse_slab(half, n + 1, K, surface, rho, SlabParts::RAYS_ONLY, passage);
        twin.cell.placement.origin = {3.0, 4.0, 5.0};
        const FieldBuildCounts c = counts(BUILD_LP, BUILD_LD, 1);
        FieldCache cache;
        const auto first = cache.get(rays.cell, rays.entries, c);
        const auto second = cache.get(twin.cell, twin.entries, c);
        const auto third = cache.get(other.cell, other.entries, c);
        const auto fourth = cache.get(finer.cell, finer.entries, c);
        const auto fifth =
            cache.get(rays.cell, rays.entries, counts(BUILD_LP + 1, BUILD_LD, 1));
        std::printf("  cache: %ld hits, %ld builds for five requests\n", cache.hits,
                    cache.misses);
        expect(first == second && cache.hits == 1,
               "the same content, grid and entries, placed elsewhere, is built once");
        expect(first != third && first != fourth && first != fifth && cache.misses == 4,
               "another albedo, another grid or another count is another key");
        const auto own_a =
            diffuse_slab(half, n, K, surface, rho, SlabParts::RAYS_ONLY, passage);
        HandmadeCell u1 = own_a, u2 = own_a;
        u1.cell.declaration.content = 0;
        u2.cell.declaration.content = 0;
        expect(
            !(field_key(u1.cell, u1.entries, c) == field_key(u2.cell, u2.entries, c)),
            "a cell with no content id is its own key");
    }

    // --- the locator ---
    {
        const EntryLocator loc(rays.cell.geometry, rays.entries);
        const FaceGeometry& f = rays.cell.geometry.faces[surface];
        const Vec3 down = -1.0 * f.normal();
        const int e = loc.find(surface, {0.5, 0.5}, down);
        bool out = false;
        const int o = loc.find(surface, {0.5, 0.5}, f.normal(), &out);
        expect(e >= 0 && o >= 0 && out && loc.find(surface, {1.5, 0.5}, down) < 0 &&
                   loc.find(surface, {0.5, 0.5}, f.frame().t1) < 0,
               "locator: the entry of a face point and a direction; none outside or in "
               "the plane");
    }

    // --- (2) the legal cells ---
    std::printf("legality: the legal cells\n");
    const FieldBuildCounts fine = counts(8, 8, 9);
    HandmadeCell both = diffuse_slab(half, n, K, surface, rho, SlabParts::BOTH, fine);
    HandmadeCell field_only =
        diffuse_slab(half, n, K, surface, rho, SlabParts::FIELD_ONLY, fine);
    HandmadeCell mirror = mirror_slab(half, n, K, surface, {0.9, 0.8, 0.7});
    HandmadeCell lamp_cell =
        lamp(half, n, K, surface, {0.25, 0.25}, {0.75, 0.75}, {2.0, 1.5, 1.0});
    const struct {
        const char* name;
        HandmadeCell* h;
    } legal_cells[] = {{"diffuse slab, both parts", &both},
                       {"diffuse slab, rays only", &rays},
                       {"diffuse slab, field only", &field_only},
                       {"mirror slab", &mirror},
                       {"lamp", &lamp_cell}};
    for (const auto& c : legal_cells) {
        const LegalReport r = legal(c.h->cell, c.h->entries, options_of(*c.h));
        print_report(c.name, r);
        expect(r.ok(), std::string(c.name) + " is legal");
    }

    // --- (3) the cells made illegal on purpose ---
    std::printf(
        "legality: the cells made illegal on purpose (each must fail its row)\n");
    {
        HandmadeCell amp =
            diffuse_slab(half, n, K, surface, {1.5, 1.5, 1.5}, SlabParts::BOTH, fine);
        const LegalReport r = legal(amp.cell, amp.entries, options_of(amp));
        print_report("albedo 1.5", r);
        expect(!row_ok(r, "column_sums"),
               "albedo 1.5: column sums above 1 are refused");
    }
    {
        HandmadeCell neg = both;
        for (Colour& v : sparse_of(neg.cell.field).vals) {
            v = -1.0 * v;
        }
        const LegalReport r = legal(neg.cell, neg.entries, options_of(neg));
        expect(!row_ok(r, "non_negative"), "a negated field part: refused as negative");
    }
    {
        HandmadeCell skew = both;
        SparseBlock& s = sparse_of(skew.cell.field);
        // Move the value of one in-entry on the surface's piece to the wrong out-entry.
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            if (s.cols[k] == 0 && s.vals[k].x > 0.0) {
                s.vals[k] = 0.5 * s.vals[k];
                break;
            }
        }
        const LegalReport r = legal(skew.cell, skew.entries, options_of(skew));
        print_report("one value halved", r);
        expect(!row_ok(r, "reciprocity") || !row_ok(r, "both_parts"),
               "one value halved: reciprocity or the builder's comparison refuses it");
    }
    {
        HandmadeCell off = both;
        for (Colour& v : sparse_of(off.cell.field).vals) {
            v = 0.9 * v;
        }
        const LegalReport r = legal(off.cell, off.entries, options_of(off));
        expect(!row_ok(r, "both_parts"),
               "a field part 10 % under its rays: both_parts refuses it");
    }
    {
        HandmadeCell sq = both;
        const auto inner = sq.cell.rays.answer;
        sq.cell.rays.answer = [inner](const Line& l, Receiver& r) {
            Answer a = inner(l, r);
            a.weight = a.weight * l.weight;  // weight squared: not linear
            return a;
        };
        const LegalReport r = legal(sq.cell, sq.entries, options_of(sq));
        expect(!row_ok(r, "linearity"),
               "a pass weight that is the line's weight squared: not linear");
    }
    {
        HandmadeCell glow = both;
        glow.cell.rays.answer = [](const Line&, Receiver&) {
            Answer a;
            a.kind = Answer::Kind::EMIT;
            a.radiance = {1.0, 1.0, 1.0};
            return a;
        };
        const LegalReport r = legal(glow.cell, glow.entries, options_of(glow));
        expect(!row_ok(r, "emission_in_source"),
               "light emitted by an answer with no source: refused");
    }
    std::printf("%s\n", bad == 0 ? "unified legal: ok" : "unified legal: FAILED");
    return bad == 0 ? 0 : 1;
}
