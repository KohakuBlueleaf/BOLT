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
    // The extinction of the scatterer that stands for an empty box: so small that
    // almost no line meets an event.
    constexpr Real EMPTY_SIGMA = 1.0e-3;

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

    // A KEPT block with one value, on the cell's first in-entry and first out-entry.
    Block table_block_for_check(const CellEntries& e) {
        Block b;
        b.from = {SetKind::IN, 0};
        b.to = {SetKind::OUT, 0};
        b.arrival = Arrival::KEPT;
        b.payload = make_sparse_block(
            {0}, {0}, {Colour{0.1, 0.1, 0.1}},
            std::vector<int>(static_cast<std::size_t>(e.in_count()), 0), 1);
        return b;
    }

    // Every SPARSE block of the part, to have its values changed in place.
    template <class F> void for_each_sparse(FieldPart& f, F&& fn) {
        for (Block& b : f.blocks) {
            if (b.format() == BlockFormat::SPARSE) {
                fn(std::get<SparseBlock>(b.payload));
            }
        }
    }

    Real max_difference(const SparseBlock& a, const SparseBlock& b, int n_out,
                        int n_in) {
        std::vector<Colour> ta(static_cast<std::size_t>(n_out) * n_in),
            tb(static_cast<std::size_t>(n_out) * n_in);
        for (std::size_t k = 0; k < a.vals.size(); ++k) {
            Colour& x = ta[static_cast<std::size_t>(a.rows[k]) * n_in + a.cols[k]];
            x = x + a.vals[k];
        }
        for (std::size_t k = 0; k < b.vals.size(); ++k) {
            Colour& x = tb[static_cast<std::size_t>(b.rows[k]) * n_in + b.cols[k]];
            x = x + b.vals[k];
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
        const SparseBlock s = summed_table(a.part);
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
            max_difference(summed_table(a.part), summed_table(a2.part),
                           rays.entries.out_count(), rays.entries.in_count());
        const Real other =
            max_difference(summed_table(a.part), summed_table(b.part),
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

    // --- the key of a turned equal cell ---
    std::printf("the builder's key: the same operator in another place, turned, or off "
                "by rounding\n");
    {
        // A cell and its copy whose own-frame numbers are moved by a relative `delta`
        // (the last place or so of what a turn through the world does to them).
        const auto moved = [&](HandmadeCell h, Real delta) {
            const Real k = 1.0 + delta;
            for (FaceGeometry& f : h.cell.geometry.faces) {
                f.origin = k * f.origin;
                f.eu = k * f.eu;
                f.ev = k * f.ev;
                for (Vec2& v : f.polygon) {
                    v = {k * v.x, k * v.y};
                }
            }
            for (EntryPiece& p : h.entries.pieces) {
                for (Polygon& poly : p.polygons) {
                    for (Vec2& v : poly) {
                        v = {k * v.x, k * v.y};
                    }
                }
                p.area = k * k * p.area;
            }
            return h;
        };
        const Real allowance = numerics().field_key_same;
        const FieldBuildCounts c = counts(BUILD_LP, BUILD_LD, 1);
        const HandmadeCell base =
            diffuse_slab(half, n, K, surface, rho, SlabParts::RAYS_ONLY, passage);
        HandmadeCell translated = base;
        translated.cell.placement.origin = {3.0, 4.0, 5.0};
        const HandmadeCell turned = moved(base, 0.01 * allowance);
        const HandmadeCell apart = moved(base, 100.0 * allowance);
        FieldCache cache;
        const auto first = cache.get(base.cell, base.entries, c);
        const auto second = cache.get(translated.cell, translated.entries, c);
        const auto third = cache.get(turned.cell, turned.entries, c);
        const auto fourth = cache.get(apart.cell, apart.entries, c);
        std::printf(
            "  four requests: a cell, its translated copy, a copy off by 0.01 x the "
            "allowance (a turn's rounding), a copy off by 100 x the allowance: %ld "
            "builds, "
            "%ld hits\n",
            cache.misses, cache.hits);
        expect(first == second && first == third,
               "translated and rounding-turned copies share one build");
        expect(first != fourth && cache.misses == 2 && cache.hits == 2,
               "a copy 100 times the allowance off is built apart");
        expect(!(field_key(base.cell, base.entries, c) ==
                 field_key(apart.cell, apart.entries, c)) &&
                   field_key(base.cell, base.entries, c) ==
                       field_key(turned.cell, turned.entries, c),
               "the key says the same: equal within the allowance, apart beyond it");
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

    // --- the builder's two blocks: how the light arrives ---
    std::printf(
        "the builder's blocks (KEPT: no field-law line touched it; MIXED: the rest)\n");
    {
        const auto count = [](const Block& b) {
            return std::get<SparseBlock>(b.payload).vals.size();
        };
        // The diffuse slab: the free passage is KEPT (columns of the other faces), the
        // surface's own columns are MIXED (every line took the field-law line).
        const BuiltFieldPart d =
            build_field_part(rays.cell, rays.entries, counts(BUILD_LP, BUILD_LD, 1));
        bool kept_off_surface = true, mixed_on_surface = true;
        for (int blk = 0; blk < 2; ++blk) {
            const SparseBlock& s = std::get<SparseBlock>(d.part.blocks[blk].payload);
            for (const int c : s.cols) {
                const int piece =
                    rays.entries.in_ref[static_cast<std::size_t>(c)].piece;
                const bool on_surface =
                    rays.entries.pieces[static_cast<std::size_t>(piece)].face ==
                    surface;
                kept_off_surface = kept_off_surface && (blk != 0 || !on_surface);
                mixed_on_surface = mixed_on_surface && (blk != 1 || on_surface);
            }
        }
        expect(
            d.part.blocks.size() == 2 && d.part.blocks[0].arrival == Arrival::KEPT &&
                d.part.blocks[1].arrival == Arrival::MIXED && kept_off_surface &&
                mixed_on_surface,
            "diffuse slab: the passage columns are KEPT, the surface's columns MIXED");
        const HandmadeCell mirror_cell =
            mirror_slab(half, n, K, surface, {0.9, 0.8, 0.7});
        const BuiltFieldPart m = build_field_part(mirror_cell.cell, mirror_cell.entries,
                                                  counts(BUILD_LP, BUILD_LD, 1));
        expect(count(m.part.blocks[0]) > 0 && count(m.part.blocks[1]) == 0,
               "mirror: everything is KEPT (passes only), the MIXED block is empty");
        const HandmadeCell glass = glass_ball({1.0, 1.0, 1.0}, 3, 4, 0.5, 1.5);
        const BuiltFieldPart g =
            build_field_part(glass.cell, glass.entries, counts(BUILD_LP, BUILD_LD, 1));
        expect(count(g.part.blocks[0]) > 0 && count(g.part.blocks[1]) == 0,
               "glass ball: reflection, refraction and passage are KEPT, the MIXED "
               "block is empty");
        const HandmadeCell fog =
            scattering_box({1.0, 1.0, 1.0}, 3, 4, 0.8, {0.9, 0.8, 0.7});
        const BuiltFieldPart f =
            build_field_part(fog.cell, fog.entries, counts(BUILD_LP, BUILD_LD, 1));
        expect(count(f.part.blocks[0]) > 0 && count(f.part.blocks[1]) > 0,
               "scattering box: the passage is KEPT, the scattered light MIXED");
        // A cell with no pass and no ray line given a KEPT block with a value: refused.
        HandmadeCell bad =
            lamp(half, n, K, surface, {0.25, 0.25}, {0.75, 0.75}, {2.0, 1.5, 1.0});
        bad.cell.field = FieldPart{};
        bad.cell.field.blocks.push_back(table_block_for_check(bad.entries));
        const LegalReport r = legal(bad.cell, bad.entries, options_of(bad));
        expect(!row_ok(r, "kept_block"),
               "a lamp (no pass, no ray line) with a KEPT block: refused");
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

    // --- the row kept_block's witness (5.1): the probes at the centres, then drawn lines ---
    std::printf("kept_block: a cell whose lines pass only off the centres, and a cell "
                "that mixes every line\n");
    {
        const auto note_of = [](const LegalReport& r) {
            for (const LegalRow& row : r.rows) {
                if (row.name == "kept_block") {
                    return row.note;
                }
            }
            return std::string("(no row)");
        };
        // The cell `both` (its passage is KEPT) with every line that starts at the
        // centre of a piece's largest polygon ended: the centre probes see neither a
        // pass nor a ray line (the cell lets light through, off the centres).
        HandmadeCell blind = both;
        std::vector<std::pair<int, Vec2>> centres;
        for (const EntryPiece& pc : blind.entries.pieces) {
            const Polygon* best = nullptr;
            for (const Polygon& poly : pc.polygons) {
                if (!best || area(poly) > area(*best)) {
                    best = &poly;
                }
            }
            Vec2 c{};
            for (const Vec2& v : *best) {
                c = c + v;
            }
            centres.push_back({pc.face, (1.0 / static_cast<Real>(best->size())) * c});
        }
        const auto inner = blind.cell.rays.answer;
        blind.cell.rays.answer = [inner, centres](const Line& l, Receiver& r) {
            if (l.start == Line::Start::ENTER) {
                for (const auto& [face, c] : centres) {
                    if (face == l.face && std::abs(l.st.x - c.x) < 1e-12 &&
                        std::abs(l.st.y - c.y) < 1e-12) {
                        Answer a;
                        a.kind = Answer::Kind::ENDED;
                        return a;
                    }
                }
            }
            return inner(l, r);
        };
        const LegalReport rb = legal(blind.cell, blind.entries, options_of(blind));
        std::printf("    centre-blind cell: %s\n", note_of(rb).c_str());
        expect(row_ok(rb, "kept_block"),
               "a legal cell whose lines pass off the centres: kept_block holds by the "
               "drawn lines");
        // The cell `both` whose every pass is ended and every event's lines taken away:
        // its KEPT block holds light that no line can carry unmixed.
        HandmadeCell mixing = both;
        const auto inner2 = mixing.cell.rays.answer;
        mixing.cell.rays.answer = [inner2](const Line& l, Receiver& r) {
            Answer a = inner2(l, r);
            if (a.kind == Answer::Kind::PASS) {
                Answer e;
                e.kind = Answer::Kind::ENDED;
                return e;
            }
            a.lines = 0;
            return a;
        };
        const LegalReport rm = legal(mixing.cell, mixing.entries, options_of(mixing));
        std::printf("    mixing cell: %s\n", note_of(rm).c_str());
        expect(!row_ok(rm, "kept_block"),
               "KEPT light in a cell whose ray part mixes every line: refused by the "
               "drawn lines");
    }

    // --- thin boxes and sampled columns ---
    std::printf(
        "legality of cells that are built by lines: thin boxes, a sampled sum\n");
    {
        // A wall's slab (aspect 20) and the empty thin box (pure free passage): the
        // reciprocity row passes at every builder count and at several keys.
        const Vec3 thin{1.0, 1.0, 0.05};
        bool all_pass = true;
        Real worst = 0.0;
        int runs = 0;
        for (const FieldBuildCounts& cnt : {FieldBuildCounts{2, 2, WALK_EVENTS, 3},
                                            FieldBuildCounts{3, 4, WALK_EVENTS, 4},
                                            FieldBuildCounts{6, 6, WALK_EVENTS, 5}}) {
            for (const std::uint64_t key : {std::uint64_t(11), std::uint64_t(12)}) {
                const HandmadeCell cells[2] = {
                    scattering_box(thin, 4, 4, EMPTY_SIGMA, {1.0, 1.0, 1.0}),
                    diffuse_slab(thin, 4, 4, 5, rho, SlabParts::RAYS_ONLY, passage)};
                for (const HandmadeCell& h : cells) {
                    LegalOptions o = options_of(h);
                    o.build = {cnt.l_p, cnt.l_d, cnt.max_events, key};
                    const LegalReport r = legal(h.cell, h.entries, o);
                    for (const LegalRow& row : r.rows) {
                        if (row.name == "reciprocity") {
                            worst = std::max(worst, row.worst);
                            all_pass = all_pass && row.ok;
                        }
                    }
                    ++runs;
                }
            }
        }
        std::printf("  %d builds of a thin empty box and a thin slab (counts 2x2, 3x4, "
                    "6x6, two keys): "
                    "worst reciprocity ratio %.3f (1 = the allowance)\n",
                    runs, worst);
        expect(all_pass,
               "a thin box passes the reciprocity row at every count and key");
    }
    {
        // A rough surface's sampler has weights above 1 (its albedo is below 1): its
        // sampled column may sum above 1; the row allows the column's own sampling
        // error and refuses a column above 1 beyond it.
        HandmadeCell rough = diffuse_slab(half, 3, 4, surface, {0.95, 0.95, 0.95},
                                          SlabParts::RAYS_ONLY, passage);
        const auto inner = rough.cell.rays.line;
        rough.cell.rays.line = [inner](const Handle& h, int i, Vec2 u) {
            LineDraw d = inner(h, i, u);
            d.weight = (u.x < 0.5 ? 1.5 : 0.5) * d.weight;
            return d;
        };
        const FieldBuildCounts few{3, 3, WALK_EVENTS, 1};
        const BuiltFieldPart built = build_field_part(rough.cell, rough.entries, few);
        const SparseBlock table = summed_table(built.part);
        std::vector<Colour> sums(static_cast<std::size_t>(rough.entries.in_count()));
        for (std::size_t k = 0; k < table.vals.size(); ++k) {
            sums[static_cast<std::size_t>(table.cols[k])] =
                sums[static_cast<std::size_t>(table.cols[k])] + table.vals[k];
        }
        long above = 0;
        for (const Colour& c : sums) {
            above += c.x > 1.0 ? 1 : 0;
        }
        LegalOptions o = options_of(rough);
        o.build = few;
        const LegalReport r = legal(rough.cell, rough.entries, o);
        std::printf("  rough surface, albedo 0.95, weights 1.425 and 0.475, 3 x 3 "
                    "position lines: "
                    "%ld of %d columns sum above 1\n",
                    above, rough.entries.in_count());
        expect(row_ok(r, "column_sums"),
               "a sampled column above 1 within its own sampling error passes");
        // The same with the albedo above 1: refused beyond the allowance.
        HandmadeCell over = diffuse_slab(half, 3, 4, surface, {1.2, 1.2, 1.2},
                                         SlabParts::RAYS_ONLY, passage);
        const LegalReport q = legal(over.cell, over.entries, options_of(over));
        expect(!row_ok(q, "column_sums"),
               "a column above 1 beyond its allowance still fails");
    }

    // --- a pair that is zero on one side and rounding on the other ---
    std::printf("reciprocity: a rounding zero on one side of a pair\n");
    {
        // Six pieces (K = 1, one piece a face), every piece sending 0.1 to every other
        // by a symmetric table: reciprocal. Then the pair (1 <- 0) and (0 <- 1) made
        // one exactly 0 and the other 1e-17, then 0.05.
        const CellGeometry g = box_geometry({1.0, 1.0, 1.0}, 1, 1);
        const CellEntries e = box_entries(g);
        const auto cell_with = [&](Real a, Real b) {
            UnifiedCell c;
            c.geometry = g;
            c.declaration.gives = Gives::FIELD_ONLY;
            std::vector<int> rows, cols, group;
            std::vector<Colour> vals;
            for (int p = 0; p < 6; ++p) {
                group.push_back(p);
                for (int q = 0; q < 6; ++q) {
                    if (p == q) {
                        continue;
                    }
                    Real v = 0.1;
                    if (p == 0 && q == 1) {
                        v = a;
                    } else if (p == 1 && q == 0) {
                        v = b;
                    }
                    rows.push_back(p);
                    cols.push_back(q);
                    vals.push_back({v, v, v});
                }
            }
            Block block;
            block.from = {SetKind::IN, 0};
            block.to = {SetKind::OUT, 0};
            block.payload = make_sparse_block(rows, cols, vals, group, 6);
            c.field.blocks.push_back(std::move(block));
            return c;
        };
        LegalOptions o;
        o.standard_errors = STANDARD_ERRORS;
        const LegalReport same = legal(cell_with(0.1, 0.1), e, o);
        const LegalReport rounding = legal(cell_with(0.0, 1.0e-17), e, o);
        const LegalReport one_sided = legal(cell_with(0.0, 0.05), e, o);
        std::printf(
            "    exact pair: reciprocity %s; 0 against 1e-17: %s (worst %.3g); 0 "
            "against "
            "0.05: %s\n",
            row_ok(same, "reciprocity") ? "ok" : "FAILS",
            row_ok(rounding, "reciprocity") ? "ok" : "FAILS",
            [&] {
                for (const LegalRow& r : rounding.rows) {
                    if (r.name == "reciprocity") {
                        return r.worst;
                    }
                }
                return Real(0);
            }(),
            row_ok(one_sided, "reciprocity") ? "ok" : "FAILS");
        expect(row_ok(same, "reciprocity") && row_ok(rounding, "reciprocity"),
               "a pair of 0 and rounding size is equal, not infinitely far");
        expect(!row_ok(one_sided, "reciprocity"), "a truly one-sided pair still fails");
    }

    // --- the glass ball's reciprocity against the builder's lines ---
    std::printf("the glass ball: reciprocity worst ratio (1 = the allowance) by lines "
                "and key\n");
    {
        const HandmadeCell ball = glass_ball({1.0, 1.0, 1.0}, 3, 4, 0.5, 1.5);
        Real highest = 0.0;
        for (const int l : {4, 8, 16}) {
            std::printf("    %2d x %-2d lines:", l, l);
            for (const std::uint64_t key : {17, 18, 19}) {
                LegalOptions o = options_of(ball);
                o.build = {l, l, WALK_EVENTS, key};
                const LegalReport r = legal(ball.cell, ball.entries, o);
                for (const LegalRow& row : r.rows) {
                    if (row.name == "reciprocity") {
                        std::printf(" %.3f", row.worst);
                        highest = std::max(highest, row.worst);
                    }
                }
            }
            std::printf("\n");
        }
        expect(highest <= 1.0, "the glass ball's reciprocity stays below its allowance "
                               "at 4, 8 and 16 lines");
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
        for_each_sparse(neg.cell.field, [](SparseBlock& s) {
            for (Colour& v : s.vals) {
                v = -1.0 * v;
            }
        });
        const LegalReport r = legal(neg.cell, neg.entries, options_of(neg));
        expect(!row_ok(r, "non_negative"), "a negated field part: refused as negative");
    }
    {
        HandmadeCell skew = both;
        // Halve the value of one entry of in-entry 0.
        bool done = false;
        for_each_sparse(skew.cell.field, [&done](SparseBlock& s) {
            for (std::size_t k = 0; k < s.vals.size() && !done; ++k) {
                if (s.cols[k] == 0 && s.vals[k].x > 0.0) {
                    s.vals[k] = 0.5 * s.vals[k];
                    done = true;
                }
            }
        });
        const LegalReport r = legal(skew.cell, skew.entries, options_of(skew));
        print_report("one value halved", r);
        expect(!row_ok(r, "reciprocity") || !row_ok(r, "both_parts"),
               "one value halved: reciprocity or the builder's comparison refuses it");
    }
    {
        HandmadeCell off = both;
        for_each_sparse(off.cell.field, [](SparseBlock& s) {
            for (Colour& v : s.vals) {
                v = 0.9 * v;
            }
        });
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
