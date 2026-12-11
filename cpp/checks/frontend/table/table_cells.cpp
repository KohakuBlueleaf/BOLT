// Check: the table kind (frontend/table). A cell given only by its field part: from
// triplets (tabulated from the hand-written diffuse slab) and from a kernel; legal; its
// own entries are the entries of the region alone; expressed on entries the assembly
// cut
// where another cell touches it, a column keeps its sum, the table stays reciprocal,
// and
// a kernel is evaluated on the entries it is bound to.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/frontend/table/table_cell.hpp"
#include "bolt/scene/regions.hpp"
#include "bolt/unified/legal.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    constexpr Real STANDARD_ERRORS = 6.0;
    constexpr int N = 3, K = 4;
    const Vec3 HALF{1.0, 1.0, 0.25};
    const Colour RHO{0.7, 0.5, 0.3};

    Region box_region(Vec3 lo, Vec3 hi) {
        Region r;
        r.centre = 0.5 * (lo + hi);
        r.axis = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
        r.half = 0.5 * (hi - lo);
        return r;
    }

    // The table of a hand-written cell's field part as triplets on its own entries.
    std::vector<TableCell::Triplet> tabulate(const HandmadeCell& h) {
        const SparseBlock s = summed_table(h.cell.field);
        std::vector<TableCell::Triplet> t;
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            t.push_back({s.rows[k], s.cols[k], s.vals[k]});
        }
        return t;
    }

    // The columns of a field part's in -> out table by in-entry.
    std::vector<Colour> column_sums(const FieldPart& part, int in_count) {
        std::vector<Colour> sums(static_cast<std::size_t>(in_count), Colour{});
        const SparseBlock s = summed_table(part);
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            sums[static_cast<std::size_t>(s.cols[k])] =
                sums[static_cast<std::size_t>(s.cols[k])] + s.vals[k];
        }
        return sums;
    }

    // The cell of the table, its entries on its own, and the same cell with the box of
    // a second cell standing on a part of its +x face (the assembly cuts that face).
    struct Cut {
        std::vector<UnifiedCell> cells;
        AssembledScene scene;
    };

    Cut cut_scene(const UnifiedCell& table, Vec3 table_half) {
        Cut c;
        c.cells.push_back(table);
        HandmadeCell other = diffuse_slab({0.5, 0.45, 0.4}, N, K, 0, RHO,
                                          SlabParts::RAYS_ONLY,
                                          {2, 2, 8, 1});
        other.cell.placement.origin = {table_half.x + 0.5, 0.3, 0.1};
        c.cells.push_back(other.cell);
        c.scene = assemble(c.cells, 2, 2, 2);
        return c;
    }

    void from_triplets() {
        std::printf("(1) a table from triplets: the diffuse slab tabulated on its own "
                    "bins\n");
        const FieldBuildCounts passage{4, 4, 64, 7};
        HandmadeCell slab = diffuse_slab(HALF, N, K, 5, RHO, SlabParts::BOTH, passage);
        const Region region = box_region({-1.0, -1.0, -0.25}, {1.0, 1.0, 0.25});
        const TableCell table = TableCell::from_triplets(region, N, K, tabulate(slab));
        const CellEntries& own = table.own_entries();
        bool same_entries = own.pieces.size() == slab.entries.pieces.size() &&
                            own.in_count() == slab.entries.in_count();
        for (std::size_t p = 0; same_entries && p < own.pieces.size(); ++p) {
            same_entries = own.pieces[p].face == slab.entries.pieces[p].face &&
                           own.pieces[p].iu == slab.entries.pieces[p].iu &&
                           own.pieces[p].iv == slab.entries.pieces[p].iv &&
                           std::abs(own.pieces[p].area - slab.entries.pieces[p].area) <=
                               1e-12 * own.pieces[p].area;
        }
        expect(same_entries, "the table's own entries are the box's plain entries (" +
                                 std::to_string(own.in_count()) + " in-entries, " +
                                 std::to_string(own.pieces.size()) + " pieces)");
        UnifiedCell cell = table.unified();
        expect(!cell.rays.present() && !cell.source.present()
               && cell.abilities.flags == 0 &&
                   cell.declaration.gives == Gives::FIELD_ONLY,
               "no ray part, no source, no ability; declared FIELD_ONLY");
        // express on the own entries is the table.
        cell.field = cell.callbacks.express(own);
        const SparseBlock a = summed_table(cell.field),
                b = summed_table(slab.cell.field);
        Real worst = 0.0;
        for (std::size_t k = 0; k < a.vals.size() && k < b.vals.size(); ++k) {
            worst = std::max(worst, std::abs(a.vals[k].x - b.vals[k].x));
        }
        expect(a.vals.size() == b.vals.size() && worst <= numerics().check_same_values,
               "express on the own entries gives the tabulated table back (" +
                   std::to_string(a.vals.size()) + " values)");
        LegalOptions o;
        o.field_rays = slab.field_rays;
        o.build = passage;
        o.standard_errors = STANDARD_ERRORS;
        const LegalReport r = legal(cell, own, o);
        expect(r.ok(),
               "legal() on the own entries (the table carries the slab's sampling "
               "noise)");

        // Cut entries: a second cell touches part of the +x face. A column keeps its
        // sum, by
        // area: every in-entry of a piece takes the column of its bin's in-entry of the
        // same
        // square, each value shared among the pieces of the out-entry's bin by their
        // areas.
        Cut c = cut_scene(cell, HALF);
        const CellEntries& cut = c.scene.cell_entries[0];
        const FieldPart part = cell.callbacks.express(cut);
        const std::vector<Colour> sums = column_sums(part, cut.in_count());
        const std::vector<Colour> own_sums = column_sums(slab.cell.field,
                                                         own.in_count());
        std::map<std::tuple<int, int, int>, int> own_piece;
        for (std::size_t p = 0; p < own.pieces.size(); ++p) {
            own_piece[{own.pieces[p].face, own.pieces[p].iu, own.pieces[p].iv}] =
                static_cast<int>(p);
        }
        Real worst_sum = 0.0;
        for (int i = 0; i < cut.in_count(); ++i) {
            const EntryRef r = cut.in_ref[static_cast<std::size_t>(i)];
            const EntryPiece& pc = cut.pieces[static_cast<std::size_t>(r.piece)];
            const int bin = own_piece.at({pc.face, pc.iu, pc.iv});
            const int own_in = own.in_group[static_cast<std::size_t>(bin)].first
                    + r.square;
            const Colour mine = sums[static_cast<std::size_t>(i)];
            const Colour theirs = own_sums[static_cast<std::size_t>(own_in)];
            worst_sum = std::max(worst_sum, std::abs(mine.x - theirs.x));
        }
        expect(cut.pieces.size() > own.pieces.size()
               && worst_sum <= numerics().check_same_values,
               "cut entries (" + std::to_string(cut.pieces.size()) + " pieces for " +
                   std::to_string(own.pieces.size()) +
                   " bins): every column keeps the own column's sum (worst difference "
                   "" +
                   std::to_string(worst_sum) + ")");
        UnifiedCell on_cut = cell;
        on_cut.field = part;
        const LegalReport rc = legal(on_cut, cut, {});
        std::string failing;
        for (const LegalRow& row : rc.rows) {
            if (!row.ok) {
                failing += " " + row.name + " " + std::to_string(row.worst);
            }
        }
        LegalOptions oc;
        oc.field_rays = {};
        oc.standard_errors = STANDARD_ERRORS;
        // The table's reciprocity on the cut entries: the sums over the faces' blocks
        // are the
        // own table's, whose asymmetry is the slab's sampling noise: legal() with the
        // lines
        // of the slab's columns repeated by bin.
        std::vector<int> rays(static_cast<std::size_t>(cut.in_count()), 0);
        for (int i = 0; i < cut.in_count(); ++i) {
            const EntryRef r = cut.in_ref[static_cast<std::size_t>(i)];
            const EntryPiece& pc = cut.pieces[static_cast<std::size_t>(r.piece)];
            const int bin = own_piece.at({pc.face, pc.iu, pc.iv});
            const int own_in = own.in_group[static_cast<std::size_t>(bin)].first
                    + r.square;
            rays[static_cast<std::size_t>(i)] =
                slab.field_rays[static_cast<std::size_t>(own_in)];
        }
        oc.field_rays = rays;
        const LegalReport rn = legal(on_cut, cut, oc);
        std::string failing_n;
        for (const LegalRow& row : rn.rows) {
            if (!row.ok) {
                failing_n += " " + row.name + " " + std::to_string(row.worst);
            }
        }
        expect(rn.ok(),
               "legal() on the cut entries (with the slab's line counts)" + failing_n);
    }

    void from_kernel() {
        std::printf("(2) a table from a kernel, evaluated on the entries it is bound "
                    "to\n");
        const Region region = box_region({-1.0, -1.0, -0.25}, {1.0, 1.0, 0.25});
        // A symmetric, closed-form kernel: reflection toward the half-space of the
        // entry's
        // face with a weight that depends on the cosines and the places: k = c (1 + cos
        // of the angle between the two directions) / total, reciprocal under reversal.
        // Constant part: every in-entry spreads c of its flux over the cell's
        // out-measure.
        const Real c = 0.6;
        const TableCell constant = TableCell::from_kernel(
            region, N, K,
                    [&](const TableEntry&,
                        const TableEntry&) { return Colour{c, c, c}; });
        Real total = 0.0;
        for (const Real m : constant.own_entries().out_measure) {
            total += m;
        }
        // k = c / total: the fraction of an in-entry's flux, summed over all
        // out-entries, is c.
        const TableCell uniform = TableCell::from_kernel(
            region, N, K,
            [c, total](const TableEntry&, const TableEntry&) {
                return Colour{c / total, c / total, c / total};
            });
        UnifiedCell cell = uniform.unified();
        cell.field = cell.callbacks.express(uniform.own_entries());
        const LegalReport r = legal(cell, uniform.own_entries(), {});
        expect(r.ok(),
               "the uniform table (every in-entry sends c of its flux, spread by "
               "measure) is legal");
        Cut cut = cut_scene(cell, {1.0, 1.0, 0.25});
        const CellEntries& e = cut.scene.cell_entries[0];
        const FieldPart part = cell.callbacks.express(e);
        const std::vector<Colour> sums = column_sums(part, e.in_count());
        Real worst = 0.0;
        for (const Colour& s : sums) {
            worst = std::max(worst, std::abs(s.x - c));
        }
        expect(worst <= numerics().check_same_values
               && e.pieces.size() > uniform.own_entries().pieces.size(),
               "on cut entries (" + std::to_string(e.pieces.size())
                       + " pieces) every column still sums to c "
               "(the out-measure is the same however the faces are cut; worst " +
                   std::to_string(worst) + ")");
        UnifiedCell on_cut = cell;
        on_cut.field = part;
        expect(legal(on_cut, e, {}).ok(),
               "the uniform table on the cut entries is legal (reciprocal)");
        // A kernel with structure: the same function of the positions on any cut.
        const TableCell structured = TableCell::from_kernel(
            region, N, K, [total](const TableEntry& in, const TableEntry& out) {
                const Real dist = length(in.position - out.position);
                const Real w = (0.6 + 0.4
                                * dot(in.direction, -1.0 * out.direction)) / total;
                return Colour{w, w, w}
                        * Colour{0.8 / (1.0 + dist), 0.7 / (1.0 + dist),
                                 0.6 / (1.0 + dist)};
            });
        UnifiedCell sc = structured.unified();
        sc.field = sc.callbacks.express(structured.own_entries());
        const LegalReport rs = legal(sc, structured.own_entries(), {});
        std::string failing;
        for (const LegalRow& row : rs.rows) {
            if (!row.ok) {
                failing += " " + row.name + " " + std::to_string(row.worst);
            }
        }
        expect(rs.ok(),
               "a kernel of the places and directions (reversal-symmetric) is legal"
                       + failing);
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    from_triplets();
    from_kernel();
    std::printf("%s\n", bad == 0 ? "table_cells: ok" : "table_cells: FAILED");
    return bad == 0 ? 0 : 1;
}
