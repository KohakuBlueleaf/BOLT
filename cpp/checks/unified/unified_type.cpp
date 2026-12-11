// Check: the unified cell type (docs/implementation.md 5.1) is a concrete type that a
// trivial cell can be built in and used through. A cube of six faces with one piece and
// one square a face; its field part is expressed on the entries the assembly gives it
// as one sparse table kept by group, applied; the other formats and the reserved
// callback name behave as declared; a placement turns and moves a point exactly and
// back; a ray part answers and writes a row through a receiver. (Values are binary
// fractions: the products and sums are exact, so the comparisons are exact and need no
// tolerance.)
#include <cstdio>
#include <stdexcept>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/unified/storage.hpp"
#include "bolt/unified/unified_cell.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const char* what) {
        std::printf("  %-62s %s\n", what, ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // A receiver that keeps the weights it was given, by unknown.
    class Collect : public Receiver {
    public:
        std::vector<std::pair<Unknown, Colour>> rows;
        void add(const Unknown& unknown, Colour weight) override {
            rows.emplace_back(unknown, weight);
        }
    };

    bool same(Colour a, Colour b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    // The cube [-1, 1]^3: face 2 a + 1 has the normal +e_a, face 2 a the normal -e_a;
    // its own axes are the edges 2 e_(a+1) and 2 e_(a+2) from its lowest corner (the
    // [0, 1]^2 of a box): the faces of the minus sides are left-handed. One grid cell,
    // K = 1.
    CellGeometry cube() {
        CellGeometry g;
        g.K = 1;
        for (int a = 0; a < 3; ++a) {
            for (int s = 0; s < 2; ++s) {
                const Real sign = s == 1 ? 1.0 : -1.0;
                Vec3 e[3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                FaceGeometry f;
                f.eu = 2.0 * e[(a + 1) % 3];
                f.ev = 2.0 * e[(a + 2) % 3];
                f.origin = sign * e[a] - e[(a + 1) % 3] - e[(a + 2) % 3];
                f.hand = s == 1 ? 1 : -1;
                f.polygon = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
                g.faces.push_back(f);
            }
        }
        return g;
    }

    // What the assembly would give a cube whose faces are one piece each.
    CellEntries entries_of(const CellGeometry& g) {
        CellEntries e;
        for (int f = 0; f < static_cast<int>(g.faces.size()); ++f) {
            EntryPiece p;
            p.face = f;
            p.polygons = {g.faces[static_cast<std::size_t>(f)].polygon};
            p.area = area(p.polygons) * g.faces[static_cast<std::size_t>(f)].scale();
            e.pieces.push_back(p);
            e.in_group.push_back({f, 1});
            e.out_group.push_back({f, 1});
            e.in_ref.push_back({f, 0});
            e.out_ref.push_back({f, 0});
            e.neighbours.emplace_back();
            e.in_measure.push_back(p.area * PI);
            e.out_measure.push_back(p.area * PI);
        }
        return e;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    UnifiedCell cell;
    cell.geometry = cube();
    const CellEntries entries = entries_of(cell.geometry);
    bool normals = true;
    for (int f = 0; f < 6; ++f) {
        const Vec3 m = cell.geometry.faces[static_cast<std::size_t>(f)].normal();
        const Real sign = f % 2 == 1 ? 1.0 : -1.0;
        const int a = f / 2;
        normals =
            normals && m[a] == sign && m[(a + 1) % 3] == 0.0 && m[(a + 2) % 3] == 0.0;
    }
    expect(normals, "faces: each normal from the hand and the axes is outward");
    std::printf("cube: %zu faces, %d in-entries, %d out-entries, measure %g\n",
                cell.geometry.faces.size(), entries.in_count(), entries.out_count(),
                entries.in_measure[0]);

    // The field part, expressed on the entries: out p = a x in p + b x in (p + 1), the
    // channels with their own binary fractions; and a private set with an applied
    // block.
    const int n = entries.in_count();
    const Colour wa{0.5, 0.25, 0.125}, wb{0.25, 0.5, 1.0};
    cell.callbacks.express = [&](const CellEntries& e) {
        FieldPart fp;
        std::vector<int> rows, cols, group_of_column;
        std::vector<Colour> vals;
        for (int p = 0; p < e.in_count(); ++p) {
            group_of_column.push_back(e.in_ref[static_cast<std::size_t>(p)].piece);
            rows.push_back(p);
            cols.push_back(p);
            vals.push_back(wa);
            rows.push_back(p);
            cols.push_back((p + 1) % e.in_count());
            vals.push_back(wb);
        }
        Block sparse;
        sparse.from = {SetKind::IN, 0};
        sparse.to = {SetKind::OUT, 0};
        sparse.payload =
            make_sparse_block(rows, cols, vals, group_of_column, e.in_count());
        fp.blocks.push_back(std::move(sparse));
        fp.sets.push_back({"total", 2, 1});
        Block applied;
        applied.from = {SetKind::IN, 0};
        applied.to = {SetKind::PRIVATE, 0};
        applied.payload =
            ApplyBlock{[](const std::vector<Colour>& x, std::vector<Colour>& y) {
                for (const Colour& c : x) {
                    y.at(0) = y.at(0) + c;
                }
            }};
        fp.blocks.push_back(std::move(applied));
        return fp;
    };
    cell.field = cell.callbacks.express(entries);
    const Block& sparse = cell.field.blocks[0];
    expect(sparse.format() == BlockFormat::SPARSE, "the first block is SPARSE");
    const SparseBlock& sb = std::get<SparseBlock>(sparse.payload);
    bool grouped = sb.group_begin.size() == static_cast<std::size_t>(n) + 1;
    for (int g = 0; grouped && g < n; ++g) {
        grouped = sb.group_begin[static_cast<std::size_t>(g)] == 2 * g;
        for (int k = sb.group_begin[static_cast<std::size_t>(g)];
             grouped && k < sb.group_begin[static_cast<std::size_t>(g) + 1]; ++k) {
            grouped = sb.cols[static_cast<std::size_t>(k)] == g;
        }
    }
    expect(grouped && sb.group_begin.back() == 2 * n,
           "triplets kept by the group of their column");

    std::vector<Colour> x(static_cast<std::size_t>(n)), y(static_cast<std::size_t>(n));
    for (int p = 0; p < n; ++p) {
        x[static_cast<std::size_t>(p)] = {Real(p + 1), Real(2 * (p + 1)),
                                          Real(4 * (p + 1))};
    }
    apply_block(sparse, x, y);
    bool exact = true;
    for (int p = 0; p < n; ++p) {
        const Colour want = wa * x[static_cast<std::size_t>(p)] +
                            wb * x[static_cast<std::size_t>((p + 1) % n)];
        exact = exact && same(y[static_cast<std::size_t>(p)], want);
    }
    expect(exact, "y += B x of the sparse block equals the sum by hand, exactly");
    apply_block(sparse, x, y);
    bool twice = true;
    for (int p = 0; p < n; ++p) {
        const Colour want = 2.0 * (wa * x[static_cast<std::size_t>(p)] +
                                   wb * x[static_cast<std::size_t>((p + 1) % n)]);
        twice = twice && same(y[static_cast<std::size_t>(p)], want);
    }
    expect(twice, "a second apply adds (y += B x, not y = B x)");

    std::vector<Colour> total(2);
    apply_block(cell.field.blocks[1], x, total);
    expect(cell.field.blocks[1].format() == BlockFormat::APPLY &&
               same(total[0], {21.0, 42.0, 84.0}) && same(total[1], {}),
           "an APPLY block into a private set calls the cell's callback");

    // The other storage formats of the same block (storage.hpp): the same apply, the same
    // columns, the same triplets; the pairs of groups are 1 x 1 here (K = 1), where a
    // factor pair never pays, so the low rank block keeps them dense.
    {
        std::vector<Colour> ys(static_cast<std::size_t>(n));
        apply_block(sparse, x, ys);
        bool same_apply = true, same_columns = true, same_triplets = true;
        for (const BlockFormat f : {BlockFormat::DENSE, BlockFormat::LOW_RANK}) {
            const Block other = convert_block(sparse, entries, {f, 0.0});
            std::vector<Colour> yo(static_cast<std::size_t>(n));
            apply_block(other, x, yo);
            for (int p = 0; p < n; ++p) {
                same_apply = same_apply && same(yo[static_cast<std::size_t>(p)],
                                                ys[static_cast<std::size_t>(p)]);
                const BlockColumn a = column_of(other, p), b = column_of(sparse, p);
                same_columns = same_columns && a.rows.size() == b.rows.size();
                for (std::size_t k = 0; k < a.rows.size() && k < b.rows.size(); ++k) {
                    same_columns = same_columns && a.rows[k] == b.rows[k] &&
                                   same(a.values[k], b.values[k]);
                }
            }
            const SparseBlock t = triplets_of(other);
            same_triplets = same_triplets && t.vals.size() == sb.vals.size();
        }
        expect(same_apply && same_columns && same_triplets,
               "DENSE and LOW_RANK: the same apply, columns and triplets as SPARSE");
        const BlockCost c = cost_of(sparse);
        const BlockCost d = cost_of(convert_block(sparse, entries, {BlockFormat::DENSE, 0.0}));
        expect(c.stored == 2 * n && c.multiply_adds == 2 * n && d.stored == 2 * n,
               "the stored values and the multiply-adds of a block are counted");
    }
    bool apply_throws = false;
    try {
        Block empty;
        empty.payload = ApplyBlock{};
        apply_block(empty, x, y);
    } catch (const std::logic_error&) {
        apply_throws = true;
    }
    expect(apply_throws, "an APPLY block with no callback throws");
    bool range = false;
    try {
        std::vector<Colour> small(1);
        apply_block(sparse, x, small);
    } catch (const std::out_of_range&) {
        range = true;
    }
    expect(range, "an index out of range throws");

    // The callbacks' reserved name.
    bool reserved = false, taken = false, added = false;
    try {
        cell.callbacks.add(Callbacks::EXPRESS_NAME, {});
    } catch (const std::invalid_argument&) {
        reserved = true;
    }
    Callback cb;
    cb.when = CallbackWhen::AFTER_SOLVE;
    cb.takes = {CallbackTakes::OUT_FIELD};
    cb.products = {"mean"};
    cb.run = [](CellVectors& v) {
        Colour s{};
        for (const Colour& c : v.out_field) {
            s = s + c;
        }
        (*v.products)["mean"] = {s};
    };
    cell.callbacks.add("mean", cb);
    added = cell.callbacks.items.size() == 1;
    try {
        cell.callbacks.add("mean", cb);
    } catch (const std::invalid_argument&) {
        taken = true;
    }
    std::map<std::string, std::vector<Colour>> products;
    CellVectors view;
    view.out_field = y;
    view.products = &products;
    cell.callbacks.items.at("mean").run(view);
    expect(reserved && taken && added && products.at("mean").size() == 1,
           "reserved name refused, a name taken once, a callback runs on a view");

    // Placement: a quarter turn about z and a move; to the world and back, exactly.
    Placement pl;
    pl.axis = {Vec3{0.0, 1.0, 0.0}, Vec3{-1.0, 0.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
    pl.origin = {1.0, 2.0, 3.0};
    const Vec3 p{1.0, 0.5, -2.0};
    const Vec3 w = pl.to_world(p);
    expect(same(w, {0.5, 3.0, 1.0}) && same(pl.to_local(w), p),
           "a placement moves a point there and back");

    // The ray part: answers a line that enters face 1 with a pass out of face 0 and
    // writes one row through the receiver; the source and the abilities hold their
    // flags.
    cell.rays.answer = [](const Line& line, Receiver& r) {
        r.add({{SetKind::OUT, 0}, 3}, line.weight);
        Answer a;
        a.kind = Answer::Kind::PASS;
        a.distance = 2.0;
        a.face = 0;
        a.weight = 0.5 * line.weight;
        return a;
    };
    expect(cell.rays.present(), "the ray part is present once answer is set");
    Line line;
    line.face = 1;
    line.weight = {2.0, 4.0, 8.0};
    Collect c;
    const Answer a = cell.rays.answer(line, c);
    expect(a.kind == Answer::Kind::PASS && same(a.weight, {1.0, 2.0, 4.0}) &&
               c.rows.size() == 1 && c.rows[0].first.index == 3 &&
               same(c.rows[0].second, line.weight),
           "answer: a PASS with a weight and a row through the receiver");
    cell.abilities.set(Ability::EMPTY);
    cell.abilities.set(Ability::SOURCE_ONLY);
    expect(cell.abilities.has(Ability::EMPTY) &&
               cell.abilities.has(Ability::SOURCE_ONLY) &&
               !cell.abilities.has(Ability::LENDS_TRIANGLES),
           "abilities: flags set and read");
    expect(!cell.source.present() && cell.declaration.gives == Gives::BOTH,
           "no source by default; the declaration gives both");

    std::printf("%s\n", bad == 0 ? "unified type: ok" : "unified type: FAILED");
    return bad == 0 ? 0 : 1;
}
