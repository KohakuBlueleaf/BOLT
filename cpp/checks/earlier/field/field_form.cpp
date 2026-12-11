// Check (docs/implementation.md 9, field form): every lit column of F0 + F1 + absorbed
// (+ cut + lost, reported) sums to 1 to 1e-12; no value is negative; the scene scaled by
// 10, turned by 37 degrees and moved gives the same tables entry by entry to 1e-12; every
// in-entry has a ray.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/earlier/field/field_form.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    void expect(bool ok, const char* what) {
        if (!ok) {
            std::printf("    FAIL: %s\n", what);
            failures += 1;
        }
    }

    std::map<std::pair<int, int>, Colour> as_map(const ColourTriplets& t) {
        std::map<std::pair<int, int>, Colour> m;
        for (std::size_t k = 0; k < t.vals.size(); ++k) {
            m[{t.rows[k], t.cols[k]}] = t.vals[k];
        }
        return m;
    }

    Real max_channel(Colour c) { return std::max({std::abs(c.x), std::abs(c.y), std::abs(c.z)}); }

    Real map_difference(const ColourTriplets& a, const ColourTriplets& b) {
        auto ma = as_map(a), mb = as_map(b);
        Real worst = 0.0;
        for (const auto& [k, v] : ma) {
            auto it = mb.find(k);
            worst = std::max(worst, max_channel(it == mb.end() ? v : v - it->second));
        }
        for (const auto& [k, v] : mb) {
            if (!ma.count(k)) {
                worst = std::max(worst, max_channel(v));
            }
        }
        return worst;
    }

    Real vector_difference(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        Real worst = 0.0;
        for (std::size_t e = 0; e < a.size(); ++e) {
            worst = std::max(worst, max_channel(a[e] - b[e]));
        }
        return worst;
    }

    void identities(const char* name, int n, int K, int l_p, int l_d) {
        const Scene s = scene_by_name(name, 16, 9);
        const Interface itf = build_interface(s, n, K);
        const FieldForm ff = field_form(itf, make_cells(s, own_scene(s)), l_p, l_d);
        const ColumnSums cs = column_sums(itf, ff);
        std::printf("  %-7s n %d K %d l_p %d l_d %d: %d columns, positions a piece %d to %d; "
                    "worst |sum - 1| %.2e, smallest %.2e, cut %.2e, lost %.2e\n",
                    name, n, K, l_p, l_d, cs.columns, ff.fewest_points, ff.most_points,
                    cs.worst, cs.smallest, cs.cut, cs.lost);
        expect(ff.fewest_points >= 1, "every in-entry has a ray");
        expect(cs.worst <= numerics().check_field_columns, "columns sum to 1");
        expect(cs.smallest >= 0.0, "no value negative");

        const Scene moved =
            transform_scene(s, 10.0, normalize(Vec3{1.0, 2.0, 3.0}), 37.0, {3.0, -1.0, 2.0});
        const Interface itm = build_interface(moved, n, K);
        if (itm.entry_count() != itf.entry_count()) {
            std::printf("    moved: %d entries against %d\n", itm.entry_count(),
                        itf.entry_count());
            expect(false, "the moved scene has the same entries");
            return;
        }
        const FieldForm fm = field_form(itm, make_cells(moved, own_scene(moved)), l_p, l_d);
        const Real d0 = map_difference(ff.F0, fm.F0), d1 = map_difference(ff.F1, fm.F1);
        const Real da = vector_difference(ff.absorbed, fm.absorbed);
        std::printf("    moved (x10, 37 deg): F0 %.2e, F1 %.2e, absorbed %.2e\n", d0, d1, da);
        expect(std::max({d0, d1, da}) <= numerics().check_field_moved, "the moved cell has the same tables");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::printf("field form: columns, non-negativity, rigid motion\n");
    identities("room", 4, 2, 4, 2);
    identities("box", 4, 2, 4, 2);
    identities("furnace", 4, 2, 4, 2);
    // A region of planes (a pillar of eight faces).
    identities("prism", 4, 2, 4, 2);
    return failures == 0 ? 0 : 1;
}
