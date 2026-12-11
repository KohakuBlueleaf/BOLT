// Check (docs/implementation.md 1.1): a box given by planes (cut by no plane) against the
// box: the same pieces, hand-over and table through the map of the faces' second axes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>

#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/regions.hpp"
#include "bolt/scene/scenes.hpp"
#include "common/configs.hpp"
#include "interface_checks.hpp"

using namespace bolt;
using namespace bolt::interface_checks;

namespace {

    // A box given by planes (cut by no plane) against the box: on its faces 0, 2, 4
    // (normal minus an axis) the plane-given face has v = n x u = -the box's v, so its
    // (s, t) is the box's (s, 1 - t), its grid row iv is the box's nv - 1 - iv and its
    // square (ku, kv) the box's (ku, K - 1 - kv); faces 1, 3, 5 are the same. Pieces are
    // matched by that and by their centre; every entry, hand-over value and table value is
    // compared through the map.
    int box_by_planes(const char* name) {
        const Scene a = scene_by_name(name, 4, 4);
        Scene b = a;
        for (Region& r : b.regions) {
            const int n = r.n, K = r.K;
            r = cut_box_region(r, {});
            r.n = n;
            r.K = K;
        }
        const Interface ia = build_interface(a, 6, 4), ib = build_interface(b, 6, 4);
        int bad = 0;
        if (ia.pieces.size() != ib.pieces.size() || ia.face_total() != ib.face_total()) {
            std::printf("  box by planes, %s: %zu pieces against %zu\n", name, ia.pieces.size(),
                        ib.pieces.size());
            return 1;
        }
        for (int fi = 0; fi < ia.face_total(); ++fi) {
            bad += (ia.face_nu[fi] != ib.face_nu[fi] || ia.face_nv[fi] != ib.face_nv[fi]) ? 1 : 0;
        }
        auto centre = [](const Interface& itf, const PositionPiece& p) {
            const PlaneCoords pc = itf.plane(p.cell, p.face);
            Vec3 c{};
            Real w = 0.0;
            for (const Polygon& poly : p.polygons) {
                const Real a = area(poly);
                Vec2 m{};
                for (const Vec2 v : poly) {
                    m = m + (1.0 / poly.size()) * v;
                }
                c = c + a * pc.point(m);
                w += a;
            }
            return (1.0 / w) * c;
        };
        std::vector<int> map(ia.pieces.size(), -1);
        Real worst_area = 0.0;
        for (std::size_t i = 0; i < ia.pieces.size(); ++i) {
            const PositionPiece& p = ia.pieces[i];
            const int fi = ia.face_index(p.cell, p.face);
            const int iv = p.face % 2 == 0 ? ia.face_nv[fi] - 1 - p.iv : p.iv;
            const Vec3 cp = centre(ia, p);
            Real best = INFINITY;
            for (const int j : ib.grid[fi][p.iu + ib.face_nu[fi] * iv]) {
                if (ib.pieces[j].part != p.part) {
                    continue;
                }
                const Real d = length(centre(ib, ib.pieces[j]) - cp);
                if (d < best) {
                    best = d;
                    map[i] = j;
                }
            }
            if (map[i] < 0 || best > numerics().check_piece_match * std::sqrt(p.area)) {
                bad += 1;
                continue;
            }
            worst_area = std::max<Real>(worst_area, std::fabs(ib.pieces[map[i]].area - p.area) / p.area);
        }
        auto entry = [&](int e) {
            const int p = ia.entry_piece(e), K = ia.K_of(ia.pieces[p].cell);
            int k = ia.entry_square(e);
            if (ia.pieces[p].face % 2 == 0) {
                k = k % K + K * (K - 1 - k / K);
            }
            return ib.entry(map[p], ia.entry_side(e), k);
        };
        auto compare = [&](const Triplets& ta, const Triplets& tb, Real& worst) {
            std::unordered_map<long, Real> mb;
            const long ne = ib.entry_count();
            for (std::size_t k = 0; k < tb.vals.size(); ++k) {
                mb[static_cast<long>(tb.rows[k]) * ne + tb.cols[k]] += tb.vals[k];
            }
            long matched = 0;
            for (std::size_t k = 0; k < ta.vals.size(); ++k) {
                const long key = static_cast<long>(entry(ta.rows[k])) * ne + entry(ta.cols[k]);
                const auto it = mb.find(key);
                worst = std::max<Real>(worst, std::fabs(ta.vals[k] - (it == mb.end() ? 0.0 : it->second)));
                matched += it == mb.end() ? 0 : 1;
            }
            return matched == static_cast<long>(ta.vals.size()) &&
                   ta.vals.size() == tb.vals.size();
        };
        Real worst_h = 0.0, worst_g = 0.0, worst_s = 0.0;
        const bool h_same = compare(hand_over(ia, 32), hand_over(ib, 32), worst_h);
        const EmptyTable ga = empty_table(ia, 2, 2), gb = empty_table(ib, 2, 2);
        const bool g_same = compare(ga.G, gb.G, worst_g);
        for (int e = 0; e < ia.entry_count(); ++e) {
            worst_s = std::max<Real>(worst_s, std::fabs(ga.sink[e] - gb.sink[entry(e)]));
        }
        std::printf("  box by planes, %-9s n 6 K 4: %zu pieces matched (%d not), worst area %.2e; "
                    "hand-over values %s, worst %.2e; table q 2 s 2 values %s, worst %.2e, sink "
                    "%.2e\n", name, ia.pieces.size(), bad, worst_area,
                    h_same ? "all matched" : "NOT matched", worst_h,
                    g_same ? "all matched" : "NOT matched", worst_g, worst_s);
        const Real same = numerics().check_same_values;
        const bool ok = bad == 0 && h_same && g_same && worst_area <= same &&
                        worst_h <= same && worst_g <= same && worst_s <= same;
        return ok ? 0 : 1;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int failures = 0;
    for (const char* name : {"box", "room", "two_rooms"}) {
        failures += box_by_planes(name);
    }
    std::printf("identity failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}
