// Check (docs/implementation.md 9, field form): every lit column of F0 + F1 + absorbed
// (+ cut + lost, reported) sums to 1 to 1e-12; no value is negative; the scene scaled by
// 10, turned by 37 degrees and moved gives the same tables entry by entry to 1e-12; the
// source of an emitter lying in a face and looking out leaves with no event (s1 = 0) and
// its s0 on every square is Le x area(piece and emitter) x pi / K^2: the totals by
// square to 1e-12, the entries to the position lattice's own error, printed for l_p 4,
// 8, 16 (it must fall).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

#include "bolt/core/squares.hpp"
#include "bolt/field/field_form.hpp"
#include "bolt/cells/make_cells.hpp"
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

    double max_channel(Colour c) { return std::max({std::abs(c.x), std::abs(c.y), std::abs(c.z)}); }

    double map_difference(const ColourTriplets& a, const ColourTriplets& b) {
        auto ma = as_map(a), mb = as_map(b);
        double worst = 0.0;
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

    double vector_difference(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        double worst = 0.0;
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
        expect(cs.worst <= 1e-12, "columns sum to 1");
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
        const double d0 = map_difference(ff.F0, fm.F0), d1 = map_difference(ff.F1, fm.F1);
        const double da = vector_difference(ff.absorbed, fm.absorbed);
        const double e = max_channel(ff.emitted);
        // The source is flux: a scene scaled by 10 emits 100 times the power.
        auto scaled = [](std::vector<Colour> v) {
            for (Colour& c : v) {
                c = 100.0 * c;
            }
            return v;
        };
        const double ds = std::max(vector_difference(scaled(ff.s0), fm.s0),
                                   vector_difference(scaled(ff.s1), fm.s1)) /
                          (e > 0.0 ? e * 100.0 : 1.0);
        std::printf("    moved (x10, 37 deg): F0 %.2e, F1 %.2e, absorbed %.2e, source %.2e "
                    "(of the power)\n",
                    d0, d1, da, ds);
        expect(std::max({d0, d1, da, ds}) <= 1e-12, "the moved cell has the same tables");
    }

    // The emitting triangles of the scene lying in a face of a region and looking out:
    // their region, face and corners in that face's coordinates.
    struct InFace {
        int region, face;
        Polygon corners;
        Colour emitted;
    };

    std::vector<InFace> in_face_emitters(const Scene& s, const Interface& itf) {
        std::vector<InFace> out;
        for (const Triangle& t : s.triangles) {
            const Colour le = s.materials[static_cast<std::size_t>(t.material)].emitted;
            if (max_channel(le) == 0.0) {
                continue;
            }
            const Vec3 m = normalize(cross(t.p[1] - t.p[0], t.p[2] - t.p[0]));
            for (int r = 0; r < static_cast<int>(s.regions.size()); ++r) {
                for (int f = 0; f < Region::FACES; ++f) {
                    const RegionFace rf = s.regions[static_cast<std::size_t>(r)].face(f);
                    const double scale = std::sqrt(rf.area());
                    bool in = dot(m, rf.normal) > 1.0 - 1e-12;
                    for (const Vec3& p : t.p) {
                        in = in && std::abs(dot(p - rf.origin, rf.normal)) <= 1e-12 * scale;
                    }
                    if (!in) {
                        continue;
                    }
                    const PlaneCoords pc = itf.plane(r, f);
                    Polygon poly;
                    for (const Vec3& p : t.p) {
                        poly.push_back(pc.coords(p));
                    }
                    out.push_back({r, f, counter_clockwise(poly), le});
                }
            }
        }
        return out;
    }

    // s0 against Le x area(piece and emitter) x pi / K^2: the worst entry and the worst
    // square total, relative to a whole entry lit, and the largest s1.
    std::pair<double, double> exact_source(const char* name, int n, int K, int l_p,
                                           int l_d) {
        const Scene s = scene_by_name(name, 16, 9);
        const Interface itf = build_interface(s, n, K);
        FieldForm ff;
        build_sources(itf, make_cells(s, own_scene(s)), l_p, l_d, ff);
        const std::vector<InFace> em = in_face_emitters(s, itf);
        const int KK = K * K;
        std::vector<Colour> exact(ff.s0.size());
        for (const InFace& t : em) {
            const PlaneCoords pc = itf.plane(t.region, t.face);
            const double scale = length(cross(pc.eu, pc.ev));
            for (int p = 0; p < static_cast<int>(itf.pieces.size()); ++p) {
                const PositionPiece& pc = itf.pieces[static_cast<std::size_t>(p)];
                if (pc.cell != t.region || pc.face != t.face) {
                    continue;
                }
                const double a = area(intersect(pc.polygons, {t.corners})) * scale;
                for (int k = 0; k < KK; ++k) {
                    const std::size_t e = static_cast<std::size_t>(itf.entry(p, SIDE_OUT, k));
                    exact[e] = exact[e] + (a * PI / KK) * t.emitted;
                }
            }
        }
        double worst = 0.0, s1 = 0.0;
        std::vector<Colour> by_square(static_cast<std::size_t>(KK)), exact_square(by_square);
        for (std::size_t e = 0; e < exact.size(); ++e) {
            const double whole = itf.measure(static_cast<int>(e));
            const double le = max_channel(em.front().emitted);
            worst = std::max(worst, max_channel(ff.s0[e] - exact[e]) / (le * whole));
            s1 = std::max(s1, max_channel(ff.s1[e]));
            const std::size_t k = static_cast<std::size_t>(itf.entry_square(static_cast<int>(e)));
            by_square[k] = by_square[k] + ff.s0[e];
            exact_square[k] = exact_square[k] + exact[e];
        }
        double square = 0.0;
        for (int k = 0; k < KK; ++k) {
            square = std::max(square, max_channel(by_square[static_cast<std::size_t>(k)] -
                                                  exact_square[static_cast<std::size_t>(k)]) /
                                          max_channel(exact_square[static_cast<std::size_t>(k)]));
        }
        std::printf("  %-6s n %d K %d l_p %2d l_d %d: %zu emitters in faces; s0 by square "
                    "%.2e, worst entry %.3e of a whole entry; largest s1 %.2e\n",
                    name, n, K, l_p, l_d, em.size(), square, worst, s1);
        expect(s1 == 0.0, "an emitter in a face looking out has no s1");
        return {square, worst};
    }

    // A panel hung inside a region, facing a floor inside the same region: its whole
    // power leaves or is absorbed (to rounding), nothing is negative, the same for the
    // scene moved, and s0, s1 settle as the lattices refine.
    Scene hung_panel() {
        Scene s;
        s.name = "hung_panel";
        s.materials.push_back({{0.6, 0.5, 0.4}, {}});
        s.materials.push_back({{0.5, 0.5, 0.5}, {4.0, 3.0, 2.0}});
        Region r;
        r.name = "box";
        r.centre = {1.0, 1.0, 1.0};
        r.axis = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
        r.half = {1.0, 1.0, 1.0};
        s.regions.push_back(r);
        auto quad = [&](Vec3 o, Vec3 a, Vec3 b, int m) {
            s.triangles.push_back({{o, o + a, o + a + b}, m, false, -1});
            s.triangles.push_back({{o, o + a + b, o + b}, m, false, -1});
        };
        quad({0.3, 0.2, 0.3}, {0, 0, 1.4}, {1.4, 0, 0}, 0);  // floor, facing +y
        quad({0.7, 1.5, 0.7}, {0.6, 0, 0}, {0, 0, 0.6}, 1);  // panel, facing -y
        return s;
    }

    std::pair<Colour, Colour> hung_source(const Scene& s, int l_p, int l_d, double power) {
        const Interface itf = build_interface(s, 4, 2);
        FieldForm ff;
        build_sources(itf, make_cells(s, own_scene(s)), l_p, l_d, ff);
        Colour s0{}, s1{};
        double smallest = 0.0;
        for (std::size_t e = 0; e < ff.s0.size(); ++e) {
            s0 = s0 + ff.s0[e];
            s1 = s1 + ff.s1[e];
            smallest = std::min({smallest, ff.s0[e].x, ff.s1[e].x});
        }
        const Colour rest = ff.emitted - s0 - s1 - ff.source_absorbed - ff.source_cut -
                            ff.source_lost;
        std::printf("  hung panel l_p %2d l_d %d: emitted %.6f (expected %.6f); s0 %.6f, s1 "
                    "%.6f, absorbed %.6f, lost %.2e; |rest| %.2e; smallest %.2e\n",
                    l_p, l_d, ff.emitted.x / power, 1.0, s0.x / power, s1.x / power,
                    ff.source_absorbed.x / power, ff.source_lost.x / power,
                    max_channel(rest) / power, smallest);
        expect(std::abs(ff.emitted.x / power - 1.0) <= 1e-12, "the panel's power");
        // Rounding of up to millions of terms.
        expect(max_channel(rest) <= 1e-10 * power, "the panel's power is all booked");
        expect(smallest >= 0.0, "no source value negative");
        return {s0, s1};
    }

}  // namespace

int main() {
    std::printf("field form: columns, non-negativity, rigid motion\n");
    identities("room", 4, 2, 4, 2);
    identities("box", 4, 2, 4, 2);
    identities("furnace", 4, 2, 4, 2);
    std::printf("the source of an emitter lying in a face\n");
    std::printf("  (by the lattice until the contract describes the emitter's polygon; then "
                "exact)\n");
    const auto a = exact_source("room", 8, 4, 4, 2);
    exact_source("room", 8, 4, 16, 8);
    const auto c = exact_source("room", 8, 4, 64, 16);
    expect(c.first < a.first && c.second < a.second, "the lattice's error falls");
    std::printf("an emitter inside a region\n");
    const Scene hp = hung_panel();
    const double power = 0.36 * PI * 4.0;
    const auto h1 = hung_source(hp, 4, 2, power);
    const auto h2 = hung_source(hp, 16, 8, power);
    const auto h3 = hung_source(hp, 32, 16, power);
    std::printf("    s0 change %.2e then %.2e; s1 change %.2e then %.2e\n",
                std::abs(h2.first.x - h1.first.x) / power,
                std::abs(h3.first.x - h2.first.x) / power,
                std::abs(h2.second.x - h1.second.x) / power,
                std::abs(h3.second.x - h2.second.x) / power);
    const Scene hm = transform_scene(hp, 10.0, normalize(Vec3{1.0, 2.0, 3.0}), 37.0,
                                     {3.0, -1.0, 2.0});
    const auto hb = hung_source(hm, 4, 2, 100.0 * power);
    const double dm = std::max(max_channel(100.0 * h1.first - hb.first),
                               max_channel(100.0 * h1.second - hb.second)) /
                      (100.0 * power);
    std::printf("    moved (x10, 37 deg): s0, s1 differ by %.2e of the power\n", dm);
    expect(dm <= 1e-12, "the moved panel has the same source");
    return failures == 0 ? 0 : 1;
}
