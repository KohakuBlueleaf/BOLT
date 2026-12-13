// Check: the analytic kind (frontend/analytic), the cells themselves. A plane or a
// sphere in a convex region (a box and a hexagonal prism): each cell is legal, its ray
// part answers by the formula it is written from, identical cells are built once, and
// the law of each material is the one the pure functions of material/ give.
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/unified/legal.hpp"
#include "../../../apps/frontend/analytic/analytic_scenes.hpp"

using namespace bolt;
using namespace analytic_check;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    constexpr Real STANDARD_ERRORS = 6.0;
    constexpr int N = 3, K = 4;

    bool near(Real a, Real b, Real rel) {
        return std::abs(a - b) <= rel * (std::abs(a) + std::abs(b));
    }
    bool near(Vec3 a, Vec3 b, Real rel) {
        return near(a.x, b.x, rel) && near(a.y, b.y, rel) && near(a.z, b.z, rel);
    }

    class Discard : public Receiver {
    public:
        void add(const Unknown&, Colour) override {}
    };

    CellEntries entries_of(const UnifiedCell& cell) {
        std::vector<UnifiedCell> lone{cell};
        return assemble(lone, 1, 1).cell_entries[0];
    }

    Line enter(const UnifiedCell& c, int face, Vec2 st, Vec3 d) {
        Line l;
        l.start = Line::Start::ENTER;
        l.face = face;
        l.st = st;
        l.origin = c.geometry.faces[static_cast<std::size_t>(face)].point(st);
        l.direction = d;
        l.weight = {1.0, 1.0, 1.0};
        return l;
    }

    const Region BOX = box_region({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0});

    // A hexagonal prism: a region that is not a box.
    Region hexagon() {
        std::vector<Vec3> base;
        for (int i = 0; i < 6; ++i) {
            const Real a = 2.0 * PI * i / 6.0;
            base.push_back({1.2 * std::cos(a), -1.0, -1.2 * std::sin(a)});
        }
        return prism_region("hex", base, {0.0, 1.0, 0.0}, 2.0);
    }

    void legality() {
        std::printf("(1) legality, on a box and on a prism (the entries are the "
                    "assembly's)\n");
        const Region hex = hexagon();
        struct Case {
            std::string name;
            const Region* region;
            UnifiedCell cell;
        };
        PlaneSurface flush;
        flush.in_face = 3;
        flush.material = lambert({0.6, 0.5, 0.4});
        PlaneSurface flush_mirror = flush;
        flush_mirror.material = mirror({0.9, 0.8, 0.7});
        PlaneSurface flush_rough = flush;
        flush_rough.material = rough({0.8, 0.6, 0.3}, 0.5, 0.4);
        PlaneSurface inner;
        inner.point = {0.1, 0.0, 0.0};
        inner.normal = normalize(Vec3{0.3, 1.0, 0.2});
        inner.material = lambert({0.6, 0.5, 0.4});
        inner.two_sided = true;
        PlaneSurface inner_mirror = inner;
        inner_mirror.material = mirror({0.9, 0.8, 0.7});
        inner_mirror.two_sided = false;
        SphereSurface ball;
        ball.centre = {0.1, 0.0, -0.1};
        ball.radius = 0.6;
        ball.law = mirror({0.9, 0.85, 0.8});
        SphereSurface diffuse = ball;
        diffuse.law = lambert({0.6, 0.5, 0.4});
        SphereSurface glass = ball;
        glass.law = Glass{1.5};
        glass.centre = {0.0, 0.0, 0.0};
        SphereSurface metal = ball;
        metal.law = rough({0.6, 0.45, 0.2}, 0.3, 0.5);
        std::vector<Case> cases;
        for (const Region* r : {&BOX, &hex}) {
            const std::string where = r == &BOX ? "box" : "prism";
            const int face = r == &BOX ? 3 : 1;  // the top face
            PlaneSurface f1 = flush, f2 = flush_mirror, f3 = flush_rough;
            f1.in_face = f2.in_face = f3.in_face = face;
            cases.push_back({where + ": Lambert plane in a face", r,
                             AnalyticCell::plane(*r, N, K, f1).unified()});
            cases.push_back({where + ": mirror plane in a face", r,
                             AnalyticCell::plane(*r, N, K, f2).unified()});
            cases.push_back({where + ": glTF plane in a face", r,
                             AnalyticCell::plane(*r, N, K, f3).unified()});
            cases.push_back({where + ": two-sided Lambert plane inside", r,
                             AnalyticCell::plane(*r, N, K, inner).unified()});
            cases.push_back({where + ": mirror plane inside", r,
                             AnalyticCell::plane(*r, N, K, inner_mirror).unified()});
            cases.push_back({where + ": mirror sphere", r,
                             AnalyticCell::sphere(*r, N, K, ball).unified()});
            cases.push_back({where + ": Lambert sphere", r,
                             AnalyticCell::sphere(*r, N, K, diffuse).unified()});
            cases.push_back({where + ": glass sphere", r,
                             AnalyticCell::sphere(*r, N, K, glass).unified()});
            cases.push_back({where + ": glTF sphere", r,
                             AnalyticCell::sphere(*r, N, K, metal).unified()});
        }
        for (const Case& c : cases) {
            LegalOptions o;
            o.build = {4, 4, 64, 3};
            o.standard_errors = STANDARD_ERRORS;
            const CellEntries e = entries_of(c.cell);
            const LegalReport r = legal(c.cell, e, o);
            Real worst = 0.0;
            std::string failing;
            for (const LegalRow& row : r.rows) {
                worst = std::max(worst,
                                 row.worst / (row.bound > 0.0 ? row.bound : 1.0));
                if (!row.ok) {
                    failing += " " + row.name + " " + std::to_string(row.worst) + "/"
                            + std::to_string(row.bound);
                }
            }
            expect(r.ok() && c.cell.declaration.gives == Gives::RAYS_ONLY,
                   c.name + ": legal, " + std::to_string(e.in_count()) +
                       " in-entries, rays only" + failing);
        }
    }

    void answers() {
        std::printf("(2) the ray part answers by its formula\n");
        Discard row;
        const Real tol = numerics().check_legal_round;
        // A Lambert plane in the top face: a line that enters it meets its front at 0;
        // one inside that reaches it meets its back; one through another face leaves.
        {
            PlaneSurface s;
            s.in_face = 3;
            s.material = lambert({0.6, 0.5, 0.4});
            const UnifiedCell c = AnalyticCell::plane(BOX, N, K, s).unified();
            const Line in = enter(c, 3, {0.3, 0.6}, normalize(Vec3{0.2, -1.0, 0.1}));
            const Answer a = c.rays.answer(in, row);
            Line below = enter(c, 2, {0.5, 0.5}, normalize(Vec3{0.0, 1.0, 0.0}));
            const Answer b = c.rays.answer(below, row);
            Line side = enter(c, 1, {0.5, 0.5}, normalize(Vec3{-1.0, 0.1, 0.0}));
            const Answer p = c.rays.answer(side, row);
            expect(a.kind == Answer::Kind::EVENT && a.distance == 0.0 && a.lines == 0 &&
                       a.visibility.side == 1 &&
                       near(a.visibility.geometric_normal, Vec3{0.0, 1.0, 0.0}, tol) &&
                       b.kind == Answer::Kind::ENDED && p.kind == Answer::Kind::PASS &&
                       p.face == 0,
                   "Lambert plane in a face: front at 0 from outside, back ends, the "
                   "side passes");
            // The field-law line: the cosine draw about the normal, weight rho, density
            // cos / pi; the kernel the same law toward a direction.
            const LineDraw d = c.rays.line(a.handle, 0, {0.3, 0.8});
            const KernelValue k = c.rays.kernel(a.handle,
                                                {false, normalize(Vec3{0.3, 0.8,
                                                        -0.2})});
            const Vec3 w = normalize(Vec3{0.3, 0.8, -0.2});
            expect(d.direction.y > 0.0 && near(length(d.direction), 1.0, tol) &&
                       near(d.weight.x, 0.6, tol) &&
                       near(d.density, d.direction.y / PI, tol) &&
                       near(k.value.x, 0.6 * w.y / PI, tol)
                               && near(k.density, w.y / PI, tol),
                   "Lambert plane: field-law line cos / pi with weight rho; kernel rho "
                   "cos / pi");
            const Colour clear = c.rays.transmit({{0.0, 1.5, 0.0}, {0.0, 1.0, 0.0}, 1.0,
                                                  -1, {}});
            const Colour blocked = c.rays.transmit({{0.0, 0.5, 0.0}, {0.0, 1.0, 0.0},
                                                    1.0, -1, {}});
            const Colour ends = c.rays.transmit({{0.0, 0.5, 0.0}, {0.0, 1.0, 0.0}, 0.5,
                                                 -1, {}});
            expect(clear.x == 1.0 && blocked.x == 0.0 && ends.x == 1.0,
                   "transmit: a segment above the plane or ending on it is clear, one "
                   "crossing it is not");
        }
        // The mirror plane inside: reflection law, weight k, the exit on the line.
        {
            PlaneSurface s;
            s.point = {0.0, 0.0, 0.0};
            s.normal = normalize(Vec3{0.3, 1.0, 0.2});
            s.material = mirror({0.9, 0.8, 0.7});
            const UnifiedCell c = AnalyticCell::plane(BOX, N, K, s).unified();
            const Vec3 d = normalize(Vec3{0.2, -0.8, -0.3});
            const Answer a = c.rays.answer(enter(c, 3, {0.4, 0.4}, d), row);
            const Vec3 r = d - (2.0 * dot(d, s.normal)) * s.normal;
            // Where the line meets the plane: o + t d with (o + t d - p0) . n = 0.
            const Vec3 o = c.geometry.faces[3].point({0.4, 0.4});
            const Real t = -dot(o - s.point, s.normal) / dot(d, s.normal);
            const Vec3 q = o + t * d;
            // The exit point is on the reflected line from q.
            const Vec3 back = a.point - q;
            expect(a.kind == Answer::Kind::PASS && near(a.direction, r, tol) &&
                       near(a.weight.x, 0.9, tol) && near(a.weight.z, 0.7, tol) &&
                       near(a.distance, t + length(back), 1e-9) &&
                       length(cross(normalize(back), r)) < 1e-9 && dot(back, r) > 0.0,
                   "mirror plane inside: PASS along the reflected direction, weight k, "
                   "from the meeting point");
            // From the back of a one-sided plane the line ends.
            const Answer e = c.rays.answer(enter(c, 2, {0.4, 0.4},
                                                 normalize(Vec3{0.1, 1.0, 0.0})), row);
            expect(e.kind == Answer::Kind::ENDED,
                   "one-sided mirror plane inside: its back ends the line");
        }
        // The sphere: the hit, the normal, the reflection, the glass weights.
        {
            SphereSurface b;
            b.centre = {0.1, 0.05, -0.1};
            b.radius = 0.6;
            b.law = Glass{1.5};
            const UnifiedCell c = AnalyticCell::sphere(BOX, N, K, b).unified();
            const Vec3 d = normalize(Vec3{0.05, -0.1, -1.0});
            const Line l = enter(c, 5, {0.55, 0.5}, d);
            const Answer a = c.rays.answer(l, row);
            // The first hit by the quadratic.
            const Vec3 o = l.origin, rel = o - b.centre;
            const Real bq = dot(rel, d), cq = dot(rel, rel) - 0.36;
            const Real t = -bq - std::sqrt(bq * bq - cq);
            const Vec3 q = o + t * d;
            const Vec3 n = (1.0 / 0.6) * (q - b.centre);
            expect(a.kind == Answer::Kind::EVENT && a.lines == 2
                   && near(a.distance, t, 1e-9) &&
                       near(a.point, q, 1e-9)
                               && near(a.visibility.geometric_normal, n, 1e-9),
                   "glass sphere: an event at the first hit of the quadratic, two ray "
                   "lines, normal outward");
            // The reflected line (weight F) and the exit chain: F + (1 - F)(1 - F^H) =
            // 1 less the tail, and the incidence is the entry's at every exit.
            const Real c0 = -dot(d, n);
            const Real s2 = (1.0 - c0 * c0) / (1.5 * 1.5);
            const Real ct = std::sqrt(1.0 - s2);
            const Real rs = (c0 - 1.5 * ct) / (c0 + 1.5 * ct),
                    rp = (1.5 * c0 - ct) / (1.5 * c0 + ct);
            const Real F = 0.5 * (rs * rs + rp * rp);
            const LineDraw reflected = c.rays.line(a.handle, 0, {0.5, 0.5});
            const LineDraw chain = c.rays.line(a.handle, 1, {0.37, 0.5});
            const LineDraw none = c.rays.line(a.handle, 2, {0.5, 0.5});
            const Vec3 r = d + (2.0 * c0) * n;
            const Vec3 out_n = normalize(chain.origin - b.centre);
            const Real cut = numerics().sharp_chain_cut_weight;
            expect(near(reflected.weight.x, F, 1e-9)
                   && near(reflected.direction, r, 1e-9) &&
                       none.weight.x == 0.0 &&
                       near(std::abs(dot(chain.direction, out_n)), c0, 1e-9) &&
                       near(length(chain.origin - b.centre), 0.6, 1e-9) &&
                       std::abs((F + chain.weight.x) - 1.0) <= cut,
                   "glass sphere: reflected line weight F(c) with the mirror "
                   "direction; chain exits at the entry's incidence on the "
                   "sphere; F + weight of the exits = 1 to the chain's cut");
            const Colour inside = c.rays.transmit({{0.1, 0.05, 0.5}, {0.0, 0.0, -1.0},
                                                   2.0, -1, {}});
            const Colour touch = c.rays.transmit({{0.9, 0.05, -0.1}, {-1.0, 0.0, 0.0},
                                                  0.2, -1, {}});
            expect(inside.x == 0.0 && touch.x == 1.0,
                   "transmit: a segment through the ball is blocked, one that stops "
                   "short is clear");
        }
        // glTF: the plane's kernel and draw are the law's (the pure functions of
        // material/).
        {
            PlaneSurface s;
            s.in_face = 3;
            s.material = rough({0.8, 0.6, 0.3}, 0.5, 0.4);
            const UnifiedCell c = AnalyticCell::plane(BOX, N, K, s).unified();
            const Vec3 d = normalize(Vec3{0.2, -1.0, 0.3});
            const Answer a = c.rays.answer(enter(c, 3, {0.3, 0.6}, d), row);
            const Vec3 wo = -1.0 * d, wi = normalize(Vec3{-0.3, 0.7, 0.2});
            const KernelValue k = c.rays.kernel(a.handle, {false, wi});
            // The law is frame-independent for an isotropic surface: any tangents give
            // the same value.
            const Frame any{{1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};
            const LawResponse r = rough_response(s.material, any, wo, wi);
            expect(near(k.value.x, r.f.x * wi.y, 1e-6)
                   && near(k.value.y, r.f.y * wi.y, 1e-6) &&
                       near(k.density, r.pdf, 1e-6),
                   "glTF plane: the kernel is f cos and the density the mixture's, by "
                   "rough_response");
            const LineDraw dr = c.rays.line(a.handle, 0, {0.31, 0.77});
            expect(dr.density > 0.0 && near(length(dr.direction), 1.0, 1e-9),
                   "glTF plane: the field-law line is the law's draw");
        }
    }

    // The table of a ray part as triplets by (row, column), summed.
    std::map<std::pair<int, int>, Colour> table_of(const UnifiedCell& c,
                                                   const CellEntries& e,
                                                   const FieldBuildCounts& counts) {
        std::map<std::pair<int, int>, Colour> t;
        const BuiltFieldPart built = build_field_part(c, e, counts);
        const SparseBlock s = summed_table(built.part);
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            Colour& x = t[{s.rows[k], s.cols[k]}];
            x = x + s.vals[k];
        }
        return t;
    }

    // The same operator as the hand-written cell: the framework's builder, with the
    // same lines, gives the same table from the analytic cell and from the hand-written
    // one.
    void same_operators() {
        std::printf("(3) the analytic cells are the hand-written ones' operators\n");
        const FieldBuildCounts counts{4, 4, 64, 5};
        const Region box = box_region({-1.0, -1.0, -0.25}, {1.0, 1.0, 0.25});
        {
            HandmadeCell h = mirror_slab({1.0, 1.0, 0.25}, N, K, 5, {0.9, 0.8, 0.7});
            PlaneSurface s;
            s.in_face = 5;
            s.material = mirror({0.9, 0.8, 0.7});
            const UnifiedCell c = AnalyticCell::plane(box, N, K, s).unified();
            const CellEntries e = entries_of(c);
            const auto a = table_of(c, e, counts), b = table_of(h.cell, e, counts);
            Real worst = 0.0;
            for (const auto& [k, v] : a) {
                const auto it = b.find(k);
                worst = std::max(worst,
                                 it == b.end() ? Real(1.0)
                                         : std::abs(v.x - it->second.x));
            }
            expect(a.size() == b.size() && worst <= numerics().check_same_values &&
                       h.entries.in_count() == e.in_count(),
                   "mirror plane in a face = mirror_slab: the same table (" +
                       std::to_string(a.size()) + " values, worst difference " +
                       std::to_string(worst) + ")");
        }
        {
            const Region cube = box_region({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0});
            HandmadeCell h = glass_ball({1.0, 1.0, 1.0}, N, K, 0.6, 1.5);
            SphereSurface s;
            s.radius = 0.6;
            s.law = Glass{1.5};
            const UnifiedCell c = AnalyticCell::sphere(cube, N, K, s).unified();
            const CellEntries e = entries_of(c);
            // The framework's builder draws its own jittered lines for each cell (keyed by
            // its content), so two cells of one operator give two samples of one table:
            // the blocks (in-face, out-face) of nu T agree within their standard errors.
            const BuiltFieldPart pa = build_field_part(c, e, counts);
            const BuiltFieldPart pb = build_field_part(h.cell, e, counts);
            const auto face_of = [&](int piece) {
                return e.pieces[static_cast<std::size_t>(piece)].face;
            };
            std::map<std::pair<int, int>, Real> sum_a, sum_b, var;
            for (int pass = 0; pass < 2; ++pass) {
                const BuiltFieldPart& built = pass == 0 ? pa : pb;
                const SparseBlock t = summed_table(built.part);
                std::map<std::pair<int, int>, Real> p;
                for (std::size_t k = 0; k < t.vals.size(); ++k) {
                    p[{t.cols[k], face_of(e.out_ref[static_cast<std::size_t>(t.rows[k])]
                                              .piece)}] += t.vals[k].x;
                }
                for (const auto& [ig, v] : p) {
                    const int fi = face_of(e.in_ref[static_cast<std::size_t>(ig.first)].piece);
                    const Real nu = e.in_measure[static_cast<std::size_t>(ig.first)];
                    (pass == 0 ? sum_a : sum_b)[{fi, ig.second}] += nu * v;
                    const Real pc = std::clamp<Real>(v, 0.0, 1.0);
                    var[{fi, ig.second}] += nu * nu * pc * (1.0 - pc) /
                                            built.rays[static_cast<std::size_t>(ig.first)];
                }
            }
            Real worst_z = 0.0;
            for (const auto& [k, v] : sum_a) {
                const Real d = std::abs(v - sum_b[k]);
                const Real sigma = std::sqrt(2.0 * var[k]);
                worst_z = std::max(worst_z, d / std::max<Real>(sigma, 1e-12));
            }
            expect(worst_z < STANDARD_ERRORS,
                   "glass sphere = glass_ball: the blocks of the two builds agree (" +
                       std::to_string(sum_a.size()) + " blocks, worst " +
                       std::to_string(worst_z) + " standard errors)");
        }
    }

    // Identical cells build once: two cells of one operator in their own frames
    // (translated copies of a region and its surface) have one field key and share one
    // built part.
    void identical_cells() {
        std::printf("(4) identical cells build once\n");
        const Region a = box_region({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0});
        const Region b = box_region({4.0, 0.0, 2.0}, {6.0, 2.0, 4.0});
        const Region c = box_region({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.5});
        PlaneSurface sa, sb, sc;
        sa.in_face = sb.in_face = sc.in_face = 3;
        sa.material = sb.material = lambert({0.6, 0.5, 0.4});
        sc.material = lambert({0.6, 0.5, 0.41});
        const UnifiedCell ca = AnalyticCell::plane(a, N, K, sa).unified();
        const UnifiedCell cb = AnalyticCell::plane(b, N, K, sb).unified();
        const UnifiedCell cc = AnalyticCell::plane(a, N, K, sc).unified();
        const UnifiedCell cd = AnalyticCell::plane(c, N, K, sa).unified();
        const FieldBuildCounts counts{3, 3, 64, 1};
        FieldCache cache;
        const CellEntries ea = entries_of(ca), eb = entries_of(cb), ec = entries_of(cc),
                          ed = entries_of(cd);
        const auto pa = cache.get(ca, ea, counts);
        const auto pb = cache.get(cb, eb, counts);
        const long same_hits = cache.hits, same_misses = cache.misses;
        const auto pc = cache.get(cc, ec, counts);
        const auto pd = cache.get(cd, ed, counts);
        expect(ca.declaration.content == cb.declaration.content && pa == pb &&
                   same_hits == 1 && same_misses == 1,
               "two translated copies of one region and one surface: one content id, "
               "one built part");
        expect(ca.declaration.content != cc.declaration.content && pc != pa &&
                   pd != pa && cache.misses == 3,
               "another albedo, or another region of the same surface, is built on its "
               "own");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    legality();
    answers();
    same_operators();
    identical_cells();
    std::printf("%s\n", bad == 0 ? "analytic_cells: ok" : "analytic_cells: FAILED");
    return bad == 0 ? 0 : 1;
}
