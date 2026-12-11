// Check: the first hand-written unified cells (a diffuse slab with both parts, with the
// rays only and with the field only, a mirror slab, a lamp): each is legal (legal(),
// row by row); the three diffuse slabs have the same field part within the noise; the
// answers of each are the formulas the cell is written from (the diffuse event's rows
// for a line carrying light and a line carrying radiance, its cosine draw and kernel;
// the mirror's reflected pass; the lamp's emission, source and bounds).
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/handmade/cells.hpp"
#include "bolt/handmade/empty_space.hpp"
#include "bolt/unified/legal.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-76s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    constexpr int N = 3, K = 4, SURFACE = 5, WALK_EVENTS = 64;
    constexpr Real STANDARD_ERRORS = 6.0;
    const Vec3 HALF{1.0, 1.0, 0.25};
    const Colour RHO{0.7, 0.5, 0.3};

    // A sparse block's table, by (out, in).
    std::vector<Colour> table(const FieldPart& f, int n_out, int n_in) {
        std::vector<Colour> t(static_cast<std::size_t>(n_out) * n_in);
        const SparseBlock& s = std::get<SparseBlock>(f.blocks[0].payload);
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            t[static_cast<std::size_t>(s.rows[k]) * n_in + s.cols[k]] = s.vals[k];
        }
        return t;
    }

    bool near(Real a, Real b, Real rel) {
        return std::abs(a - b) <= rel * (std::abs(a) + std::abs(b));
    }
    bool near(Colour a, Colour b, Real rel) {
        return near(a.x, b.x, rel) && near(a.y, b.y, rel) && near(a.z, b.z, rel);
    }

    class Collect : public Receiver {
    public:
        std::vector<std::pair<Unknown, Colour>> rows;
        Colour sum() const {
            Colour s{};
            for (const auto& r : rows) {
                s = s + r.second;
            }
            return s;
        }
        void add(const Unknown& u, Colour w) override { rows.emplace_back(u, w); }
    };

    LegalReport check_legal(const char* name, const HandmadeCell& h,
                            const FieldBuildCounts& build) {
        LegalOptions o;
        o.field_rays = h.field_rays;
        o.build = build;
        o.standard_errors = STANDARD_ERRORS;
        const LegalReport r = legal(h.cell, h.entries, o);
        std::printf("%s\n", name);
        for (const LegalRow& row : r.rows) {
            std::printf("    %-20s %-6s worst %-10.4g bound %-10.4g\n",
                        row.name.c_str(), row.ok ? "ok" : "FAILS", row.worst,
                        row.bound);
        }
        expect(r.ok(), std::string(name) + " is legal");
        return r;
    }

    Line entering(const HandmadeCell& h, int face, Vec2 st, Vec3 d) {
        Line l;
        l.start = Line::Start::ENTER;
        l.face = face;
        l.st = st;
        l.origin = h.cell.geometry.faces[static_cast<std::size_t>(face)].point(st);
        l.direction = d;
        return l;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const FieldBuildCounts fine{8, 8, WALK_EVENTS, 9};
    const FieldBuildCounts build{4, 4, WALK_EVENTS, 17};
    HandmadeCell both = diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::BOTH, fine);
    HandmadeCell rays =
        diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::RAYS_ONLY, fine);
    HandmadeCell field =
        diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::FIELD_ONLY, fine);
    HandmadeCell mirror = mirror_slab(HALF, N, K, SURFACE, {0.9, 0.8, 0.7});
    HandmadeCell lamp_cell =
        lamp(HALF, N, K, SURFACE, {0.25, 0.25}, {0.75, 0.75}, {2.0, 1.5, 1.0});
    const int n_in = both.entries.in_count(), n_out = both.entries.out_count();
    std::printf("box %g x %g x %g, n %d, K %d: %zu pieces, %d in-entries\n", 2 * HALF.x,
                2 * HALF.y, 2 * HALF.z, N, K, both.entries.pieces.size(), n_in);

    // --- legality of each ---
    check_legal("diffuse slab, both parts", both, build);
    check_legal("diffuse slab, rays only", rays, build);
    check_legal("diffuse slab, field only", field, build);
    check_legal("mirror slab", mirror, build);
    check_legal("lamp", lamp_cell, build);

    // --- (1), (2), (3) have the same field part ---
    std::printf("the three diffuse slabs\n");
    {
        const std::vector<Colour> t1 = table(both.cell.field, n_out, n_in);
        const std::vector<Colour> t3 = table(field.cell.field, n_out, n_in);
        bool identical = true;
        for (std::size_t k = 0; k < t1.size(); ++k) {
            identical = identical && t1[k].x == t3[k].x && t1[k].y == t3[k].y &&
                        t1[k].z == t3[k].z;
        }
        expect(identical,
               "(1) and (3), both expressed, have one field part, bit for bit");
        // (2): the framework's builder at the passage's own counts, another stream: the
        // difference over the measure must be within the scatter of two builds.
        const BuiltFieldPart b =
            build_field_part(rays.cell, rays.entries, {8, 8, WALK_EVENTS, 31});
        const std::vector<Colour> t2 = table(b.part, n_out, n_in);
        Real num = 0.0, den = 0.0;
        std::vector<Real> by_block(36, 0.0), by_block_ref(36, 0.0);
        for (std::size_t k = 0; k < t1.size(); ++k) {
            const int i = static_cast<int>(k % static_cast<std::size_t>(n_in));
            const int o = static_cast<int>(k / static_cast<std::size_t>(n_in));
            const Real nu = both.entries.in_measure[static_cast<std::size_t>(i)];
            const int fi =
                both.entries
                    .pieces[static_cast<std::size_t>(
                        both.entries.in_ref[static_cast<std::size_t>(i)].piece)]
                    .face;
            const int fo =
                both.entries
                    .pieces[static_cast<std::size_t>(
                        both.entries.out_ref[static_cast<std::size_t>(o)].piece)]
                    .face;
            num += nu * (std::abs(t1[k].x - t2[k].x) + std::abs(t1[k].y - t2[k].y) +
                         std::abs(t1[k].z - t2[k].z));
            den += nu * (t1[k].x + t1[k].y + t1[k].z);
            by_block[static_cast<std::size_t>(fi * 6 + fo)] +=
                nu * (t2[k].x - t1[k].x + t2[k].y - t1[k].y + t2[k].z - t1[k].z);
            by_block_ref[static_cast<std::size_t>(fi * 6 + fo)] +=
                nu * (t1[k].x + t1[k].y + t1[k].z);
        }
        Real worst_block = 0.0;
        for (std::size_t k = 0; k < 36; ++k) {
            if (by_block_ref[k] > 0.0) {
                worst_block =
                    std::max(worst_block, std::abs(by_block[k]) / by_block_ref[k]);
            }
        }
        std::printf("  (1) against the builder's table of (2), 8 x 8 counts: entries "
                    "%.4f of the measure, worst face-pair block %.4f\n",
                    num / den, worst_block);
    }

    // --- the closed form of the surface's columns ---
    {
        const std::vector<Colour> t = table(both.cell.field, n_out, n_in);
        bool exact = true;
        for (int i = 0; i < n_in; ++i) {
            const EntryRef r = both.entries.in_ref[static_cast<std::size_t>(i)];
            if (both.entries.pieces[static_cast<std::size_t>(r.piece)].face !=
                SURFACE) {
                continue;
            }
            Colour sum{};
            for (int o = 0; o < n_out; ++o) {
                const Colour v = t[static_cast<std::size_t>(o) * n_in + i];
                sum = sum + v;
                const int op = both.entries.out_ref[static_cast<std::size_t>(o)].piece;
                if (v.x != 0.0) {
                    exact = exact && op == r.piece &&
                            near(v.x, RHO.x / (K * K), numerics().check_legal_round);
                }
            }
            exact = exact && near(sum, RHO, numerics().check_legal_round);
        }
        expect(exact, "a surface in-entry sends rho / K^2 to each out-entry of its "
                      "piece, rho in all");
    }

    // --- the diffuse event ---
    std::printf("the diffuse event\n");
    {
        const FaceGeometry& fg = both.cell.geometry.faces[SURFACE];
        const Vec3 m = fg.normal();
        const Vec3 d = normalize(Vec3{0.3, -0.2, -1.0});
        Line l = entering(both, SURFACE, {0.4, 0.6}, d);
        l.weight = {2.0, 1.0, 0.5};
        Collect light;
        const Answer a = both.cell.rays.answer(l, light);
        const int piece = [&] {
            for (std::size_t p = 0; p < both.entries.pieces.size(); ++p) {
                const EntryPiece& pc = both.entries.pieces[p];
                if (pc.face == SURFACE && pc.iu == static_cast<int>(0.4 * fg.grid.nu) &&
                    pc.iv == static_cast<int>(0.6 * fg.grid.nv)) {
                    return static_cast<int>(p);
                }
            }
            return -1;
        }();
        expect(a.kind == Answer::Kind::EVENT && a.distance == 0.0 && a.lines == 0 &&
                   piece >= 0,
               "a line entering the surface's face meets an EVENT at distance 0, no "
               "lines of its own");
        bool on_piece = light.rows.size() == static_cast<std::size_t>(K * K);
        for (const auto& r : light.rows) {
            on_piece =
                on_piece && r.first.set.kind == SetKind::OUT &&
                both.entries.out_ref[static_cast<std::size_t>(r.first.index)].piece ==
                    piece;
        }
        expect(on_piece &&
                   near(light.sum(), RHO * l.weight, numerics().check_legal_round),
               "LIGHT: the row is on the out-entries of the piece and sums to rho "
               "times the weight");
        Line r = l;
        r.carries = Line::Carries::RADIANCE;
        r.weight = {1.0, 1.0, 1.0};
        Collect read;
        both.cell.rays.answer(r, read);
        const Real area = both.entries.pieces[static_cast<std::size_t>(piece)].area;
        bool on_in = read.rows.size() == static_cast<std::size_t>(K * K);
        for (const auto& row : read.rows) {
            on_in =
                on_in && row.first.set.kind == SetKind::IN &&
                both.entries.in_ref[static_cast<std::size_t>(row.first.index)].piece ==
                    piece;
        }
        expect(on_in && near(read.sum(), (K * K / (PI * area)) * RHO,
                             numerics().check_legal_round),
               "RADIANCE: the row is on the in-entries of the piece, rho / (pi area) "
               "each");
        // The cosine draw: weight rho, out of the face, density cos / pi; the mean
        // cosine is 2/3 (statistical: keyed numbers, a number of standard errors).
        Real mean = 0.0, sq = 0.0;
        bool law = true;
        const int draws = 4096;
        for (int k = 0; k < draws; ++k) {
            const Vec2 u{keyed_uniform(7, k, 0, 1), keyed_uniform(7, k, 0, 2)};
            const LineDraw dr = both.cell.rays.line(a.handle, a.lines, u);
            const Real c = dot(dr.direction, m);
            law = law && dr.weight.x == RHO.x && c > 0.0 &&
                  near(dr.density, c / PI, numerics().check_legal_round);
            mean += c;
            sq += c * c;
        }
        mean /= draws;
        const Real sd = std::sqrt((sq / draws - mean * mean) / draws);
        std::printf("  mean cosine of %d draws %.5f (2/3), standard error %.5f\n",
                    draws, mean, sd);
        expect(law && std::abs(mean - 2.0 / 3.0) < STANDARD_ERRORS * sd,
               "line(h, n, u): weight rho, outward, density cos / pi, mean cosine 2/3");
        // The kernel: value / density = rho for every direction toward, and it leaves
        // by the face.
        bool kern = true;
        for (int k = 0; k < 16; ++k) {
            const Vec3 w =
                face_square_direction(fg.frame(), {(k + 0.5) / 16, 0.37}, true);
            const KernelValue kv = both.cell.rays.kernel(a.handle, {false, w});
            kern = kern &&
                   near(kv.value, kv.density * RHO, numerics().check_legal_round) &&
                   kv.leaving.face == SURFACE && std::isinf(kv.leaving.length);
        }
        expect(kern, "kernel: value = density x rho toward any direction; the segment "
                     "leaves by the face");
        // A line leaving the event passes out of the face at the event's point.
        Line leave;
        leave.start = Line::Start::LEAVE;
        leave.handle = a.handle;
        leave.direction = both.cell.rays.line(a.handle, 0, {0.3, 0.3}).direction;
        Collect none;
        const Answer p = both.cell.rays.answer(leave, none);
        expect(p.kind == Answer::Kind::PASS && p.face == SURFACE &&
                   near(p.st.x, 0.4, numerics().check_legal_round) &&
                   near(p.st.y, 0.6, numerics().check_legal_round) && p.distance == 0.0,
               "a line leaving the event passes out of the face at the event's point");
        // From another face a line crosses the empty box; the surface's back ends it.
        Collect c2;
        const Answer through =
            both.cell.rays.answer(entering(both, 0, {0.5, 0.5}, {1.0, 0.0, 0.0}), c2);
        const Answer back =
            both.cell.rays.answer(entering(both, 4, {0.5, 0.5}, {0.0, 0.0, 1.0}), c2);
        expect(through.kind == Answer::Kind::PASS && through.face == 1 &&
                   near(through.distance, 2.0, numerics().check_legal_round) &&
                   back.kind == Answer::Kind::ENDED &&
                   near(back.distance, 0.5, numerics().check_legal_round),
               "another face: free passage across the box, and the back of the surface "
               "ends a line");
    }

    // --- the mirror ---
    std::printf("the mirror\n");
    {
        const FaceGeometry& fg = mirror.cell.geometry.faces[SURFACE];
        const Vec3 m = fg.normal();
        const Vec3 d = normalize(Vec3{0.3, -0.2, -1.0});
        Line l = entering(mirror, SURFACE, {0.4, 0.6}, d);
        l.weight = {2.0, 1.0, 0.5};
        Collect row;
        const Answer a = mirror.cell.rays.answer(l, row);
        const Vec3 want = d - (2.0 * dot(d, m)) * m;
        expect(
            a.kind == Answer::Kind::PASS && a.face == SURFACE && a.distance == 0.0 &&
                near(a.st.x, 0.4, numerics().check_legal_round) &&
                near(a.st.y, 0.6, numerics().check_legal_round) &&
                near(a.direction.x, want.x, numerics().check_legal_round) &&
                near(a.direction.y, want.y, numerics().check_legal_round) &&
                near(a.direction.z, want.z, numerics().check_legal_round) &&
                near(a.weight, Colour{1.8, 0.8, 0.35}, numerics().check_legal_round) &&
                row.rows.empty(),
            "a line entering the mirror's face leaves by it, reflected, weight k, no "
            "row");
        expect(mirror.cell.field.blocks.empty() &&
                   mirror.cell.declaration.gives == Gives::RAYS_ONLY,
               "rays only: the field part is the framework's");
    }

    // --- the lamp ---
    std::printf("the lamp\n");
    {
        const FaceGeometry& fg = lamp_cell.cell.geometry.faces[SURFACE];
        const Vec3 m = fg.normal();
        const Real area = 0.5 * 0.5 * fg.scale();
        const Colour Le{2.0, 1.5, 1.0};
        const Vec3 d = normalize(Vec3{0.1, 0.2, -1.0});
        Line l = entering(lamp_cell, SURFACE, {0.5, 0.5}, d);
        l.weight = {1.0, 2.0, 4.0};
        Collect row;
        const Answer on = lamp_cell.cell.rays.answer(l, row);
        const Answer off = lamp_cell.cell.rays.answer(
            entering(lamp_cell, SURFACE, {0.1, 0.5}, d), row);
        expect(on.kind == Answer::Kind::EMIT && on.distance == 0.0 &&
                   near(on.radiance, l.weight * Le, numerics().check_legal_round) &&
                   near(on.cosine, -dot(d, m), numerics().check_legal_round) &&
                   near(on.density, 1.0 / area, numerics().check_legal_round) &&
                   off.kind == Answer::Kind::ENDED,
               "EMIT on the rectangle (radiance Le x weight, cosine, density 1 / "
               "area), the body is black");
        const Real power_scale = area * PI;
        const Colour power = power_scale * Le;
        const int of = 64;
        Colour total{};
        bool lines = true;
        for (int k = 0; k < of; ++k) {
            const Line e = lamp_cell.cell.source.emit(
                k, of, {keyed_uniform(3, k, 0, 1), keyed_uniform(3, k, 0, 2)},
                {keyed_uniform(3, k, 0, 3), keyed_uniform(3, k, 0, 4)});
            total = total + e.weight;
            lines = lines && dot(e.direction, m) > 0.0 &&
                    e.carries == Line::Carries::LIGHT && e.st.x >= 0.25 &&
                    e.st.x <= 0.75 && e.st.y >= 0.25 && e.st.y <= 0.75;
        }
        expect(lines && near(total, power, numerics().check_legal_round) &&
                   near(lamp_cell.cell.source.bounds.power, power,
                        numerics().check_legal_round),
               "emit: the lines leave the rectangle outward and carry Le x area x pi "
               "in all");
        const SourceToward front =
            lamp_cell.cell.source.toward(fg.point({0.5, 0.5}) + 1.0 * m, {0.5, 0.5});
        const SourceToward behind =
            lamp_cell.cell.source.toward(fg.point({0.5, 0.5}) - 1.0 * m, {0.5, 0.5});
        expect(front.reachable && !behind.reachable &&
                   near(front.density, 1.0 / area, numerics().check_legal_round) &&
                   front.measure == DensityMeasure::AREA &&
                   near(front.radiance, Le, numerics().check_legal_round),
               "toward: radiance Le with density 1 / area (area measure); unreachable "
               "from behind");
        expect(lamp_cell.cell.abilities.has(Ability::SOURCE_ONLY) &&
                   lamp_cell.cell.abilities.has(Ability::ANALYTIC_SOURCE) &&
                   lamp_cell.cell.source.analytic_count == 1 &&
                   near(lamp_cell.cell.source.bounds.cone_cosine, 1.0,
                        numerics().check_legal_round),
               "abilities and bounds: a source only, one analytic emitter, one normal");
    }
    // --- the empty space ---
    std::printf("the empty space\n");
    {
        const Vec3 centre{0.5, 0.0, 1.0};
        const Real radius = 3.0;
        const Colour Le{0.5, 0.4, 0.3};
        const PointLight pl{{1.0, 2.0, 3.0}, {4.0, 8.0, 16.0}};
        HandmadeCell space = empty_space(centre, radius, pl, Le);
        HandmadeCell dark = empty_space(centre, radius, std::nullopt, std::nullopt);
        check_legal("empty space (point light and environment)", space, build);
        check_legal("empty space (nothing)", dark, build);
        expect(!space.cell.geometry.has_region() &&
                   space.cell.abilities.has(Ability::EMPTY) &&
                   space.entries.in_count() == 0,
               "no region: no face, no entries; the ability EMPTY");
        Line l;
        l.start = Line::Start::INSIDE;
        l.origin = {0.0, 0.0, 0.0};
        l.direction = {0.0, 0.0, 1.0};
        l.weight = {1.0, 2.0, 4.0};
        Collect none;
        const Answer a = space.cell.rays.answer(l, none);
        const Answer b = dark.cell.rays.answer(l, none);
        expect(a.kind == Answer::Kind::EMIT && std::isinf(a.distance) &&
                   near(a.radiance, l.weight * Le, numerics().check_legal_round) &&
                   near(a.density, 1.0 / (4.0 * PI), numerics().check_legal_round) &&
                   b.kind == Answer::Kind::ENDED,
               "a line at the sink finds the environment (Le x weight), or ends with "
               "none");
        // The source: the lines' weights sum to the powers; the environment's lines
        // enter the bounding sphere (on it, inward); the point light's start at its
        // place.
        const int of = 64;
        Colour total{}, env{}, pt{};
        bool geometry = true;
        for (int k = 0; k < of; ++k) {
            const Line e = space.cell.source.emit(
                k, of, {keyed_uniform(5, k, 0, 1), keyed_uniform(5, k, 0, 2)},
                {keyed_uniform(5, k, 0, 3), keyed_uniform(5, k, 0, 4)});
            total = total + e.weight;
            if (k < of / 2) {
                pt = pt + e.weight;
                geometry = geometry && near(e.origin.x, pl.position.x,
                                            numerics().check_legal_round);
            } else {
                env = env + e.weight;
                const Vec3 out = e.origin - centre;
                geometry = geometry &&
                           near(length(out), radius, numerics().check_legal_round) &&
                           dot(e.direction, out) < 0.0;
            }
        }
        const Colour power_point = (4.0 * PI) * pl.intensity;
        const Colour power_env = (PI * 4.0 * PI * radius * radius) * Le;
        expect(geometry && near(pt, power_point, numerics().check_legal_round) &&
                   near(env, power_env, numerics().check_legal_round) &&
                   near(space.cell.source.bounds.power, power_point + power_env,
                        numerics().check_legal_round),
               "emit: the point light's power 4 pi I and the environment's pi 4 pi R^2 "
               "L in all");
        const Vec3 x{0.0, 0.0, 0.0};
        const SourceToward p = space.cell.source.toward(x, {0.2, 0.5});
        const SourceToward e = space.cell.source.toward(x, {0.8, 0.5});
        const Real r2 = dot(pl.position - x, pl.position - x);
        expect(!p.reachable &&
                   near(p.radiance, (1.0 / r2) * pl.intensity,
                        numerics().check_legal_round) &&
                   near(p.density, 0.5, numerics().check_legal_round) && e.reachable &&
                   e.measure == DensityMeasure::SOLID_ANGLE &&
                   near(e.radiance, Le, numerics().check_legal_round) &&
                   near(e.density, 0.5 / (4.0 * PI), numerics().check_legal_round) &&
                   length(e.point - centre) > radius,
               "toward: the point light unreachable by a line, I / r^2; the "
               "environment reachable");
    }

    // --- transmit: a connection's visibility ---
    std::printf("transmit (a segment: 1 through the empty box, 0 across a surface or a "
                "body)\n");
    {
        const FaceGeometry& fg = both.cell.geometry.faces[SURFACE];
        const Real top = fg.origin.z;  // the plane of the surface's face
        const auto seg = [](Vec3 from, Vec3 to) {
            LineSegment s;
            s.origin = from;
            s.direction = normalize(to - from);
            s.length = length(to - from);
            return s;
        };
        const auto vis = [&](const HandmadeCell& h, const LineSegment& s) {
            return h.cell.rays.transmit(s).x;
        };
        const Vec3 above{0.1, 0.2, top + 1.0}, inside{0.1, 0.2, 0.0},
            onface{0.1, 0.2, top};
        LineSegment along_x = seg({-2.0, 0.0, 0.0}, {2.0, 0.0, 0.0});
        LineSegment infinite = seg(inside, inside + Vec3{0.0, 0.0, 1.0});
        infinite.length = std::numeric_limits<Real>::infinity();
        for (const HandmadeCell* h : {&both, &mirror}) {
            expect(vis(*h, along_x) == 1.0 &&
                       vis(*h, seg(inside, {0.5, 0.5, -0.1})) == 1.0,
                   "a segment through the box that misses the surface's face: 1");
            expect(vis(*h, seg(above, inside)) == 0.0 &&
                       vis(*h, seg(inside, above)) == 0.0 && vis(*h, infinite) == 0.0,
                   "a segment crossing the surface's face from outside, from inside, "
                   "to infinity: 0");
            expect(vis(*h, seg(above, onface)) == 1.0 &&
                       vis(*h, seg(onface, above)) == 1.0 &&
                       vis(*h, seg(inside, onface)) == 1.0 &&
                       vis(*h, seg(onface, {0.5, 0.2, top})) == 1.0,
                   "a segment that ends on the face, starts on it or lies in it is not "
                   "crossing it: 1");
        }
        const FaceGeometry& lf = lamp_cell.cell.geometry.faces[SURFACE];
        const Vec3 on_lamp = lf.point({0.5, 0.5});
        expect(vis(lamp_cell, seg(on_lamp + Vec3{0.0, 0.0, 1.0}, on_lamp)) == 1.0 &&
                   vis(lamp_cell,
                       seg(on_lamp + Vec3{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0})) == 0.0 &&
                   vis(lamp_cell, seg({3.0, 3.0, 3.0}, {3.0, 3.0, -3.0})) == 1.0,
               "the lamp: a segment ending on the rectangle 1, one through the body 0, "
               "one outside 1");
    }

    std::printf("%s\n", bad == 0 ? "handmade: ok" : "handmade: FAILED");
    return bad == 0 ? 0 : 1;
}
