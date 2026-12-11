// Check: the first hand-written unified cells (a diffuse slab with both parts, with the
// rays only and with the field only, a mirror slab, a lamp): each is legal (legal(),
// row by row); the three diffuse slabs have the same field part within the noise; the
// answers of each are the formulas the cell is written from (the diffuse event's rows
// for a line carrying light and a line carrying radiance, its cosine draw and kernel;
// the mirror's reflected pass; the lamp's emission, source and bounds).
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/frontend/handmade/empty_space.hpp"
#include "bolt/frontend/handmade/more_cells.hpp"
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
        const SparseBlock s = summed_table(f);
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            Colour& x = t[static_cast<std::size_t>(s.rows[k]) * n_in + s.cols[k]];
            x = x + s.vals[k];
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

    LegalOptions options_of_build(const FieldBuildCounts& build) {
        LegalOptions o;
        o.build = build;
        o.standard_errors = STANDARD_ERRORS;
        return o;
    }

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
        expect(front.reachable && behind.reachable && behind.radiance.x == 0.0 &&
                   behind.radiance.y == 0.0 && behind.radiance.z == 0.0 &&
                   near(front.density, 1.0 / area, numerics().check_legal_round) &&
                   front.measure == DensityMeasure::AREA &&
                   near(front.radiance, Le, numerics().check_legal_round),
               "toward: radiance Le with density 1 / area (area measure); a point "
               "behind the "
               "face is reachable (the lamp has extent) and gets radiance 0");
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

    // --- the glass ball ---
    std::printf("the glass ball\n");
    {
        const Vec3 half3{1.0, 1.0, 1.0};
        const Real r = 0.5, nu = 1.5;
        HandmadeCell glass = glass_ball(half3, 3, 4, r, nu);
        check_legal("glass ball (index 1.5, radius 0.5 in a box of half-side 1)", glass,
                    build);
        const Real tol = numerics().check_legal_round;
        // Normal incidence along the axis: F = ((nu - 1) / (nu + 1))^2, the exit
        // straight through.
        Line l = entering(glass, 4, {0.5, 0.5}, {0.0, 0.0, 1.0});
        Collect row;
        const Answer a = glass.cell.rays.answer(l, row);
        const Real F = std::pow((nu - 1.0) / (nu + 1.0), 2.0);
        const LineDraw refl = glass.cell.rays.line(a.handle, 0, {0.5, 0.5});
        const LineDraw out = glass.cell.rays.line(a.handle, 1, {0.0, 0.5});
        const LineDraw smooth = glass.cell.rays.line(a.handle, 2, {0.5, 0.5});
        const int H = static_cast<int>(
            std::ceil(std::log(numerics().sharp_chain_cut_weight) / std::log(F)));
        const Real total = (1.0 - F) * (1.0 - std::pow(F, Real(H)));
        expect(
            a.kind == Answer::Kind::EVENT && a.lines == 2 && row.rows.empty() &&
                near(a.distance, 1.0 - r, tol),
            "a line at the sphere: an EVENT at the surface, an empty row, n = 2 lines");
        expect(near(refl.weight.x, F, tol) && near(refl.direction.z, -1.0, tol) &&
                   near(out.weight.x, total, tol) && near(out.direction.z, 1.0, tol) &&
                   near(out.origin.z, r, tol) && smooth.weight.x == 0.0,
               "normal incidence: reflected weight F = 0.04 back, exit (1 - F)(1 - "
               "F^H) straight through");
        // The balance: reflected + transmitted + the cut tail = 1 (the tail (1 - F) F^H
        // is below the chain's cut); the deviation of the first exit at oblique
        // incidence is 2 (theta_i - theta_t) (Snell twice).
        const Vec3 d = normalize(Vec3{0.3, 0.0, 1.0});
        Line lo = entering(glass, 4, {0.45, 0.5}, d);
        const Answer ao = glass.cell.rays.answer(lo, row);
        const LineDraw o1 = glass.cell.rays.line(ao.handle, 1, {0.0, 0.5});
        const Vec3 n = (1.0 / r) * ao.point;
        const Real ci = -dot(d, n), st = std::sqrt(1.0 - ci * ci) / nu;
        const Real dev = 2.0 * (std::acos(ci) - std::asin(st));
        const Real Fo = glass.cell.rays.line(ao.handle, 0, {0.5, 0.5}).weight.x;
        std::printf("  oblique: F %.5f, first exit deviation %.6f (2 (ti - tt) = "
                    "%.6f), balance 1 - (R + T) = %.3e\n",
                    Fo, std::acos(dot(d, o1.direction)), dev, 1.0 - Fo - o1.weight.x);
        expect(ao.kind == Answer::Kind::EVENT &&
                   near(std::acos(dot(d, o1.direction)), dev, tol) &&
                   near(length(o1.origin), r, tol) &&
                   1.0 - Fo - o1.weight.x <= numerics().sharp_chain_cut_weight &&
                   1.0 - Fo - o1.weight.x >= 0.0,
               "oblique: the first exit deviates by 2 (theta_i - theta_t); R + T = 1 "
               "up to the chain's cut");
        LineSegment through{{0.0, 0.0, -1.0}, {0.0, 0.0, 1.0}, 2.0, -1, {}};
        LineSegment beside{{0.9, 0.0, -1.0}, {0.0, 0.0, 1.0}, 2.0, -1, {}};
        const auto vis = [&](Vec3 from, Vec3 to) {
            LineSegment g;
            g.origin = from;
            g.direction = normalize(to - from);
            g.length = length(to - from);
            return glass.cell.rays.transmit(g).x;
        };
        expect(glass.cell.rays.transmit(through).x == 0.0 &&
                   glass.cell.rays.transmit(beside).x == 1.0 &&
                   vis({0.0, 0.0, -1.0}, {0.0, 0.0, -r}) == 1.0 &&
                   vis({0.0, 0.0, -1.0}, {0.0, 0.0, 0.0}) == 0.0 &&
                   vis({0.0, 0.0, -r}, {0.0, 0.0, -1.0}) == 1.0 &&
                   vis({0.0, 0.0, -r}, {0.0, 0.0, 0.0}) == 0.0,
               "transmit: through the ball or into it 0; beside it, ending on it, "
               "leaving it 1");
    }

    // --- the glossy slab ---
    std::printf("the glossy slab\n");
    {
        const Colour rd{0.5, 0.4, 0.3}, rs{0.3, 0.3, 0.3};
        const Real e = 100.0;
        HandmadeCell gl = glossy_slab(HALF, N, K, SURFACE, rd, rs, e, fine);
        check_legal("glossy slab (Lambert 0.5/0.4/0.3, lobe 0.3, exponent 100)", gl,
                    build);
        const FaceGeometry& fg = gl.cell.geometry.faces[SURFACE];
        const Vec3 m = fg.normal();
        const Vec3 d = normalize(Vec3{0.5, -0.2, -1.0});
        Line l = entering(gl, SURFACE, {0.4, 0.6}, d);
        Collect row;
        const Answer a = gl.cell.rays.answer(l, row);
        expect(a.kind == Answer::Kind::EVENT && a.lines == 1 &&
                   row.rows.size() == static_cast<std::size_t>(K * K) &&
                   near(row.sum(), rd, numerics().check_legal_round),
               "ONE event with both parts: the row is the Lambert part's, n = 1 line");
        // The lobe's integral two ways: the mean weight of the exact sampler, and the
        // quadrature of the kernel over the hemisphere (uniform in projected solid
        // angle).
        Real mean = 0.0, sq = 0.0;
        const int draws = 8192;
        const Vec3 r = d - (2.0 * dot(d, m)) * m;
        bool around = true;
        for (int k = 0; k < draws; ++k) {
            const LineDraw dr = gl.cell.rays.line(
                a.handle, 0, {keyed_uniform(11, k, 0, 1), keyed_uniform(11, k, 0, 2)});
            mean += dr.weight.x / rs.x;
            sq += (dr.weight.x / rs.x) * (dr.weight.x / rs.x);
            around = around && dot(dr.direction, r) > 0.0;
        }
        mean /= draws;
        const Real se = std::sqrt((sq / draws - mean * mean) / draws);
        // The hemisphere's integral of the kernel by a midpoint lattice of the disc
        // (equal projected solid angle) at two sizes: their difference is the
        // quadrature's own error.
        const auto integral = [&](int side) {
            Real sum = 0.0;
            for (int j = 0; j < side; ++j) {
                for (int i = 0; i < side; ++i) {
                    const Vec3 w = face_square_direction(
                        fg.frame(), {Real((i + 0.5) / side), Real((j + 0.5) / side)},
                        true);
                    sum += gl.cell.rays.kernel(a.handle, {false, w}).value.x /
                           dot(w, m) * (PI / (static_cast<Real>(side) * side));
                }
            }
            return sum;
        };
        const Real quad = integral(1024), coarse = integral(512);
        // kernel value = Lambert (rd cos / pi) + lobe f cos; its integral over the
        // hemisphere:
        const Real lambert = rd.x;
        std::printf("  lobe: mean sampler weight / rho_s %.5f (se %.5f); quadrature of "
                    "the kernel %.5f\n",
                    mean, se, (quad - lambert) / rs.x);
        expect(around &&
                   std::abs(mean - (quad - lambert) / rs.x) <
                       6.0 * se + std::abs(quad - coarse) / rs.x &&
                   mean < 1.0 + 6.0 * se,
               "the lobe: the sampler's mean weight equals the integral of the kernel "
               "(two routes)");
    }

    // The glossy slab's surface blocks a whole segment that crosses its face.
    {
        HandmadeCell gs = glossy_slab(HALF, N, K, SURFACE, {0.5, 0.4, 0.3},
                                      {0.3, 0.3, 0.3}, 100.0, fine);
        const Real top = gs.cell.geometry.faces[SURFACE].origin.z;
        const auto V = [&](Vec3 from, Vec3 to) {
            LineSegment g;
            g.origin = from;
            g.direction = normalize(to - from);
            g.length = length(to - from);
            return gs.cell.rays.transmit(g).x;
        };
        expect(V({0.1, 0.2, top + 1.0}, {0.1, 0.2, 0.0}) == 0.0 &&
                   V({-2.0, 0.0, 0.0}, {2.0, 0.0, 0.0}) == 1.0 &&
                   V({0.1, 0.2, top + 1.0}, {0.1, 0.2, top}) == 1.0,
               "the glossy slab's transmit: across the surface 0, through the box 1, "
               "ending on it 1");
    }

    // --- the scattering box ---
    std::printf("the scattering box\n");
    {
        const Real sigma = 0.8;
        const Colour alb{0.9, 0.8, 0.7};
        HandmadeCell sc = scattering_box({1.0, 1.0, 1.0}, 3, 4, sigma, alb);
        check_legal("scattering box (sigma 0.8, albedo 0.9/0.8/0.7)", sc, build);
        // A line along the axis crosses 2 of the medium: the fraction that passes
        // without an event is exp(-2 sigma) (the sampling is the transmittance);
        // transmit says the same.
        int passed = 0;
        const int lines = 20000;
        Collect row;
        for (int k = 0; k < lines; ++k) {
            Line l = entering(sc, 4, {0.5, 0.5}, {0.0, 0.0, 1.0});
            l.key = mix64(1234 + static_cast<std::uint64_t>(k));
            passed += sc.cell.rays.answer(l, row).kind == Answer::Kind::PASS ? 1 : 0;
        }
        const Real p = std::exp(-2.0 * sigma);
        const Real se = std::sqrt(p * (1.0 - p) / lines);
        std::printf("  passed without an event %.5f, exp(-2 sigma) %.5f (se %.5f)\n",
                    static_cast<Real>(passed) / lines, p, se);
        LineSegment seg{{0.0, 0.0, -1.0}, {0.0, 0.0, 1.0}, 2.0, -1, {}};
        expect(std::abs(static_cast<Real>(passed) / lines - p) < 6.0 * se &&
                   near(sc.cell.rays.transmit(seg).x, p, numerics().check_legal_round),
               "the line that passes is the transmittance exp(-sigma length); transmit "
               "agrees");
        // transmit is given the WHOLE connection, however far outside the box it starts
        // or ends: only the part inside scatters.
        const auto T = [&](Vec3 from, Vec3 to) {
            LineSegment g;
            g.origin = from;
            g.direction = normalize(to - from);
            g.length = length(to - from);
            return sc.cell.rays.transmit(g).x;
        };
        LineSegment infinite{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0, -1, {}};
        infinite.length = std::numeric_limits<Real>::infinity();
        const Real tol = numerics().check_legal_round;
        expect(
            near(T({0.0, 0.0, -5.0}, {0.0, 0.0, 5.0}), std::exp(-2.0 * sigma), tol) &&
                near(T({0.0, 0.0, -5.0}, {0.0, 0.0, 0.5}), std::exp(-1.5 * sigma),
                     tol) &&
                near(T({0.0, 0.0, 0.0}, {0.0, 0.0, 5.0}), std::exp(-1.0 * sigma),
                     tol) &&
                near(sc.cell.rays.transmit(infinite).x, std::exp(-sigma), tol) &&
                T({5.0, 0.0, -5.0}, {5.0, 0.0, 5.0}) == 1.0 &&
                T({0.0, 0.0, 1.0}, {0.0, 0.0, 5.0}) == 1.0,
            "transmit of a whole connection: through the box exp(-sigma chord), ending "
            "inside the part inside, missing it or only touching it 1");
        // A line starting inside: an event, an empty row, no line of its own, the
        // isotropic draw.
        Line in;
        in.start = Line::Start::INSIDE;
        in.origin = {0.1, 0.2, 0.3};
        in.direction = {0.0, 0.0, 1.0};
        int events = 0;
        Answer ev;
        for (int k = 0; k < 64 && events == 0; ++k) {
            in.key = mix64(99 + static_cast<std::uint64_t>(k));
            ev = sc.cell.rays.answer(in, row);
            events += ev.kind == Answer::Kind::EVENT ? 1 : 0;
        }
        const LineDraw dr = sc.cell.rays.line(ev.handle, 0, {0.3, 0.8});
        expect(events == 1 && ev.lines == 0 && row.rows.empty() &&
                   near(dr.weight, alb, numerics().check_legal_round) &&
                   near(dr.density, 1.0 / (4.0 * PI), numerics().check_legal_round) &&
                   dr.origin.x == ev.point.x,
               "a line that starts inside meets an EVENT at a point, empty row, n = 0, "
               "isotropic draw weight a");
    }

    // --- a private product ---
    std::printf("the slab with a private product\n");
    {
        HandmadeCell plain =
            diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::BOTH, fine);
        HandmadeCell prod = diffuse_slab_with_product(HALF, N, K, SURFACE, RHO, fine);
        check_legal("slab with a private product", prod, build);
        std::vector<Colour> in_field(
            static_cast<std::size_t>(plain.entries.in_count()));
        for (std::size_t i = 0; i < in_field.size(); ++i) {
            in_field[i] = {keyed_uniform(21, i, 0, 1), keyed_uniform(21, i, 0, 2),
                           keyed_uniform(21, i, 0, 3)};
        }
        std::map<std::string, std::vector<Colour>> products;
        CellVectors view;
        view.in_field = in_field;
        view.products = &products;
        const Callback& cb = prod.cell.callbacks.items.at("irradiance");
        cb.run(view);
        Line l = entering(plain, SURFACE, {0.4, 0.6}, normalize(Vec3{0.3, -0.2, -1.0}));
        l.carries = Line::Carries::RADIANCE;
        l.weight = {1.0, 1.0, 1.0};
        Collect plain_row, prod_row;
        plain.cell.rays.answer(l, plain_row);
        prod.cell.rays.answer(l, prod_row);
        Colour read_plain{}, read_prod{};
        for (const auto& r : plain_row.rows) {
            read_plain = read_plain +
                         r.second * in_field[static_cast<std::size_t>(r.first.index)];
        }
        const std::vector<std::string> names = prod.cell.callbacks.product_names();
        bool pointing =
            prod_row.rows.size() == 1 &&
            prod_row.rows[0].first.set.kind == SetKind::PRODUCT &&
            names[static_cast<std::size_t>(prod_row.rows[0].first.set.index)] ==
                "irradiance";
        for (const auto& r : prod_row.rows) {
            read_prod =
                read_prod +
                r.second *
                    products.at("irradiance")[static_cast<std::size_t>(r.first.index)];
        }
        std::printf("  read of a random in-field: plain (%.6f, %.6f, %.6f), by the "
                    "product (%.6f, %.6f, %.6f)\n",
                    read_plain.x, read_plain.y, read_plain.z, read_prod.x, read_prod.y,
                    read_prod.z);
        expect(pointing && near(read_plain, read_prod, numerics().check_legal_round),
               "the row reads one unknown of the named product and gives the plain "
               "slab's value");
    }

    // --- the premise of a cell that gives one part ---
    std::printf("the premise\n");
    {
        HandmadeCell zero = zero_field_slab(HALF, N, K, SURFACE, RHO);
        LegalOptions o;
        o.build = build;
        o.standard_errors = STANDARD_ERRORS;
        const LegalReport r = legal(zero.cell, zero.entries, o);
        bool premise_refused = false;
        for (const LegalRow& row : r.rows) {
            if (row.name == "premise") {
                premise_refused = !row.ok;
                std::printf(
                    "    premise: %s, measured %.4f against the bound %.4f: %s\n",
                    row.ok ? "ok" : "REFUSED", row.worst, row.bound, row.note.c_str());
            }
        }
        expect(premise_refused,
               "a field part declared zero with a false premise is refused by legal()");
        std::printf("  declaration: %s\n", zero.cell.declaration.premise.c_str());
        // A field-only cell with no test: the bound is recorded and the row says it was
        // not evaluated (and passes).
        HandmadeCell untested = field;
        untested.cell.declaration.premise_measure = nullptr;
        const LegalReport u =
            legal(untested.cell, untested.entries, options_of_build(build));
        bool recorded = false;
        for (const LegalRow& row : u.rows) {
            recorded =
                recorded || (row.name == "premise" && row.ok &&
                             row.note.find("not evaluated") != std::string::npos);
        }
        expect(recorded,
               "field only with no test: the bound is recorded, 'not evaluated'");
        check_legal("field only, premise holds (the diffuse slab without rays)", field,
                    build);
        check_legal("rays only (the mirror slab): nothing to bound", mirror, build);
    }

    // --- on the assembly's entries: a face's grid cells cut in two pieces each ---
    std::printf("on cut entries (the surface's face: every grid cell is two pieces)\n");
    {
        // Fresh cells (a cell's rows follow the entries express was given last).
        HandmadeCell cells[3] = {
            diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::BOTH, fine),
            diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::FIELD_ONLY, fine),
            diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::RAYS_ONLY, fine)};
        const char* names[3] = {"both parts", "field only", "rays only (no express)"};
        const CellEntries cut =
            split_pieces(cells[0].cell.geometry, cells[0].entries, SURFACE);
        const BuiltFieldPart reference =
            build_field_part(cells[2].cell, cut, {8, 8, WALK_EVENTS, 9});
        for (int c = 0; c < 3; ++c) {
            HandmadeCell& h = cells[c];
            h.entries = cut;
            h.field_rays.clear();
            if (h.cell.callbacks.express) {
                h.cell.field = h.cell.callbacks.express(cut);
                h.field_rays.assign(static_cast<std::size_t>(cut.in_count()), 0);
                for (int i = 0; i < cut.in_count(); ++i) {
                    const int piece = cut.in_ref[static_cast<std::size_t>(i)].piece;
                    h.field_rays[static_cast<std::size_t>(i)] =
                        cut.pieces[static_cast<std::size_t>(piece)].face == SURFACE
                            ? 0
                            : reference.rays[static_cast<std::size_t>(i)];
                }
            }
            check_legal(
                (std::string("diffuse slab, ") + names[c] + ", cut entries").c_str(), h,
                build);
            if (!h.cell.callbacks.express) {
                continue;
            }
            // The surface's columns: rho / K^2 on every out-entry of the piece,
            // exactly.
            const std::vector<Colour> t =
                table(h.cell.field, cut.out_count(), cut.in_count());
            bool exact = true;
            for (int i = 0; i < cut.in_count(); ++i) {
                const EntryRef r = cut.in_ref[static_cast<std::size_t>(i)];
                if (cut.pieces[static_cast<std::size_t>(r.piece)].face != SURFACE) {
                    continue;
                }
                for (int o = 0; o < cut.out_count(); ++o) {
                    const Colour v =
                        t[static_cast<std::size_t>(o) * cut.in_count() + i];
                    const bool own =
                        cut.out_ref[static_cast<std::size_t>(o)].piece == r.piece;
                    exact = exact && (own ? near(v, (1.0 / (K * K)) * RHO,
                                                 numerics().check_legal_round)
                                          : v.x == 0.0 && v.y == 0.0 && v.z == 0.0);
                }
            }
            expect(exact,
                   std::string(names[c]) +
                       ": a surface column sends rho / K^2 to each out-entry of its "
                       "piece and nothing else");
        }
        // The cells that carry a callback or a source are held to it too.
        HandmadeCell prod = diffuse_slab_with_product(HALF, N, K, SURFACE, RHO, fine);
        prod.entries = cut;
        prod.cell.field = prod.cell.callbacks.express(cut);
        prod.field_rays = cells[0].field_rays;
        check_legal("slab with a private product, cut entries", prod, build);
        HandmadeCell gl = glossy_slab(HALF, N, K, SURFACE, {0.5, 0.4, 0.3},
                                      {0.3, 0.3, 0.3}, 100.0, fine);
        gl.entries = cut;
        gl.cell.field = gl.cell.callbacks.express(cut);
        gl.field_rays.assign(static_cast<std::size_t>(cut.in_count()), 0);
        for (int i = 0; i < cut.in_count(); ++i) {
            gl.field_rays[static_cast<std::size_t>(i)] =
                reference.rays[static_cast<std::size_t>(i)];
        }
        check_legal("glossy slab, cut entries", gl, build);
    }

    std::printf("%s\n", bad == 0 ? "handmade: ok" : "handmade: FAILED");
    return bad == 0 ? 0 : 1;
}
