// Check: the emitter kind (frontend/emitter), the cells themselves. A surface emitter
// and a volume emitter in a box and in a hexagonal prism: legal; the ray part answers
// by its formula; the lines of the lamp side carry the power and have the source's own
// law; the connection draws the source's own radiance with its own density.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/unified/legal.hpp"
#include "../../../apps/frontend/emitter/emitter_scenes.hpp"

using namespace bolt;
using namespace emitter_check;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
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

    Region hexagon() {
        std::vector<Vec3> base;
        for (int i = 0; i < 6; ++i) {
            const Real a = 2.0 * PI * i / 6.0;
            base.push_back({1.2 * std::cos(a), -1.0, -1.2 * std::sin(a)});
        }
        return prism_region("hex", base, {0.0, 1.0, 0.0}, 2.0);
    }

    // The lamp lattice of one source (the lamp side's rule).
    Line lattice_line(const UnifiedCell& cell, int k, int P, int d,
                      std::uint64_t stream) {
        const auto jitter = [&](std::uint64_t purpose) {
            return keyed_uniform(stream, 0, static_cast<std::uint64_t>(k), purpose);
        };
        const int a = k / (d * d), b = k % (d * d);
        const Vec2 u{Real((a / P + jitter(PURPOSE_EMITTER_U)) / P),
                     Real((a % P + jitter(PURPOSE_EMITTER_V)) / P)};
        const Vec2 v{Real((b / d + jitter(PURPOSE_DIRECTION_U)) / d),
                     Real((b % d + jitter(PURPOSE_DIRECTION_V)) / d)};
        return cell.source.emit(k, P * P * d * d, u, v);
    }

    void legality() {
        std::printf("(1) legality, on a box and on a prism\n");
        const Region box = box_region({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0});
        const Region hex = hexagon();
        for (const Region* r : {&box, &hex}) {
            const std::string where = r == &box ? "box" : "prism";
            const Polygon part{{0.2, 0.2}, {0.8, 0.3}, {0.7, 0.9}, {0.3, 0.8}};
            const UnifiedCell cells[3] = {
                EmitterCell::face(*r, N, K, 3, {}, RADIANCE).unified(),
                EmitterCell::face(*r, N, K, 3, part, RADIANCE).unified(),
                EmitterCell::volume(*r, N, K, EMISSION, 6).unified()};
            const char* names[3] = {"surface emitter (whole face)",
                                    "surface emitter (a part of the face)",
                                            "volume emitter"};
            for (int i = 0; i < 3; ++i) {
                LegalOptions o;
                o.build = {3, 3, 64, 1};
                o.standard_errors = STANDARD_ERRORS;
                o.source_lines = 200000;
                const CellEntries e = entries_of(cells[i]);
                const LegalReport rep = legal(cells[i], e, o);
                std::string rows;
                for (const LegalRow& row : rep.rows) {
                    if (row.name == "source_forms") {
                        rows = " (source_forms worst " + std::to_string(row.worst)
                                + ")";
                    }
                }
                expect(rep.ok() && cells[i].abilities.has(Ability::SOURCE_ONLY) &&
                           cells[i].abilities.has(Ability::SOURCE_FIELD) &&
                           cells[i].source.present(),
                       where + ": " + names[i] +
                           ": legal (field form against 200000 lines), SOURCE_ONLY and "
                           "SOURCE_FIELD" + rows);
            }
        }
    }

    void surface_emitter() {
        std::printf("(2) the surface emitter: answers, lines, connection\n");
        Discard row;
        const Real tol = numerics().check_legal_round;
        const Region box = box_region({-1.0, -0.5, -1.0}, {1.0, 0.5, 1.0});
        const Polygon part = half_part();
        const UnifiedCell c = EmitterCell::face(box, N, K, MINUS_Y, part,
                                                RADIANCE).unified();
        const FaceGeometry& f = c.geometry.faces[MINUS_Y];
        const Real A = 0.5 * length(f.eu) * length(f.ev);
        const Vec3 normal = f.normal();
        const Real P = (A * PI);
        const auto enter = [&](int face, Vec2 st, Vec3 d) {
            Line l;
            l.start = Line::Start::ENTER;
            l.carries = Line::Carries::RADIANCE;
            l.face = face;
            l.st = st;
            l.direction = d;
            l.weight = {1.0, 2.0, 4.0};
            return l;
        };
        const Vec3 d = normalize(Vec3{0.2, 1.0, 0.1});
        const Answer on = c.rays.answer(enter(MINUS_Y, {0.25, 0.4}, d), row);
        const Answer off = c.rays.answer(enter(MINUS_Y, {0.75, 0.4}, d), row);
        const Answer other = c.rays.answer(enter(PLUS_Y, {0.5, 0.5}, -1.0 * d), row);
        expect(on.kind == Answer::Kind::EMIT && on.distance == 0.0 &&
                   near(on.radiance.x, RADIANCE.x, tol)
                           && near(on.radiance.z, 4.0 * RADIANCE.z, tol) &&
                   near(on.cosine, -dot(d, normal), tol)
                           && near(on.density, 1.0 / A, tol) &&
                   off.kind == Answer::Kind::ENDED && other.kind == Answer::Kind::ENDED,
               "a line entering the part meets L times its weight (cosine, density 1 / "
               "A); outside the part, or "
               "through another face, the black body ends it");
        // Lines: the power, the face and the part, the cosine law.
        const int Pn = 24, dn = 16, of = Pn * Pn * dn * dn;
        Colour total{};
        bool on_part = true, outward = true;
        Real mean_cosine = 0.0;
        for (int k = 0; k < of; ++k) {
            const Line l = lattice_line(c, k, Pn, dn, 5);
            total = total + l.weight;
            on_part = on_part && l.face == MINUS_Y
                    && inside_margin(part, l.st) >= 0.0 &&
                      near(l.origin, f.point(l.st), tol);
            outward = outward && dot(l.direction, normal) > 0.0;
            mean_cosine += dot(l.direction, normal) / of;
        }
        expect(near(total, P * RADIANCE, 1e-9)
               && near(c.source.bounds.power, P * RADIANCE, tol) &&
                   on_part && outward && near(mean_cosine, 2.0 / 3.0, 2e-3),
               "emit: the lines carry pi L A (exactly), start on the part of the face, "
               "outward, mean cosine 2/3 "
               "(the cosine law)");
        // toward: a point of the part, L in front, 0 behind, density 1 / A.
        const Vec3 front = f.point({0.25, 0.5}) + 0.7 * normal;
        const SourceToward t = c.source.toward(front, {0.3, 0.6});
        const SourceToward behind = c.source.toward(f.point({0.25, 0.5}) - 0.7 * normal,
                                                    {0.3, 0.6});
        expect(t.reachable && t.measure == DensityMeasure::AREA
               && near(t.radiance, RADIANCE, tol) &&
                   near(t.density, 1.0 / A, tol)
                           && inside_margin(part, f.coords(t.point)) >= 0.0 &&
                   near(t.normal, normal, tol) && behind.radiance.x == 0.0,
               "toward: a point of the part by area, radiance L in front of it and 0 "
               "behind, density 1 / A");
        // transmit: the body blocks, a segment ending on the face does not.
        const Colour through = c.rays.transmit({{0.0, -2.0, 0.0}, {0.0, 1.0, 0.0}, 4.0,
                                                -1, {}});
        const Colour ends = c.rays.transmit({{0.0, -2.0, 0.0}, {0.0, 1.0, 0.0}, 1.5, -1,
                                             {}});
        expect(through.x == 0.0 && ends.x == 1.0,
               "transmit: a segment through the body is blocked, one that ends on the "
               "face is not");
        // The field form, mathematically: out-entries of the part carry L area pi /
        // K^2.
        const CellEntries e = entries_of(c);
        Real emitted = 0.0;
        for (int o = 0; o < e.out_count(); ++o) {
            const EntryRef r = e.out_ref[static_cast<std::size_t>(o)];
            const EntryPiece& pc = e.pieces[static_cast<std::size_t>(r.piece)];
            if (pc.face != MINUS_Y) {
                continue;
            }
            Real a = 0.0;
            for (const Polygon& poly : pc.polygons) {
                for (const Polygon& cut : {intersect_convex(poly, part)}) {
                    a += area(cut);
                }
            }
            emitted += RADIANCE.x * a * f.scale() * PI / (K * K);
        }
        expect(near(emitted, P * RADIANCE.x, 1e-9),
               "the field form by entry (L x area of the piece inside the part x pi / "
               "K^2) sums to pi L A");
    }

    void volume_emitter() {
        std::printf("(3) the volume emitter: answers, lines, connection\n");
        Discard row;
        const Real tol = numerics().check_legal_round;
        const Region box = box_region({-1.0, -0.5, -1.0}, {1.0, 0.5, 1.0});
        const UnifiedCell c = EmitterCell::volume(box, N, K, EMISSION, 6).unified();
        const Real V = 2.0 * 1.0 * 2.0;
        // A radiance line through the body finds j times the chord; light entering is
        // absorbed; the cell's own lines (start inside, light) pass out.
        Line l;
        l.start = Line::Start::ENTER;
        l.carries = Line::Carries::RADIANCE;
        l.face = 5;  // +z face (z = 1)
        l.st = {0.5, 0.5};
        l.origin = c.geometry.faces[5].point(l.st);
        l.direction = normalize(Vec3{0.3, 0.1, -1.0});
        l.weight = {1.0, 2.0, 4.0};
        const Answer a = c.rays.answer(l, row);
        // The chord: through z from 1 to -1 along the direction, unless it leaves the
        // box by the side first: y in [-0.5, 0.5], x in [-1, 1], from (0, 0, 1).
        const Vec3 d = l.direction, o = l.origin;
        Real t_exit = 1e30;
        for (int axis = 0; axis < 3; ++axis) {
            const Real lim[3] = {1.0, 0.5, 1.0};
            const Real di = axis == 0 ? d.x : axis == 1 ? d.y : d.z;
            const Real oi = axis == 0 ? o.x : axis == 1 ? o.y : o.z;
            if (di != 0.0) {
                t_exit = std::min(t_exit,
                                  ((di > 0.0 ? lim[axis] : -lim[axis]) - oi) / di);
            }
        }
        Line own = l;
        own.start = Line::Start::INSIDE;
        own.carries = Line::Carries::LIGHT;
        own.origin = {0.0, 0.0, 0.0};
        own.direction = {0.0, 0.0, 1.0};
        const Answer pass = c.rays.answer(own, row);
        Line light = l;
        light.carries = Line::Carries::LIGHT;
        const Answer absorbed = c.rays.answer(light, row);
        expect(a.kind == Answer::Kind::EMIT
               && near(a.radiance.x, t_exit * EMISSION.x, 1e-9) &&
                   near(a.radiance.z, 4.0 * t_exit * EMISSION.z, 1e-9) &&
                   pass.kind == Answer::Kind::PASS && pass.face == 5 &&
                   absorbed.kind == Answer::Kind::EMIT,
               "a camera line through the body finds j times its chord; the cell's own "
               "light passes out");
        // Lines: the power 4 pi j V, points uniform in the box, isotropic.
        const int Pn = 24, dn = 16, of = Pn * Pn * dn * dn;
        Colour total{};
        Vec3 mean{};
        Real mean_xx = 0.0, mean_yy = 0.0, mean_dy = 0.0, mean_dyy = 0.0;
        bool inside = true;
        for (int k = 0; k < of; ++k) {
            const Line e = lattice_line(c, k, Pn, dn, 9);
            total = total + e.weight;
            mean = mean + (1.0 / of) * e.origin;
            mean_xx += e.origin.x * e.origin.x / of;
            mean_yy += e.origin.y * e.origin.y / of;
            mean_dy += e.direction.y / of;
            mean_dyy += e.direction.y * e.direction.y / of;
            inside = inside && std::abs(e.origin.x) <= 1.0
                    && std::abs(e.origin.y) <= 0.5 &&
                     std::abs(e.origin.z) <= 1.0 && e.start == Line::Start::INSIDE
                             && e.face == -1;
        }
        expect(near(total, (4.0 * PI * V) * EMISSION, 1e-9) &&
                   near(c.source.bounds.power, (4.0 * PI * V) * EMISSION, tol)
                           && inside &&
                   length(mean) < 4.0 / std::sqrt(static_cast<Real>(of)) &&
                   near(mean_xx, 1.0 / 3.0, 3e-3) && near(mean_yy, 0.25 / 3.0, 3e-3) &&
                   std::abs(mean_dy) < 3.0 / std::sqrt(static_cast<Real>(of)) &&
                   near(mean_dyy, 1.0 / 3.0, 3e-3),
               "emit: power 4 pi j V (exactly), points uniform in the box (means 0, "
               "x^2 1/3, y^2 1/12), isotropic "
               "directions");
        // toward: a point on a face that faces x, radiance j times the chord from
        // there, density 1 / (the area facing x).
        const Vec3 x{3.0, 0.2, 2.0};  // sees the +x and +z faces
        const Real A_front = 1.0 * 2.0 + 2.0 * 1.0;  // +x: y 1 x z 2, +z: x 2 x y 1
        bool ok = true;
        Real mean_chord = 0.0;
        const int draws = 20000;
        for (int k = 0; k < draws; ++k) {
            const SourceToward t = c.source.toward(
                x, {keyed_uniform(2, 0, k, 1), keyed_uniform(2, 0, k, 2)});
            const bool on_front = near(t.point.x, 1.0, 1e-9)
                    || near(t.point.z, 1.0, 1e-9);
            const Vec3 w = normalize(t.point - x);
            Real tt = 1e30;
            for (int axis = 0; axis < 3; ++axis) {
                const Real lim[3] = {1.0, 0.5, 1.0};
                const Real di = axis == 0 ? w.x : axis == 1 ? w.y : w.z;
                const Real oi = axis == 0 ? t.point.x : axis == 1 ? t.point.y
                        : t.point.z;
                if (di != 0.0) {
                    tt = std::min(tt, ((di > 0.0 ? lim[axis] : -lim[axis]) - oi) / di);
                }
            }
            ok = ok && t.reachable && on_front
                    && near(t.density, 1.0 / A_front, 1e-9) &&
                 near(t.radiance.x, tt * EMISSION.x, 1e-6);
            mean_chord += t.radiance.x / draws;
        }
        expect(ok, "toward: a point on a face that faces x (the +x and +z faces), "
                   "radiance j x the chord "
                   "from there, density 1 / (the area facing x)");
        // The field form: every out-entry's flux, summed over the cell, is 4 pi j V up
        // to the lattice of the integral, whose error falls as the lattice is refined.
        {
            Real error[3];
            const int sides[3] = {3, 6, 12};
            for (int i = 0; i < 3; ++i) {
                const UnifiedCell lc = EmitterCell::volume(box, N, K, EMISSION,
                                                           sides[i]).unified();
                const CellEntries e = entries_of(lc);
                Real total_form = 0.0;
                for (const SourceVector& v : lc.callbacks.express_source(e)) {
                    for (const Colour& x : v.values) {
                        total_form += x.x;
                    }
                }
                error[i] = std::abs(total_form / (4.0 * PI * V * EMISSION.x) - 1.0);
            }
            expect(error[2] < error[1] && error[1] < error[0]
                   && error[2] < 0.5 * error[0],
                   "the field form's sum is 4 pi j V up to its lattice: error " +
                       std::to_string(error[0]) + ", " + std::to_string(error[1])
                               + ", " +
                       std::to_string(error[2]) + " at 3, 6, 12 points a side");
        }
        // The connection's mean: the radiance integrated over the area, cos y / r^2 ...
        // against the closed form is in the pictures check.
        (void)mean_chord;
    }

    void prism_volume() {
        std::printf("(4) the volume emitter in a prism\n");
        const Region hex = hexagon();
        const UnifiedCell c = EmitterCell::volume(hex, N, K, EMISSION, 6).unified();
        const Real hex_area = 1.5 * std::sqrt(3.0) * 1.2 * 1.2, V = hex_area * 2.0;
        const int Pn = 24, dn = 16, of = Pn * Pn * dn * dn;
        Colour total{};
        Vec3 mean{};
        bool inside = true;
        const Placement pl = c.placement;
        for (int k = 0; k < of; ++k) {
            const Line e = lattice_line(c, k, Pn, dn, 3);
            total = total + e.weight;
            mean = mean + (1.0 / of) * e.origin;
            for (const FaceGeometry& f : c.geometry.faces) {
                inside = inside && dot(e.origin - f.origin, f.normal()) <= 0.0;
            }
        }
        (void)pl;
        expect(near(total, (4.0 * PI * V) * EMISSION, 1e-9) && inside &&
                   length(mean) < 4.0 / std::sqrt(static_cast<Real>(of)),
               "prism: power 4 pi j V with V the hexagon's area times its "
               "height; every point inside; "
               "the mean at the centre");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    legality();
    surface_emitter();
    volume_emitter();
    prism_volume();
    std::printf("%s\n", bad == 0 ? "emitter_cells: ok" : "emitter_cells: FAILED");
    return bad == 0 ? 0 : 1;
}
