// Check: the kind of cell made of a homogeneous medium (frontend/medium, docs/implementation.md
// 13), on a box region and on a box with a corner cut off.
// (1) legal(): every row of the report, on a thin, a default and a thick medium, a
//     forward-peaked one (a sharp lobe at K = 4) and the cut box.
// (2) Which lobe is sharp: the table of K, g and the half-power solid angle against the
//     direction square 2 pi / K^2, and the cell's classification: a smooth lobe gives
//     the kernel and no ray line, a sharp one gives the ray line and no kernel.
// (3) The pass is the transmittance: the share of lines through the box that leave
//     unscattered is exp(-sigma chord) within its standard error, and `transmit` of the
//     whole segment is the same, against a count of points along the segment inside the
//     region by the region's own planes (an independent route).
// (4) The sampler against the kernel: the cosines of the lines the event draws, binned,
//     against the integral of the kernel's density over each bin; weight times density
//     is the kernel's value; the handle holds the arrival direction.
// (5) The field part by the framework's builder against an independent truth: an analog
//     walk of light particles in the region (flight by the exponential law, the
//     collision absorbed or scattered, the direction by the law's own sampler, the exit
//     by the region's planes) from every face, uniform in position and in the projected
//     solid angle: the share of the flux that leaves through each face, apart for what
//     never scattered (the KEPT block of a smooth lobe) and for what scattered (the MIXED
//     block); a sharp lobe has every light kept. Blocks of (face in, face out), in
//     standard errors of both.
// (6) Emission: a medium of albedo 0 that emits Le: the value a line carries is
//     Le (1 - exp(-sigma chord)) in the mean.
// Usage: check_medium_cell  (no arguments).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/medium/medium_cell.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/material/medium.hpp"
#include "bolt/scene/regions.hpp"
#include "bolt/unified/legal.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    constexpr int N_GRID = 3, K_SQUARES = 4;
    constexpr Real STANDARD_ERRORS = 6.0;
    constexpr Real BAR = 5.0;

    Region box_region() {
        return {"fog",
                {0.3, -0.2, 0.5},
                {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}},
                {0.6, 0.5, 0.4}};
    }

    // The box with the corner at +x +y +z cut off by a plane.
    Region cut_region() {
        const Region box = box_region();
        const Vec3 n = normalize(Vec3{1.0, 1.0, 1.0});
        return cut_box_region(box, {{n, box.centre + Vec3{0.35, 0.3, 0.2}}});
    }

    Medium medium_of(Real sigma, Colour albedo, Real g, Colour emitted = {}) {
        Medium m;
        m.extinction = sigma;
        m.albedo = albedo;
        m.g = g;
        m.emitted = emitted;
        return m;
    }

    // Whether the world point p lies inside the region, by the region's own planes.
    bool inside(const Region& r, Vec3 p) {
        for (int f = 0; f < r.face_count(); ++f) {
            const Region::Plane pl = r.plane(f);
            if (!(dot(p - pl.point, pl.normal) < 0.0)) {
                return false;
            }
        }
        return true;
    }

    // The chord of the line from the world point o along d through the region, by the
    // region's own planes (the slab method on Region::plane).
    Real chord(const Region& r, Vec3 o, Vec3 d, Real t_max) {
        Real t0 = 0.0, t1 = t_max;
        for (int f = 0; f < r.face_count(); ++f) {
            const Region::Plane pl = r.plane(f);
            const Real height = dot(o - pl.point, pl.normal), rate = dot(d, pl.normal);
            if (rate == 0.0) {
                if (height >= 0.0) {
                    return 0.0;
                }
                continue;
            }
            const Real t = -height / rate;
            if (rate > 0.0) {
                t1 = std::min(t1, t);
            } else {
                t0 = std::max(t0, t);
            }
        }
        return t1 > t0 ? t1 - t0 : 0.0;
    }

    struct Fixture {
        Region region;
        UnifiedCell cell;
        CellEntries entries;
    };

    Fixture make(const Region& region, const Medium& m, int n, int K) {
        Fixture f;
        f.region = region;
        f.cell = MediumCell(region, m).unified(n, K);
        const AssembledScene scene = assemble({f.cell}, 4, 4, 4);
        f.entries = scene.cell_entries[0];
        return f;
    }

    Line entering(const Fixture& f, int face, Vec2 st, Vec3 d) {
        Line l;
        l.start = Line::Start::ENTER;
        l.face = face;
        l.st = st;
        l.direction = d;
        l.origin = f.cell.geometry.faces[static_cast<std::size_t>(face)].point(st);
        return l;
    }

    class Discard : public Receiver {
    public:
        void add(const Unknown&, Colour) override {}
    };

    // A line of the cell's frame as a world point and back.
    Vec3 world(const Fixture& f, Vec3 local) {
        return f.cell.placement.to_world(local);
    }

    // ---- (1) ----
    void section_legal() {
        std::printf("(1) legal()\n");
        struct Case {
            const char* name;
            Region region;
            Medium medium;
            int K;
        };
        const Colour A{0.8, 0.7, 0.6};
        const std::vector<Case> cases = {
            {"box, thin (optical depth 0.2 across)", box_region(),
             medium_of(0.2 / 1.2, A, 0.3), K_SQUARES},
            {"box, default (sigma 1.2, g 0.3)", box_region(), medium_of(1.2, A, 0.3),
             K_SQUARES},
            {"box, thick (optical depth 5 across)", box_region(),
             medium_of(5.0 / 1.2, A, 0.3), K_SQUARES},
            {"box, forward-peaked (g 0.9: a sharp lobe at K = 4)", box_region(),
             medium_of(1.2, A, 0.9), K_SQUARES},
            {"box, backward-peaked (g -0.9: a sharp lobe)", box_region(),
             medium_of(1.2, A, -0.9), K_SQUARES},
            {"box, isotropic", box_region(), medium_of(1.2, A, 0.0), K_SQUARES},
            {"box with a corner cut off (general region)", cut_region(),
             medium_of(1.2, A, 0.3), K_SQUARES}};
        for (const Case& c : cases) {
            const Fixture f = make(c.region, c.medium, N_GRID, c.K);
            LegalOptions o;
            o.build = FieldBuildCounts{4, 4, 64, 17};
            o.standard_errors = STANDARD_ERRORS;
            const LegalReport r = legal(f.cell, f.entries, o);
            std::printf("  %s\n", c.name);
            for (const LegalRow& row : r.rows) {
                std::printf("      %-20s %-6s worst %-10.4g bound %-10.4g\n",
                            row.name.c_str(), row.ok ? "ok" : "FAILS", row.worst,
                            row.bound);
            }
            expect(r.ok(), std::string(c.name) + " is legal");
        }
    }

    // ---- (2) ----
    void section_classification() {
        std::printf("(2) which lobe is sharp (half-power solid angle against 2 pi / K^2)\n");
        std::printf("      K     square      g: half-power solid angle -> class\n");
        bool monotone = true;
        for (const int K : {2, 4, 8}) {
            const Real square = 2.0 * PI / (K * K);
            std::printf("      %d  %9.4f   ", K, square);
            bool was_sharp = false;
            for (const Real g : {0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95}) {
                const MediumCell cell(box_region(), medium_of(1.0, {0.5, 0.5, 0.5}, g));
                const bool sharp = cell.lobe_is_sharp(K);
                std::printf("%.2f:%.3f->%s  ", g, phase_half_power_solid_angle(g),
                            sharp ? "rays" : "field");
                monotone = monotone && (!was_sharp || sharp);
                was_sharp = sharp;
            }
            std::printf("\n");
        }
        expect(monotone, "a lobe that is sharp at one g stays sharp at every larger g");
        const Fixture smooth = make(box_region(), medium_of(1.2, {0.8, 0.8, 0.8}, 0.3), 3, 4);
        const Fixture sharp = make(box_region(), medium_of(1.2, {0.8, 0.8, 0.8}, 0.9), 3, 4);
        Discard row;
        Answer a;
        Line probe = entering(smooth, 0, {0.5, 0.5}, {1.0, 0.0, 0.0});
        for (int k = 0; k < 64 && a.kind != Answer::Kind::EVENT; ++k) {
            probe.key = mix64(5 + static_cast<std::uint64_t>(k));
            a = smooth.cell.rays.answer(probe, row);
        }
        Answer b;
        probe = entering(sharp, 0, {0.5, 0.5}, {1.0, 0.0, 0.0});
        for (int k = 0; k < 64 && b.kind != Answer::Kind::EVENT; ++k) {
            probe.key = mix64(5 + static_cast<std::uint64_t>(k));
            b = sharp.cell.rays.answer(probe, row);
        }
        expect(a.kind == Answer::Kind::EVENT && a.lines == 0 &&
                   static_cast<bool>(smooth.cell.rays.kernel),
               "a smooth lobe (g 0.3, K 4): an event has no ray line, the field-law line "
               "is the phase function, the cell gives the kernel");
        const Real zero_weight =
            sharp.cell.rays.line(b.handle, 1, {0.4, 0.4}).weight.x +
            sharp.cell.rays.line(b.handle, 1, {0.4, 0.4}).weight.y;
        expect(b.kind == Answer::Kind::EVENT && b.lines == 1 &&
                   !static_cast<bool>(sharp.cell.rays.kernel) && zero_weight == 0.0 &&
                   sharp.cell.rays.line(b.handle, 0, {0.4, 0.4}).weight.x == 0.8,
               "a sharp lobe (g 0.9, K 4): one ray line carries the phase function with "
               "weight albedo, the field-law line carries nothing, the cell gives no kernel");
    }

    // ---- (3) ----
    void section_pass() {
        std::printf("(3) the pass is the transmittance\n");
        for (const Region& region : {box_region(), cut_region()}) {
            for (const Real sigma : {1.7, 5.0 / 1.2}) {
            for (const Real g : {0.3, 0.9}) {
                const Fixture f = make(region, medium_of(sigma, {0.8, 0.8, 0.8}, g), 3, 4);
                Discard row;
                // Lines from random points of every face toward the inside.
                long passed = 0, lines = 0;
                Real expected = 0.0, variance = 0.0;
                for (std::size_t face = 0; face < f.cell.geometry.faces.size(); ++face) {
                    const FaceGeometry& fg = f.cell.geometry.faces[face];
                    for (int k = 0; k < 40000; ++k) {
                        const std::uint64_t key = mix64(77 + 100000 * face + k);
                        Vec2 st{keyed_uniform(key, 0, 0, 1), keyed_uniform(key, 0, 0, 2)};
                        if (!face_holds(f.region, static_cast<int>(face), st)) {
                            continue;
                        }
                        const Vec3 d = face_square_direction(
                            fg.frame(),
                            {keyed_uniform(key, 0, 0, 3), keyed_uniform(key, 0, 0, 4)},
                            false);
                        Line l = entering(f, static_cast<int>(face), st, d);
                        l.key = mix64(key);
                        const Answer a = f.cell.rays.answer(l, row);
                        const Vec3 o = world(f, l.origin);
                        const Real p = std::exp(-sigma * chord(f.region, o, d, 1e9));
                        passed += a.kind == Answer::Kind::PASS ? 1 : 0;
                        expected += p;
                        variance += p * (1.0 - p);
                        lines += 1;
                    }
                }
                const Real z = (static_cast<Real>(passed) - expected) / std::sqrt(variance);
                std::printf("    %s g %.1f: %ld lines, passed %ld, expected %.1f (%+.2f "
                            "standard errors)\n",
                            region.is_box() ? "box" : "cut box", g, lines, passed,
                            expected, z);
                expect(std::abs(z) <= BAR,
                       std::string(region.is_box() ? "box" : "cut box") + " g " +
                           std::to_string(g).substr(0, 3) +
                           ": the lines that pass are exp(-sigma chord) within " +
                           std::to_string(int(BAR)) + " standard errors");
                // transmit of whole segments against a count of points inside.
                Real worst = 0.0;
                long cases = 0;
                for (int k = 0; k < 300; ++k) {
                    const std::uint64_t key = mix64(900 + k);
                    const auto point = [&](int s) {
                        return Vec3{-1.4 + 2.8 * keyed_uniform(key, 0, s, 1) + 0.3,
                                    -1.2 + 2.4 * keyed_uniform(key, 0, s, 2) - 0.2,
                                    -1.2 + 2.4 * keyed_uniform(key, 0, s, 3) + 0.5};
                    };
                    const Vec3 a = point(0), b = point(1);
                    LineSegment sg;
                    sg.origin = f.cell.placement.to_local(a);
                    sg.direction = normalize(b - a);
                    sg.length = length(b - a);
                    const int steps = 6000;
                    long in = 0;
                    for (int i = 0; i < steps; ++i) {
                        in += inside(f.region, a + ((i + 0.5) / steps) * (b - a)) ? 1 : 0;
                    }
                    const Real l = sg.length * static_cast<Real>(in) / steps;
                    worst = std::max(worst,
                                     std::abs(f.cell.rays.transmit(sg).x -
                                              std::exp(-sigma * l)));
                    cases += 1;
                }
                std::printf("    %s: transmit of %ld whole segments against the count "
                            "of points inside: largest difference %.2e\n",
                            region.is_box() ? "box" : "cut box", cases, worst);
                expect(worst <= 4.0 * sigma * 2.8 * 3.0 / 6000.0,
                       std::string(region.is_box() ? "box" : "cut box") +
                           ": transmit is exp(-sigma length inside) to the count's own "
                           "resolution");
            }
            }
        }
    }

    // ---- (4) ----
    void section_sampler() {
        std::printf("(4) the sampler against the kernel\n");
        // The reference density: the kernel of the event for a cell whose lobe is
        // smooth; a cell whose lobe is sharp gives no kernel, and its ray line is held
        // against the law's density (material/medium.hpp, itself held against its own
        // quadrature in check_medium_law).
        for (const Real g : {0.0, 0.3, -0.5, 0.9}) {
            const Medium m = medium_of(1.2, {0.8, 0.7, 0.6}, g);
            const Fixture f = make(box_region(), m, 3, 4);
            const bool has_kernel = static_cast<bool>(f.cell.rays.kernel);
            Discard row;
            const Vec3 along = normalize(Vec3{0.3, -0.5, 0.8});
            Answer a;
            Line l;
            l.start = Line::Start::INSIDE;
            l.origin = {0.0, 0.0, 0.0};
            l.direction = along;
            for (int k = 0; k < 256 && a.kind != Answer::Kind::EVENT; ++k) {
                l.key = mix64(41 + static_cast<std::uint64_t>(k));
                a = f.cell.rays.answer(l, row);
            }
            expect(a.kind == Answer::Kind::EVENT,
                   "g " + std::to_string(g).substr(0, 4) + ": a line starting inside meets an event");
            const auto density = [&](Vec3 w) {
                return has_kernel ? f.cell.rays.kernel(a.handle, {false, w}).density
                                  : phase(dot(along, w), g);
            };
            const int N = 1 << 18, BINS = 32;
            std::vector<long> bin(BINS, 0);
            Real worst_value = 0.0;
            for (int i = 0; i < N; ++i) {
                const Vec2 u{(i % 512 + 0.5) / 512.0, (i / 512 + 0.5) / 512.0};
                const LineDraw d = f.cell.rays.line(a.handle, 0, u);
                const Real c = dot(d.direction, along);
                bin[static_cast<std::size_t>(std::min<long>(
                    BINS - 1, static_cast<long>((c + 1.0) * 0.5 * BINS)))] += 1;
                if (i % 997 == 0) {
                    const Real own = density(d.direction);
                    worst_value = std::max(worst_value, std::abs(d.density - own) / own);
                    if (has_kernel) {
                        const Real v = f.cell.rays.kernel(a.handle, {false, d.direction}).value.y;
                        worst_value = std::max(worst_value,
                                               std::abs(d.weight.y * d.density - v) / v);
                    }
                }
            }
            const Vec3 t1 = normalize(cross(along, Vec3{1.0, 0.0, 0.0}));
            Real worst_bin = 0.0;
            for (int b = 0; b < BINS; ++b) {
                const Real lo = -1.0 + 2.0 * b / BINS, hi = -1.0 + 2.0 * (b + 1) / BINS;
                const int panels = 4000;
                Real mass = 0.0;
                for (int i = 0; i < panels; ++i) {
                    const Real c = lo + (i + 0.5) * (hi - lo) / panels;
                    mass += density(c * along + std::sqrt(1.0 - c * c) * t1);
                }
                mass *= 2.0 * PI * (hi - lo) / panels;
                worst_bin = std::max(
                    worst_bin, std::abs(static_cast<Real>(bin[static_cast<std::size_t>(b)]) / N -
                                        mass));
            }
            std::printf("    g %+.1f (%s lobe): %d bins of the cosine against the %s: largest "
                        "difference %.2e; the line's density and weight x density against it: "
                        "%.2e (relative)\n",
                        g, has_kernel ? "smooth" : "sharp", BINS,
                        has_kernel ? "kernel's density" : "law's density", worst_bin, worst_value);
            // The lattice of u is not stratified in the cosine alone: its error is of
            // the order of 1 / 512 of a bin's share.
            expect(worst_bin <= 4.0e-3 && worst_value <= numerics().check_medium_law,
                   "g " + std::to_string(g).substr(0, 4) +
                       ": the drawn cosines are the density, weight x density the kernel's "
                       "value, the handle holds the arrival direction");
        }
    }

    // ---- (5) ----
    struct Exit {
        int face = -1;
        bool scattered = false;
    };

    // The analog walk of one light particle through the region (world coordinates):
    // from o along d; flight, collision (scattered with probability the albedo, else
    // absorbed), the direction by the law's sampler; the face it leaves by.
    Exit analog(const Region& r, Vec3 o, Vec3 d, Real sigma, Real albedo, Real g,
                std::uint64_t key) {
        Exit out;
        for (int event = 0;; ++event) {
            Real best = 1e30;
            int face = -1;
            for (int f = 0; f < r.face_count(); ++f) {
                const Region::Plane pl = r.plane(f);
                const Real rate = dot(d, pl.normal);
                if (!(rate > 0.0)) {
                    continue;
                }
                const Real t = dot(pl.point - o, pl.normal) / rate;
                if (t < best) {
                    best = t;
                    face = f;
                }
            }
            const Real flight = flight_distance(keyed_uniform(key, 1, event, 31), sigma);
            if (!(flight < std::max<Real>(0.0, best))) {
                out.face = face;
                return out;
            }
            o = o + flight * d;
            if (!(keyed_uniform(key, 1, event, 32) < albedo)) {
                out.face = -1;
                return out;
            }
            d = phase_direction(d, g,
                                {keyed_uniform(key, 1, event, 33),
                                 keyed_uniform(key, 1, event, 34)});
            out.scattered = true;
        }
    }

    // The builder's flux shares by (face in, face out) for the KEPT and the MIXED block
    // of one build: the sum over the face's in-entries of measure x the column's sum over
    // the face's out-entries, over the face's measure.
    struct Shares {
        std::vector<Real> kept, mixed;
    };

    Shares shares_of(const Fixture& f, const BuiltFieldPart& built) {
        const int faces = static_cast<int>(f.cell.geometry.faces.size());
        const auto face_of_out = [&](int o) {
            return f.entries.pieces[static_cast<std::size_t>(
                                        f.entries.out_ref[static_cast<std::size_t>(o)].piece)]
                .face;
        };
        const auto face_of_in = [&](int i) {
            return f.entries.pieces[static_cast<std::size_t>(
                                        f.entries.in_ref[static_cast<std::size_t>(i)].piece)]
                .face;
        };
        Shares s;
        s.kept.assign(static_cast<std::size_t>(faces * faces), 0.0);
        s.mixed = s.kept;
        std::vector<Real> measure(static_cast<std::size_t>(faces), 0.0);
        for (int i = 0; i < f.entries.in_count(); ++i) {
            measure[static_cast<std::size_t>(face_of_in(i))] +=
                f.entries.in_measure[static_cast<std::size_t>(i)];
        }
        for (int block = 0; block < 2; ++block) {
            const SparseBlock& b = std::get<SparseBlock>(built.part.blocks[static_cast<std::size_t>(block)].payload);
            std::vector<Real>& into = block == 0 ? s.kept : s.mixed;
            for (std::size_t k = 0; k < b.vals.size(); ++k) {
                const int fi = face_of_in(b.cols[k]);
                into[static_cast<std::size_t>(fi * faces + face_of_out(b.rows[k]))] +=
                    f.entries.in_measure[static_cast<std::size_t>(b.cols[k])] * b.vals[k].y /
                    measure[static_cast<std::size_t>(fi)];
            }
        }
        return s;
    }

    // R builds of the framework's builder, each with its own stream (its own jitter of
    // every lattice): the mean of each share and its standard error from the builds'
    // own spread (the lattices of positions are shared by a piece's columns, so the
    // lines of a block are not independent and the spread is measured, not computed).
    struct Averaged {
        std::vector<Real> kept, mixed, kept_se, mixed_se;
        BuiltFieldPart last;
    };

    Averaged average_builds(const Fixture& f, int lp, int R) {
        Averaged a;
        std::vector<Shares> all;
        for (int r = 0; r < R; ++r) {
            BuiltFieldPart built = build_field_part(
                f.cell, f.entries, {lp, lp, 64, static_cast<std::uint64_t>(23 + r)});
            all.push_back(shares_of(f, built));
            if (r + 1 == R) {
                a.last = std::move(built);
            }
        }
        const std::size_t n = all[0].kept.size();
        for (int block = 0; block < 2; ++block) {
            std::vector<Real>& mean = block == 0 ? a.kept : a.mixed;
            std::vector<Real>& se = block == 0 ? a.kept_se : a.mixed_se;
            mean.assign(n, 0.0);
            se.assign(n, 0.0);
            for (std::size_t k = 0; k < n; ++k) {
                Real m = 0.0, m2 = 0.0;
                for (const Shares& s : all) {
                    const Real v = block == 0 ? s.kept[k] : s.mixed[k];
                    m += v;
                    m2 += v * v;
                }
                m /= R;
                mean[k] = m;
                se[k] = std::sqrt(std::max<Real>(0.0, m2 / R - m * m) / (R - 1));
            }
        }
        return a;
    }

    constexpr int BUILDS = 12;

    // The face of the region a line from o along d leaves by.
    int exit_face(const Region& r, Vec3 o, Vec3 d) {
        Real best = 1e30;
        int face = -1;
        for (int q = 0; q < r.face_count(); ++q) {
            const Region::Plane pl = r.plane(q);
            const Real rate = dot(d, pl.normal);
            if (!(rate > 0.0)) {
                continue;
            }
            const Real t = dot(pl.point - o, pl.normal) / rate;
            if (t < best) {
                best = t;
                face = q;
            }
        }
        return face;
    }

    void report_blocks(const char* what, const std::vector<Real>& mean,
                       const std::vector<Real>& se, const std::vector<Real>& truth,
                       const std::vector<Real>& truth_se, int faces, Real* worst,
                       std::string* where, long* judged) {
        for (int fi = 0; fi < faces; ++fi) {
            for (int go = 0; go < faces; ++go) {
                const std::size_t k = static_cast<std::size_t>(fi * faces + go);
                if (!(truth[k] > 1e-3 || mean[k] > 1e-3)) {
                    continue;
                }
                const Real s = std::sqrt(se[k] * se[k] + truth_se[k] * truth_se[k]);
                const Real z = std::abs(mean[k] - truth[k]) / s;
                *judged += 1;
                if (z > *worst) {
                    *worst = z;
                    char text[160];
                    std::snprintf(text, sizeof text,
                                  "%s face %d -> %d: builder %.5f, truth %.5f, se %.5f", what, fi,
                                  go, mean[k], truth[k], s);
                    *where = text;
                }
            }
        }
    }

    void section_field(const Region& region, const char* name, Real sigma, Real g, int K) {
        const Real albedo = 0.8;
        const Fixture f = make(region, medium_of(sigma, {albedo, albedo, albedo}, g), 3, K);
        const int faces = static_cast<int>(f.cell.geometry.faces.size());
        const bool sharp = !static_cast<bool>(f.cell.rays.kernel);
        const Averaged built = average_builds(f, 4, BUILDS);
        // The truth: particles from every face, uniform in position over the face and
        // in the projected solid angle.
        const long M = 400000;
        const std::size_t nb = static_cast<std::size_t>(faces * faces);
        std::vector<long> tk(nb, 0), tm(nb, 0);
        for (int fi = 0; fi < faces; ++fi) {
            const FaceGeometry& fg = f.cell.geometry.faces[static_cast<std::size_t>(fi)];
            long drawn = 0;
            for (long k = 0; drawn < M; ++k) {
                const std::uint64_t key = mix64(1000003ULL * (fi + 1) + k);
                const Vec2 st{keyed_uniform(key, 0, 0, 1), keyed_uniform(key, 0, 0, 2)};
                if (!face_holds(f.region, fi, st)) {
                    continue;
                }
                drawn += 1;
                const Vec3 d = face_square_direction(
                    fg.frame(), {keyed_uniform(key, 0, 0, 3), keyed_uniform(key, 0, 0, 4)}, false);
                const Exit e = analog(f.region, world(f, fg.point(st)), d, sigma, albedo, g, key);
                if (e.face >= 0) {
                    (e.scattered ? tm : tk)[static_cast<std::size_t>(fi * faces + e.face)] += 1;
                }
            }
        }
        std::vector<Real> qk(nb), qm(nb), sk(nb), sm(nb);
        for (std::size_t k = 0; k < nb; ++k) {
            // For a sharp lobe the scattered light is kept too: the particles' two sums
            // are the builder's KEPT sum, and the MIXED block is empty.
            qk[k] = static_cast<Real>(sharp ? tk[k] + tm[k] : tk[k]) / M;
            qm[k] = static_cast<Real>(sharp ? 0 : tm[k]) / M;
            sk[k] = std::sqrt(qk[k] * (1.0 - qk[k]) / M);
            sm[k] = std::sqrt(qm[k] * (1.0 - qm[k]) / M);
        }
        Real worst = 0.0;
        std::string where;
        long judged = 0;
        report_blocks("KEPT", built.kept, built.kept_se, qk, sk, faces, &worst, &where, &judged);
        report_blocks("MIXED", built.mixed, built.mixed_se, qm, sm, faces, &worst, &where, &judged);
        Real mixed_total = 0.0;
        for (const Real v : built.mixed) {
            mixed_total += v;
        }
        std::printf("    %s sigma %.2f g %.1f K %d (%s lobe), %d builds: %ld flux shares (face in -> face out) "
                    "against the particles, worst %.2f standard errors (%s)\n",
                    name, sigma, g, K, sharp ? "sharp" : "smooth", BUILDS, judged, worst,
                    where.c_str());
        expect(worst <= BAR && (!sharp || mixed_total == 0.0),
               std::string(name) + " sigma " + std::to_string(sigma).substr(0, 4) + " g " +
                   std::to_string(g).substr(0, 4) + " K " + std::to_string(K) +
                   ": KEPT and MIXED against the particles within " + std::to_string(int(BAR)) +
                   " standard errors" + (sharp ? ", MIXED empty" : ""));
        // The column sums with the losses are 1 (the builder's bookkeeping).
        Real worst_sum = 0.0;
        const BuiltFieldPart& one = built.last;
        std::vector<Real> sum(static_cast<std::size_t>(f.entries.in_count()), 0.0);
        for (int block = 0; block < 2; ++block) {
            const SparseBlock& b = std::get<SparseBlock>(one.part.blocks[static_cast<std::size_t>(block)].payload);
            for (std::size_t k = 0; k < b.vals.size(); ++k) {
                sum[static_cast<std::size_t>(b.cols[k])] += b.vals[k].y;
            }
        }
        for (int i = 0; i < f.entries.in_count(); ++i) {
            const std::size_t c = static_cast<std::size_t>(i);
            worst_sum = std::max(worst_sum, std::abs(sum[c] + one.losses.absorbed[c].y +
                                                     one.losses.cut[c].y + one.losses.lost[c].y - 1.0));
        }
        expect(worst_sum <= numerics().check_legal_round * 1e3,
               "every column: KEPT + MIXED + absorbed + cut + lost = 1 (largest gap " +
                   std::to_string(worst_sum) + ")");
    }

    // ---- (5b) ----
    // The KEPT block of a smooth lobe has a closed form: the flux share of an in-entry
    // that leaves unscattered through face g is the mean over the entry's positions and
    // directions of exp(-sigma chord) where the exit is g, by a lattice over each entry's
    // piece (a rectangle of its face's coordinates) and its direction square.
    void section_kept_closed_form(Real sigma, int K) {
        const Fixture f = make(box_region(), medium_of(sigma, {0.8, 0.8, 0.8}, 0.3), 3, K);
        const Averaged built = average_builds(f, 4, BUILDS);
        const int faces = static_cast<int>(f.cell.geometry.faces.size());
        std::vector<Real> truth(static_cast<std::size_t>(faces * faces), 0.0),
            zero(truth.size(), 0.0), measure(static_cast<std::size_t>(faces), 0.0);
        for (int i = 0; i < f.entries.in_count(); ++i) {
            const EntryRef ref = f.entries.in_ref[static_cast<std::size_t>(i)];
            const EntryPiece& pc = f.entries.pieces[static_cast<std::size_t>(ref.piece)];
            const FaceGeometry& fg = f.cell.geometry.faces[static_cast<std::size_t>(pc.face)];
            Vec2 lo = pc.polygons[0][0], hi = lo;
            for (const Vec2& v : pc.polygons[0]) {
                lo = {std::min(lo.x, v.x), std::min(lo.y, v.y)};
                hi = {std::max(hi.x, v.x), std::max(hi.y, v.y)};
            }
            const int P = 12, D = 12;
            const Real nu = f.entries.in_measure[static_cast<std::size_t>(i)];
            measure[static_cast<std::size_t>(pc.face)] += nu;
            for (int a = 0; a < P; ++a) {
                for (int b = 0; b < P; ++b) {
                    const Vec3 o = world(f, fg.point({lo.x + (hi.x - lo.x) * (a + 0.5) / P,
                                                      lo.y + (hi.y - lo.y) * (b + 0.5) / P}));
                    for (int c = 0; c < D; ++c) {
                        for (int e = 0; e < D; ++e) {
                            const Vec3 d = face_square_direction(
                                fg.frame(),
                                {(ref.square % K + (c + 0.5) / D) / K,
                                 (ref.square / K + (e + 0.5) / D) / K},
                                false);
                            truth[static_cast<std::size_t>(pc.face * faces + exit_face(f.region, o, d))] +=
                                nu * std::exp(-sigma * chord(f.region, o, d, 1e9)) / (P * P * D * D);
                        }
                    }
                }
            }
        }
        for (int fi = 0; fi < faces; ++fi) {
            for (int go = 0; go < faces; ++go) {
                truth[static_cast<std::size_t>(fi * faces + go)] /= measure[static_cast<std::size_t>(fi)];
            }
        }
        Real worst = 0.0;
        std::string where;
        long judged = 0;
        report_blocks("KEPT", built.kept, built.kept_se, truth, zero, faces, &worst, &where, &judged);
        std::printf("    sigma %.2f K %d, %d builds: %ld KEPT flux shares against the closed form "
                    "(mean of exp(-sigma chord)), worst %.2f standard errors (%s)\n",
                    sigma, K, BUILDS, judged, worst, where.c_str());
        expect(worst <= BAR, "sigma " + std::to_string(sigma).substr(0, 4) +
                                 ": the KEPT block is the unscattered passage's closed form within " +
                                 std::to_string(int(BAR)) + " standard errors");
    }

    // ---- (6) ----
    void section_emission() {
        std::printf("(6) emission\n");
        const Real sigma = 1.3, le = 2.5;
        const Fixture f = make(box_region(), medium_of(sigma, {0.0, 0.0, 0.0}, 0.3, {le, le, le}), 3, 4);
        Discard row;
        Real sum = 0.0, expected = 0.0, variance = 0.0;
        long lines = 0;
        for (std::size_t face = 0; face < f.cell.geometry.faces.size(); ++face) {
            const FaceGeometry& fg = f.cell.geometry.faces[face];
            for (int k = 0; k < 6000; ++k) {
                const std::uint64_t key = mix64(55 + 100000 * face + k);
                const Vec2 st{keyed_uniform(key, 0, 0, 1), keyed_uniform(key, 0, 0, 2)};
                const Vec3 d = face_square_direction(
                    fg.frame(),
                    {keyed_uniform(key, 0, 0, 3), keyed_uniform(key, 0, 0, 4)}, false);
                Line l = entering(f, static_cast<int>(face), st, d);
                l.key = mix64(key);
                const Answer a = f.cell.rays.answer(l, row);
                const Real value = a.kind == Answer::Kind::EVENT && a.value ? a.value->y : 0.0;
                const Real c = chord(f.region, world(f, l.origin), d, 1e9);
                const Real p = 1.0 - std::exp(-sigma * c);
                sum += value;
                expected += le * p;
                variance += le * le * p * (1.0 - p);
                lines += 1;
            }
        }
        const Real z = (sum - expected) / std::sqrt(variance);
        std::printf("    %ld lines: mean emission %.5f, Le (1 - exp(-sigma chord)) %.5f (%+.2f "
                    "standard errors)\n",
                    lines, sum / lines, expected / lines, z);
        expect(std::abs(z) <= BAR,
               "the emission a line meets is Le (1 - exp(-sigma chord)) in the mean");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    section_legal();
    section_classification();
    section_pass();
    section_sampler();
    std::printf("(5) the field part by the builder against the analog walk of particles\n");
    section_field(box_region(), "box", 1.2, 0.3, 4);
    section_field(box_region(), "box", 0.2 / 1.2, 0.3, 4);
    section_field(box_region(), "box", 5.0 / 1.2, 0.3, 4);
    section_field(box_region(), "box", 1.2, 0.9, 4);
    section_field(box_region(), "box", 1.2, 0.0, 2);
    section_field(cut_region(), "cut box", 1.2, 0.3, 4);
    section_kept_closed_form(0.2 / 1.2, 4);
    section_kept_closed_form(1.2, 4);
    section_kept_closed_form(5.0 / 1.2, 4);
    section_emission();
    std::printf("medium_cell: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
