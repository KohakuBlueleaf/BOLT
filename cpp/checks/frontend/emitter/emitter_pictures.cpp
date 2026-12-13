// Check: the emitter kind's pictures (frontend/emitter). A floor under an emitter box
// (the whole face, half of it, the volume): the rays-only picture against the closed
// form, by blocks with the standard errors, the emitter seen directly and the floor it
// lights; and the lamp side's ledger.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "../../../apps/common/chain_run.hpp"
#include "../../../apps/frontend/emitter/emitter_scenes.hpp"

using namespace bolt;
using namespace emitter_check;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    constexpr Real STANDARD_ERRORS = 5.0;

    ArrangementCounts make_counts() {
        ArrangementCounts c;
        c.n = 6;
        c.K = 4;
        c.passage = {3, 3, 64, 1};
        c.handover_m = 4;
        c.table_s = 4;
        return c;
    }

    // The slab method: where the line from o along d meets the box [LO, HI].
    bool box_hit(Vec3 o, Vec3 d, Real* t0, Real* t1, int* axis_in, bool* from_low) {
        const Real lo[3] = {LO.x, LO.y, LO.z}, hi[3] = {HI.x, HI.y, HI.z};
        const Real oo[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z};
        Real near_t = -std::numeric_limits<Real>::infinity(),
             far_t = std::numeric_limits<Real>::infinity();
        for (int a = 0; a < 3; ++a) {
            if (dd[a] == 0.0) {
                if (oo[a] < lo[a] || oo[a] > hi[a]) {
                    return false;
                }
                continue;
            }
            Real ta = (lo[a] - oo[a]) / dd[a], tb = (hi[a] - oo[a]) / dd[a];
            const bool low_first = ta < tb;
            if (!low_first) {
                std::swap(ta, tb);
            }
            if (ta > near_t) {
                near_t = ta;
                *axis_in = a;
                *from_low = low_first;
            }
            far_t = std::min(far_t, tb);
        }
        *t0 = near_t;
        *t1 = far_t;
        return far_t > near_t && far_t > 0.0 && near_t > 0.0;
    }

    struct Closed {
        std::string kind;

        Colour floor(Vec3 x) const {
            Real e = 0.0;
            if (kind == "volume") {
                const int nx = 32, ny = 16, nz = 32;
                const Real dv = (HI.x - LO.x) * (HI.y - LO.y)
                        * (HI.z - LO.z) / (nx * ny * nz);
                for (int i = 0; i < nx; ++i) {
                    for (int j = 0; j < ny; ++j) {
                        for (int k = 0; k < nz; ++k) {
                            const Vec3 y{LO.x + (HI.x - LO.x) * (i + 0.5) / nx,
                                         LO.y + (HI.y - LO.y) * (j + 0.5) / ny,
                                         LO.z + (HI.z - LO.z) * (k + 0.5) / nz};
                            const Vec3 r = y - x;
                            const Real r2 = dot(r, r);
                            e += (r.y / std::sqrt(r2)) / r2 * dv;
                        }
                    }
                }
                return (e / PI) * (FLOOR_RHO * EMISSION);
            }
            const int n = 100;
            const Real z0 = LO.z, z1 = kind == "half" ? Real(0.0) : HI.z;
            const Real da = (HI.x - LO.x) * (z1 - z0) / (n * n);
            for (int i = 0; i < n; ++i) {
                for (int k = 0; k < n; ++k) {
                    const Vec3 y{LO.x + (HI.x - LO.x) * (i + 0.5) / n, LO.y,
                                 z0 + (z1 - z0) * (k + 0.5) / n};
                    const Vec3 r = y - x;
                    const Real r2 = dot(r, r);
                    e += (r.y * r.y) / (r2 * r2) * da;
                }
            }
            return (e / PI) * (FLOOR_RHO * RADIANCE);
        }

        Colour pixel(const CarryCamera& camera, int i, int j) const {
            const Vec3 o = camera.position, d = camera.direction(i, j);
            Real t_floor = std::numeric_limits<Real>::infinity();
            if (d.y < 0.0) {
                t_floor = -o.y / d.y;
                const Vec3 q = o + t_floor * d;
                if (!(std::abs(q.x) <= 3.0 && std::abs(q.z) <= 3.0)) {
                    t_floor = std::numeric_limits<Real>::infinity();
                }
            }
            Real t0 = 0.0, t1 = 0.0;
            int axis = 0;
            bool low = false;
            if (box_hit(o, d, &t0, &t1, &axis, &low) && t0 < t_floor) {
                if (kind == "volume") {
                    return (t1 - t0) * EMISSION;
                }
                // Entering by the bottom face (axis y, from its low side) at a point of
                // the emitting part: L; every other way in, the body is black.
                if (axis == 1 && low) {
                    const Vec3 q = o + t0 * d;
                    const Real s = (q.z - LO.z) / (HI.z - LO.z);
                    const Real limit = kind == "half" ? Real(0.5) : Real(1.0);
                    if (s <= limit) {
                        return RADIANCE;
                    }
                }
                return {};
            }
            if (std::isinf(t_floor)) {
                return {};
            }
            return floor(o + t_floor * d);
        }
    };

    void pictures() {
        std::printf("(1) the rays-only picture of a floor under an emitter against the "
                    "closed form\n");
        const ArrangementCounts counts = make_counts();
        const int width = 96, height = 72;
        for (const std::string kind : {"face", "half", "volume"}) {
            BoundArrangement b = bind(make_scene("floor", kind, width, height, counts,
                                                 6),
                                      counts);
            const Carrier carrier(b.pointers());
            WalkOptions walk;
            walk.max_events = 64;
            walk.max_steps = 4096;
            walk.stream = 5;
            const int samples = kind == "volume" ? 512 : 64;
            const CarryPicture truth = carry_render(carrier, b.camera, samples, walk);
            const Closed closed{kind};
            std::vector<Real> mean(static_cast<std::size_t>(3 * width * height));
            long seen = 0;
            Real seen_worst = 0.0;
            for (int j = 0; j < height; ++j) {
                for (int i = 0; i < width; ++i) {
                    const Colour c = closed.pixel(b.camera, i, j);
                    const std::size_t p = static_cast<std::size_t>(3 * (j * width + i));
                    mean[p] = c.x;
                    mean[p + 1] = c.y;
                    mean[p + 2] = c.z;
                    // A pixel of the emitter seen directly (no floor bounce): radiance
                    // L or j x chord exactly.
                    if (kind != "volume" && c.x == RADIANCE.x && c.y == RADIANCE.y) {
                        ++seen;
                        seen_worst = std::max(seen_worst,
                                              std::abs(truth.mean[p] - c.x));
                    }
                }
            }
            const PictureComparison c = compare_pictures(
                {width, height, truth.mean, truth.error},
                {width, height, mean, std::vector<Real>(mean.size(), 0.0)}, 8);
            std::printf("    %-7s deviation %+.3e (%+.2f se) of mean %.4f; blocks "
                        "beyond 3 se %d of %d, "
                        "worst %.2f; %ld pixels see the emitting part (worst "
                        "difference %.1e)\n",
                        kind.c_str(), c.deviation, c.z, c.truth_mean, c.beyond3,
                                c.blocks, c.worst,
                        seen, seen_worst);
            expect(std::abs(c.z) < STANDARD_ERRORS
                   && c.beyond3 <= std::max(1, c.blocks / 100) &&
                       (kind == "volume" || (seen > 0 && seen_worst <= 1e-9)),
                   "floor under the " + kind
                           + " emitter: the rays-only picture is the closed form");
        }
    }

    Real sum3(Colour c) {
        return c.x + c.y + c.z;
    }

    // The lamp side's ledger with the source carried by its lines and by its field
    // form.
    // lines: emitted = the source's power (every line carries the same weight) and the
    //   ledger closes, to rounding.
    // field: the ledger's emitted is the field form's own sum, to rounding (it is exact
    //   about what was put in), and the ledger closes; the form's sum against the power
    //   is a premise, which is 0 for the surface emitter and the volume lattice's error
    //   for the volume (it falls with the lattice: emitter_cells, 3, 6, 12 a side).
    void ledger() {
        std::printf("(2) the lamp side: the ledger closes; emitted = the power by the "
                    "lines, = the field form's sum by the field form\n");
        const ArrangementCounts counts = make_counts();
        const Real tol = numerics().check_lamp_ledger;
        for (const std::string layout : {"floor", "room"}) {
            for (const std::string kind : {"face", "half", "volume"}) {
                for (const bool field : {false, true}) {
                    BoundArrangement b =
                        bind(make_scene(layout, kind, 8, 8, counts, 6), counts);
                    const Carrier carrier(b.pointers());
                    LampCounts lc;
                    lc.lines = 200000;
                    lc.direction_side = 8;
                    lc.max_events = 64;
                    lc.max_steps = 4096;
                    lc.stream = 3;
                    lc.field_sources = field;
                    const LampSide lamp = lamp_side(carrier, b.scene, lc);
                    const UnifiedCell& source = b.cells.back();
                    const Real power = sum3(source.source.bounds.power);
                    Real form = 0.0;
                    for (const SourceVector& v : source.source.field) {
                        for (const Colour& c : v.values) {
                            form += sum3(c);
                        }
                    }
                    const LampLedger& L = lamp.ledger;
                    const Real emitted = sum3(L.emitted);
                    const Real closes = (sum3(L.out()) - emitted) / emitted;
                    const Real against = field ? form : power;
                    const Real rel = (emitted - against) / against;
                    std::printf("    %-6s %-7s %-5s emitted %.5e: %+.1e of the %s, "
                                "closes to %+.1e; the form's sum is %+.1e of the "
                                "power; "
                                "%ld lines\n",
                                layout.c_str(), kind.c_str(), field ? "field" : "lines",
                                emitted, rel, field ? "form's sum" : "power", closes,
                                form / power - 1.0, L.lines);
                    expect(std::abs(closes) <= tol && std::abs(rel) <= tol &&
                               (field ? L.lines == 0 && form > 0.0 : L.lines > 0),
                           layout + " with the " + kind + " emitter by its " +
                               (field ? "field form" : "lines")
                                       + ": ledger closes, emitted = " +
                               (field ? "the form's sum" : "the power")
                                       + " to rounding");
                    if (field && kind != "volume") {
                        expect(std::abs(form / power - 1.0) <= tol,
                               layout + " with the " + kind +
                                   " emitter: the form's sum is the power (exact)");
                    }
                }
            }
        }
    }

    // ---- (3) one carrier a source, through the whole chain -----------------------

    // The emitter's light carried by its rays and by its field form, each read at e =
    // 0.02
    // and at e = infinity against the rays-only truth (the room, 64 x 48). Carried by
    // the
    // field, the read neither connects to the emitter nor counts its emission: no
    // double
    // count (the earlier read gave +53 % and +17 % at e = infinity for the half face
    // and
    // the volume). At e = infinity the picture is the bare field, bins and all: its
    // mean
    // is held below BARE_FIELD, and it is printed beside the rays-carried run's.
    constexpr Real BARE_FIELD = 0.02;

    void carriers() {
        std::printf("(3) the emitter's light carried by its rays and by its field "
                    "form, through the whole chain\n");
        chain_run::Options o;
        o.samples = 16;
        o.truth = 64;
        o.lines = 200000;
        o.q = 8;
        const int width = 64, height = 48;
        const ArrangementCounts counts = chain_run::counts_of(o);
        for (const std::string kind : {"half", "volume"}) {
            BoundArrangement original =
                bind(make_scene("room", kind, width, height, counts, 6), counts);
            const CarryPicture truth = chain_run::truth_of(original, o);
            Real mean_truth = 0.0;
            for (const Real x : truth.mean) {
                mean_truth += x / static_cast<Real>(truth.mean.size());
            }
            Real at_inf[2] = {0.0, 0.0};
            for (const int field : {0, 1}) {
                o.field_sources = field;
                BoundArrangement b =
                    bind(make_scene("room", kind, width, height, counts, 6), counts);
                const CarryCamera camera = b.camera;
                const FrameResult frame = chain_run::solve_chain(b, o);
                for (const Real e
                     : {Real(0.02), std::numeric_limits<Real>::infinity()}) {
                    const ReadPicture p = chain_run::read_at(frame, camera, e, o);
                    const PictureComparison c = compare_pictures(
                        {width, height, p.mean, p.error},
                        {width, height, truth.mean, truth.error}, 8);
                    const Real relative = c.deviation / mean_truth;
                    std::printf("    %-6s carried by %-5s e = %-5g deviation %+.3f %% "
                                "(%+.2f se), blocks beyond 3 se %d of %d\n",
                                kind.c_str(), field ? "field" : "rays",
                                std::isinf(e) ? 999.0 : static_cast<double>(e),
                                100.0 * relative, c.z, c.beyond3, c.blocks);
                    if (std::isinf(e)) {
                        at_inf[field] = relative;
                    } else {
                        expect(std::abs(c.z) < STANDARD_ERRORS,
                               kind + " carried by "
                                       + (field ? "its field form" : "its rays") +
                                   ", e = 0.02: within the picture's noise");
                    }
                }
            }
            expect(std::abs(at_inf[1]) <= BARE_FIELD,
                   kind + " carried by its field form, e = infinity: the bare field, "
                          "no double count ("
                                  + std::to_string(100.0 * at_inf[1]).substr(0, 5) +
                       " %, the rays-carried run's " +
                       std::to_string(100.0 * at_inf[0]).substr(0, 5) + " %)");
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    pictures();
    ledger();
    carriers();
    std::printf("%s\n", bad == 0 ? "emitter_pictures: ok" : "emitter_pictures: FAILED");
    return bad == 0 ? 0 : 1;
}
