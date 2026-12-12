// Check: the carried lines and the rays-only walk on unified cells.
// (f) The carrier on boxes: where a line first meets a region, what lies across a face
//     point (a shared part, an exposed part, an edge between two cells' parts decided
//     by the keyed number), the cell that holds the camera.
// (g) The table's ray part (a diffuse slab with its field part only): every draw has
//     the column's sum for weight, leaves from the piece the line fell into, and the
//     cosine of its directions has the mean 2/3 within its standard error.
// (a) The picture of the walk on the hand-written room, the mirror wall and the room
//     under a constant environment against the path tracer's own picture of the scene
//     of the same content (a different program that knows nothing of unified cells):
//     the mean's deviation in standard errors and, by 8 x 8 blocks, the count beyond 3
//     standard errors (a pixel's three channels are ONE sample: the pixel is the mean
//     of its channels, its error the mean of the channels' errors, an upper bound).
// (c) The room with every slab RAYS_ONLY against the room with BOTH parts: to the bit.
// (e) The walk's ledger: the weight in = absorbed + emitted + cut + left, to rounding.
// (h) One diffuse slab under a point light and under a constant environment against
//     their closed forms (L = rho I cos / (pi r^2); L = rho Le), by blocks.
// Usage: check_carry [WIDTH HEIGHT SAMPLES]; with arguments the references are read
// from the files of render_reference (room_reference_SAMPLES, mirror_wall_...), the
// pictures of the walk are written under out/, and the room with every slab FIELD_ONLY
// is reported against the room.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/goes_on.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The bars, in standard errors: of the picture's mean, of the worst block.
    constexpr Real MEAN_BAR = 4.0, BLOCK_BAR = 5.0;
    constexpr int BLOCK = 8;
    constexpr Real INF = std::numeric_limits<Real>::infinity();

    struct Picture {
        int width = 0, height = 0;
        std::vector<Real> mean, error;
    };

    struct Compared {
        Real z = 0.0, deviation = 0.0, worst = 0.0;
        int blocks = 0, beyond3 = 0;
    };

    // a - b: the pixel is the mean of its channels, its error the mean of the channels'
    // errors (an upper bound: the channels of a sample are one sample); the mean of the
    // picture and each block of BLOCK x BLOCK pixels in standard errors.
    Compared compare(const Picture& a, const Picture& b) {
        Compared c;
        const auto pixel = [](const Picture& p, int i, int j, Real* m, Real* e) {
            const std::size_t k = 3 * (static_cast<std::size_t>(j) * p.width + i);
            *m = (p.mean[k] + p.mean[k + 1] + p.mean[k + 2]) / 3.0;
            *e = (p.error[k] + p.error[k + 1] + p.error[k + 2]) / 3.0;
        };
        Real sum = 0.0, var = 0.0, mean_b = 0.0;
        for (int j = 0; j < a.height; ++j) {
            for (int i = 0; i < a.width; ++i) {
                Real ma, ea, mb, eb;
                pixel(a, i, j, &ma, &ea);
                pixel(b, i, j, &mb, &eb);
                sum += ma - mb;
                var += ea * ea + eb * eb;
                mean_b += mb;
            }
        }
        const Real n = static_cast<Real>(a.width) * a.height;
        c.deviation = sum / n;
        c.z = var > 0.0 ? sum / std::sqrt(var) : 0.0;
        for (int j0 = 0; j0 < a.height; j0 += BLOCK) {
            for (int i0 = 0; i0 < a.width; i0 += BLOCK) {
                Real d = 0.0, v = 0.0, scale = 0.0;
                int count = 0;
                for (int j = j0; j < std::min(a.height, j0 + BLOCK); ++j) {
                    for (int i = i0; i < std::min(a.width, i0 + BLOCK); ++i) {
                        Real ma, ea, mb, eb;
                        pixel(a, i, j, &ma, &ea);
                        pixel(b, i, j, &mb, &eb);
                        d += ma - mb;
                        v += ea * ea + eb * eb;
                        scale += std::fabs(mb);
                        count += 1;
                    }
                }
                // A block with no noise at all (both exact) agrees to rounding.
                const Real round = numerics().check_carry_ledger;
                const Real z = v > 0.0 ? d / std::sqrt(v)
                                       : (std::fabs(d) <= round * scale ? 0.0 : INF);
                c.blocks += 1;
                c.beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
                c.worst = std::max(c.worst, std::fabs(z));
            }
        }
        return c;
    }

    void report(const std::string& what, const Compared& c) {
        std::printf("    %s: mean deviation %+.3e (%+.2f standard errors), blocks "
                    "beyond 3: %d of %d (%.2f %%), worst block %.2f\n",
                    what.c_str(), c.deviation, c.z, c.beyond3, c.blocks,
                    100.0 * c.beyond3 / c.blocks, c.worst);
        expect(std::fabs(c.z) <= MEAN_BAR && c.worst <= BLOCK_BAR,
               what + ": the mean within " + std::to_string(int(MEAN_BAR)) +
                   " and every block within " + std::to_string(int(BLOCK_BAR)) +
                   " standard errors");
    }

    // The counts of this check (arguments of the walk, no default elsewhere).
    ArrangementCounts counts() {
        ArrangementCounts c;
        c.n = 4;
        c.K = 2;
        c.passage = {2, 2, 16, 1};
        c.handover_m = 4;
        c.table_s = 4;
        return c;
    }
    WalkOptions walk_options() {
        WalkOptions w;
        w.max_events = 128;
        w.max_steps = 512;
        w.stream = 7;
        return w;
    }

    struct Carried {
        Picture picture;
        Ledger ledger;
        // The framework's builder: cells built, cells that took a built part from the
        // cache.
        long builds = 0, cache_hits = 0;
    };

    Carried carry(const std::string& name, int w, int h, int samples) {
        const BoundArrangement a =
            bind(make_arrangement(name, w, h, counts()), counts());
        const Carrier carrier(a.pointers());
        const CarryPicture r = carry_render(carrier, a.camera, samples, walk_options());
        return {{r.width, r.height, r.mean, r.error},
                r.ledger,
                a.operators.builds,
                a.operators.cache_hits};
    }

    Picture trace_scene(const Scene& scene, int samples) {
        const World world(scene, make_cells(scene, own_scene(scene)));
        guard::reset();
        const Rendering r = render(world, scene.camera, samples);
        return {r.width, r.height, r.mean, r.error};
    }

    // The control (path tracing over one list of all surfaces and the media): the only
    // tracer that has media on main.
    Picture trace_control(const Scene& scene, int samples) {
        const ControlTracer tracer(scene);
        const Rendering r = render(tracer, scene.camera, samples);
        return {r.width, r.height, r.mean, r.error};
    }

    Picture read_reference(const std::string& scene, int w, int h, int samples) {
        const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene +
                                 "_reference_" + std::to_string(samples);
        Picture p{w, h, read_npy_f8(base + ".npy"), read_npy_f8(base + "_error.npy")};
        return p;
    }

    void save(const Carried& c, const std::string& name, int samples) {
        write_picture(std::string(BOLT_OUT_DIR) + "/" + name + "_handmade_" +
                          std::to_string(samples),
                      c.picture.width, c.picture.height, c.picture.mean);
    }

    Real mean_of(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    void ledger_row(const std::string& name, const Ledger& l) {
        Real worst = 0.0;
        const Colour out = l.out();
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::fabs(l.in[ch] - out[ch]) / l.in[ch]);
        }
        const Real paths = static_cast<Real>(l.paths);
        std::printf("    %s ledger per path (channel mean): absorbed %.6f, emitted "
                    "%.6f, cut %.2e, left %.6f; relative gap %.2e; events %.1f, "
                    "connections %.1f (blocked %.1f) a path\n",
                    name.c_str(), mean_of(l.absorbed) / paths,
                    mean_of(l.emitted) / paths, mean_of(l.cut) / paths,
                    mean_of(l.left) / paths, worst,
                    l.events / paths, l.connections / paths, l.blocked / paths);
        expect(worst <= numerics().check_carry_ledger,
               name + ": weight in = absorbed + emitted + cut + left to rounding");
    }

    // ---- (f) the carrier ----
    UnifiedCell box_cell(Vec3 lo, Vec3 hi) {
        UnifiedCell c;
        c.geometry = box_geometry(0.5 * (hi - lo), 2, 1);
        c.placement.origin = 0.5 * (lo + hi);
        return c;
    }

    // A connected smooth sample reaches a partly covered sheet. The straight
    // child is covered by the existing connection, its near-collinear sibling
    // is not. The emitter returns the weight it received, so both bookkeeping
    // errors can be distinguished from the correct answer of 1/4.
    void check_sheet() {
        expect(!sharp_split(1, 0, 0) && !sharp_split(5, 4, 0) && !sharp_split(5, 4, 4) &&
                   sharp_split(6, 4, 0) && sharp_split(6, 4, 1) && !sharp_split(6, 4, 2) &&
                   !sharp_split(2, 0, 2),
               "only multiple non-lattice ray branches are sampling candidates");
        for (bool reverse : {false, true}) {
            UnifiedCell c = box_cell({-1, -1, -1}, {1, 1, 1});
            const Real co = std::cos(0.43), si = std::sin(0.43);
            c.placement.axis = {Vec3{co, si, 0}, Vec3{-si, co, 0}, Vec3{0, 0, 1}};
            c.source.toward = [](Vec3, Vec2) { return SourceToward{}; };
            c.rays.kernel = [](const Handle&, const Toward&) { return KernelValue{}; };
            Vec3 incoming{};
            bool preserved = false;
            c.rays.answer = [&](const Line& l, Receiver&) {
                Answer a;
                if (l.start == Line::Start::INSIDE) {
                    a.kind = Answer::Kind::EVENT;
                    a.handle.word[0] = 1;
                    a.lines = 0;
                } else if (l.handle.word[0] == 1) {
                    incoming = l.direction;
                    a.kind = Answer::Kind::EVENT;
                    a.handle.word[0] = 2;
                    a.lines = 2;
                } else {
                    a.kind = Answer::Kind::EMIT;
                    a.radiance = l.weight;
                    if (l.weight.x == 0.75) {
                        preserved = continues_straight(l, incoming);
                    }
                }
                return a;
            };
            c.rays.line = [&](const Handle& h, int i, Vec2) {
                if (h.word[0] == 1) {
                    return LineDraw{{}, {1, 0, 0}, {1, 1, 1}};
                }
                if (i == 2) {
                    return LineDraw{};
                }
                if (i == static_cast<int>(reverse)) {
                    return LineDraw{{}, incoming, {0.75, 0.75, 0.75}};
                }
                Vec3 turned = incoming;
                turned.y += 8 * std::numeric_limits<Real>::epsilon();
                return LineDraw{{}, turned, {0.25, 0.25, 0.25}};
            };
            CarryCamera cam;
            cam.width = cam.height = 1;
            Ledger ledger;
            const Colour L = carry_sample(Carrier({&c}), cam, 0, 0, 0, {4, 8, 1}, &ledger);
            expect(preserved && ledger.emitted.x == 1 && ledger.events == 2 &&
                       L.x == 0.25 && L.y == 0.25 && L.z == 0.25,
                   reverse ? "rotated sheet: tiny turn first, straight sibling stays connected"
                           : "rotated sheet: straight first, tiny turn counts its emitter");
            // Force p=1/2 on the turned sibling only. Retained samples must
            // contribute exactly twice the enumerated value, with the original
            // (not reweighted) throughput accounted for by the walk ledger.
            const Carrier carrier({&c});
            Ledger raw, sampled;
            const Colour exact = carry_sample(carrier, cam, 0, 0, 0, {4, 8, 1, 0}, &raw);
            constexpr int n = 4096;
            int hits = 0;
            for (int s = 0; s < n; ++s) {
                const Colour v = carry_sample(carrier, cam, 0, 0, s, {4, 8, 1, 0.5}, &sampled);
                if (v.x == 2 * exact.x && v.y == v.x && v.z == v.x) {
                    ++hits;
                }
            }
            expect(exact.x == 0.25 && raw.branch_trials == 0 && sampled.branch_trials == n &&
                       hits + sampled.branch_skips == n && std::abs(hits - n/2) <= 6 * std::sqrt(n * 0.25) &&
                       sampled.sampled_out.x == 0.25 * sampled.branch_skips && sampled.out().x == n,
                   "sampled sheet: half-survival, compensated RGB, skipped weight closes without absorption");
        }
    }

    void check_carrier() {
        std::printf("the carrier\n");
        const Real eps = numerics().check_legal_round;
        // A: x in [0, 1], y in [0, 2]; B and C stand against its +x face, B below
        // y = 1.
        const UnifiedCell a = box_cell({0, 0, 0}, {1, 2, 1}),
                          b = box_cell({1, 0, 0}, {2, 1, 1}),
                          c = box_cell({1, 1, 0}, {2, 2, 1});
        const Carrier carrier({&a, &b, &c});
        CarrierHit h;
        bool met = carrier.first_region({-3, 0.5, 0.5}, {1, 0, 0}, -1, 0, &h);
        expect(met && h.cell == 0 && h.face == 0 &&
                   std::fabs(h.distance - 3.0) <= eps &&
                   std::fabs(h.st.x - 0.25) <= eps && std::fabs(h.st.y - 0.5) <= eps,
               "a line from outside meets A's -x face at distance 3, face coordinates "
               "(1/4, 1/2)");
        met = carrier.first_region({3, 1.5, 0.5}, {-1, 0, 0}, -1, 0, &h);
        expect(met && h.cell == 2 && h.face == 1 && std::fabs(h.distance - 1.0) <= eps,
               "from the other side it meets C's +x face first");
        expect(!carrier.first_region({-3, 5, 0.5}, {1, 0, 0}, -1, 0, &h),
               "a line that passes above every region leaves the scene");
        expect(!carrier.first_region({1.5, 0.5, 0.5}, {1, 0, 0}, 1, 0, &h),
               "the cell just left is skipped");
        Across x = carrier.across(0, 1, {1, 0.5, 0.5}, 0);
        expect(x.cell == 1 && x.face == 0 && std::fabs(x.st.x - 0.5) <= eps &&
                   std::fabs(x.st.y - 0.5) <= eps,
               "across A's +x face at a point under y = 1: B's -x face, same point");
        x = carrier.across(0, 1, {1, 1.5, 0.5}, 0);
        expect(x.cell == 2 && x.face == 0, "across it at a point over y = 1: C");
        expect(carrier.across(0, 3, {0.5, 2, 0.5}, 0).cell == -1,
               "across A's +y face (exposed): the empty space");
        int to_b = 0, to_c = 0, stable = 0;
        for (std::uint64_t key = 0; key < 64; ++key) {
            const Across e = carrier.across(0, 1, {1, 1.0, 0.5}, key);
            to_b += e.cell == 1;
            to_c += e.cell == 2;
            stable += e.cell == carrier.across(0, 1, {1, 1.0, 0.5}, key).cell;
        }
        expect(to_b > 0 && to_c > 0 && to_b + to_c == 64 && stable == 64,
               "a point on the edge between B and C goes to either by the keyed "
               "number, the same one for the same key (" +
                   std::to_string(to_b) + " / " + std::to_string(to_c) +
                   " of 64 keys)");
        expect(carrier.inside({0.5, 0.5, 0.5}) == 0 &&
                   carrier.inside({1.5, 1.5, 0.5}) == 2 &&
                   carrier.inside({1.0, 0.5, 0.5}) == -1 &&
                   carrier.inside({5, 5, 5}) == -1,
               "the cell that holds a point strictly inside; none on a face or "
               "outside");
    }

    // ---- (g) the table's ray part ----
    void check_table() {
        std::printf("the table's ray part\n");
        const Vec3 half{1.0, 1.0, 0.25};
        const Colour rho{0.7, 0.5, 0.3};
        const int face = 5, K = 4;
        FieldBuildCounts passage;
        passage.max_events = 4;
        passage.stream = 1;
        HandmadeCell h =
            diffuse_slab(half, 3, K, face, rho, SlabParts::FIELD_ONLY, passage);
        const RayPart table = rays_from_field(h.cell, h.entries);
        const FaceGeometry& fg = h.cell.geometry.faces[face];
        const Vec3 m = fg.normal();
        const Vec2 st{0.4, 0.6};
        // The piece that holds the entry point.
        const int piece = static_cast<int>(st.x * fg.grid.nu) +
                          fg.grid.nu * static_cast<int>(st.y * fg.grid.nv);
        int on_piece = 0, outward = 0, weights = 0;
        Real mean_cos = 0.0, sq_cos = 0.0;
        const int N = 4000;
        class Discard : public Receiver {
        public:
            void add(const Unknown&, Colour) override {}
        } row;
        int base = 0;
        for (int f = 0; f < face; ++f) {
            base += h.cell.geometry.faces[f].grid.nu * h.cell.geometry.faces[f].grid.nv;
        }
        for (int s = 0; s < N; ++s) {
            Line l;
            l.start = Line::Start::ENTER;
            l.carries = Line::Carries::RADIANCE;
            l.face = face;
            l.st = st;
            l.direction = normalize(Vec3{0.3, -0.2, -1.0});
            l.key = mix64(static_cast<std::uint64_t>(s) + 1);
            const Answer a = table.answer(l, row);
            if (a.kind != Answer::Kind::PASS) {
                continue;
            }
            const EntryPiece& p = h.entries.pieces[base + piece];
            on_piece += a.face == face && inside_margin(p.polygons[0], a.st) >= 0.0;
            outward += dot(a.direction, m) > 0.0;
            const Real eps = numerics().check_legal_round;
            weights += std::fabs(a.weight.x - rho.x) <= eps &&
                       std::fabs(a.weight.y - rho.y) <= eps &&
                       std::fabs(a.weight.z - rho.z) <= eps;
            const Real c = dot(a.direction, m);
            mean_cos += c;
            sq_cos += c * c;
        }
        mean_cos /= N;
        const Real var = std::max<Real>(0.0, sq_cos / N - mean_cos * mean_cos);
        const Real se = std::sqrt(var / N);
        expect(on_piece == N && outward == N && weights == N,
               "every draw leaves from the piece it fell into, outward, with the "
               "column's sum (rho) for weight");
        expect(std::fabs(mean_cos - 2.0 / 3.0) <= 5.0 * se,
               "the directions are cosine distributed: mean cos " +
                   std::to_string(mean_cos) + " against 2/3, standard error " +
                   std::to_string(se));
        Line l;
        l.start = Line::Start::INSIDE;
        expect(table.answer(l, row).kind == Answer::Kind::ENDED &&
                   table.transmit({}).x == 0.0,
               "a line that starts inside ends; a segment through a table is blocked");
    }

    // ---- (h) one slab, closed forms ----
    void check_slab(const std::string& name, int w, int h, int samples) {
        const Carried r = carry(name, w, h, samples);
        const Arrangement a = make_arrangement(name, w, h, counts());
        const Colour rho{0.60, 0.55, 0.50};
        Picture truth{w, h, std::vector<Real>(3 * static_cast<std::size_t>(w) * h),
                      std::vector<Real>(3 * static_cast<std::size_t>(w) * h, 0.0)};
        for (int j = 0; j < h; ++j) {
            for (int i = 0; i < w; ++i) {
                const Vec3 d = a.camera.direction(i, j), o = a.camera.position;
                Colour value{};
                bool hit = false;
                if (d.y < 0.0) {
                    const Real t = -o.y / d.y;
                    const Vec3 x = o + t * d;
                    hit = std::fabs(x.x) <= 3.0 && std::fabs(x.z) <= 3.0;
                    if (hit && name == "slab_point") {
                        const Vec3 light{0.5, 1.5, 0.3};
                        const Colour I{4.0, 3.0, 2.0};
                        const Vec3 v = light - x;
                        const Real r2 = dot(v, v);
                        value = (v.y / std::sqrt(r2) / (PI * r2)) * (rho * I);
                    } else if (hit) {
                        value = 0.8 * rho;
                    }
                }
                if (!hit && name == "slab_env") {
                    value = {0.8, 0.8, 0.8};
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const std::size_t pixel = static_cast<std::size_t>(j) * w + i;
                    truth.mean[3 * pixel + ch] = value[ch];
                }
            }
        }
        report(name + " against its closed form", compare(r.picture, truth));
        ledger_row(name, r.ledger);
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const bool big = argc == 4;
    const int w = big ? std::atoi(argv[1]) : 32, h = big ? std::atoi(argv[2]) : 18;
    const int samples = big ? std::atoi(argv[3]) : 8;
    std::printf("check_carry %d x %d, %d samples\n", w, h, samples);

    check_carrier();
    check_sheet();
    check_table();

    std::printf("against the path tracer's picture of the scene\n");
    const Carried room = carry("room", w, h, samples);
    const Carried mirror = carry("mirror_wall", w, h, samples);
    const Carried env = carry("room_env", w, h, samples);
    if (big) {
        save(room, "room", samples);
        save(mirror, "mirror_wall", samples);
        save(env, "room_env", samples);
    }
    report("room against render_reference room",
           compare(room.picture, big ? read_reference("room", w, h, samples)
                                     : trace_scene(scene_by_name("room", w, h),
                                                   samples)));
    report("mirror_wall against render_reference mirror_wall",
           compare(mirror.picture,
                   big ? read_reference("mirror_wall", w, h, samples)
                       : trace_scene(scene_by_name("mirror_wall", w, h), samples)));
    {
        // The room under a constant environment is the scene open_sky without its box.
        Scene sky = scene_by_name("open_sky", w, h);
        sky.regions.pop_back();
        std::vector<Triangle> kept;
        for (const Triangle& t : sky.triangles) {
            if (t.mesh != 0) {
                kept.push_back(t);
            }
        }
        sky.triangles = kept;
        const Picture reference = trace_scene(sky, samples);
        if (big) {
            write_picture(std::string(BOLT_OUT_DIR) + "/room_env_reference_" +
                              std::to_string(samples),
                          w, h, reference.mean);
        }
        report("room_env against the path tracer on open_sky without its box",
               compare(env.picture, reference));
    }

    {
        // The fog of the scene fog is Henyey-Greenstein with g = 0.3; the hand-written
        // scatterer is isotropic, so the scene's medium is made isotropic.
        const Carried fog = carry("room_fog", w, h, samples);
        Scene scene = scene_by_name("fog", w, h);
        scene.media[0].g = 0.0;
        if (big) {
            save(fog, "room_fog", samples);
        }
        report("room_fog against the control on the scene fog with g = 0",
               compare(fog.picture, trace_control(scene, samples)));
        ledger_row("room_fog", fog.ledger);
    }
    std::printf("the same room, the slabs with the rays only and with both parts\n");
    const Carried rays_only = carry("room_rays_only", w, h, samples);
    expect(rays_only.picture.mean.size() == room.picture.mean.size() &&
               std::memcmp(rays_only.picture.mean.data(), room.picture.mean.data(),
                           room.picture.mean.size() * sizeof(Real)) == 0 &&
               std::memcmp(rays_only.picture.error.data(), room.picture.error.data(),
                           room.picture.error.size() * sizeof(Real)) == 0,
           "RAYS_ONLY and BOTH give the same picture and errors, to the bit");

    std::printf("the ledgers\n");
    ledger_row("room", room.ledger);
    ledger_row("mirror_wall", mirror.ledger);
    ledger_row("room_env", env.ledger);

    std::printf("one slab\n");
    check_slab("slab_point", w, h, samples);
    check_slab("slab_env", w, h, samples);

    {
        // The remaining hand-written operators, each in a room whose path tracer's
        // picture exists (the scene room with the walls' albedos set to what the
        // operators give).
        const Carried product = carry("room_product", w, h, samples);
        report("room_product against the path tracer on the scene room",
               compare(product.picture,
                       trace_scene(scene_by_name("room", w, h), samples)));
        ledger_row("room_product", product.ledger);

        // A wall that gives the field part only, declared zero, is a black wall.
        const Carried zero = carry("room_zero_field", w, h, samples);
        Scene black = scene_by_name("room", w, h);
        black.materials[3].rho = Colour{};
        report("room_zero_field against the scene room with the right wall black",
               compare(zero.picture, trace_scene(black, samples)));
        ledger_row("room_zero_field", zero.ledger);

        // The same operator placed twice, the second turned: built once.
        const Carried twice = carry("room_twice", w, h, samples);
        Scene same = scene_by_name("room", w, h);
        same.materials[3].rho = same.materials[2].rho;
        report("room_twice against the scene room with both side walls alike",
               compare(twice.picture, trace_scene(same, samples)));
        ledger_row("room_twice", twice.ledger);
        // The two side walls are one description, the second turned half a turn: the
        // builder's key compares a cell's own-frame geometry within a rounding
        // allowance, so the turned copy shares the first's build (one build, one hit).
        std::printf("    room_twice: the builder built %ld cells and took %ld from its "
                    "cache (the two walls are one description, the second turned)\n",
                    twice.builds, twice.cache_hits);
        expect(twice.builds == 1 && twice.cache_hits == 1,
               "room_twice: the two equal cells, one of them turned, are built once");

        // Walls of the three kinds: the BOTH and RAYS_ONLY walls are the plain room's,
        // the FIELD_ONLY back wall is its bins' average: reported, not held.
        const Carried mixed = carry("room_mixed_gives", w, h, samples);
        const Compared cm =
            compare(mixed.picture, trace_scene(scene_by_name("room", w, h), samples));
        std::printf("    room_mixed_gives against the scene room: mean deviation %+.3e "
                    "(%+.2f standard errors), blocks beyond 3: %d of %d, worst block "
                    "%.2f\n",
                    cm.deviation, cm.z, cm.beyond3, cm.blocks, cm.worst);
        ledger_row("room_mixed_gives", mixed.ledger);
    }
    for (const char* name :
         {"room_glass", "room_moved", "room_glossy", "room_gallery"}) {
        // No reference on main yet: the ledger only.
        const Carried c = carry(name, w, h, samples);
        if (big) {
            save(c, name, samples);
        }
        ledger_row(name, c.ledger);
    }
    {
        const Carried field = carry("room_field_only", w, h, samples);
        if (big) {
            save(field, "room_field_only", samples);
        }
        std::printf("the room with every slab FIELD_ONLY (no equality expected)\n");
        const Compared c = compare(field.picture, room.picture);
        std::printf("    room_field_only against room: mean deviation %+.3e (%+.2f "
                    "standard errors), blocks beyond 3: %d of %d (%.2f %%), worst "
                    "block %.2f\n",
                    c.deviation, c.z, c.beyond3, c.blocks, 100.0 * c.beyond3 / c.blocks,
                    c.worst);
        ledger_row("room_field_only", field.ledger);
    }
    std::printf("%s\n", bad == 0 ? "check_carry: ok" : "check_carry: FAILED");
    return bad == 0 ? 0 : 1;
}
