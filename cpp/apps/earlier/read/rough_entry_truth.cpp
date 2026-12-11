// A THIRD COUNT OF THE FLUX BY ENTRY, that presumes neither the cells' ray form nor
// the cell-free particles, and the weights of the rough law's draw.
//
// (A) The adjoint count. The flux that crosses an entry (a position piece of a
//     region's face, a direction square, in or out) is
//         integral over the piece of dA  integral over the square of L(x, w) cos dw,
//     L the radiance that travels along w at x. cos dw = pi ds over the square's own
//     coordinates, so with x uniform on the piece and s uniform in the square the flux
//     is (piece area) pi / K^2 mean(L). L is the path tracer's own estimate
//     (estimate_path: next-event estimation and the walk combined, the law of every
//     surface met), the ray looking back along -w. No particle and no unified cell
//     takes part: the scene's own triangles and materials, and the assembly's entry
//     numbering (find_entry decides that the sample lies in the entry; the first
//     samples are all tested).
// (B) The weights of the rough law's draw (rough_sample, the draw both the particles'
//     bounce and the cells' event make): over many draws at one outgoing direction,
//     the mean (the law's directional albedo), the largest, the share above 1 and 2,
//     the relative spread, and the largest draw taken apart. A heavy tail would show
//     as a largest weight many times the mean.
// (C) The cell-free particles' own record of the same entries (trace_particles, binned
//     by find_entry as ray_form_truth bins them): over `batches` batches the mean flux
//     and its standard error, how it settles with the batches, the number of
//     crossings, the flux of the smallest and the largest crossing, the part carried by
//     light that has met no smoothing event, and the crossings' flux in quanta (one
//     lamp particle carries pi A Le / count).
// Usage: rough_entry_truth SCENE [key=value ...]
//   SCENE   a scene of the kit or of scenes.hpp (the triangle kind's cells as
//           render_scene makes them).
//   keys    n, K, hm, q, s (the assembly's counts, as ray_form_truth's), rays (samples
//           an entry), draws (draws a case in B), roughness (B: the nine of the rough
//           row if absent, else one value), entries (PIECE:SIDE:SQUARE[:CELLS:CELLS_SE:
//           FREE:FREE_SE],... side 0 in, 1 out; with the four values the other counts'
//           flux is printed beside, with the difference in standard errors),
//           lamp_only (1: every emitter but the brightest is switched off, in A and
//           C), batches, per_batch and first (C: the particles' count and the index of
//           the first batch; batches 0 leaves C out).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <omp.h>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/estimator.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/material/ggx.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    Real sum3(Colour c) {
        return c.x + c.y + c.z;
    }

    bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() &&
               s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    Scene load_scene(const std::string& name) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, 16, 9) : scene_by_name(name, 16, 9);
    }

    struct Probe {
        int piece = 0, side = 0, square = 0;
        bool other = false;
        Real cells = 0.0, cells_se = 0.0, free_count = 0.0, free_se = 0.0;
    };

    // The probes of "PIECE:SIDE:SQUARE[:CELLS:CELLS_SE:FREE:FREE_SE],...".
    std::vector<Probe> parse_probes(const std::string& text) {
        std::vector<Probe> out;
        std::string list = text + ",";
        for (std::size_t at = 0; at < list.size();) {
            const std::size_t end = list.find(',', at);
            const std::string item = list.substr(at, end - at);
            at = end + 1;
            Probe p;
            std::vector<std::string> field;
            for (std::size_t from = 0; from <= item.size();) {
                const std::size_t colon = item.find(':', from);
                const std::size_t stop =
                    colon == std::string::npos ? item.size() : colon;
                field.push_back(item.substr(from, stop - from));
                from = stop + 1;
            }
            if (field.size() >= 3) {
                p.piece = std::atoi(field[0].c_str());
                p.side = std::atoi(field[1].c_str());
                p.square = std::atoi(field[2].c_str());
                if (field.size() >= 7) {
                    p.other = true;
                    p.cells = std::atof(field[3].c_str());
                    p.cells_se = std::atof(field[4].c_str());
                    p.free_count = std::atof(field[5].c_str());
                    p.free_se = std::atof(field[6].c_str());
                }
                out.push_back(p);
            }
        }
        return out;
    }

    // ---- (A) the adjoint count of one entry ----

    struct Adjoint {
        Real flux = 0.0, error = 0.0, area = 0.0, piece_area = 0.0, direct = 0.0;
        long mismatches = 0, tested = 0;
    };

    // `lamp`: the largest emitted radiance (channels summed) of the scene's materials;
    // a sample whose estimate is that or more saw the emitter straight from the point.
    Adjoint adjoint_entry(const ControlTracer& control, const Interface& itf, int cell,
                          const Probe& pr, long rays, int stream, Real lamp) {
        const PositionPiece& piece = itf.pieces[static_cast<std::size_t>(pr.piece)];
        const int face = piece.face;
        const RegionFace rf = itf.regions[static_cast<std::size_t>(cell)].face(face);
        const Frame frame = itf.regions[static_cast<std::size_t>(cell)].frame(face);
        const int K = itf.K_of(cell);
        const int entry = itf.entry(pr.piece, pr.side, pr.square);
        // The piece's polygons in the face's (s, t): their areas, and the world area.
        std::vector<Real> cdf;
        Real st_area = 0.0;
        for (const Polygon& poly : piece.polygons) {
            st_area += area(poly);
            cdf.push_back(st_area);
        }
        const Real world = length(cross(rf.eu, rf.ev));
        Adjoint a;
        a.piece_area = piece.area;
        a.area = st_area * world;
        const Real mu = a.area * PI / (static_cast<Real>(K) * K);
        const int iu = pr.square % K, iv = pr.square / K;
        const bool out = pr.side == SIDE_OUT;
        Real sum = 0.0, sq = 0.0, direct = 0.0;
        long bad = 0, tested = 0;
#pragma omp parallel for reduction(+ : sum, sq, direct, bad, tested) schedule(static)
        for (long k = 0; k < rays; ++k) {
            const auto u = [&](int purpose) {
                return keyed_uniform(static_cast<std::uint64_t>(stream),
                                     static_cast<std::uint64_t>(k), 0,
                                     static_cast<std::uint64_t>(purpose));
            };
            // The point: a polygon by area, a triangle of its fan by area, uniform in
            // it.
            const Real pick = u(1) * st_area;
            std::size_t pi = 0;
            while (pi + 1 < cdf.size() && pick >= cdf[pi]) {
                ++pi;
            }
            const Polygon& poly = piece.polygons[pi];
            Real fan_total = 0.0;
            std::vector<Real> fan;
            for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                const Vec2 e1 = poly[i] - poly[0], e2 = poly[i + 1] - poly[0];
                fan_total += 0.5 * std::fabs(e1.x * e2.y - e1.y * e2.x);
                fan.push_back(fan_total);
            }
            const Real tp = u(2) * fan_total;
            std::size_t ti = 0;
            while (ti + 1 < fan.size() && tp >= fan[ti]) {
                ++ti;
            }
            Real r1 = u(3), r2 = u(4);
            if (r1 + r2 > 1.0) {
                r1 = 1.0 - r1;
                r2 = 1.0 - r2;
            }
            const Vec2 st = poly[0] + r1 * (poly[ti + 1] - poly[0]) +
                            r2 * (poly[ti + 2] - poly[0]);
            // The direction: the square's point, the way the light travels.
            const Vec2 sq_point{(iu + u(5)) / K, (iv + u(6)) / K};
            const Vec3 w = face_square_direction(frame, sq_point, out);
            if (k < 2000) {
                tested += 1;
                bad += find_entry(itf, cell, face, st, w) == entry ? 0 : 1;
            }
            Camera cam;
            cam.eye = rf.point(st);
            cam.forward = -1.0 * w;
            const Vec3 a1 = std::fabs(cam.forward.x) < 0.9 ? Vec3{1.0, 0.0, 0.0}
                                                            : Vec3{0.0, 1.0, 0.0};
            cam.right = normalize(cross(a1, cam.forward));
            cam.up = cross(cam.forward, cam.right);
            cam.width = cam.height = 1;
            cam.tan_half_x = cam.tan_half_y = 1.0;
            PathStats stats;
            const Colour L = estimate_path(control, cam, 0, 0,
                                           static_cast<int>(k % 2000000000L), stats);
            const Real v = sum3(L);
            sum += v;
            sq += v * v;
            direct += v >= lamp ? v : 0.0;
        }
        const Real n = static_cast<Real>(rays);
        const Real mean = sum / n;
        a.direct = mu * direct / n;
        a.flux = mu * mean;
        a.error = mu * std::sqrt(std::max<Real>(0.0, sq / n - mean * mean) / n);
        a.mismatches = bad;
        a.tested = tested;
        return a;
    }

    // ---- (B) the weights of the rough law's draw ----

    struct Weights {
        Real mean = 0.0, largest = 0.0, above1 = 0.0, above2 = 0.0, zero = 0.0;
        Real rel = 0.0;
        Real albedo = 0.0;
        // The largest draw: its lobe number, the cosine of wi, f, the density, the
        // density of the specular technique alone and the share ps they imply, and
        // whether the specular technique drew it (u_lobe < ps).
        Real u_lobe = 0.0, ci = 0.0, f = 0.0, pdf = 0.0, pdf_s = 0.0, ps = 0.0;
    };

    Weights weights_of(const Material& m, Real cos_o, long draws, int stream) {
        const Frame side{Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
        const Vec3 wo{static_cast<Real>(std::sqrt(1.0 - cos_o * cos_o)), 0.0, cos_o};
        Real sum = 0.0, sq = 0.0, a1 = 0.0, a2 = 0.0, z = 0.0;
        long best = 0;
        Real big = -1.0;
#pragma omp parallel
        {
            Real my_big = -1.0;
            long my_best = 0;
#pragma omp for reduction(+ : sum, sq, a1, a2, z) schedule(static)
            for (long k = 0; k < draws; ++k) {
                const auto u = [&](int purpose) {
                    return keyed_uniform(static_cast<std::uint64_t>(stream),
                                         static_cast<std::uint64_t>(k), 0,
                                         static_cast<std::uint64_t>(purpose));
                };
                const LawSample d = rough_sample(m, side, wo, u(1), {u(2), u(3)});
                const Real w = d.pdf > 0.0 ? d.weight.x : 0.0;
                sum += w;
                sq += w * w;
                if (w > my_big) {
                    my_big = w;
                    my_best = k;
                }
                a1 += w > 1.0 ? 1.0 : 0.0;
                a2 += w > 2.0 ? 1.0 : 0.0;
                z += w == 0.0 ? 1.0 : 0.0;
            }
#pragma omp critical(largest_draw)
            {
                if (my_big > big || (my_big == big && my_best < best)) {
                    big = my_big;
                    best = my_best;
                }
            }
        }
        const Real n = static_cast<Real>(draws);
        Weights r;
        r.mean = sum / n;
        r.largest = big;
        r.above1 = a1 / n;
        r.above2 = a2 / n;
        r.zero = z / n;
        r.rel = r.mean > 0.0
                    ? std::sqrt(std::max<Real>(0.0, sq / n - r.mean * r.mean)) / r.mean
                    : 0.0;
        {
            const auto u = [&](int purpose) {
                return keyed_uniform(static_cast<std::uint64_t>(stream),
                                     static_cast<std::uint64_t>(best), 0,
                                     static_cast<std::uint64_t>(purpose));
            };
            const LawSample d = rough_sample(m, side, wo, u(1), {u(2), u(3)});
            const LawResponse resp = rough_response(m, side, wo, d.direction);
            const Real alpha = ggx::alpha_of(m.roughness);
            const Real a2g = alpha * alpha;
            const Vec3 h = normalize(wo + d.direction);
            const Real ch = std::max<Real>(0.0, h.z);
            const Real pdf_s =
                ggx::smith_g1(cos_o, a2g) * ggx::ggx_d(ch, a2g) / (4.0 * cos_o);
            const Real ci = d.direction.z;
            r.u_lobe = u(1);
            r.ci = ci;
            r.f = resp.f.x;
            r.pdf = resp.pdf;
            r.pdf_s = pdf_s;
            r.ps = pdf_s != ci / PI ? (resp.pdf - ci / PI) / (pdf_s - ci / PI) : 0.0;
        }
        r.albedo = rough_albedo(m, cos_o).x;
        return r;
    }


    // ---- (C) the cell-free particles' record of the probed entries ----

    struct Record {
        long crossings = 0, direct_crossings = 0;
        Real flux = 0.0, direct_flux = 0.0, smallest = 1.0e30, largest = 0.0;
        Real direct_smallest = 1.0e30, direct_largest = 0.0;
        std::vector<Real> all;
    };

    // Every crossing of the batches (not only the probed entries): the count, the
    // flux's sum and largest, over all crossings and over the births (ordinal 0).
    struct Spread {
        long all = 0, births = 0;
        Real all_sum = 0.0, all_max = 0.0, birth_sum = 0.0, birth_max = 0.0;
    };

    void particle_record(const Scene& scene, const AssembledScene& assembled,
                         const std::vector<Probe>& probes, int batches, long per_batch,
                         long first_batch) {
        const Interface& itf = assembled.faces;
        std::vector<int> entry;
        for (const Probe& pr : probes) {
            entry.push_back(itf.entry(pr.piece, pr.side, pr.square));
        }
        const int threads = omp_get_max_threads();
        std::vector<std::vector<Record>> per_thread(
            static_cast<std::size_t>(threads),
            std::vector<Record>(probes.size()));
        std::vector<std::vector<Real>> by_batch(probes.size());
        std::vector<Spread> spread(static_cast<std::size_t>(threads));
        Real quantum = 0.0;
        for (int b = 0; b < batches; ++b) {
            std::vector<std::vector<Real>> mine(static_cast<std::size_t>(threads),
                                                std::vector<Real>(probes.size(), 0.0));
            const ParticleLedger led = trace_particles(
                scene, per_batch, (first_batch + b) * per_batch,
                [&](int th, const Crossing& c) {
                    Spread& sp = spread[static_cast<std::size_t>(th)];
                    const Real flux = sum3(c.flux);
                    sp.all += 1;
                    sp.all_sum += flux;
                    sp.all_max = std::max(sp.all_max, flux);
                    if (c.ordinal == 0) {
                        sp.births += 1;
                        sp.birth_sum += flux;
                        sp.birth_max = std::max(sp.birth_max, flux);
                    }
                    const int cell =
                        assembled.face_cell_of[static_cast<std::size_t>(c.region)];
                    const int e = find_entry(itf, cell, c.face, c.st, c.direction);
                    if (e < 0) {
                        return;
                    }
                    for (std::size_t i = 0; i < entry.size(); ++i) {
                        if (entry[i] != e) {
                            continue;
                        }
                        Record& r = per_thread[static_cast<std::size_t>(th)][i];
                        const Real v = sum3(c.flux);
                        r.crossings += 1;
                        r.all.push_back(v);
                        r.flux += v;
                        r.smallest = std::min(r.smallest, v);
                        r.largest = std::max(r.largest, v);
                        if (!c.scattered) {
                            r.direct_crossings += 1;
                            r.direct_flux += v;
                            r.direct_smallest = std::min(r.direct_smallest, v);
                            r.direct_largest = std::max(r.direct_largest, v);
                        }
                        mine[static_cast<std::size_t>(th)][i] += v;
                    }
                });
            quantum = sum3(led.emitted) / static_cast<Real>(per_batch);
            for (std::size_t i = 0; i < probes.size(); ++i) {
                Real t = 0.0;
                for (int th = 0; th < threads; ++th) {
                    t += mine[static_cast<std::size_t>(th)][i];
                }
                by_batch[i].push_back(t);
            }
        }
        std::printf("(C) cell-free particles: %d batches x %ld, one lamp particle "
                    "carries %.5g (the quantum)\n",
                    batches, per_batch, quantum);
        {
            Spread t;
            for (const Spread& sp : spread) {
                t.all += sp.all;
                t.births += sp.births;
                t.all_sum += sp.all_sum;
                t.birth_sum += sp.birth_sum;
                t.all_max = std::max(t.all_max, sp.all_max);
                t.birth_max = std::max(t.birth_max, sp.birth_max);
            }
            std::printf("  every crossing: %ld, mean flux %.5g, largest %.5g = %.2f x "
                        "the mean; births (ordinal 0): %ld, mean %.5g, largest %.5g = "
                        "%.3f x the mean\n",
                        t.all, t.all_sum / t.all, t.all_max,
                        t.all_max * t.all / t.all_sum, t.births,
                        t.births > 0 ? t.birth_sum / t.births : 0.0, t.birth_max,
                        t.births > 0 ? t.birth_max * t.births / t.birth_sum : 0.0);
        }
        for (std::size_t i = 0; i < probes.size(); ++i) {
            Record t;
            for (int th = 0; th < threads; ++th) {
                const Record& r = per_thread[static_cast<std::size_t>(th)][i];
                t.crossings += r.crossings;
                t.all.insert(t.all.end(), r.all.begin(), r.all.end());
                t.direct_crossings += r.direct_crossings;
                t.flux += r.flux;
                t.direct_flux += r.direct_flux;
                t.smallest = std::min(t.smallest, r.smallest);
                t.largest = std::max(t.largest, r.largest);
                t.direct_smallest = std::min(t.direct_smallest, r.direct_smallest);
                t.direct_largest = std::max(t.direct_largest, r.direct_largest);
            }
            Real m = 0.0, q = 0.0;
            for (const Real v : by_batch[i]) {
                m += v;
                q += v * v;
            }
            const Real B = static_cast<Real>(batches);
            m /= B;
            // The mean over the first 1/8, 1/4, 1/2 of the batches and all: how the
            // count settles with the number of particles.
            std::printf("  piece %d %s square %d: mean after", probes[i].piece,
                        probes[i].side == SIDE_IN ? "in " : "out", probes[i].square);
            for (const int part : {8, 4, 2, 1}) {
                const int upto = std::max(1, batches / part);
                Real run = 0.0;
                for (int b = 0; b < upto; ++b) {
                    run += by_batch[i][static_cast<std::size_t>(b)];
                }
                std::printf(" %d batches %.4g", upto, run / upto);
            }
            std::printf("\n");
            const Real se = std::sqrt(std::max<Real>(0.0, q / B - m * m) / (B - 1.0));
            std::printf("  piece %d %s square %d: flux %.5g +- %.2g; %ld crossings "
                        "(smallest %.4g = %.3f quanta, largest %.4g = %.3f quanta); of "
                        "them without a smoothing event: %ld crossings, flux %.5g "
                        "(smallest %.4g, largest %.4g)\n",
                        probes[i].piece, probes[i].side == SIDE_IN ? "in " : "out",
                        probes[i].square, m, se, t.crossings,
                        t.crossings > 0 ? t.smallest : 0.0,
                        t.crossings > 0 ? t.smallest / quantum : 0.0, t.largest,
                        t.largest / quantum, t.direct_crossings, t.direct_flux / B,
                        t.direct_crossings > 0 ? t.direct_smallest : 0.0,
                        t.direct_largest);
            // The crossings' flux in quanta: the shares of the crossings and of the
            // flux in each band (a bright lamp's particles are many quanta each).
            const Real edges[6] = {0.5, 1.0, 2.0, 10.0, 100.0, 1.0e30};
            long count[6] = {0, 0, 0, 0, 0, 0};
            Real mass[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (const Real v : t.all) {
                int band = 0;
                while (v / quantum >= edges[band]) {
                    ++band;
                }
                count[band] += 1;
                mass[band] += v;
            }
            std::printf("      crossings by flux in quanta (<0.5, <1, <2, <10, <100, "
                        "more): counts %ld %ld %ld %ld %ld %ld; flux %.3g %.3g %.3g "
                        "%.3g %.3g %.3g\n",
                        count[0], count[1], count[2], count[3], count[4], count[5],
                        mass[0] / B, mass[1] / B, mass[2] / B, mass[3] / B, mass[4] / B,
                        mass[5] / B);
        }
    }

}  // namespace

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        if (a.rfind("--", 0) == 0) {
            continue;
        }
        if (eq == std::string::npos) {
            positional.push_back(a);
        } else {
            keys[a.substr(0, eq)] = a.substr(eq + 1);
        }
    }
    if (positional.empty()) {
        std::printf("usage: rough_entry_truth SCENE [key=value ...]\n");
        return 2;
    }
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)), q = static_cast<int>(key("q", 4)),
              s = static_cast<int>(key("s", 8));
    const long rays = key("rays", 200000);
    const long draws = key("draws", 4000000);

    // (B) first: it needs no scene.
    {
        std::printf("(B) WEIGHTS OF THE ROUGH LAW'S DRAW (metal 1, base 0.9; %ld draws "
                    "a case): mean weight against the law's albedo, largest weight, "
                    "share above 1 and above 2, share of zero weights, relative "
                    "spread\n",
                    draws);
        std::vector<Real> rough;
        if (keys.count("roughness")) {
            rough.push_back(std::atof(keys["roughness"].c_str()));
        } else {
            for (int i = 0; i < 9; ++i) {
                rough.push_back(0.1 + 0.05 * i);
            }
        }
        const std::vector<Real> cosines = {0.05, 0.2, 0.5, 0.8, 0.98};
        int stream = 7000;
        for (const Real r : rough) {
            Material m;
            m.rho = {0.9, 0.9, 0.9};
            m.gltf = true;
            m.metallic = 1.0;
            m.roughness = r;
            for (const Real c : cosines) {
                const Weights w = weights_of(m, c, draws, stream++);
                std::printf("  roughness %.2f cos_o %.2f: mean %.5f (albedo %.5f), "
                            "largest %.4f (%.2f x mean), above 1: %.4f, above 2: %.2g, "
                            "zero %.4f, relative spread %.3f\n",
                            r, c, w.mean, w.albedo, w.largest,
                            w.mean > 0.0 ? w.largest / w.mean : 0.0, w.above1, w.above2,
                            w.zero, w.rel);
                if (w.largest > 2.0) {
                    std::printf("      the largest draw: u_lobe %.4f (specular share "
                                "%.4f, so %s technique), cos wi %.3g, f %.4g, density "
                                "%.4g (the specular technique alone %.4g, the cosine's "
                                "%.4g)\n",
                                w.u_lobe, w.ps,
                                w.u_lobe < w.ps ? "the specular" : "the cosine", w.ci,
                                w.f, w.pdf, w.pdf_s, w.ci / PI);
                }
            }
        }
    }

    // (A) the adjoint count.
    if (!keys.count("entries") && key("batches", 0) <= 0) {
        return 0;
    }
    Scene loaded = load_scene(positional[0]);
    if (key("lamp_only", 0) > 0) {
        // Only the brightest emitter shines: the other emitters' radiance is zero.
        Real brightest = 0.0;
        for (const Material& m : loaded.materials) {
            brightest = std::max(brightest, sum3(m.emitted));
        }
        for (Material& m : loaded.materials) {
            if (sum3(m.emitted) < 0.999 * brightest) {
                m.emitted = Colour{};
            }
        }
    }
    const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(loaded);
    UnifiedScene unified = unified_scene(scene, n, K);
    const AssembledScene assembled = assemble(unified.cells, hm, q, s);
    const Interface& itf = assembled.faces;
    std::printf("(A) scene %s: %d entries, %zu pieces\n", positional[0].c_str(),
                assembled.numbering.entry_count, itf.pieces.size());
    const ControlTracer control(*scene);
    Real lamp = 0.0;
    for (const Material& m : scene->materials) {
        lamp = std::max(lamp, sum3(m.emitted));
    }
    lamp *= 0.999;
    const std::vector<Probe> probes =
        keys.count("entries") ? parse_probes(keys["entries"]) : std::vector<Probe>{};
    int stream = 100;
    for (const Probe& pr : probes) {
        const int cell = itf.pieces[static_cast<std::size_t>(pr.piece)].cell;
        const int face = itf.pieces[static_cast<std::size_t>(pr.piece)].face;
        const Adjoint a = adjoint_entry(control, itf, cell, pr, rays, stream++, lamp);
        std::printf("  cell %d face %d piece %d %s square %d: adjoint %.5g +- %.2g "
                    "(%.2f %%; piece area %.5g, from the polygons %.5g; find_entry "
                    "disagrees on %ld of %ld first samples; of the flux the part by "
                    "samples that saw the lamp straight from the entry: %.5g)",
                    cell, face, pr.piece, pr.side == SIDE_IN ? "in " : "out", pr.square,
                    a.flux, a.error, a.flux > 0.0 ? 100.0 * a.error / a.flux : 0.0,
                    a.piece_area, a.area, a.mismatches, a.tested, a.direct);
        if (pr.other) {
            const Real zc = (a.flux - pr.cells) / std::hypot(a.error, pr.cells_se);
            const Real zf = (a.flux - pr.free_count) / std::hypot(a.error, pr.free_se);
            std::printf("; cells %.5g +- %.2g (%+.1f SE of the difference), cell-free "
                        "%.5g +- %.2g (%+.1f SE)",
                        pr.cells, pr.cells_se, zc, pr.free_count, pr.free_se, zf);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    if (key("batches", 0) > 0) {
        particle_record(*scene, assembled, probes, static_cast<int>(key("batches", 0)),
                        key("per_batch", 375000), key("first", 0));
    }
    return 0;
}

// A scene the path tracer refuses (what it does not read, a rule of the scene's data) ends the
// program with the sentence and the status 2.
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
