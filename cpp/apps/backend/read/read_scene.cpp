// The read of a scene by carriers (docs/implementation.md 7, 7.1): the scene by name (the kit's
// or the scenes' of scene/scenes.hpp) is cut into cells by the front end, the frame solves the
// field, and the camera is read by look-up (the camera's pencil, rows, the reconstruction, the
// arrival by the lamp end's maps, the deposit or connections) or by lines (the earlier read),
// with beside the picture the size each class of its error is predicted to have, per pixel.
// Usage: read_scene [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]
// Keys (every count is an argument; the first line printed has the values taken):
//   out=DIR          where the files go (default: the build's out folder)
//   tag=NAME         added to the file names
//   read=lookup|lines  the read (default lookup)
//   arrival=map|deposit|connect  the line-carried arrival at a row (default map)
//   recon=1|0        the reconstruction (default 1; 0: one value an entry)
//   lat=N            lines a pixel side (N x N regular lines a pixel; default 1)
//   reps=N           repetitions of the parts made by lines with a random number (default 4)
//   cammap=raster|lines  the realisation of the camera's map (default raster)
//   compare=1        also the camera's map by lines and the identity against it
//   e, g, gd         the lines read's boundary rule, its lattice at an event, the lattice of
//                    points a source (defaults 0.02, 4, 4); samples (read=lines: default 16)
//   share=needed|rays|field  the solve's share (rays with read=lines and e=0 is path tracing
//                    by the cells, the baseline)
//   ref=BASE         a reference picture BASE.npy and BASE_error.npy of the same size
//   n, K, hm, q, s, lp, ld, lamp, lampd, rounds, events, steps, stream: as render_scene
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/pencil/compare.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    Real seconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real>(Clock::now() - t0).count();
    }

    bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    Scene load_scene(const std::string& name, int width, int height) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, width, height) : scene_by_name(name, width, height);
    }

    Real mean3(const std::vector<Real>& v, std::size_t pixel) {
        return (v[3 * pixel] + v[3 * pixel + 1] + v[3 * pixel + 2]) / 3.0;
    }

    // An 8-bit picture of one value a pixel: blue (negative) white (zero) red (positive) over
    // [-range, range], or black to white over [0, range].
    void write_ppm(const std::string& path, int width, int height, const std::vector<Real>& v,
                   Real range, bool signed_scale) {
        std::ofstream out(path, std::ios::binary);
        out << "P6\n" << width << " " << height << "\n255\n";
        for (const Real x : v) {
            const Real t = std::clamp<Real>(x / range, signed_scale ? -1.0 : 0.0, 1.0);
            unsigned char px[3];
            if (signed_scale) {
                const Real a = std::fabs(t);
                px[0] = static_cast<unsigned char>(255.0 * (t > 0 ? 1.0 : 1.0 - a));
                px[1] = static_cast<unsigned char>(255.0 * (1.0 - a));
                px[2] = static_cast<unsigned char>(255.0 * (t > 0 ? 1.0 - a : 1.0));
            } else {
                px[0] = px[1] = px[2] = static_cast<unsigned char>(255.0 * t);
            }
            out.write(reinterpret_cast<const char*>(px), 3);
        }
    }

    // One value a pixel to a three-channel array (the same in the three) for the writers.
    std::vector<Real> triple(const std::vector<Real>& one) {
        std::vector<Real> out;
        out.reserve(3 * one.size());
        for (const Real x : one) {
            out.insert(out.end(), {x, x, x});
        }
        return out;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int k = 1; k < argc; ++k) {
        const char* eq = std::strchr(argv[k], '=');
        if (eq && std::strncmp(argv[k], "--", 2) != 0) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else if (std::strncmp(argv[k], "--", 2) != 0) {
            positional.push_back(argv[k]);
        }
    }
    if (positional.size() != 3) {
        std::fprintf(stderr, "usage: %s SCENE WIDTH HEIGHT [key=value ...]\n", argv[0]);
        return 2;
    }
    const std::string name = positional[0];
    const int width = std::atoi(positional[1].c_str());
    const int height = std::atoi(positional[2].c_str());
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const auto word = [&](const char* k, const char* fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? std::string(fallback) : it->second;
    };
    const std::string read = word("read", "lookup");
    const std::string arrival = word("arrival", "map");
    const std::string cammap = word("cammap", "raster");
    const std::string share_name = word("share", "needed");
    if ((read != "lookup" && read != "lines") ||
        (arrival != "map" && arrival != "deposit" && arrival != "connect") ||
        (cammap != "raster" && cammap != "lines") ||
        (share_name != "needed" && share_name != "rays" && share_name != "field")) {
        std::fprintf(stderr, "read is lookup or lines; arrival map, deposit or connect; cammap "
                             "raster or lines; share needed, rays or field\n");
        return 2;
    }
    const bool lookup = read == "lookup";
    const bool recon = key("recon", 1) != 0;
    const int lat = static_cast<int>(key("lat", 1)), reps = static_cast<int>(key("reps", 4));
    const Real e = keys.count("e") ? static_cast<Real>(std::atof(keys["e"].c_str())) : Real(0.02);
    const int g = static_cast<int>(key("g", 4)), gd = static_cast<int>(key("gd", 4));
    const int samples = static_cast<int>(key("samples", 16));
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)), q = static_cast<int>(key("q", 4)),
              s = static_cast<int>(key("s", 8));
    const int lp = static_cast<int>(key("lp", FieldBuildCounts().l_p)),
              ld = static_cast<int>(key("ld", FieldBuildCounts().l_d));
    const long lamp_lines = key("lamp", 0);
    const int lamp_d = static_cast<int>(key("lampd", 16));
    const int rounds = static_cast<int>(key("rounds", 2000));
    const std::uint64_t stream = static_cast<std::uint64_t>(key("stream", 11));
    const ShareSetting share = share_name == "rays"    ? ShareSetting::ALL_RAYS
                               : share_name == "field" ? ShareSetting::ALL_FIELD
                                                       : ShareSetting::NEEDED;
    const std::string out_dir = word("out", BOLT_OUT_DIR);
    std::filesystem::create_directories(out_dir);
    const std::string tag = keys.count("tag") ? "_" + keys["tag"] : "";
    const std::string stem = std::filesystem::path(name).stem().string();
    const std::string base =
        out_dir + "/" + stem + "_" + read + (lookup ? "_" + arrival + (recon ? "" : "_norecon") : "") + tag;

    auto t0 = Clock::now();
    const std::shared_ptr<const Scene> scene =
        std::make_shared<const Scene>(load_scene(name, width, height));
    const int walk_events = walk_cut(largest_albedo(*scene));
    const int events = key("events", 0) > 0 ? static_cast<int>(key("events", 0)) : walk_events;
    const int steps = key("steps", 0) > 0 ? static_cast<int>(key("steps", 0)) : 4 * events;
    std::printf("counts: read %s arrival %s recon %d lat %d reps %d e %g g %d gd %d samples %d share %s "
                "cammap %s, n %d K %d assembly m %d q %d s %d, builder lp %d ld %d, cuts %d events %d "
                "steps, lamp %ld lines d %d, solve %d rounds, stream %llu\n",
                read.c_str(), arrival.c_str(), recon ? 1 : 0, lat, reps, static_cast<double>(e), g, gd,
                samples, share_name.c_str(), cammap.c_str(), n, K, hm, q, s, lp, ld, events, steps,
                lamp_lines, lamp_d, rounds, static_cast<unsigned long long>(stream));
    std::printf("scene %s: %zu regions, %zu triangles, %zu materials, loaded %.1f s\n",
                scene->name.c_str(), scene->regions.size(), scene->triangles.size(),
                scene->materials.size(), seconds_since(t0));

    UnifiedScene unified = unified_scene(scene, n, K);
    const CarryCamera camera = unified.camera;
    const std::size_t region_count = scene->regions.size();
    std::vector<UnifiedCell> cells = std::move(unified.cells);

    // The back end up to the solved field. With read=lines and e=0 nothing is solved: the read
    // follows every line (path tracing through the cells).
    const bool solved = lookup || e != 0.0;
    std::unique_ptr<FrameResult> frame;
    std::unique_ptr<AssembledScene> assembled;
    std::unique_ptr<Carrier> bare_carrier;
    FieldSolution empty_solution;
    t0 = Clock::now();
    if (solved) {
        LampCounts lamp;
        lamp.lines = lamp_lines;
        lamp.direction_side = lamp_d;
        lamp.max_events = events;
        lamp.max_steps = steps;
        lamp.sequence_length = 4;
        lamp.stream = stream;
        lamp.share = share;
        FrameCounts fc;
        fc.handover_m = hm;
        fc.table_q = q;
        fc.table_s = s;
        fc.builder.l_p = lp;
        fc.builder.l_d = ld;
        fc.builder.max_events = events;
        fc.builder.stream = stream;
        fc.builder.share = share;
        fc.solve.max_rounds = rounds;
        frame = std::make_unique<FrameResult>(run_frame(std::move(cells), fc, standard_stages(lamp)));
        std::printf("frame: %zu cells, %d entries, %.1f s; solve %d rounds, last change %.1e\n",
                    frame->cells().size(), frame->scene().numbering.entry_count, frame->seconds,
                    frame->solution().rounds, frame->solution().last_change);
    } else {
        assembled = std::make_unique<AssembledScene>(assemble(cells, hm, q, s));
        FieldBuildCounts build;
        build.l_p = lp;
        build.l_d = ld;
        build.max_events = events;
        build.stream = stream;
        build.share = share;
        const Operators ops = prepare_operators(cells, *assembled, build);
        std::vector<const UnifiedCell*> pointers;
        for (const UnifiedCell& c : cells) {
            pointers.push_back(&c);
        }
        bare_carrier = std::make_unique<Carrier>(pointers);
        empty_solution.u.assign(static_cast<std::size_t>(assembled->numbering.unknown_count), Colour{});
        empty_solution.xu = empty_solution.u;
        empty_solution.in_field = empty_solution.u;
        empty_solution.products.resize(cells.size());
        std::printf("e = 0, read=lines: the lamp side and the solve are not run (%.1f s, %ld built)\n",
                    seconds_since(t0), ops.builds);
    }
    const Carrier& carrier = solved ? frame->carrier() : *bare_carrier;
    const double frame_seconds = seconds_since(t0);

    ReadInputs inputs;
    inputs.scene = solved ? &frame->scene() : assembled.get();
    inputs.solution = solved ? &frame->solution() : &empty_solution;
    if (solved) {
        for (const SourceCarrier c :
             frame->products.get<std::vector<SourceCarrier>>(product::SOURCE_CARRIERS)) {
            inputs.source_in_field.push_back(c == SourceCarrier::FIELD ? 1 : 0);
        }
        if (frame->products.has(product::LIGHT_MAPS)) {
            for (const LampSide::LightMap& l :
                 frame->products.get<std::vector<LampSide::LightMap>>(product::LIGHT_MAPS)) {
                inputs.light_maps.push_back({l.cell, &l.map});
            }
        }
    }
    ReadOptions options;
    options.e = e;
    options.g = g;
    options.g_direct = gd;
    options.max_events = events;
    options.max_steps = steps;
    options.stream = stream;
    options.arrival = arrival == "map"       ? ArrivalMode::MAP
                      : arrival == "deposit" ? ArrivalMode::DEPOSIT
                                             : ArrivalMode::CONNECT;
    options.reconstruct = recon;
    options.skip_ray_only = false;
    const Reader reader(carrier, inputs, options);
    const std::size_t cell_count = static_cast<std::size_t>(carrier.count());
    const auto cell_name = [&](std::size_t c) {
        return c < region_count ? scene->regions[c].name : std::string("empty space");
    };

    // The classes the read does not estimate (named, whatever the picture).
    std::printf("predicted size (per pixel, beside the picture): (a) the representation term of the "
                "look-ups by its first order, an ESTIMATE and not a bound: `delta` the row's weights "
                "times the reconstructed read less the read of one value an entry, `span` the weights "
                "times the largest difference of the neighbouring values the row combines; (b) for the "
                "parts made by lines with a random number (connections' lattices, chains' draws, reader "
                "lines) the standard error of the pixel's mean over %d repetitions. NOT estimated here: "
                "the solve's own covariance error (COV) of the field, the quadrature of the cells' "
                "tables (the builder's and the lamp end's lines), the inner projection of a kind "
                "(its patches), the line-carried light that turned after a mirror or a refraction "
                "(arrival=map and connect take the direct light of the lamps only), and the reference's "
                "own noise.\n", reps);

    std::vector<Real> mean, error, predicted, span, delta;
    std::vector<std::uint8_t> path;
    std::vector<int> first_cell;
    t0 = Clock::now();
    ReadStats stats;
    long lines = 0, repeated = 0;
    if (lookup) {
        LookupPicture pic = lookup_render(reader, carrier, camera, lat, reps,
                                          cammap == "lines" ? PencilMode::LINES : PencilMode::RASTER);
        mean = pic.mean;
        error = pic.error;
        predicted = pic.predicted;
        span = pic.span;
        delta = pic.delta;
        path = pic.path;
        first_cell = pic.cell;
        stats = pic.stats;
        lines = pic.lines;
        repeated = pic.repeated_lines;
        const PencilCounts& m = pic.map_counts;
        std::printf("camera's map by %s on a %d x %d lattice (%d lines a pixel): points %ld; by raster: "
                    "triangles %ld (set aside %ld), points tested %ld covered %ld, face triangles %ld, "
                    "merged lines %ld; by lines: answers %ld, empty stretches %ld, cells crossed %ld\n",
                    cammap.c_str(), width * lat, height * lat, lat * lat, m.lattice_points,
                    m.triangles_submitted, m.triangles_set_aside, m.points_tested, m.points_covered,
                    m.face_triangles, m.merged_lines, m.answers, m.empty_stretches, m.cells_crossed);
        if (key("compare", 0) != 0) {
            CarryCamera fine = camera;
            fine.width = width * lat;
            fine.height = height * lat;
            PencilCounts counts;
            const PencilMap other = make_map(carrier, camera_pencil(fine),
                                             cammap == "lines" ? PencilMode::RASTER : PencilMode::LINES,
                                             &counts, true);
            const MapComparison c = cammap == "lines" ? compare_maps(other, pic.map, false)
                                                      : compare_maps(pic.map, other, false);
            std::printf("camera's map, raster against lines, entry by entry: %ld points, agree %ld, tied "
                        "%ld, band %ld, unexplained %ld, sides wrong %ld\n",
                        c.points, c.agree, c.tied, c.band, c.unexplained, c.side_wrong);
        }
    } else {
        const ReadPicture pic = read_render(reader, camera, samples);
        mean = pic.mean;
        error = pic.error;
        predicted = pic.error;
        span.assign(mean.size(), 0.0);
        delta.assign(mean.size(), 0.0);
        stats = pic.stats;
        lines = static_cast<long>(width) * height * samples;
    }
    const double read_seconds = seconds_since(t0);
    const long pixels = static_cast<long>(width) * height;
    std::printf("read %s %dx%d: %.1f s (frame %.1f s); camera lines %ld (%.2f a pixel), repetitions of "
                "lines with random parts %ld\n",
                read.c_str(), width, height, read_seconds, frame_seconds, lines,
                static_cast<double>(lines) / static_cast<double>(pixels), repeated);
    std::printf("  look-up events %ld (row entries %ld, %.1f a event); events with no row read by lines "
                "%ld; camera lines ended on faces %ld; walked from the camera %ld; chain lines %ld; "
                "lattice lines %ld; reads of the field by the rule %ld (refused %ld)\n",
                stats.lookup_events, stats.row_entries,
                stats.lookup_events > 0 ? static_cast<double>(stats.row_entries) / stats.lookup_events : 0.0,
                stats.fallback_events, stats.table_reads, stats.walked_from_camera, stats.chain_lines,
                stats.lattice_lines, stats.reads, stats.refused);
    std::printf("  arrival at rows: by the lamp end's maps %ld events (%ld look-ups: seen %ld hidden %ld, "
                "%ld not sure and resolved by a line), by the deposit %ld, by connections %ld events "
                "(%ld connections, %ld blocked)\n",
                stats.arrival_map, stats.map_asked, stats.map_seen, stats.map_hidden, stats.map_unsure,
                stats.arrival_deposit, stats.arrival_connect, stats.connections, stats.blocked);
    std::printf("  lines walked a pixel by path: camera lines walked from the camera %.3f, chain lines "
                "%.3f, connections %.3f, reader lattice lines %.3f; row entries a pixel %.1f\n",
                static_cast<double>(stats.walked_from_camera) / pixels,
                static_cast<double>(stats.chain_lines) / pixels,
                static_cast<double>(stats.connections) / pixels,
                static_cast<double>(stats.lattice_lines) / pixels,
                static_cast<double>(stats.row_entries) / pixels);
    if (lookup) {
        std::printf("  the cells by path (lookup events / events read by lines / camera lines ended on "
                    "faces):\n");
        for (std::size_t c = 0; c < cell_count; ++c) {
            const long lk = c < stats.lookup_by_cell.size() ? stats.lookup_by_cell[c] : 0;
            const long fb = c < stats.fallback_by_cell.size() ? stats.fallback_by_cell[c] : 0;
            const long fc2 = c < stats.face_by_cell.size() ? stats.face_by_cell[c] : 0;
            if (lk + fb + fc2 > 0) {
                std::printf("    cell %zu (%s): %ld / %ld / %ld\n", c, cell_name(c).c_str(), lk, fb, fc2);
            }
        }
    }

    // The files.
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3};
    write_picture(base, width, height, mean);
    write_npy(base + "_error.npy", error, shape);
    write_picture(base + "_predicted", width, height, predicted);
    write_npy(base + "_span.npy", span, shape);
    write_npy(base + "_delta.npy", delta, shape);
    if (lookup) {
        std::vector<Real> bits(static_cast<std::size_t>(pixels));
        for (std::size_t p = 0; p < bits.size(); ++p) {
            bits[p] = path[p];
        }
        write_npy(base + "_path.npy", bits, {static_cast<std::size_t>(height), static_cast<std::size_t>(width)});
    }
    Real sum = 0.0;
    for (const Real v : mean) {
        sum += v;
    }
    const Real mean_all = sum / static_cast<Real>(mean.size());
    std::printf("picture: mean pixel %.6f -> %s.npy; predicted size: mean %.3e (span %.3e, noise %.3e); "
                "signed delta mean %+.3e\n",
                mean_all, base.c_str(),
                [&] { Real t = 0; for (const Real v : predicted) t += v; return t / predicted.size(); }(),
                [&] { Real t = 0; for (const Real v : span) t += v; return t / span.size(); }(),
                [&] { Real t = 0; for (const Real v : error) t += v; return t / error.size(); }(),
                [&] { Real t = 0; for (const Real v : delta) t += v; return t / delta.size(); }());

    // Against a reference: the signed difference and its size over the predicted size.
    if (keys.count("ref")) {
        const std::vector<Real> ref = read_npy_f8(keys["ref"] + ".npy");
        const std::vector<Real> ref_error = read_npy_f8(keys["ref"] + "_error.npy");
        if (ref.size() != mean.size() || ref_error.size() != mean.size()) {
            std::fprintf(stderr, "the reference %s has %zu values, the picture %zu\n",
                         keys["ref"].c_str(), ref.size(), mean.size());
            return 2;
        }
        std::vector<Real> diff(mean.size()), z(static_cast<std::size_t>(pixels)),
            dpix(static_cast<std::size_t>(pixels));
        long inside1 = 0, inside3 = 0, outside_span = 0, outside_noise = 0;
        Real ref_mean = 0.0;
        for (std::size_t p = 0; p < static_cast<std::size_t>(pixels); ++p) {
            const Real d = mean3(mean, p) - mean3(ref, p);
            const Real size = std::sqrt(std::pow(mean3(predicted, p), 2) + std::pow(mean3(ref_error, p), 2));
            for (int ch = 0; ch < 3; ++ch) {
                diff[3 * p + ch] = mean[3 * p + ch] - ref[3 * p + ch];
            }
            dpix[p] = d;
            z[p] = size > 0.0 ? d / size : (d == 0.0 ? 0.0 : INFINITY);
            ref_mean += mean3(ref, p);
            inside1 += std::fabs(z[p]) <= 1.0 ? 1 : 0;
            inside3 += std::fabs(z[p]) <= 3.0 ? 1 : 0;
            if (std::fabs(z[p]) > 3.0) {
                (mean3(span, p) >= mean3(error, p) ? outside_span : outside_noise) += 1;
            }
        }
        ref_mean /= static_cast<Real>(pixels);
        write_npy(base + "_diff.npy", diff, shape);
        write_npy(base + "_ratio.npy", z, {static_cast<std::size_t>(height), static_cast<std::size_t>(width)});
        write_ppm(base + "_diff.ppm", width, height, dpix, 0.25 * ref_mean, true);
        write_ppm(base + "_ratio.ppm", width, height, z, 3.0, true);
        const PictureComparison c = compare_pictures({width, height, mean, error},
                                                     {width, height, ref, ref_error}, 8);
        std::printf("against the reference %s: mean deviation %+.3e (%+.2f se; %+.3f %% of the mean %.5f); "
                    "pixels with |difference| inside the predicted size (with the reference's own noise "
                    "in quadrature): within 1x %ld of %ld (%.1f %%), within 3x %ld (%.1f %%); beyond 3x: %ld, "
                    "of them where the span term is the larger %ld, the noise term %ld; blocks of 8 x 8 "
                    "beyond 3 se: %d of %d\n",
                    keys["ref"].c_str(), c.deviation, c.z, 100.0 * c.relative, c.truth_mean, inside1, pixels,
                    100.0 * inside1 / pixels, inside3, 100.0 * inside3 / pixels, pixels - inside3,
                    outside_span, outside_noise, c.beyond3, c.blocks);
        // The worst pixels (far outside the prediction), by cell.
        std::vector<std::size_t> order(static_cast<std::size_t>(pixels));
        for (std::size_t p = 0; p < order.size(); ++p) {
            order[p] = p;
        }
        std::sort(order.begin(), order.end(),
                  [&](std::size_t a, std::size_t b) { return std::fabs(z[a]) > std::fabs(z[b]); });
        for (std::size_t k = 0; k < std::min<std::size_t>(order.size(), 8); ++k) {
            const std::size_t p = order[k];
            if (!(std::fabs(z[p]) > 3.0)) {
                break;
            }
            const int cell = lookup && first_cell[p] >= 0 ? first_cell[p] : -1;
            std::printf("  outside: pixel (%zu, %zu) difference %+.3e = %+.1f x predicted (span %.2e, "
                        "noise %.2e, reference noise %.2e), first meets cell %d (%s), path bits %d\n",
                        p % static_cast<std::size_t>(width), p / static_cast<std::size_t>(width), dpix[p],
                        z[p], mean3(span, p), mean3(error, p), mean3(ref_error, p), cell,
                        cell >= 0 ? cell_name(static_cast<std::size_t>(cell)).c_str() : "-",
                        lookup ? path[p] : 0);
        }
    }
    if (solved && key("cost", 0) != 0) {
        print_cost_table(stdout, *frame);
    }
    return 0;
}
