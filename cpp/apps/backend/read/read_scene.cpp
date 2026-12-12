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
//   arrangement=1    SCENE is a hand-written arrangement (room_product, room_field_only, ...)
//   compare=1        also the camera's map by lines and the identity against it
//   e, g, gd         the lines read's boundary rule, its lattice at an event, the lattice of
//                    points a source (defaults 0.02, 4, 4); samples (read=lines: default 16)
//   share=field|rays  the ray share of the lines at an exit (default field; rays with read=lines and
//                    e=0 is path tracing by the cells, the baseline: THE REFERENCE)
//   batch=B          read=lines: the run's keyed shifts are batch B's; the picture is written
//                    with its sample count and per-pixel sums of squares (read_combine averages
//                    the batches into one reference with its standard error by pixel)
//   pred=1|0         the field's term (c) of the predicted error: a second solve once after the
//                    loop (default 1; not made when nothing is solved)
//   ref=BASE         a reference picture BASE.npy and BASE_error.npy of the same size
//   field_sources=1  a source that has both forms is laid in its field form (no lamp line is
//                    drawn for it), as solve_truth's key of the same name (default 0)
//   n, K, hm, s, lp, ld, lamp, lampd, rounds, events, steps, stream: as render_scene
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
#include "bolt/backend/frame/predicted.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/pencil/compare.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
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
    const std::string share_name = word("share", "field");
    if ((read != "lookup" && read != "lines") ||
        (arrival != "map" && arrival != "deposit" && arrival != "connect") ||
        (cammap != "raster" && cammap != "lines") ||
        (share_name != "rays" && share_name != "field")) {
        std::fprintf(stderr, "read is lookup or lines; arrival map, deposit or connect; cammap "
                             "raster or lines; share field or rays\n");
        return 2;
    }
    const bool lookup = read == "lookup";
    const bool recon = key("recon", 1) != 0;
    const int lat = static_cast<int>(key("lat", 1)), reps = static_cast<int>(key("reps", 4));
    const Real e = keys.count("e") ? static_cast<Real>(std::atof(keys["e"].c_str())) : Real(0.02);
    const int g = static_cast<int>(key("g", 4)), gd = static_cast<int>(key("gd", 4));
    const int samples = static_cast<int>(key("samples", 16));
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)),
              s = static_cast<int>(key("s", 8));
    const int lp = static_cast<int>(key("lp", FieldBuildCounts().l_p)),
              ld = static_cast<int>(key("ld", FieldBuildCounts().l_d));
    const long lamp_lines = key("lamp", 0);
    const int lamp_d = static_cast<int>(key("lampd", 16));
    const int rounds = static_cast<int>(key("rounds", 2000));
    const long batch = key("batch", 0);
    const bool want_predicted = key("pred", 1) != 0;
    const std::uint64_t stream =
        static_cast<std::uint64_t>(key("stream", 11) + 7919 * batch);
    const ShareSetting share = share_name == "rays" ? ShareSetting::ALL_RAYS : ShareSetting::ALL_FIELD;
    const std::string out_dir = word("out", BOLT_OUT_DIR);
    std::filesystem::create_directories(out_dir);
    const std::string tag = keys.count("tag") ? "_" + keys["tag"] : "";
    const std::string stem = std::filesystem::path(name).stem().string() + (key("arrangement", 0) ? "_arr" : "");
    const std::string base =
        out_dir + "/" + stem + "_" + read + (lookup ? "_" + arrival + (recon ? "" : "_norecon") : "") + tag +
        (keys.count("batch") ? "_b" + std::to_string(batch) : "");

    // The cells: a scene of the kit or of scenes.hpp cut by the front end, or (arrangement=1)
    // a hand-written arrangement of the unified cells (handmade/arrangements.hpp: a cell with a
    // row on a product, a cell that gives the field only, ...).
    auto t0 = Clock::now();
    const bool arrangement = key("arrangement", 0) != 0;
    std::shared_ptr<const Scene> scene;
    CarryCamera camera;
    std::vector<UnifiedCell> cells;
    std::size_t region_count = 0;
    int events = static_cast<int>(key("events", 0)), steps = static_cast<int>(key("steps", 0));
    if (arrangement) {
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {lp, ld, 4, stream};
        counts.handover_m = hm;
        counts.table_s = s;
        Arrangement a = make_arrangement(name, width, height, counts);
        camera = a.camera;
        for (HandmadeCell& h : a.cells) {
            cells.push_back(std::move(h.cell));
        }
        region_count = cells.size();
        events = events > 0 ? events : 64;
        steps = steps > 0 ? steps : 4 * events;
    } else {
        scene = std::make_shared<const Scene>(load_scene(name, width, height));
        events = events > 0 ? events : walk_cut(largest_albedo(*scene));
        steps = steps > 0 ? steps : 4 * events;
        UnifiedScene unified = unified_scene(scene, n, K);
        camera = unified.camera;
        region_count = scene->regions.size();
        cells = std::move(unified.cells);
    }
    std::printf("counts: read %s arrival %s recon %d lat %d reps %d e %g g %d gd %d samples %d share %s "
                "cammap %s, n %d K %d assembly m %d s %d, builder lp %d ld %d, cuts %d events %d "
                "steps, lamp %ld lines d %d, solve %d rounds, stream %llu\n",
                read.c_str(), arrival.c_str(), recon ? 1 : 0, lat, reps, static_cast<double>(e), g, gd,
                samples, share_name.c_str(), cammap.c_str(), n, K, hm, s, lp, ld, events, steps,
                lamp_lines, lamp_d, rounds, static_cast<unsigned long long>(stream));
    if (scene) {
        std::printf("scene %s: %zu regions, %zu triangles, %zu materials, loaded %.1f s\n",
                    scene->name.c_str(), scene->regions.size(), scene->triangles.size(),
                    scene->materials.size(), seconds_since(t0));
    } else {
        std::printf("arrangement %s: %zu cells, %.1f s\n", name.c_str(), cells.size(), seconds_since(t0));
    }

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
        lamp.field_sources = key("field_sources", 0) != 0;
        lamp.stream = stream;
        lamp.share = share;
        FrameCounts fc;
        fc.handover_m = hm;
        fc.table_s = s;
        fc.builder.l_p = lp;
        fc.builder.l_d = ld;
        fc.builder.max_events = events;
        fc.builder.stream = stream;
        fc.builder.share = share;
        fc.solve.max_rounds = rounds;
        std::vector<Stage> stages = standard_stages(lamp);
        if (want_predicted) {
            stages.push_back(predicted_error_stage(fc.solve));
        }
        frame = std::make_unique<FrameResult>(run_frame(std::move(cells), fc, stages));
        std::printf("frame: %zu cells, %d entries, %.1f s; solve %d rounds, last change %.1e\n",
                    frame->cells().size(), frame->scene().numbering.entry_count, frame->seconds,
                    frame->solution().rounds, frame->solution().last_change);
    } else {
        assembled = std::make_unique<AssembledScene>(assemble(cells, hm, s));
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
    const PredictedError* predicted_error = solved && frame->products.has(product::PREDICTED_ERROR)
                                                ? &frame->products.get<PredictedError>(product::PREDICTED_ERROR)
                                                : nullptr;
    if (predicted_error != nullptr) {
        inputs.predicted = &predicted_error->solution;
        std::printf("predicted error (the field's term): D-hat on %ld out-entries (%ld held as not readable by "
                    "the differences), summing to %.4e (by position %.4e, by direction %.4e); e-bar (the same solve, %d rounds) sums to %.4e; "
                    "%ld out-entries jump (D_pos at least half their radiance: an edge, a shadow, a corner) and hold %.3f of D-hat; NOT estimated (0): %ld private unknowns of the cells' own\n",
                    predicted_error->estimated, predicted_error->unreadable, predicted_error->d_hat_sum, predicted_error->d_pos_sum, predicted_error->d_dir_sum,
                    predicted_error->solution.rounds, predicted_error->e_bar_sum,
                    predicted_error->jump_entries, static_cast<double>(predicted_error->jump_share),
                    predicted_error->private_unknowns);
        std::vector<std::pair<Real, std::size_t>> by_cell;
        for (std::size_t c = 0; c < predicted_error->d_hat_by_cell.size(); ++c) {
            by_cell.push_back({predicted_error->d_hat_by_cell[c], c});
        }
        std::sort(by_cell.rbegin(), by_cell.rend());
        std::printf("  D-hat by cell (share of its sum):");
        for (std::size_t k = 0; k < std::min<std::size_t>(by_cell.size(), 5); ++k) {
            std::printf(" cell %zu %.3f;", by_cell[k].second,
                        static_cast<double>(by_cell[k].first / std::max<Real>(predicted_error->d_hat_sum, 1e-300)));
        }
        std::printf("\n");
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
        if (!scene) {
            return "cell " + std::to_string(c);
        }
        return c < region_count ? scene->regions[c].name : std::string("empty space");
    };

    // The terms of the predicted error and the classes the read does not estimate (named,
    // whatever the picture).
    std::printf("predicted error, per pixel, beside the picture, three terms and their sum (a)+(c)+3(b): "
                "(a) the read's own term, a first-order ESTIMATE and not a bound: for the row a pixel "
                "reads, `span` is the row's weights times the largest difference between the neighbouring "
                "values the row combines (the reconstruction's entries; for a product's or a private "
                "unknown's row the half range of the values it combines), `delta` the row's weights times "
                "the reconstructed read less the read of one value an entry (signed); (b) the drawn lines' "
                "term, the standard error of the pixel's mean over %d repetitions of the parts made by "
                "lines with a random number (connections' lattices, chains' draws, reader lines); (c) the "
                "field's term carried to the pixels, (PRED): e-bar = (I - T)^-1 T D-hat, D-hat the "
                "differences an entry cannot hold, read through the same rows. NOT estimated: the quadrature "
                "of the tables (the builder's and the lamp end's lines), the inner projection of a kind "
                "(its patches), the line-carried light that turned after a mirror or a refraction "
                "(arrival=map and connect take the direct light of the lamps only), D-hat of a private "
                "unknown, and the reference's own noise.\n", reps);

    std::vector<Real> mean, error, predicted, span, delta, field, sumsq;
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
        field = pic.field;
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
        sumsq = pic.sumsq;
        span.assign(mean.size(), 0.0);
        delta.assign(mean.size(), 0.0);
        field = pic.field;
        predicted.assign(mean.size(), 0.0);
        for (std::size_t k = 0; k < mean.size(); ++k) {
            predicted[k] = 3.0 * error[k] + (field.empty() ? Real(0) : field[k]);
        }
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
    if (field.empty()) {
        field.assign(mean.size(), 0.0);
    }
    write_picture(base + "_predicted", width, height, predicted);
    write_picture(base + "_a", width, height, span);
    write_picture(base + "_b", width, height, error);
    write_picture(base + "_c", width, height, field);
    write_npy(base + "_delta.npy", delta, shape);
    if (!sumsq.empty()) {
        write_npy(base + "_sumsq.npy", sumsq, shape);
        std::ofstream(base + "_samples.txt") << samples << "\n";
    }
    if (lookup) {
        std::vector<Real> bits(static_cast<std::size_t>(pixels));
        for (std::size_t p = 0; p < bits.size(); ++p) {
            bits[p] = path[p];
        }
        write_npy(base + "_path.npy", bits, {static_cast<std::size_t>(height), static_cast<std::size_t>(width)});
    }
    const auto average = [&](const std::vector<Real>& v) {
        Real t = 0.0;
        for (const Real x : v) {
            t += x;
        }
        return t / static_cast<Real>(v.size());
    };
    const Real mean_all = average(mean), mean_a = average(span), mean_b = average(error),
               mean_c = average(field);
    std::printf("picture: mean pixel %.6f -> %s.npy; predicted terms (means over the picture): (a) %.3e "
                "(signed delta %+.3e), (b) %.3e, (c) %.3e\n",
                mean_all, base.c_str(), mean_a, average(delta), mean_b, mean_c);

    // Against a reference: the signed difference, and its size over the predicted bound
    // (a) + (c) + 3 sqrt((b)^2 + the reference's own standard error^2).
    Real mean_abs = -1.0, inside_share = -1.0;
    if (keys.count("ref")) {
        const std::vector<Real> ref = read_npy_f8(keys["ref"] + ".npy");
        const std::vector<Real> ref_error = read_npy_f8(keys["ref"] + "_error.npy");
        if (ref.size() != mean.size() || ref_error.size() != mean.size()) {
            std::fprintf(stderr, "the reference %s has %zu values, the picture %zu\n",
                         keys["ref"].c_str(), ref.size(), mean.size());
            return 2;
        }
        std::vector<Real> diff(mean.size()), z(static_cast<std::size_t>(pixels)),
            dpix(static_cast<std::size_t>(pixels)), bound(static_cast<std::size_t>(pixels));
        long inside = 0, outside_a = 0, outside_b = 0, outside_c = 0;
        Real ref_mean = 0.0, abs_sum = 0.0;
        for (std::size_t p = 0; p < static_cast<std::size_t>(pixels); ++p) {
            const Real d = mean3(mean, p) - mean3(ref, p);
            const Real a_p = mean3(span, p), c_p = mean3(field, p);
            const Real se = std::sqrt(std::pow(mean3(error, p), 2) + std::pow(mean3(ref_error, p), 2));
            bound[p] = a_p + c_p + 3.0 * se;
            for (int ch = 0; ch < 3; ++ch) {
                diff[3 * p + ch] = mean[3 * p + ch] - ref[3 * p + ch];
                abs_sum += std::fabs(diff[3 * p + ch]);
            }
            dpix[p] = d;
            z[p] = bound[p] > 0.0 ? d / bound[p] : (d == 0.0 ? Real(0.0) : Real(INFINITY));
            ref_mean += mean3(ref, p);
            inside += std::fabs(z[p]) <= 1.0 ? 1 : 0;
            if (std::fabs(z[p]) > 1.0) {
                const Real big = std::max(std::max(a_p, c_p), static_cast<Real>(3.0) * se);
                (big == a_p ? outside_a : big == c_p ? outside_c : outside_b) += 1;
            }
        }
        ref_mean /= static_cast<Real>(pixels);
        mean_abs = abs_sum / static_cast<Real>(3 * pixels);
        inside_share = static_cast<Real>(inside) / static_cast<Real>(pixels);
        write_npy(base + "_diff.npy", diff, shape);
        write_npy(base + "_bound.npy", bound, {static_cast<std::size_t>(height), static_cast<std::size_t>(width)});
        write_npy(base + "_ratio.npy", z, {static_cast<std::size_t>(height), static_cast<std::size_t>(width)});
        write_ppm(base + "_diff.ppm", width, height, dpix, 0.25 * ref_mean, true);
        write_ppm(base + "_ratio.ppm", width, height, z, 3.0, true);
        const PictureComparison c = compare_pictures({width, height, mean, error},
                                                     {width, height, ref, ref_error}, 8);
        std::printf("against the reference %s: mean deviation %+.3e (%+.2f se; %+.3f %% of the mean %.5f), "
                    "mean |difference| %.3e; pixels with |difference| <= (a) + (c) + 3 se of the "
                    "difference: %ld of %ld (%.1f %%); of the %ld outside, the largest term is (a) in "
                    "%ld, (b) with the reference's noise in %ld, (c) in %ld; blocks of 8 x 8 beyond 3 se: "
                    "%d of %d\n",
                    keys["ref"].c_str(), c.deviation, c.z, 100.0 * c.relative, c.truth_mean, mean_abs, inside,
                    pixels, 100.0 * inside_share, pixels - inside, outside_a, outside_b, outside_c,
                    c.beyond3, c.blocks);
        // The pixels far outside the prediction, with their term and cell.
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
            std::printf("  outside: pixel (%zu, %zu) difference %+.3e = %+.1f x the bound (a) %.2e, (b) %.2e, "
                        "(c) %.2e, reference noise %.2e), first meets cell %d (%s), path bits %d\n",
                        p % static_cast<std::size_t>(width), p / static_cast<std::size_t>(width), dpix[p],
                        z[p], mean3(span, p), mean3(error, p), mean3(field, p), mean3(ref_error, p), cell,
                        cell >= 0 ? cell_name(static_cast<std::size_t>(cell)).c_str() : "-",
                        lookup ? path[p] : 0);
        }
    }
    // The one line of the run.
    std::printf("SUMMARY scene=%s read=%s arrival=%s recon=%d size=%dx%d lat=%d reps=%d n=%d K=%d lp=%d ld=%d "
                "lamp=%ld lampd=%d share=%s batch=%ld frame_s=%.1f read_s=%.1f lines=%ld row_entries=%ld "
                "mean=%.5f a=%.3e b=%.3e c=%.3e",
                name.c_str(), read.c_str(), lookup ? arrival.c_str() : "-", recon ? 1 : 0, width, height, lat,
                reps, n, K, lp, ld, lamp_lines, lamp_d, share_name.c_str(), batch, frame_seconds, read_seconds,
                lines, stats.row_entries, mean_all, mean_a, mean_b, mean_c);
    if (inside_share >= 0.0) {
        std::printf(" ref=%s mean_abs_diff=%.3e inside=%.4f", keys["ref"].c_str(), mean_abs, inside_share);
    }
    std::printf("\n");
    if (solved && key("cost", 0) != 0) {
        print_cost_table(stdout, *frame);
    }
    return 0;
}
