#include <string>
#include <cstdio>
#include <cstdlib>
// The bench of the read's forms (docs/implementation.md 9): ONE frame is built and solved once, and the read is
// made on it many times, one setting each, so that the differences between the pictures are the read's alone.
// Usage: read_bench [--numerics=FILE] SCENE WIDTH HEIGHT ref=SETTING list=SETTING;SETTING;... [box=x0,y0,x1,y1]
//                   [the frame's keys and the read's common keys, as read_scene]
//   ref=SETTING   the reference setting, read first (for example gather=lines,lat=4,reps=64 or gform=point,gk=32);
//                 printed with the table
//   list=...      the settings to be tested, separated by `;` (quote the list in a shell)
//   box=...       a region of the picture in pixels, x0 and y0 included, x1 and y1 excluded: the table is of it
//                 only (a wall above an object, a penumbra); the pictures are whole
// A SETTING is a comma list of read keys (`gform=share,gk=4`); the other keys of the command line are common to
// all settings (they are the base the setting is put on). A key of the frame (the scene's cut, the lamp end, the
// builder, the walks' counts) is one value for the whole run and is refused in a setting. The keys, their
// defaults and the refusals are read_scene's (apps/common/read_keys.hpp). Only the read by look-up is benched.
// Files, in the out folder: <scene>_bench<tag>_ref.npy, and for the setting number i (from 1)
// <scene>_bench<tag>_<i>.npy (the picture) and _<i>_diff.npy (the picture less the reference, signed, whole
// picture), and <scene>_bench<tag>_table.txt (the table that is printed at the end).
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

#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"

#include "../../common/accum.hpp"
#include "../../common/read_frame.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;
using namespace bolt::setup;

namespace {

    struct PixelBox {
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    };

    // What a setting made: its picture and what the read cost, SPACE (once for the frame) and PIXEL (grows with
    // the pixels), by the classes of the cost table's read rows.
    struct Made {
        std::vector<Real> mean;
        long long segments_space = 0, segments_pixel = 0;
        long long raster_space = 0, raster_pixel = 0;
        long long lookups_space = 0, lookups_pixel = 0;
        long long geometry = 0, multiply_adds = 0, stored = 0;
        long long lines_space = 0, lines_pixel = 0;
        Real seconds = 0.0;
        // The forms' counts a pixel: the gather's (nodes cut, undecided, sub-lines sent, finer look-ups) and the
        // direct term's (bins summed, cut, undecided, lines sent).
        Real gather_form[4] = {0.0, 0.0, 0.0, 0.0}, direct_form[4] = {0.0, 0.0, 0.0, 0.0};
    };

    // The look-ups of a read's stats, as the cost table books them (a field read of an in-entry, a table or a row,
    // and a lamp map's answer).
    long long lookups_of(const ReadStats& s) {
        return static_cast<long long>(s.reads) + s.table_reads + s.row_reads + s.map_asked +
               s.observation_query.node_reads;
    }

    // The lines of a read's stats: the lattice lines drawn at events and the connections.
    long long lines_of(const ReadStats& s) {
        return static_cast<long long>(s.lattice_lines) + s.connections;
    }

    bool parse_setting(const std::string& text, std::map<std::string, std::string>* out, std::string* why) {
        std::size_t at = 0;
        while (at <= text.size()) {
            std::size_t comma = text.find(',', at);
            if (comma == std::string::npos) {
                comma = text.size();
            }
            const std::string item = text.substr(at, comma - at);
            at = comma + 1;
            if (item.empty()) {
                continue;
            }
            const std::size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0) {
                *why = "'" + item + "' is not key=value";
                return false;
            }
            (*out)[item.substr(0, eq)] = item.substr(eq + 1);
        }
        return true;
    }

    // A setting on the base: the base's keys with the setting's put over them; refused when it holds a frame's key
    // or fails the checks of the read's keys, or is not a read by look-up.
    bool setting_keys(const std::map<std::string, std::string>& base, const std::string& text, const char* program,
                      ReadKeys* out) {
        std::map<std::string, std::string> setting;
        std::string why;
        if (!parse_setting(text, &setting, &why)) {
            std::fprintf(stderr, "setting '%s': %s\n", text.c_str(), why.c_str());
            return false;
        }
        std::map<std::string, std::string> merged = base;
        for (const auto& kv : setting) {
            if (is_frame_key(kv.first)) {
                std::fprintf(stderr,
                             "setting '%s': the key %s belongs to the frame, which is one for the whole run: give it "
                             "on the command line\n",
                             text.c_str(), kv.first.c_str());
                return false;
            }
            merged[kv.first] = kv.second;
        }
        *out = make_read_keys(merged);
        if (!check_read_keys(*out, stderr, program, "SCENE WIDTH HEIGHT")) {
            std::fprintf(stderr, "(in the setting '%s')\n", text.c_str());
            return false;
        }
        if (out->word("read") != "lookup") {
            std::fprintf(stderr, "setting '%s': only the read by look-up is benched\n", text.c_str());
            return false;
        }
        return true;
    }

    // The read of one setting on the frame: the reader, its gather, the picture.
    Made make_read(const ReadFrame& rf, const ReadKeys& sk, int width, int height) {
        const ReadInputs inputs = make_read_inputs(rf, sk, false);
        const ReadOptions options = make_read_options(rf, sk);
        say_begin("a read: the reader and the gather's build");
        const auto t0 = std::chrono::steady_clock::now();
        Reader reader(rf.carrier(), inputs, options);
        reader.build_gather(rf.camera);
        say_begin("a read: the picture");
        const LookupPicture pic = lookup_render(reader, rf.carrier(), rf.camera, static_cast<int>(sk.key("lat")),
                                                static_cast<int>(sk.key("reps")),
                                                sk.word("cammap") == "lines" ? PencilMode::LINES : PencilMode::RASTER);
        Made m;
        m.seconds = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
        m.mean = pic.mean;
        ReadCost cost;
        if (options.observation) {
            cost.observation = options.observation->build_cost();
            m.seconds += Real(cost.observation.seconds);
        }
        cost.stats = pic.stats;
        // Include every executed repetition, but only one camera raster and gather build.
        cost.stats.add(pic.repeated_stats);
        print_spatial_work(stdout, cost.stats);
        if (options.observation) {
            std::printf("DIRECT candidates=%ld used=%ld fallback=%ld\n", cost.stats.observation_candidates,
                        cost.stats.observation_used, cost.stats.observation_fallback);
            const bool first_ok = report_direct_samples("PRIMARY", pic.stats, pic.lines);
            const bool repeat_ok = report_direct_samples("REPEAT", pic.repeated_stats, pic.repeated_lines);
            if (!pic.stats.observation_used || !first_ok || !repeat_ok)
                throw std::runtime_error("direct read unavailable or incomplete");
        }
        cost.built = reader.gather_stats();
        cost.primary_lines = pic.lines;
        cost.camera_tests = pic.map_counts.points_tested + pic.map_counts.face_points_tested;
        cost.pixels = static_cast<long>(width) * height;
        const StageCost read = read_row(cost);
        m.geometry = read.geometric_total();
        m.multiply_adds = read.multiply_adds;
        m.stored = read.stored_values;
        const ReadSegments seg = read_segments(cost);
        m.segments_space = seg.space;
        m.segments_pixel = seg.pixel;
        m.raster_space = cost.built.gather_raster_cells;
        m.raster_pixel = pic.map_counts.points_tested;
        m.lookups_space = lookups_of(cost.built);
        m.lookups_pixel = lookups_of(cost.stats);
        m.lines_space = lines_of(cost.built);
        m.lines_pixel = static_cast<long long>(pic.lines) + lines_of(cost.stats);
        const Accum pixels = static_cast<Accum>(cost.pixels);
        m.gather_form[0] = cost.stats.gather_cut / pixels;
        m.gather_form[1] = cost.stats.gather_undecided / pixels;
        m.gather_form[2] = cost.stats.gather_sub_lines / pixels;
        m.gather_form[3] = cost.stats.gather_fine_lookups / pixels;
        const DirectCounts d = reader.direct_counts();
        m.direct_form[0] = d.summed / pixels;
        m.direct_form[1] = d.cut / pixels;
        m.direct_form[2] = d.undecided / pixels;
        m.direct_form[3] = d.lines / pixels;
        return m;
    }

    // The sum of the three channels of the pixel p.
    Real total(const std::vector<Real>& rgb, std::size_t p) {
        return rgb[3 * p] + rgb[3 * p + 1] + rgb[3 * p + 2];
    }

    struct Errors {
        Accum mean_ratio = 0.0, rms = 0.0, rms_low = 0.0, worst_low = 0.0;
    };

    // The errors of a picture against the reference in the region, on the sum of the channels: the ratio of the
    // means, the rms of the relative difference ((a - r) / the region's mean of r, the one scale of the region: no
    // pixel's own value in a denominator, and no absolute number), and the same after a low-pass of 4 pixels (the
    // mean over a 4 x 4 window clipped to the region: the systematic part, what noise averages out of), with its
    // largest absolute value.
    Errors errors_of(const std::vector<Real>& a, const std::vector<Real>& r, int width, const PixelBox& box) {
        Errors out;
        const int w = box.x1 - box.x0, h = box.y1 - box.y0;
        Accum sum_a = 0.0, sum_r = 0.0;
        std::vector<Accum> diff(static_cast<std::size_t>(w) * h);
        for (int j = 0; j < h; ++j) {
            for (int i = 0; i < w; ++i) {
                const std::size_t p = static_cast<std::size_t>(box.y0 + j) * width + (box.x0 + i);
                const Accum x = total(a, p), y = total(r, p);
                sum_a += x;
                sum_r += y;
                diff[static_cast<std::size_t>(j) * w + i] = x - y;
            }
        }
        const Accum count = static_cast<Accum>(w) * h;
        const Accum scale = sum_r / count;
        out.mean_ratio = sum_r != 0.0 ? sum_a / sum_r : 0.0;
        if (!(scale > 0.0)) {
            return out;
        }
        Accum sq = 0.0, sq_low = 0.0;
        for (int j = 0; j < h; ++j) {
            for (int i = 0; i < w; ++i) {
                const Accum d = diff[static_cast<std::size_t>(j) * w + i] / scale;
                sq += d * d;
                Accum window = 0.0;
                int taken = 0;
                for (int v = std::max(0, j - 2); v < std::min(h, j + 2); ++v) {
                    for (int u = std::max(0, i - 2); u < std::min(w, i + 2); ++u) {
                        window += diff[static_cast<std::size_t>(v) * w + u];
                        ++taken;
                    }
                }
                const Accum low = window / taken / scale;
                sq_low += low * low;
                out.worst_low = std::max(out.worst_low, std::fabs(low));
            }
        }
        out.rms = std::sqrt(sq / count);
        out.rms_low = std::sqrt(sq_low / count);
        return out;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    say_begin("read_bench: the keys and the settings");
    const char* arguments = "SCENE WIDTH HEIGHT ref=SETTING list='SETTING;SETTING;...' [box=x0,y0,x1,y1]";
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv,
                                     {arguments, 3,
                                      [] {
                                          std::vector<std::string> k = bolt::setup::key_names();
                                          k.insert(k.end(), {"ref", "list", "box"});
                                          return k;
                                      }()},
                                     &taken)) {
        return 2;
    }
    std::vector<std::string> positional = taken.positional;
    std::map<std::string, std::string> keys = taken.keys;
    // The bench's own keys are taken out; the rest are the frame's and the base of every setting.
    std::string ref_text, list_text, box_text;
    const bool has_ref = keys.count("ref") != 0, has_list = keys.count("list") != 0;
    ref_text = has_ref ? keys["ref"] : "";
    list_text = has_list ? keys["list"] : "";
    const bool has_box = keys.count("box") != 0;
    box_text = has_box ? keys["box"] : "";
    keys.erase("ref");
    keys.erase("list");
    keys.erase("box");
    // The keys of read_scene that only print or compare have no output in the bench: refused, not ignored.
    for (const char* none : {"compare", "diag", "cost"}) {
        if (keys.count(none)) {
            std::fprintf(stderr, "the key %s is read_scene's output: the bench has none\n", none);
            return 2;
        }
    }
    if (positional.size() != 3 || !has_ref || !has_list) {
        print_usage(stderr, argv[0], arguments, make_read_keys(keys).table);
        return 2;
    }
    long width_value = 0, height_value = 0;
    if (!parse_integer(positional[1], &width_value) || !parse_integer(positional[2], &height_value) ||
        width_value < 1 || height_value < 1) {
        std::fprintf(stderr, "WIDTH and HEIGHT are integers of 1 or more\n");
        return 2;
    }
    const std::string name = positional[0];
    const int width = static_cast<int>(width_value), height = static_cast<int>(height_value);
    PixelBox box{0, 0, width, height};
    if (has_box) {
        long v[4] = {0, 0, 0, 0};
        std::size_t at = 0;
        bool ok = true;
        for (int c = 0; c < 4 && ok; ++c) {
            const std::size_t comma = box_text.find(',', at);
            const std::string part = box_text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            ok = parse_integer(part, &v[c]) && (c == 3 ? comma == std::string::npos : comma != std::string::npos);
            at = comma == std::string::npos ? box_text.size() : comma + 1;
        }
        if (!ok || v[0] < 0 || v[1] < 0 || v[2] > width || v[3] > height || v[0] >= v[2] || v[1] >= v[3]) {
            std::fprintf(stderr, "box is x0,y0,x1,y1 in pixels with 0 <= x0 < x1 <= %d and 0 <= y0 < y1 <= %d\n", width,
                         height);
            return 2;
        }
        box = {static_cast<int>(v[0]), static_cast<int>(v[1]), static_cast<int>(v[2]), static_cast<int>(v[3])};
    }
    // The settings, all checked before the frame is built (a mistake in the last is found at once).
    std::vector<std::string> settings;
    {
        std::size_t at = 0;
        while (at <= list_text.size()) {
            std::size_t semi = list_text.find(';', at);
            if (semi == std::string::npos) {
                semi = list_text.size();
            }
            const std::string item = list_text.substr(at, semi - at);
            at = semi + 1;
            if (!item.empty()) {
                settings.push_back(item);
            }
        }
    }
    if (settings.empty()) {
        std::fprintf(stderr, "list holds no setting\n");
        return 2;
    }
    const ReadKeys base = make_read_keys(keys);
    if (!check_read_keys(base, stderr, argv[0], arguments) || base.word("read") != "lookup") {
        std::fprintf(stderr, "only the read by look-up is benched (read=lookup)\n");
        return 2;
    }
    ReadKeys ref_keys = base;
    if (!setting_keys(keys, ref_text, argv[0], &ref_keys)) {
        return 2;
    }
    std::vector<ReadKeys> setting_keys_list;
    for (const std::string& s : settings) {
        ReadKeys sk = base;
        if (!setting_keys(keys, s, argv[0], &sk)) {
            return 2;
        }
        setting_keys_list.push_back(sk);
    }
    // The reference and all actual settings, not an unused base reader,
    // determine the common frame. Different readers can share the same default order.
    bool flight = ref_keys.word("reader") == "flight";
    bool retain = ref_keys.word("reader") == "direct";
    for (const auto& sk : setting_keys_list) {
        if (sk.word("gather") == "split" && sk.key("leaves") > 0 &&
            (ref_keys.word("gather") != "split" || ref_keys.key("leaves") != sk.key("leaves"))) {
            std::fprintf(stderr, "split projection requires a split reference with the same leaves budget\n");
            return 2;
        }
        flight = flight || sk.word("reader") == "flight";
        retain = retain || sk.word("reader") == "direct";
        if (sk.key("order") != ref_keys.key("order")) {
            std::fprintf(stderr, "different reader defaults require a shared order (direct=%ld, otherwise %ld)\n",
                         direct_order, rank_order);
            return 2;
        }
    }
    report_read_selection(ref_keys);
    for (const auto& sk : setting_keys_list) {
        report_read_selection(sk);
    }
    const std::string out_dir = base.word("out");
    std::filesystem::create_directories(out_dir);
    const std::string tag = base.given("tag") ? "_" + base.word("tag") : "";
    const std::string stem =
        std::filesystem::path(name).stem().string() + (base.key("arrangement") ? "_arr" : "") + "_bench" + tag;
    const std::string files = out_dir + "/" + stem;
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3};

    // The one frame.
    say_begin("read_bench: the one frame");
    ReadFrame rf;
    build_read_frame(rf, name, width, height, ref_keys, retain, flight);
    std::printf("bench: one frame (%.1f s), %zu settings, region %d,%d,%d,%d of %d x %d; reference: %s\n",
                rf.frame_seconds, settings.size(), box.x0, box.y0, box.x1, box.y1, width, height, ref_text.c_str());

    // The reference first.
    say_begin("read_bench: the reference read");
    const Made ref = make_read(rf, ref_keys, width, height);
    if (rf.scene) {
        std::printf("reference read, toy scene lines:\n");
        print_toy_measured(name, rf.scene->camera, ref.mean);
    }
    write_npy(files + "_ref.npy", ref.mean, shape);
    std::printf("reference read: %.1f s; segments SPACE %lld PIXEL %lld\n", ref.seconds, ref.segments_space,
                ref.segments_pixel);

    char head[512];
    std::snprintf(head, sizeof head,
                  "%-3s %-9s %-9s %-9s %-9s %14s %14s %14s %14s %14s %14s %14s %14s %14s %14s %14s %9s  %s  %s", "no",
                  "mean-ratio", "rms", "rms-low4", "worst-low4", "segments SP", "segments PX", "raster SP", "raster PX",
                  "look-ups SP", "look-ups PX", "lines SP", "lines PX", "geometry", "mult-adds", "stored", "read s",
                  "gather cut/undec/sub-lines/fine a px; direct summed/cut/undec/lines a px", "setting");
    std::vector<std::string> table;
    table.push_back(head);
    const auto row = [&](const char* number, const Errors& e, const Made& m, const std::string& text) {
        char line[768];
        std::snprintf(line, sizeof line,
                      "%-3s %-9.5f %-9.3e %-9.3e %-9.3e %14lld %14lld %14lld %14lld %14lld %14lld %14lld %14lld %14lld "
                      "%14lld %14lld %9.2f  "
                      "%.2f/%.2f/%.2f/%.2f; %.2f/%.2f/%.2f/%.2f  %s",
                      number, e.mean_ratio, e.rms, e.rms_low, e.worst_low, m.segments_space, m.segments_pixel,
                      m.raster_space, m.raster_pixel, m.lookups_space, m.lookups_pixel, m.lines_space, m.lines_pixel,
                      m.geometry, m.multiply_adds, m.stored, m.seconds, m.gather_form[0], m.gather_form[1],
                      m.gather_form[2], m.gather_form[3], m.direct_form[0], m.direct_form[1], m.direct_form[2],
                      m.direct_form[3], text.c_str());
        table.push_back(line);
    };
    Errors zero;
    zero.mean_ratio = 1.0;
    row("ref", zero, ref, ref_text);

    for (std::size_t s = 0; s < settings.size(); ++s) {
        say_begin(("read_bench: setting " + std::to_string(s + 1) + " of " + std::to_string(settings.size()) + ": " +
                   settings[s])
                      .c_str());
        const Made made = make_read(rf, setting_keys_list[s], width, height);
        const std::string number = std::to_string(s + 1);
        std::vector<Real> diff(made.mean.size());
        for (std::size_t k = 0; k < diff.size(); ++k) {
            diff[k] = made.mean[k] - ref.mean[k];
        }
        write_npy(files + "_" + number + ".npy", made.mean, shape);
        write_npy(files + "_" + number + "_diff.npy", diff, shape);
        row(number.c_str(), errors_of(made.mean, ref.mean, width, box), made, settings[s]);
        if (rf.scene) {
            print_toy_measured(name, rf.scene->camera, made.mean);
        }
        std::printf("setting %s done: %s (%s)\n", number.c_str(), settings[s].c_str(),
                    setting_keys_list[s].effective(rf.events, rf.steps, rf.stream).c_str());
    }

    say_begin("read_bench: the table");
    print_toy_expected(name);
    // The table: printed and written. Errors are on the sum of the channels in the region; the costs are the
    // read's SPACE and PIXEL counts (docs/implementation.md 6, the read's rows), the gather's build in SPACE.
    std::printf("TABLE of the error against cost (region %d,%d,%d,%d; reference %s)\n", box.x0, box.y0, box.x1, box.y1,
                ref_text.c_str());
    std::ofstream file(files + "_table.txt");
    file << "region " << box.x0 << "," << box.y0 << "," << box.x1 << "," << box.y1 << " of " << width << "x" << height
         << "; reference: " << ref_text << "; solve=" << ref_keys.word("solve") << " order=" << ref_keys.key("order")
         << " order_source=" << (base.given("order") ? "explicit" : "reader_default") << "\n";
    for (const std::string& line : table) {
        std::printf("%s\n", line.c_str());
        file << line << "\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
