// The read of a scene by carriers (docs/implementation.md 7, 7.1): the scene by name (the kit's
// or the scenes' of scene/scenes.hpp) is cut into cells by the front end, the frame solves the
// field, and the camera is read by look-up (the camera's pencil, rows, the reconstruction, the
// arrival by the lamp end's maps, the deposit or connections) or by lines (the earlier read),
// with beside the picture the size each class of its error is predicted to have, per pixel.
// Usage: read_scene [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]
// Keys: the table below (key_table) is the one list: the parser, the refusal of an unknown key, the usage
// text and the keys printed on the `counts:` and the SUMMARY lines all read it, each key with its default as
// parsed. An unknown key, an integer key that is not an integer and a key with no effect in the chosen read are
// refused. `read_scene` with no argument prints the usage.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/pencil/compare.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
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

    // A key of the program: its name, its type (i integer, r real, w word), its default as parsed (the text
    // the parser takes when the key is not given) and what it does.
    struct KeyInfo {
        std::string name;
        char type;
        std::string value;
        std::string doc;
    };

    std::string text_of(long v) { return std::to_string(v); }

    // `lookup_read`: the default of push depends on the read (1 with read=lookup, 0 with read=lines).
    std::vector<KeyInfo> key_table(bool lookup_read) {
        const FieldBuildCounts build{};
        const KindChoice kind{};
        const FrameCounts frame{};
        const EmitterPointCounts emitter{};
        return {
            {"out", 'w', BOLT_OUT_DIR, "where the files go"},
            {"tag", 'w', "", "added to the file names"},
            {"read", 'w', "lookup", "lookup | lines: the read"},
            {"arrival", 'w', "map", "map | deposit | connect: the line-carried arrival at a row (read=lookup)"},
            {"push", 'i', lookup_read ? "1" : "0",
             "the read's expansion count: the pixel's weight goes through K integrating events before a solved value is read (read=lookup; 0 the row of the camera's own event)"},
            {"gather", 'w', "raster",
             "raster | lines: how the expanded read takes a camera event's field part (raster: the frame's fixed lattice of directions, one layered parallel raster a direction; lines: a lattice of lines carried to their next event, the reference)"},
            {"gk", 'i', "4", "the lattice of directions: N x N nodes on each face of the direction cube (96 nodes at 4)"},
            {"gr", 'i', "0", "the raster's cells a side (0: the footprint of the median pixel, 64 to 256)"},
            {"nodes", 'i', "0",
             "the points the gather is evaluated at: 0 every pixel's own point; M >= 2 a lattice of M x M points on a visible patch interpolated to the pixels"},
            {"patch", 'i', "16", "the split of a visible patch's per-patch list"},
            {"edge", 'i', "1", "0 | 1: the reader's edge handling of the patches"},
            {"recon", 'i', "1",
             "the reconstruction (read=lookup): 1 with the limited linear extrapolation at a part's edge, 0 one value an entry, 2 with the edge held (for comparison)"},
            {"lat", 'i', "1", "lines a pixel side: N x N regular lines a pixel (read=lookup)"},
            {"reps", 'i', "4", "repetitions of the parts made by lines with a random number (read=lookup)"},
            {"cammap", 'w', "raster", "raster | lines: the realisation of the camera's map (read=lookup)"},
            {"arrangement", 'i', "0", "1: SCENE is a hand-written arrangement (room_product, room_field_only, ...)"},
            {"compare", 'i', "0", "1: also the camera's map by lines and the identity against it (read=lookup)"},
            {"e", 'r', "0.02", "the lines read's boundary rule (0: never reads the field: with read=lines, path tracing by the cells)"},
            {"g", 'i', "4", "the lines read's lattice at an event"},
            {"gd", 'i', "4", "the lattice of points a source"},
            {"samples", 'i', "16", "samples a pixel (read=lines)"},
            {"kind", 'w', "formula", "formula | lines: the kind of the regions' cells (lines: the line-built kind for every region)"},
            {"share", 'w', "needed", "needed | field | rays: the ray share of the lines at an exit (rays with read=lines and e=0 is path tracing by the cells)"},
            {"batch", 'i', "0", "the run's keyed shifts are batch B's (the picture is written with its sample count and per-pixel sums of squares for read_combine, read=lines)"},
            {"ref", 'w', "", "a reference picture BASE.npy and BASE_error.npy of the same size"},
            {"cam", 'w', "", "ex,ey,ez,tx,ty,tz,fov[,v]: a camera of our own for a file with none (the field of view in degrees, horizontal or with v vertical)"},
            {"skyd", 'i', text_of(kind.sky_d), "the sky's lattice of parallel pencils: 2 D^2 directions (0: its lines)"},
            {"lp", 'i', text_of(build.l_p), "the builder's and the formula kind's regular lines a side"},
            {"ld", 'i', text_of(build.l_d), "the builder's and the formula kind's directions a side"},
            {"lu", 'i', text_of(kind.lattice.l_u), "the formula kind's law's lattice"},
            {"ep", 'i', text_of(kind.lattice.emitter_points), "the kind's emitters are P x P cone pencils a piece (0: lines)"},
            {"efield", 'i', "0", "1: the kind's emitters are carried by the field instead (the cheap setting)"},
            {"order", 'i', "2", "the kind's first-moment correction order and the frame's number of corrections"},
            {"tent", 'i', "1", "1: the direction tent of the formula kind"},
            {"field_sources", 'i', "0", "0 the cell's own carrier of a source with both forms, 1 its field form for all, 2 its lines for all"},
            {"n", 'i', "8", "the cut's lattice of the regions' faces (as render_scene)"},
            {"K", 'i', "4", "the bins a face side (as render_scene)"},
            {"hm", 'i', text_of(8), "the hand-over's lattice m"},
            {"lamp", 'i', "0", "lines of the lamp end (0: its own rule)"},
            {"lampd", 'i', "16", "the lamp end's direction side"},
            {"rounds", 'i', "2000", "the solve's most rounds"},
            {"events", 'i', "0", "the walks' events (0: the cut of the scene's largest albedo)"},
            {"steps", 'i', "0", "the walks' segments (0: 4 x events)"},
            {"stream", 'i', "11", "the run's random stream"},
            {"eshare", 'r', "0", "the lamp end's ray share of an event with a row"},
            {"edepth", 'i', "1", "the events of one line the lamp end's ray share is taken at"},
            {"ejoin", 'i', text_of(static_cast<long>(emitter.join * 100.0 + 0.5)), "the emitter points' join, in hundredths"},
            {"emax", 'i', text_of(frame.emitter.max_points), "the most points an emitting piece has a side"},
            {"diag", 'i', "0", "1: print where the relation G lands on private unknowns"},
            {"cost", 'i', "0", "1: print the stage table of the frame as well as the class table"},
        };
    }

    // Keys that change only what is printed or where it goes, not the picture or the counts.
    bool result_free(const std::string& k) {
        return k == "out" || k == "tag" || k == "ref" || k == "cost" || k == "diag" || k == "compare";
    }

    bool parse_integer(const std::string& s, long* out) {
        if (s.empty()) {
            return false;
        }
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(s.c_str(), &end, 10);
        if (errno != 0 || end != s.c_str() + s.size()) {
            return false;
        }
        *out = v;
        return true;
    }

    bool parse_real(const std::string& s, double* out) {
        if (s.empty()) {
            return false;
        }
        char* end = nullptr;
        errno = 0;
        const double v = std::strtod(s.c_str(), &end);
        if (errno != 0 || end != s.c_str() + s.size()) {
            return false;
        }
        *out = v;
        return true;
    }

    void print_usage(std::FILE* out, const char* program, const std::vector<KeyInfo>& table) {
        std::fprintf(out, "usage: %s [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]\nkeys (default as parsed):\n", program);
        for (const KeyInfo& k : table) {
            std::fprintf(out, "  %s=%s  %s\n", k.name.c_str(), k.value.c_str(), k.doc.c_str());
        }
    }

    // The keys that have no effect with read=lines, and the one with read=lookup.
    const char* const DEAD_WITH_LINES[] = {"push", "arrival", "recon", "lat", "reps", "cammap", "compare", "gather", "gk", "gr", "nodes"};
    const char* const DEAD_WITH_LOOKUP[] = {"samples"};

    Scene load_scene(const std::string& name, int width, int height) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, width, height) : scene_by_name(name, width, height);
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
    const bool lookup_default = !(keys.count("read") && keys["read"] == "lines");
    const std::vector<KeyInfo> table = key_table(lookup_default);
    if (positional.size() != 3) {
        print_usage(stderr, argv[0], table);
        return 2;
    }
    const auto info = [&](const std::string& k) -> const KeyInfo& {
        for (const KeyInfo& i : table) {
            if (i.name == k) {
                return i;
            }
        }
        throw std::logic_error("read_scene: the key " + k + " is not in the key table");
    };
    // Every key given is known and has the form of its type.
    for (const auto& given : keys) {
        const KeyInfo* found = nullptr;
        for (const KeyInfo& i : table) {
            found = i.name == given.first ? &i : found;
        }
        long iv = 0;
        double rv = 0.0;
        if (found == nullptr) {
            std::fprintf(stderr, "unknown key '%s'\n", given.first.c_str());
            print_usage(stderr, argv[0], table);
            return 2;
        }
        if ((found->type == 'i' && !parse_integer(given.second, &iv)) ||
            (found->type == 'r' && !parse_real(given.second, &rv))) {
            std::fprintf(stderr, "the key %s is %s: '%s' is not\n", given.first.c_str(),
                         found->type == 'i' ? "an integer" : "a number", given.second.c_str());
            return 2;
        }
    }
    long width_value = 0, height_value = 0;
    if (!parse_integer(positional[1], &width_value) || !parse_integer(positional[2], &height_value) ||
        width_value < 1 || height_value < 1) {
        std::fprintf(stderr, "WIDTH and HEIGHT are integers of 1 or more\n");
        return 2;
    }
    const std::string name = positional[0];
    const int width = static_cast<int>(width_value);
    const int height = static_cast<int>(height_value);
    const auto text = [&](const char* k) {
        const auto it = keys.find(k);
        return it == keys.end() ? info(k).value : it->second;
    };
    const auto key = [&](const char* k) { return std::atol(text(k).c_str()); };
    const auto real = [&](const char* k) { return std::atof(text(k).c_str()); };
    const auto word = [&](const char* k) { return text(k); };
    const std::string read = word("read");
    const std::string arrival = word("arrival");
    const std::string cammap = word("cammap");
    const std::string share_name = word("share");
    const std::string gather_name = word("gather");
    if (gather_name != "raster" && gather_name != "lines") {
        std::fprintf(stderr, "gather is raster or lines\n");
        return 2;
    }
    if (key("nodes") < 0 || key("nodes") == 1) {
        std::fprintf(stderr, "nodes is 0 (every pixel's own point) or M >= 2 (an M x M lattice on each patch)\n");
        return 2;
    }
    if ((read != "lookup" && read != "lines") ||
        (arrival != "map" && arrival != "deposit" && arrival != "connect") ||
        (cammap != "raster" && cammap != "lines") ||
        (share_name != "rays" && share_name != "field" && share_name != "needed")) {
        std::fprintf(stderr, "read is lookup or lines; arrival map, deposit or connect; cammap "
                             "raster or lines; share needed, field or rays\n");
        return 2;
    }
    const bool lookup = read == "lookup";
    if (word("kind") != "formula" && word("kind") != "lines") {
        std::fprintf(stderr, "kind is formula or lines\n");
        return 2;
    }
    // A key with no effect in the chosen read is refused, not accepted and ignored.
    for (const char* dead : lookup ? std::vector<const char*>(std::begin(DEAD_WITH_LOOKUP), std::end(DEAD_WITH_LOOKUP))
                                   : std::vector<const char*>(std::begin(DEAD_WITH_LINES), std::end(DEAD_WITH_LINES))) {
        if (keys.count(dead)) {
            std::fprintf(stderr, "the key %s has no effect with read=%s\n", dead, read.c_str());
            return 2;
        }
    }
    // The empty space's table is made with this many sub-directions a side; nothing in the program reads the
    // count back (the table's rule is the adaptive one of the cells), so it is not a key.
    constexpr int TABLE_S = 8;
    // recon=0: one value an entry; 1 (default): the reconstruction with the limited linear extrapolation at a
    // part's edge; 2: the reconstruction with the edge held (the comparison).
    const int recon_value = static_cast<int>(key("recon"));
    const bool recon = recon_value != 0;
    const int lat = static_cast<int>(key("lat")), reps = static_cast<int>(key("reps"));
    const Real e = static_cast<Real>(real("e"));
    const int g = static_cast<int>(key("g")), gd = static_cast<int>(key("gd"));
    const int samples = static_cast<int>(key("samples"));
    const int n = static_cast<int>(key("n")), K = static_cast<int>(key("K"));
    const int hm = static_cast<int>(key("hm"));
    const int lp = static_cast<int>(key("lp")),
              ld = static_cast<int>(key("ld"));
    const long lamp_lines = key("lamp");
    const int lamp_d = static_cast<int>(key("lampd"));
    const int rounds = static_cast<int>(key("rounds"));
    const long batch = key("batch");
    const std::uint64_t stream =
        static_cast<std::uint64_t>(key("stream") + 7919 * batch);
    const ShareSetting share = share_name == "rays" ? ShareSetting::ALL_RAYS
                                : share_name == "needed" ? ShareSetting::NEEDED : ShareSetting::ALL_FIELD;
    const std::string out_dir = word("out");
    std::filesystem::create_directories(out_dir);
    const std::string tag = keys.count("tag") ? "_" + keys["tag"] : "";
    const std::string stem = std::filesystem::path(name).stem().string() + (key("arrangement") ? "_arr" : "");
    const std::string base =
        out_dir + "/" + stem + "_" + read + (lookup ? "_" + arrival + (recon_value == 1 ? "" : recon_value == 0 ? "_norecon" : "_held") : "") + tag +
        (keys.count("batch") ? "_b" + std::to_string(batch) : "");

    // The cells: a scene of the kit or of scenes.hpp cut by the front end, or (arrangement=1)
    // a hand-written arrangement of the unified cells (handmade/arrangements.hpp: a cell with a
    // row on a product, a cell that gives the field only, ...).
    auto t0 = Clock::now();
    const bool arrangement = key("arrangement") != 0;
    std::shared_ptr<const Scene> scene;
    CarryCamera camera;
    std::vector<UnifiedCell> cells;
    std::size_t region_count = 0;
    int events = static_cast<int>(key("events")), steps = static_cast<int>(key("steps"));
    if (arrangement) {
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {lp, ld, 4, stream};
        counts.handover_m = hm;
        counts.table_s = TABLE_S;
        Arrangement a = make_arrangement(name, width, height, counts);
        camera = a.camera;
        for (HandmadeCell& h : a.cells) {
            cells.push_back(std::move(h.cell));
        }
        region_count = cells.size();
        events = events > 0 ? events : 64;
        steps = steps > 0 ? steps : 4 * events;
    } else {
        Scene loaded = load_scene(name, width, height);
        if (keys.count("cam")) {
            // cam=ex,ey,ez,tx,ty,tz,fov[,v]: the eye, the target and the field of view in degrees (horizontal;
            // with a last `v` the vertical one) of a camera of our own (the world's y up), for a file with none.
            double v[7] = {0, 0, 0, 0, 0, 0, 60};
            char tail = 'h';
            std::sscanf(keys["cam"].c_str(), "%lf,%lf,%lf,%lf,%lf,%lf,%lf,%c", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
                        &v[6], &tail);
            Camera cam;
            cam.eye = {static_cast<Real>(v[0]), static_cast<Real>(v[1]), static_cast<Real>(v[2])};
            cam.forward = normalize(Vec3{static_cast<Real>(v[3] - v[0]), static_cast<Real>(v[4] - v[1]),
                                         static_cast<Real>(v[5] - v[2])});
            cam.right = normalize(cross(cam.forward, Vec3{0.0, 1.0, 0.0}));
            cam.up = cross(cam.right, cam.forward);
            const Real t = std::tan(0.5 * v[6] * 3.14159265358979323846 / 180.0);
            cam.width = width;
            cam.height = height;
            cam.tan_half_x = tail == 'v' ? t * width / height : t;
            cam.tan_half_y = cam.tan_half_x * height / width;
            loaded.camera = cam;
        }
        scene = std::make_shared<const Scene>(std::move(loaded));
        events = events > 0 ? events : walk_cut(largest_albedo(*scene));
        steps = steps > 0 ? steps : 4 * events;
        KindChoice kind;
        kind.formula = word("kind") != "lines";
        kind.sky_d = static_cast<int>(key("skyd"));
        kind.lattice.l_p = lp;
        kind.lattice.l_d = ld;
        kind.lattice.l_u = static_cast<int>(key("lu"));
        kind.lattice.emitter_points = static_cast<int>(key("ep"));
        kind.lattice.emitters_in_field = key("efield") != 0;
        kind.lattice.order = static_cast<int>(key("order"));
        kind.lattice.direction_tent = key("tent") != 0;
        UnifiedScene unified = unified_scene(scene, n, K, {}, kind);
        std::string kinds;
        for (const std::string& k : unified.kinds) {
            kinds += (kinds.empty() ? "" : ", ") + k;
        }
        std::printf("kinds of the regions' cells: %s\n", kinds.c_str());
        camera = unified.camera;
        region_count = scene->regions.size();
        cells = std::move(unified.cells);
    }
    // Every key that changes the result with the value taken (the given or its default), the resolved walk
    // counts and stream in place of the 0 defaults of events and steps and of the stream's batch shift.
    std::string effective;
    for (const KeyInfo& k : table) {
        if (result_free(k.name)) {
            continue;
        }
        std::string v = keys.count(k.name) ? keys[k.name] : k.value;
        v = k.name == "events" ? std::to_string(events) : k.name == "steps" ? std::to_string(steps)
            : k.name == "stream" ? std::to_string(stream) : v;
        if (v.empty()) {
            continue;
        }
        effective += (effective.empty() ? "" : " ") + k.name + "=" + v;
    }
    std::printf("counts: %s\n", effective.c_str());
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
        lamp.field_sources = key("field_sources");
        lamp.stream = stream;
        lamp.share = share;
        lamp.event_share = static_cast<Real>(real("eshare"));
        lamp.event_depth = static_cast<int>(key("edepth"));
        FrameCounts fc;
        fc.handover_m = hm;
        fc.table_s = TABLE_S;
        fc.builder.l_p = lp;
        fc.builder.l_d = ld;
        fc.builder.max_events = events;
        fc.builder.stream = stream;
        fc.builder.share = share;
        fc.solve.max_rounds = rounds;
        fc.order = static_cast<int>(key("order"));
        fc.emitter.join = static_cast<Real>(key("ejoin")) / 100.0;
        fc.emitter.max_points = static_cast<int>(key("emax"));
        std::vector<Stage> stages = standard_stages(lamp);
        frame = std::make_unique<FrameResult>(run_frame(std::move(cells), fc, stages));
        if (frame->emitter_report.pieces > 0) {
            std::printf("emitter points: %ld pieces, %ld refined by their pilot, points %ld -> %ld, pilot lattice points %ld; by count p:",
                        frame->emitter_report.pieces, frame->emitter_report.refined,
                        frame->emitter_report.points_before, frame->emitter_report.points_after,
                        frame->emitter_report.pilot_points);
            for (const auto& e : frame->emitter_report.by_count) {
                std::printf(" p=%d x%ld", e.first, e.second);
            }
            std::printf("\n");
        }
        std::printf("frame: %zu cells, %d entries, %.1f s; solve %d rounds, last change %.1e\n",
                    frame->cells().size(), frame->scene().numbering.entry_count, frame->seconds,
                    frame->solution().rounds, frame->solution().last_change);
    } else {
        // Path tracing by the cells: the assembly (the entries the cells are bound to) and the binding the
        // frame does (a cell with a region and no ray part, or that gives the field part only, has the
        // framework's table ray part on its entries); no builder runs: nothing is made to be thrown away.
        assembled = std::make_unique<AssembledScene>(assemble(cells, hm, TABLE_S));
        for (std::size_t c = 0; c < cells.size(); ++c) {
            UnifiedCell& cell = cells[c];
            if (cell.geometry.has_region() &&
                (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY)) {
                cell.rays = rays_from_field(cell, assembled->cell_entries[c]);
            }
        }
        std::vector<const UnifiedCell*> pointers;
        for (const UnifiedCell& c : cells) {
            pointers.push_back(&c);
        }
        bare_carrier = std::make_unique<Carrier>(pointers);
        empty_solution.u.assign(static_cast<std::size_t>(assembled->numbering.unknown_count), Colour{});
        empty_solution.xu = empty_solution.u;
        empty_solution.in_field = empty_solution.u;
        empty_solution.products.resize(cells.size());
        std::printf("e = 0, read=lines: the lamp side, the builder and the solve are not run (%.1f s)\n",
                    seconds_since(t0));
    }
    const Carrier& carrier = solved ? frame->carrier() : *bare_carrier;
    const double frame_seconds = seconds_since(t0);

    ReadInputs inputs;
    inputs.scene = solved ? &frame->scene() : assembled.get();
    inputs.edge = key("edge") != 0;
    inputs.patch_split = static_cast<int>(key("patch"));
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
                std::printf("light map of cell %d: by %s, %zu view(s) of %d x %d, %zu lattice cells kept\n", l.cell,
                            l.map.mode == PencilMode::RASTER ? "raster" : "lines", l.map.pencil.views.size(),
                            l.map.pencil.views.empty() ? 0 : l.map.pencil.views[0].width,
                            l.map.pencil.views.empty() ? 0 : l.map.pencil.views[0].height,
                            l.map.cells.empty() ? std::size_t(0) : l.map.cells[0].size());
            }
        }
    }
    ReadOptions options;
    options.e = e;
    options.g = g;
    options.g_direct = gd;
    options.push = static_cast<int>(key("push"));
    options.gather = gather_name == "raster" ? GatherMode::RASTER : GatherMode::LINES;
    options.gather_k = static_cast<int>(key("gk"));
    options.gather_cells = static_cast<int>(key("gr"));
    options.nodes = static_cast<int>(key("nodes"));
    options.max_events = events;
    options.max_steps = steps;
    options.stream = stream;
    options.arrival = arrival == "map"       ? ArrivalMode::MAP
                      : arrival == "deposit" ? ArrivalMode::DEPOSIT
                                             : ArrivalMode::CONNECT;
    options.reconstruct = recon;
    options.edge = recon_value == 2 ? Reconstruction::EdgeMode::HELD : Reconstruction::EdgeMode::EXTRAPOLATED;
    options.skip_ray_only = false;
    Reader reader(carrier, inputs, options);
    const std::size_t cell_count = static_cast<std::size_t>(carrier.count());
    const auto cell_name = [&](std::size_t c) {
        if (!scene) {
            return "cell " + std::to_string(c);
        }
        return c < region_count ? scene->regions[c].name : std::string("empty space");
    };    if (solved && key("diag") != 0 && frame->products.has(product::KEPT_RELATION)) {
        // Where the light that lands as a row on a private unknown of a cell comes from the relation G
        // (formulation 9.1: field light that a cell's answer keeps on lines, then written in a row), by
        // cell: its flux, against the flux the cell's private unknowns leave.
        const EntryRelation& relation = frame->products.get<EntryRelation>(product::KEPT_RELATION);
        const FieldSolution& sol = frame->solution();
        const EntryNumbering& num = frame->scene().numbering;
        std::vector<Colour> landed(static_cast<std::size_t>(num.unknown_count), Colour{});
        // The relation's rows start at any unknown: an in-entry (its in-field) or a private unknown
        // (its solved value).
        for (int in = 0; in < relation.unknowns; ++in) {
            const Colour source = in < relation.entries ? sol.in_field[static_cast<std::size_t>(in)]
                                                        : sol.u[static_cast<std::size_t>(in)];
            for (int k = relation.row_start[static_cast<std::size_t>(in)];
                 k < relation.row_start[static_cast<std::size_t>(in) + 1]; ++k) {
                const std::size_t out = static_cast<std::size_t>(relation.row_out[static_cast<std::size_t>(k)]);
                landed[out] = landed[out] + relation.row_weight[static_cast<std::size_t>(k)] * source;
            }
        }
        std::printf("the relation G lands on private unknowns (cell: flux landed on its private unknowns / flux its "
                    "private unknowns leave; and on out-entries):\n");
        for (std::size_t c = 0; c < frame->cells().size(); ++c) {
            Colour on_private{}, leaves{}, on_entries{};
            if (c < num.private_first.size()) {
                for (std::size_t set = 0; set < frame->cells()[c].field.sets.size(); ++set) {
                    for (int i = 0; i < frame->cells()[c].field.sets[set].count; ++i) {
                        const std::size_t g = static_cast<std::size_t>(num.private_first[c][set] + i);
                        on_private = on_private + landed[g];
                        leaves = leaves + sol.u[g];
                    }
                }
            }
            for (const int g : num.out_global[c]) {
                on_entries = on_entries + landed[static_cast<std::size_t>(g)];
            }
            const Real a = on_private.x + on_private.y + on_private.z, b = leaves.x + leaves.y + leaves.z;
            // The surface the cell's content shows: its largest face (a slab's inner side), in the world.
            Real face_area = 0.0;
            for (std::size_t f = 0; f < frame->cells()[c].geometry.faces.size(); ++f) {
                face_area = std::max(face_area, area(frame->cells()[c].geometry.faces[f].polygon) *
                                                    frame->cells()[c].geometry.faces[f].scale());
            }
            if (b > 0.0 || a > 0.0) {
                std::printf("  cell %zu (%s): %.5g / %.5g = %.4f; on out-entries %.5g; largest face %.4g, so landed "
                            "as radiance (flux / (pi area), mean of the channels) %.4e\n",
                            c, cell_name(c).c_str(), a, b, b > 0.0 ? a / b : 0.0,
                            on_entries.x + on_entries.y + on_entries.z, face_area,
                            face_area > 0.0 ? a / 3.0 / (PI * face_area) : 0.0);
            }
        }
    }


    std::vector<Real> mean, error, span, delta, sumsq, part_value, part_carried, part_rows;
    std::vector<std::uint8_t> path;
    std::vector<int> first_cell;
    long long camera_raster_points = 0;
    t0 = Clock::now();
    reader.build_gather(camera);
    ReadStats stats;
    long lines = 0, repeated = 0;
    if (lookup) {
        LookupPicture pic = lookup_render(reader, carrier, camera, lat, reps,
                                          cammap == "lines" ? PencilMode::LINES : PencilMode::RASTER);
        mean = pic.mean;
        error = pic.error;
        span = pic.span;
        part_value = pic.value;
        part_carried = pic.carried;
        part_rows = pic.row_sum;
        delta = pic.delta;
        path = pic.path;
        first_cell = pic.cell;
        stats = pic.stats;
        lines = pic.lines;
        repeated = pic.repeated_lines;
        const PencilCounts& m = pic.map_counts;
        camera_raster_points = m.points_tested;
        std::printf("camera's map by %s on a %d x %d lattice (%d lines a pixel): points %ld; by raster: "
                    "triangles %ld (set aside %ld), points tested %ld covered %ld, face triangles %ld, "
                    "merged lines %ld; by lines: answers %ld, empty stretches %ld, cells crossed %ld\n",
                    cammap.c_str(), width * lat, height * lat, lat * lat, m.lattice_points,
                    m.triangles_submitted, m.triangles_set_aside, m.points_tested, m.points_covered,
                    m.face_triangles, m.merged_lines, m.answers, m.empty_stretches, m.cells_crossed);
        if (key("compare") != 0) {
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
        part_value = pic.value;
        part_carried = pic.carried;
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
    if (stats.map_unsure > 0) {
        std::string why;
        for (std::size_t k = 0; k < stats.map_reasons.size(); ++k) {
            if (stats.map_reasons[k] > 0) {
                why += std::string(why.empty() ? "" : ", ") + unsure_name(static_cast<Unsure>(k)) + " " +
                       std::to_string(stats.map_reasons[k]);
            }
        }
        std::printf("  the look-ups the map was not sure of, by reason: %s\n", why.c_str());
    }
    std::printf("  arrival at rows: by the lamp end's maps %ld events (%ld look-ups: seen %ld hidden %ld, "
                "%ld not sure and resolved by a line), by the deposit %ld, by connections %ld events "
                "(%ld connections, %ld blocked)\n",
                stats.arrival_map, stats.map_asked, stats.map_seen, stats.map_hidden, stats.map_unsure,
                stats.arrival_deposit, stats.arrival_connect, stats.connections, stats.blocked);
    if (stats.patch_lit + stats.patch_shadow + stats.patch_mixed > 0) {
        std::printf("  per-patch list: (event, pencil) pairs answered by it: wholly lit %ld, wholly in shadow %ld; "
                    "looked up (a change across the patch or no list) %ld; the lists' own probes %ld look-ups\n",
                    stats.patch_lit, stats.patch_shadow, stats.patch_mixed, stats.patch_probes);
    }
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
    const std::vector<std::size_t> shape2{static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
    write_picture(base, width, height, mean);
    write_npy(base + "_error.npy", error, shape);
    write_picture(base + "_a", width, height, span);
    write_npy(base + "_delta.npy", delta, shape);
    if (!sumsq.empty()) {
        write_npy(base + "_sumsq.npy", sumsq, shape);
        std::ofstream(base + "_samples.txt") << samples << "\n";
    }
    write_npy(base + "_value.npy", part_value, shape);
    write_npy(base + "_carried.npy", part_carried, shape);
    if (lookup) {
        std::vector<Real> cells_of(static_cast<std::size_t>(pixels)), bits(static_cast<std::size_t>(pixels));
        for (std::size_t p = 0; p < cells_of.size(); ++p) {
            cells_of[p] = first_cell[p];
            bits[p] = path[p];
        }
        write_npy(base + "_cell.npy", cells_of, shape2);
        write_npy(base + "_path.npy", bits, shape2);
    }
    const auto average = [&](const std::vector<Real>& v) {
        Real t = 0.0;
        for (const Real x : v) {
            t += x;
        }
        return v.empty() ? Real(0.0) : t / static_cast<Real>(v.size());
    };
    {
        const Real v = average(part_value), c = average(part_carried), m = average(mean);
        std::printf("parts of the picture (means): emission %.6f, line-carried arrival %.6f, field-carried (the rest) "
                    "%.6f, total %.6f\n", v, c, m - v - c, m);
    }
    // The cost of the picture, by class, as counts (docs/implementation.md 6): the frame's rows and the read's. The
    // line SEGMENTS are every segment the read makes, each once (read_segments): the cells' answers, the stretches
    // through the empty space, every connection and the maps' look-ups resolved by a line, SPACE (the gather's
    // build: once a frame) apart from PIXEL (the pixels' walks); `combined` adds the classes as counts (segments +
    // geometric operations + multiply-adds).
    ReadCost read_cost;
    read_cost.stats = stats;
    read_cost.built = reader.gather_stats();
    read_cost.primary_lines = lines;
    read_cost.pixels = static_cast<long>(width) * height;
    read_cost.seconds = read_seconds;
    const StageCost read_row_cost = read_row(read_cost);
    long long seg_frame = 0, geo = 0, mad = 0, stored = 0, draws = 0, raster_points = camera_raster_points;
    if (solved) {
        for (const StageCost& c : frame->costs) {
            seg_frame += c.segments;
            geo += c.geometric_total();
            mad += c.multiply_adds;
            stored += c.stored_values;
            draws += c.draws;
            for (const NamedCount& g : c.geometric) {
                if (g.name.find("lattice points tested") != std::string::npos) {
                    raster_points += g.count;
                }
            }
        }
    }
    const ReadSegments read_seg = read_segments(read_cost);
    const long long seg_read = read_seg.total();
    mad += read_row_cost.multiply_adds;
    const long long combined = seg_frame + seg_read + geo + mad;
    {
        std::ofstream cost_file(base + "_cost.txt");
        cost_file << "segments_frame " << seg_frame << "\nsegments_read " << seg_read << "\nsegments_read_space "
                  << read_seg.space << "\nsegments_read_pixel " << read_seg.pixel << "\ngeometric " << geo
                  << "\nmultiply_adds " << mad << "\nstored " << stored << "\ncombined " << combined
                  << "\ndraws " << draws + read_row_cost.draws << "\nraster_points " << raster_points
                  << "\ngather_raster_cells " << reader.gather_stats().gather_raster_cells
                  << "\ngather_fragments " << reader.gather_stats().gather_fragments
                  << "\ngather_answers " << reader.gather_stats().gather_answers
                  << "\ngather_marked " << reader.gather_stats().gather_marked
                  << "\ngather_events " << stats.gather_events << "\ngather_lookups " << stats.gather_lookups
                  << "\ngather_fallback_lines " << stats.gather_fallback_lines
                  << "\ngather_unknown " << stats.gather_unknown
                  << "\ngather_nodes_made " << stats.gather_nodes_made
                  << "\ngather_node_lookups " << stats.gather_node_lookups
                  << "\ngather_node_events " << stats.gather_node_events
                  << "\ngather_node_misses " << stats.gather_node_misses
                  << "\nmap_lookups " << stats.map_asked << "\npixels " << pixels << "\nframe_seconds " << frame_seconds
                  << "\nread_seconds " << read_seconds << "\n";
    }
    // The gather's cost by class, SPACE against PIXEL (docs/implementation.md 7.1): the rasters made once for the
    // frame (cells, fragments, fragment answers: rows read once a fragment) and what a pixel costs (look-ups: one a
    // node in its hemisphere, and the lines taken from the event where a node lands on a fragment that is not a
    // terminal or on nothing); the segments of the wide part are zero by construction.
    if (reader.gather_active()) {
        const ReadStats& gs = reader.gather_stats();
        std::printf("gather: SPACE: lattice of %zu directions, rasters %lld cells (%d a side), %lld fragments, "
                    "%lld fragment answers (%lld marked, not terminals); PIXEL: %.1f events gathered, %.1f look-ups, "
                    "%.2f fall-back lines a pixel; %lld events whose cell could not say its density; NODES: SPACE %lld "
                    "made (%lld look-ups) on %zu patches, PIXEL %.2f interpolations a pixel, %lld events with no nodes\n",
                    reader.gather_nodes(), static_cast<long long>(gs.gather_raster_cells), reader.gather_cells(),
                    static_cast<long long>(gs.gather_fragments), static_cast<long long>(gs.gather_answers),
                    static_cast<long long>(gs.gather_marked), static_cast<double>(stats.gather_events) / pixels,
                    static_cast<double>(stats.gather_lookups) / pixels,
                    static_cast<double>(stats.gather_fallback_lines) / pixels,
                    static_cast<long long>(stats.gather_unknown),
                    static_cast<long long>(stats.gather_nodes_made),
                    static_cast<long long>(stats.gather_node_lookups), reader.patch_count(),
                    static_cast<double>(stats.gather_node_events) / pixels,
                    static_cast<long long>(stats.gather_node_misses));
    }
    const Real mean_all = average(mean), mean_a = average(span), mean_b = average(error);
    std::printf("picture: mean pixel %.6f -> %s.npy; (a) the reconstruction's difference: mean span %.3e (signed "
                "delta %+.3e); in-run width %.3e; cost: segments %lld (frame %lld, read %lld), geometric %lld, "
                "multiply-adds %lld, combined %lld\n",
                mean_all, base.c_str(), mean_a, average(delta), mean_b, seg_frame + seg_read, seg_frame, seg_read, geo,
                mad, combined);

    // Against a reference (one run: the statistics of 9.4 need R runs, read_stats).
    Real mean_abs = -1.0, mean_diff = 0.0;
    if (keys.count("ref")) {
        const std::vector<Real> ref = read_npy_f8(keys["ref"] + ".npy");
        const std::vector<Real> ref_error = read_npy_f8(keys["ref"] + "_error.npy");
        if (ref.size() != mean.size() || ref_error.size() != mean.size()) {
            std::fprintf(stderr, "the reference %s has %zu values, the picture %zu\n",
                         keys["ref"].c_str(), ref.size(), mean.size());
            return 2;
        }
        std::vector<Real> diff(mean.size());
        Real abs_sum = 0.0, sum = 0.0;
        for (std::size_t k = 0; k < mean.size(); ++k) {
            diff[k] = mean[k] - ref[k];
            abs_sum += std::fabs(diff[k]);
            sum += diff[k];
        }
        mean_abs = abs_sum / static_cast<Real>(mean.size());
        mean_diff = sum / static_cast<Real>(mean.size());
        write_npy(base + "_diff.npy", diff, shape);
        const PictureComparison c = compare_pictures({width, height, mean, error},
                                                     {width, height, ref, ref_error}, 8);
        std::printf("against the reference %s: mean deviation %+.3e (%+.2f se; %+.3f %% of the mean %.5f), "
                    "mean |difference| %.3e; blocks of 8 x 8 beyond 3 se: "
                    "%d of %d\n",
                    keys["ref"].c_str(), c.deviation, c.z, 100.0 * c.relative, c.truth_mean, mean_abs,
                    c.beyond3, c.blocks);
    }
    // The one line of the run.
    std::printf("SUMMARY scene=%s read=%s arrival=%s recon=%d size=%dx%d lat=%d reps=%d n=%d K=%d lp=%d ld=%d "
                "lamp=%ld lampd=%d share=%s batch=%ld frame_s=%.1f read_s=%.1f lines=%ld row_entries=%ld "
                "mean=%.5f span=%.3e width=%.3e segments=%lld combined=%lld keys: %s",
                name.c_str(), read.c_str(), lookup ? arrival.c_str() : "-", recon ? 1 : 0, width, height, lat,
                reps, n, K, lp, ld, lamp_lines, lamp_d, share_name.c_str(), batch, frame_seconds, read_seconds,
                lines, stats.row_entries, mean_all, mean_a, mean_b, seg_frame + seg_read, combined, effective.c_str());
    if (mean_abs >= 0.0) {
        std::printf(" ref=%s mean_abs_diff=%.3e mean_diff=%+.3e", keys["ref"].c_str(), mean_abs, mean_diff);
    }
    std::printf("\n");
    if (solved) {
        // The cost of every frame by class, with the read (docs/implementation.md 6).
        print_cost_classes(stdout, *frame, &read_cost);
    }
    if (solved && key("cost") != 0) {
        print_cost_table(stdout, *frame);
    }
    return 0;
}
