// What read_scene and read_bench share (docs/implementation.md 9): the table of the read programs' keys (the one
// list the parser, the refusal of an unknown key, the usage and the printed keys read), the frame built from
// the keys (the scene cut into cells, assembled, solved once; or, with read=lines and e=0, assembled and bound
// for path tracing by the cells), and the read's inputs and options made from the keys. Header only: every
// program is built twice (one real type each) from its own source.
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/scene/toy_scenes.hpp"

namespace bolt::setup {

    using Clock = std::chrono::steady_clock;

    inline Real seconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real>(Clock::now() - t0).count();
    }

    // Every stage of a program says it begins: one line, flushed, with the seconds since the program's first line,
    // so that a run that dies is placed (docs/implementation.md 9).
    inline void say_begin(const char* what) {
        static const Clock::time_point start = Clock::now();
        std::printf("[%7.1f s] begin: %s\n", seconds_since(start), what);
        std::fflush(stdout);
    }

    // The closed forms of a toy scene (toy_scenes.hpp), printed as the expected values; nothing for another scene.
    inline void print_toy_expected(const std::string& name) {
        const std::vector<std::string> toy = toy_scene_names();
        if (std::find(toy.begin(), toy.end(), name) == toy.end()) {
            return;
        }
        std::printf("expected (closed form of %s):\n", name.c_str());
        for (const ToyExpected& e : toy_expected(name)) {
            std::printf("  expected %s = %.6g   [%s]\n", e.label.c_str(), static_cast<double>(e.value), e.meaning.c_str());
        }
        std::fflush(stdout);
    }

    // The toy scene's expected lines beside what the picture MEASURES (toy_measured): for each line
    // `measured NAME = value  expected value  relative difference`, then `toy NAME: worst relative difference X at
    // LINE`. Numbers only. The relative difference is (measured - expected) / |expected|; where the expected value is
    // 0 the absolute difference is printed instead (marked abs). A band (a lower and an upper end) has the measured
    // value between: its difference is 0 inside, else to the nearer end. Nothing for a scene that is not a toy.
    inline void print_toy_measured(const std::string& name, const Camera& camera, const std::vector<Real>& rgb) {
        const std::vector<std::string> toy = toy_scene_names();
        if (std::find(toy.begin(), toy.end(), name) == toy.end()) {
            return;
        }
        const std::vector<ToyExpected> expected = toy_expected(name);
        const std::vector<Real> measured = toy_measured(name, camera, rgb);
        double worst = -1.0;
        std::string worst_at = "(none measured)";
        double lower = 0.0;
        for (std::size_t k = 0; k < expected.size(); ++k) {
            const double e = static_cast<double>(expected[k].value), m = static_cast<double>(measured[k]);
            if (!std::isfinite(m)) {
                std::printf("  measured %s = n/a (the picture does not give it)  expected %.6g\n",
                            expected[k].label.c_str(), e);
                continue;
            }
            double diff = e != 0.0 ? (m - e) / std::fabs(e) : m - e;
            std::printf("  measured %s = %.6g  expected %.6g  %s difference %+.4g\n", expected[k].label.c_str(), m, e,
                        e != 0.0 ? "relative" : "abs", diff);
            if (expected[k].band == 1) {
                lower = e;
                continue;
            }
            if (expected[k].band == 2) {
                diff = m < lower ? (m - lower) / std::fabs(lower) : m > e ? (m - e) / std::fabs(e) : 0.0;
                std::printf("    (between the ends %.6g and %.6g: difference %+.4g)\n", lower, e, diff);
            }
            if (std::fabs(diff) > worst) {
                worst = std::fabs(diff);
                worst_at = expected[k].label;
            }
        }
        std::printf("toy %s: worst relative difference %.4g at %s\n", name.c_str(), worst, worst_at.c_str());
        std::fflush(stdout);
    }

    inline bool ends_with(const std::string& s, const std::string& tail) {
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

    inline std::string text_of(long v) { return std::to_string(v); }

    // The word of a gather form (the key gform), in the order of the enumeration.
    inline const char* gather_form_name(GatherForm f) {
        return f == GatherForm::SHARE ? "share" : f == GatherForm::LEVELS ? "levels" : f == GatherForm::LINES ? "lines" : "point";
    }

    inline std::string text_of_real(Real v) {
        char buffer[32];
        std::snprintf(buffer, sizeof buffer, "%g", static_cast<double>(v));
        return buffer;
    }

    // `lookup_read`: the default of push depends on the read (1 with read=lookup, 0 with read=lines).
    inline std::vector<KeyInfo> key_table(bool lookup_read) {
        const FieldBuildCounts build{};
        const KindChoice kind{};
        const FrameCounts frame{};
        const EmitterPointCounts emitter{};
        // The read's own defaults are those of ReadOptions (reader.hpp), stated once.
        const ReadOptions reader{};
        return {
            {"out", 'w', BOLT_OUT_DIR, "where the files go"},
            {"tag", 'w', "", "added to the file names"},
            {"read", 'w', "lookup", "lookup | lines: the read"},
            {"arrival", 'w', reader.arrival == ArrivalMode::MAP ? "map" : "connect", "map | connect: how a pushed event takes the sources (read=lookup)"},
            {"push", 'i', lookup_read ? text_of(reader.push) : "0",
             "the read's expansion count: the pixel's weight goes through K integrating events before a solved value is read (read=lookup; 0 the row of the camera's own event)"},
            {"gather", 'w', "raster",
             "raster | lines (this default, raster, is the programs' own; ReadOptions' own is lines, the reference): how the expanded read takes a camera event's field part (raster: the frame's fixed lattice of directions, one layered parallel raster a direction; lines: a lattice of lines carried to their next event, the reference)"},
            {"gform", 'w', gather_form_name(reader.gather_form),
             "point | share | levels | lines: the form of the gather's sum over the direction nodes (point: a node stands for the value along its centre; share: a node cut by one edge takes the share of its solid angle on each side; levels: a cut node is replaced by its four children of the lattice of twice the side; lines: a cut node sends gm x gm lines inside its solid angle); applies at the pixel's own point (nodes=0)"},
            {"gdetect", 'w', reader.gather_detect == GatherDetect::VALUE ? "value" : "map", "map | value: how levels and lines find a node cut (map: the node's raster, the first fragment beyond the point and its neighbours' are not one surface; value: the node differs from a neighbouring node by more than e times the gathered sum)"},
            {"gm", 'i', text_of(reader.gather_m), "the form lines: gm x gm regular lines inside a cut node"},
            {"dform", 'w', direct_form_name(reader.direct.form), "point | ramp | share | march | lines: the form of an area lamp's direct term at a pushed event (point: each bin by its centre's map; ramp: the edge ramp; share: the bin's exposed share by the edge's position; march: the edge between the bins' centres; lines: a cut bin sends dm x dm lines) (read=lookup)"},
            {"dm", 'i', text_of(DirectOptions{}.lines), "the lines a side of a cut bin of an area lamp (dform=lines, and the undecided bins of the other forms)"},
            {"gk", 'i', text_of(reader.gather_k), "the lattice of directions: N x N nodes on each face of the direction cube (96 nodes at 4)"},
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
            {"e", 'r', text_of_real(reader.e), "the lines read's boundary rule (0: never reads the field: with read=lines, path tracing by the cells)"},
            {"g", 'i', text_of(reader.g), "the lines read's lattice at an event"},
            {"gd", 'i', text_of(reader.g_direct), "the lattice of points a source"},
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
            {"breport", 'i', "0", "1: each formula cell prints the measurement of its tables (row sums, furnace, pair gap, refused part)"},
            {"bsweeps", 'i', "1024", "the most sweeps of the formula kind's balance of its tables"},
            {"order", 'i', "2", "the kind's first-moment correction order and the frame's number of corrections"},
            {"tent", 'i', "1", "1: the direction tent of the formula kind"},
            {"handon", 'w', "none",
             "none | bound | point: what the exits' hand-on weight is multiplied by, in the builder and the solve (none: no hand-on term; bound: the derived bound 1; point: a point reader's geometry, no propagation law)"},
            {"deposit", 'w', "footprint",
             "footprint | hit | weights: how the formula kind spreads a line's light over the patches (footprint: by the overlap area of the line's beam with the patches of the same surface; hit: all to the patch it hits; weights: the reconstruction's weights, a second basis kept for comparison)"},
            {"sources", 'w', "split",
             "split | rays: the lamp is the solve's initial value, each source carried as it declares (split); rays: the comparison setting, every source as rays (the sky's lattice as pencils, the emitter points refined by their pilot)"},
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
            {"ejoin", 'i', text_of(static_cast<long>(emitter.join * 100.0 + 0.5)), "the emitter points' join, in hundredths (acts only with sources=rays)"},
            {"emax", 'i', text_of(frame.emitter.max_points), "the most points an emitting piece has a side (acts only with sources=rays)"},
            {"diag", 'i', "0", "1: print where the relation G lands on private unknowns"},
            {"cost", 'i', "0", "1: print the stage table of the frame as well as the class table"},
        };
    }

    // Keys that change only what is printed or where it goes, not the picture or the counts.
    inline bool result_free(const std::string& k) {
        return k == "out" || k == "tag" || k == "ref" || k == "cost" || k == "diag" || k == "compare";
    }

    inline bool parse_integer(const std::string& s, long* out) {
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

    inline bool parse_real(const std::string& s, double* out) {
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

    inline void print_usage(std::FILE* out, const char* program, const char* arguments, const std::vector<KeyInfo>& table) {
        std::fprintf(out, "usage: %s [--numerics=FILE] %s [key=value ...]\nkeys (default as parsed):\n", program, arguments);
        for (const KeyInfo& k : table) {
            std::fprintf(out, "  %s=%s  %s\n", k.name.c_str(), k.value.c_str(), k.doc.c_str());
        }
    }

    // The keys that have no effect with read=lines, and the one with read=lookup.
    inline const char* const DEAD_WITH_LINES[] = {"push", "arrival", "recon", "lat", "reps", "cammap", "compare", "gather", "gform", "gdetect", "gm", "dform", "dm", "gk", "gr", "nodes"};
    inline const char* const DEAD_WITH_LOOKUP[] = {"samples"};

    // (the scene by name is bolt::load_scene, scene/named_scenes.hpp: one function for every program)



    // The keys of a run: the given ones with the table that gives the rest their defaults.
    struct ReadKeys {
        std::map<std::string, std::string> keys;
        std::vector<KeyInfo> table;

        const KeyInfo& info(const std::string& k) const {
            for (const KeyInfo& i : table) {
                if (i.name == k) {
                    return i;
                }
            }
            throw std::logic_error("the key " + k + " is not in the key table");
        }
        std::string text(const char* k) const {
            const auto it = keys.find(k);
            return it == keys.end() ? info(k).value : it->second;
        }
        long key(const char* k) const { return std::atol(text(k).c_str()); }
        double real(const char* k) const { return std::atof(text(k).c_str()); }
        std::string word(const char* k) const { return text(k); }
        bool given(const char* k) const { return keys.count(k) != 0; }

        // Every key that changes the result with the value taken (the given or its default), the resolved walk
        // counts and stream in place of the 0 defaults of events and steps and of the stream's batch shift.
        std::string effective(int events, int steps, std::uint64_t stream) const {
            std::string out;
            for (const KeyInfo& k : table) {
                if (result_free(k.name)) {
                    continue;
                }
                std::string v = keys.count(k.name) ? keys.at(k.name) : k.value;
                v = k.name == "events" ? std::to_string(events) : k.name == "steps" ? std::to_string(steps)
                    : k.name == "stream" ? std::to_string(stream) : v;
                if (v.empty()) {
                    continue;
                }
                out += (out.empty() ? "" : " ") + k.name + "=" + v;
            }
            return out;
        }
    };

    inline ReadKeys make_read_keys(const std::map<std::string, std::string>& given) {
        const auto read = given.find("read");
        ReadKeys k;
        k.keys = given;
        k.table = key_table(!(read != given.end() && read->second == "lines"));
        return k;
    }

    // The keys that made the frame, or that only print or place files: they are one value for every read of one
    // frame. Every other key of the table is a read's, and can differ between two reads of one frame (a key a
    // later writer adds to the table is a read key unless it is listed here).
    inline bool is_frame_key(const std::string& k) {
        static const char* const names[] = {"out", "tag", "ref", "cam", "kind", "skyd", "lp", "ld", "lu", "ep", "sources", "handon", "deposit", "breport", "bsweeps",
                                            "order", "tent", "n", "K", "hm", "lamp", "lampd", "rounds",
                                            "events", "steps", "stream", "eshare", "edepth", "ejoin", "emax", "arrangement",
                                            "share", "batch", "diag", "cost", "compare"};
        return std::find(std::begin(names), std::end(names), k) != std::end(names);
    }

    // Refuses (false, the reason on `err`) an unknown key, an integer or a number that is not one, the choices
    // of the words and a key with no effect in the chosen read. `arguments` names the program's positional
    // arguments for the usage.
    inline bool check_read_keys(const ReadKeys& rk, std::FILE* err, const char* program, const char* arguments) {
        for (const auto& given : rk.keys) {
            const KeyInfo* found = nullptr;
            for (const KeyInfo& i : rk.table) {
                found = i.name == given.first ? &i : found;
            }
            long iv = 0;
            double rv = 0.0;
            if (found == nullptr) {
                std::fprintf(err, "unknown key '%s'\n", given.first.c_str());
                print_usage(err, program, arguments, rk.table);
                return false;
            }
            if ((found->type == 'i' && !parse_integer(given.second, &iv)) ||
                (found->type == 'r' && !parse_real(given.second, &rv))) {
                std::fprintf(err, "the key %s is %s: '%s' is not\n", given.first.c_str(),
                             found->type == 'i' ? "an integer" : "a number", given.second.c_str());
                return false;
            }
        }
        const std::string read = rk.word("read"), arrival = rk.word("arrival"), cammap = rk.word("cammap"),
                          share = rk.word("share"), gather = rk.word("gather");
        if (gather != "raster" && gather != "lines") {
            std::fprintf(err, "gather is raster or lines\n");
            return false;
        }
        if (rk.key("nodes") < 0 || rk.key("nodes") == 1) {
            std::fprintf(err, "nodes is 0 (every pixel's own point) or M >= 2 (an M x M lattice on each patch)\n");
            return false;
        }
        if ((read != "lookup" && read != "lines") ||
            (arrival != "map" && arrival != "connect") ||
            (cammap != "raster" && cammap != "lines") ||
            (share != "rays" && share != "field" && share != "needed")) {
            std::fprintf(err, "read is lookup or lines; arrival map or connect; cammap "
                              "raster or lines; share needed, field or rays\n");
            return false;
        }
        if ((rk.word("gform") != "point" && rk.word("gform") != "share" && rk.word("gform") != "levels" &&
             rk.word("gform") != "lines") ||
            (rk.word("gdetect") != "map" && rk.word("gdetect") != "value") || rk.key("gm") < 1) {
            std::fprintf(err, "gform is point, share, levels or lines; gdetect map or value; gm 1 or more\n");
            return false;
        }
        DirectForm dform_checked;
        if (!direct_form_from_name(rk.word("dform"), &dform_checked) || rk.key("dm") < 1) {
            std::fprintf(err, "dform is point, ramp, share, march or lines; dm 1 or more\n");
            return false;
        }
        if ((rk.word("handon") != "none" && rk.word("handon") != "bound" && rk.word("handon") != "point") ||
            (rk.word("deposit") != "footprint" && rk.word("deposit") != "hit" && rk.word("deposit") != "weights")) {
            std::fprintf(err, "handon is none, bound or point; deposit footprint, hit or weights\n");
            return false;
        }
        // The integer keys that divide or size something have their range: a key below its least is refused.
        struct Range {
            const char* name;
            long least, most;
        };
        static const Range ranges[] = {
            {"gk", 1, 1000000}, {"gr", 0, 1000000}, {"push", 0, 1000}, {"nodes", 0, 1000000}, {"patch", 1, 1000000},
            {"edge", 0, 1}, {"recon", 0, 2}, {"lat", 1, 1000}, {"reps", 1, 1000000}, {"arrangement", 0, 1},
            {"compare", 0, 1}, {"g", 1, 1000}, {"gd", 1, 1000}, {"samples", 1, 1000000000}, {"skyd", 0, 1000000},
            {"lp", 1, 1000}, {"ld", 1, 1000}, {"lu", 1, 1000}, {"ep", 0, 1000}, {"breport", 0, 1}, {"bsweeps", 0, 1000000}, {"order", 0, 100}, {"tent", 0, 1},
            {"n", 1, 1000}, {"K", 1, 1000}, {"hm", 1, 1000}, {"lamp", 0, 1000000000000}, {"lampd", 1, 1000000},
            {"rounds", 1, 1000000}, {"events", 0, 1000000}, {"steps", 0, 100000000}, {"edepth", 0, 1000},
            {"ejoin", 0, 10000}, {"emax", 1, 1000}, {"diag", 0, 1}, {"cost", 0, 1}};
        for (const Range& r : ranges) {
            const long v = rk.key(r.name);
            if (v < r.least || v > r.most) {
                std::fprintf(err, "the key %s is from %ld to %ld: %ld is not\n", r.name, r.least, r.most, v);
                return false;
            }
        }
        if (rk.word("sources") == "rays" && rk.key("arrangement") != 0) {
            std::fprintf(err, "sources=rays is the comparison setting of the cut scenes: it does not apply to a "
                              "hand-written arrangement (arrangement=1)\n");
            return false;
        }
        if (rk.word("sources") != "split" && rk.word("sources") != "rays") {
            std::fprintf(err, "sources is split or rays\n");
            return false;
        }
        if (rk.word("read") == "lines" && rk.real("e") > 0.0 && rk.word("sources") != "rays") {
            // The classical lines read connects every source at an event and lets its lines read the field
            // in flight; with the lamp as the solve's initial value the field holds the sources' own light,
            // which would be counted twice. It is defined with the sources as rays.
            std::fprintf(err, "read=lines with e > 0 (the classical rule) needs sources=rays; e=0 is path tracing by the cells\n");
            return false;
        }
        if (rk.word("kind") != "formula" && rk.word("kind") != "lines") {
            std::fprintf(err, "kind is formula or lines\n");
            return false;
        }
        // A key with no effect in the chosen read is refused, not accepted and ignored.
        const bool lookup = read == "lookup";
        for (const char* dead : lookup ? std::vector<const char*>(std::begin(DEAD_WITH_LOOKUP), std::end(DEAD_WITH_LOOKUP))
                                       : std::vector<const char*>(std::begin(DEAD_WITH_LINES), std::end(DEAD_WITH_LINES))) {
            if (rk.given(dead)) {
                std::fprintf(err, "the key %s has no effect with read=%s\n", dead, read.c_str());
                return false;
            }
        }
        return true;
    }

    // The empty space's table is made with this many sub-directions a side; nothing in the program reads the
    // count back (the table's rule is the adaptive one of the cells), so it is not a key.
    constexpr int TABLE_S = 8;

    // The frame of a run: the cells' scene, the camera, the frame solved once (or, with read=lines and e=0, the
    // cells assembled and bound, with no solve) and what the read needs of it. Built in place by
    // build_read_frame and never moved (the read's inputs point into it).
    struct ReadFrame {
        ReadFrame() = default;
        ReadFrame(const ReadFrame&) = delete;
        ReadFrame& operator=(const ReadFrame&) = delete;

        std::shared_ptr<const Scene> scene;
        CarryCamera camera;
        std::vector<UnifiedCell> cells;  // the cells when no frame was run (e = 0, read=lines)
        std::size_t region_count = 0;
        std::unique_ptr<FrameResult> frame;
        std::unique_ptr<AssembledScene> assembled;
        std::unique_ptr<Carrier> bare_carrier;
        FieldSolution empty_solution;
        bool solved = false, lookup = true;
        int events = 0, steps = 0;
        std::uint64_t stream = 0;
        std::string effective;
        double frame_seconds = 0.0;

        const Carrier& carrier() const { return solved ? frame->carrier() : *bare_carrier; }
        std::string cell_name(std::size_t c) const {
            if (!scene) {
                return "cell " + std::to_string(c);
            }
            return c < region_count ? scene->regions[c].name : std::string("empty space");
        }
    };

    // Builds the frame of the keys (docs/implementation.md 7): the one frame every read of a run is made on.
    inline void build_read_frame(ReadFrame& rf, const std::string& name, int width, int height,
                                 const ReadKeys& rk) {
        const std::map<std::string, std::string>& keys = rk.keys;
        const auto key = [&](const char* k) { return rk.key(k); };
        const auto real = [&](const char* k) { return rk.real(k); };
        const auto word = [&](const char* k) { return rk.word(k); };
        const bool lookup = word("read") == "lookup";
        const Real e = static_cast<Real>(real("e"));
        const int n = static_cast<int>(key("n")), K = static_cast<int>(key("K"));
        const int hm = static_cast<int>(key("hm"));
        const int lp = static_cast<int>(key("lp")), ld = static_cast<int>(key("ld"));
        const long lamp_lines = key("lamp");
        const int lamp_d = static_cast<int>(key("lampd"));
        const int rounds = static_cast<int>(key("rounds"));
        const long batch = key("batch");
        const std::uint64_t stream = static_cast<std::uint64_t>(key("stream") + 7919 * batch);
        const std::string share_name = word("share");
        // sources=rays: the comparison setting (the lamp side's SOURCES_RAYS, the empty space's sources as rays, the
        // emitter points refined by their pilot).
        const bool rays = word("sources") == "rays";
        const ShareSetting share = share_name == "rays" ? ShareSetting::ALL_RAYS
                                    : share_name == "needed" ? ShareSetting::NEEDED : ShareSetting::ALL_FIELD;
        // The cells: a scene of the kit or of scenes.hpp cut by the front end, or (arrangement=1)
        // a hand-written arrangement of the unified cells (handmade/arrangements.hpp: a cell with a
        // row on a product, a cell that gives the field only, ...).
        say_begin("the scene: load and cut into cells");
        auto t0 = Clock::now();
        const bool arrangement = key("arrangement") != 0;
        std::shared_ptr<const Scene>& scene = rf.scene;
        CarryCamera& camera = rf.camera;
        std::vector<UnifiedCell>& cells = rf.cells;
        std::size_t& region_count = rf.region_count;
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
                std::sscanf(keys.at("cam").c_str(), "%lf,%lf,%lf,%lf,%lf,%lf,%lf,%c", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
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
            kind.lattice.report = key("breport") != 0;
            kind.lattice.balance_sweeps = static_cast<int>(key("bsweeps"));
            kind.sources_as_rays = rays;
            // The deposit of the formula kind's lines (FormulaCounts::deposit): the setting by its names.
            using DepositSetting = decltype(kind.lattice.deposit);
            const std::string deposit = word("deposit");
            kind.lattice.deposit = deposit == "hit"       ? DepositSetting::HIT
                                   : deposit == "weights" ? DepositSetting::WEIGHTS
                                                          : DepositSetting::FOOTPRINT;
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
        const std::string effective = rk.effective(events, steps, stream);
        std::printf("counts: %s\n", effective.c_str());
        if (scene) {
            print_toy_expected(name);
            std::printf("scene %s: %zu regions, %zu triangles, %zu materials, loaded %.1f s\n",
                        scene->name.c_str(), scene->regions.size(), scene->triangles.size(),
                        scene->materials.size(), seconds_since(t0));
        } else {
            std::printf("arrangement %s: %zu cells, %.1f s\n", name.c_str(), cells.size(), seconds_since(t0));
        }

        // The back end up to the solved field. With read=lines and e=0 nothing is solved: the read
        // follows every line (path tracing through the cells).
        const bool solved = lookup || e != 0.0;
        std::unique_ptr<FrameResult>& frame = rf.frame;
        std::unique_ptr<AssembledScene>& assembled = rf.assembled;
        std::unique_ptr<Carrier>& bare_carrier = rf.bare_carrier;
        FieldSolution& empty_solution = rf.empty_solution;
        t0 = Clock::now();
        if (solved) {
            LampCounts lamp;
            lamp.lines = lamp_lines;
            lamp.direction_side = lamp_d;
            lamp.max_events = events;
            lamp.max_steps = steps;
            lamp.sequence_length = 4;
            lamp.field_sources = rays ? SOURCES_RAYS : SOURCES_AS_DECLARED;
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
            // The hand-on of the exits, one setting for the builder and the solve (the solve reads the builder's).
            const std::string handon = word("handon");
            fc.builder.hand_on = handon == "bound" ? HandOn::BOUND : handon == "point" ? HandOn::POINT_READER : HandOn::NONE;
            fc.on_begin = [](const std::string& stage) { say_begin(("the frame's stage " + stage).c_str()); };
            fc.solve.max_rounds = rounds;
            fc.order = static_cast<int>(key("order"));
            fc.emitter.join = static_cast<Real>(key("ejoin")) / 100.0;
            fc.emitter.max_points = static_cast<int>(key("emax"));
            fc.emitter.pilot = rays;
            say_begin("the frame: assembly, builder, the stages, the loop");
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
            say_begin("e = 0: assembly and binding (no builder, no solve)");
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
        rf.solved = solved;
        rf.lookup = lookup;
        rf.events = events;
        rf.steps = steps;
        rf.stream = stream;
        rf.effective = effective;
        rf.frame_seconds = seconds_since(t0);

    }

    // The read's inputs on the frame: the solved field, the lamps' maps and the carriers of the sources, and the
    // reader's patch split and edge handling from the keys. `print` lists the lamps' maps.
    inline ReadInputs make_read_inputs(const ReadFrame& rf, const ReadKeys& rk, bool print) {
        ReadInputs inputs;
        const bool solved = rf.solved;
        inputs.scene = solved ? &rf.frame->scene() : rf.assembled.get();
        inputs.edge = rk.key("edge") != 0;
        inputs.patch_split = static_cast<int>(rk.key("patch"));
        inputs.solution = solved ? &rf.frame->solution() : &rf.empty_solution;
        if (solved) {
            // (The read no longer looks at the sources' carriers: every source with `toward` is taken at a pushed
            // event whatever form its light enters the solve by, so ReadInputs::source_in_field is not filled.)
            if (rf.frame->products.has(product::LIGHT_MAPS)) {
                for (const LampSide::LightMap& l :
                     rf.frame->products.get<std::vector<LampSide::LightMap>>(product::LIGHT_MAPS)) {
                    inputs.light_maps.push_back({l.cell, &l.map});
                    if (print) {
                        std::printf("light map of cell %d: by %s, %zu view(s) of %d x %d, %zu lattice cells kept\n", l.cell,
                                    l.map.mode == PencilMode::RASTER ? "raster" : "lines", l.map.pencil.views.size(),
                                    l.map.pencil.views.empty() ? 0 : l.map.pencil.views[0].width,
                                    l.map.pencil.views.empty() ? 0 : l.map.pencil.views[0].height,
                                    l.map.cells.empty() ? std::size_t(0)
                                                        : static_cast<std::size_t>(l.map.cells[0].width) *
                                                              static_cast<std::size_t>(l.map.cells[0].height));
                    }
                }
            }
        }
        return inputs;
    }

    // The read's options from the keys on the frame's resolved walk counts and stream.
    inline ReadOptions make_read_options(const ReadFrame& rf, const ReadKeys& rk) {
        const std::string arrival = rk.word("arrival");
        const int recon_value = static_cast<int>(rk.key("recon"));
        ReadOptions options;
        options.e = static_cast<Real>(rk.real("e"));
        options.g = static_cast<int>(rk.key("g"));
        options.g_direct = static_cast<int>(rk.key("gd"));
        options.push = static_cast<int>(rk.key("push"));
        options.gather = rk.word("gather") == "raster" ? GatherMode::RASTER : GatherMode::LINES;
        options.gather_k = static_cast<int>(rk.key("gk"));
        const std::string gform = rk.word("gform");
        options.gather_form = gform == "share"    ? GatherForm::SHARE
                              : gform == "levels" ? GatherForm::LEVELS
                              : gform == "lines"  ? GatherForm::LINES
                                                  : GatherForm::POINT;
        options.gather_detect = rk.word("gdetect") == "value" ? GatherDetect::VALUE : GatherDetect::MAP;
        options.gather_m = static_cast<int>(rk.key("gm"));
        direct_form_from_name(rk.word("dform"), &options.direct.form);
        options.direct.lines = static_cast<int>(rk.key("dm"));
        options.gather_cells = static_cast<int>(rk.key("gr"));
        options.nodes = static_cast<int>(rk.key("nodes"));
        options.max_events = rf.events;
        options.max_steps = rf.steps;
        options.stream = rf.stream;
        options.arrival = arrival == "map" ? ArrivalMode::MAP : ArrivalMode::CONNECT;
        options.reconstruct = recon_value != 0;
        options.edge = recon_value == 2 ? Reconstruction::EdgeMode::HELD : Reconstruction::EdgeMode::EXTRAPOLATED;
        options.skip_ray_only = false;
        return options;
    }

}  // namespace bolt::setup
