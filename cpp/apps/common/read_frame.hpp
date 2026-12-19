// The frame of a read program (docs/implementation.md 7): the scene cut into cells, assembled and solved once (or,
// with read=lines and e=0, assembled and bound for path tracing by the cells), and the read's inputs and options made
// from the keys (read_keys.hpp). Header only: every program is built twice (one real type each) from its own source.
#pragma once
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/gpu_bridge.hpp"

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
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/read/angular.hpp"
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
#include "camera_key.hpp"
#include "../../src/geometry/load_check.hpp"
#include "progress.hpp"
#include "read_keys.hpp"
#include "region_resolution.hpp"
#include "toy_expected.hpp"

namespace bolt::setup {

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
        Real frame_seconds = 0.0;

        const Carrier& carrier() const { return solved ? frame->carrier() : *bare_carrier; }
        std::string cell_name(std::size_t c) const {
            if (!scene) {
                return "cell " + std::to_string(c);
            }
            return c < region_count ? scene->regions[c].name : std::string("empty space");
        }
    };

    // Replay needs the same bound cells, options and map stages, without a solve.
    struct BoundSetup {
        FrameCounts counts;
        std::vector<Stage> stages;
    };

    // Builds the frame of the keys (docs/implementation.md 7): the one frame every read of a run is made on.
    inline void build_read_frame(ReadFrame& rf, const std::string& name, int width, int height, const ReadKeys& rk,
                                 bool retain_paths = false, bool want_flight = false,
                                 FrameCounts* measured_counts = nullptr, BoundSetup* bound = nullptr) {
        const std::map<std::string, std::string>& keys = rk.keys;
        const auto key = [&](const char* k) { return rk.key(k); };
        const auto real = [&](const char* k) { return rk.real(k); };
        const auto word = [&](const char* k) { return rk.word(k); };
        const bool lookup = word("read") == "lookup";
        const Real e = static_cast<Real>(real("e"));
        const int n = static_cast<int>(key("n")), K = static_cast<int>(key("K"));
        const int hm = static_cast<int>(key("hm"));
        const Real table_c = real("tc");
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
        const ShareSetting share = share_name == "rays"     ? ShareSetting::ALL_RAYS
                                   : share_name == "needed" ? ShareSetting::NEEDED
                                                            : ShareSetting::ALL_FIELD;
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
            load::Session load_time;
            Scene loaded = load_scene(name, width, height);
            if (keys.count("cam")) {
                apply_camera_key(loaded, keys.at("cam"), width, height);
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
            kind.lattice.fine_reference = static_cast<int>(key("bfine"));
            kind.lattice.certify = key("certify") != 0;
            kind.sources_as_rays = rays;
            // The deposit of the formula kind's lines (FormulaCounts::deposit): the setting by its names.
            using DepositSetting = decltype(kind.lattice.deposit);
            const std::string deposit = word("deposit");
            kind.lattice.deposit = deposit == "hit"       ? DepositSetting::HIT
                                   : deposit == "weights" ? DepositSetting::WEIGHTS
                                                          : DepositSetting::FOOTPRINT;
            kind.lattice.order = static_cast<int>(key("order"));
            kind.lattice.direction_tent = key("tent") != 0;
            const auto grid = key("nk") ? balanced_counts(*scene, n, K) : std::vector<CellCounts>{};
            UnifiedScene unified = unified_scene(scene, n, K, grid, kind);
            load_time.finish();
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
            std::printf("scene %s: %zu regions, %zu triangles, %zu materials, loaded %.1f s\n", scene->name.c_str(),
                        scene->regions.size(), scene->triangles.size(), scene->materials.size(), seconds_since(t0));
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
            fc.want_flight = lamp.want_flight = want_flight || word("reader") == "flight";
            fc.handover_m = hm;
            fc.table_s = TABLE_S;
            fc.table_c = table_c;
            fc.builder.l_p = lp;
            fc.builder.l_d = ld;
            fc.builder.max_events = events;
            fc.builder.stream = stream;
            fc.builder.share = share;
            // The hand-on of the exits, one setting for the builder and the solve (the solve reads the builder's).
            const std::string handon = word("handon");
            fc.builder.hand_on = handon == "bound"   ? HandOn::BOUND
                                 : handon == "point" ? HandOn::POINT_READER
                                                     : HandOn::NONE;
            fc.on_begin = [](const std::string& stage) { say_begin(("the frame's stage " + stage).c_str()); };
            fc.solve.max_rounds = rounds;
            fc.solve.compressed = word("solve") == "compressed";
            fc.order = static_cast<int>(key("order"));
            fc.retain_paths = retain_paths || word("reader") == "direct";
            // The lamp end may launch a finite source by its lines, except where the light must stay a
            // right-hand side (the paths kept for the direct read, the comparison setting, a hand-written
            // arrangement, the lines kind, an explicit share).
            lamp.area_first_flight = lookup && !fc.retain_paths && !arrangement && !rays && word("kind") == "formula" &&
                                     share == ShareSetting::NEEDED;
            fc.emitter.join = static_cast<Real>(key("ejoin")) / 100.0;
            fc.emitter.max_points = static_cast<int>(key("emax"));
            if (const char* sm = std::getenv("BOLT_SOLVE_STORAGE")) {
                if (std::strcmp(sm, "dense") == 0)
                    fc.storage.format = BlockFormat::DENSE;
                else if (std::strcmp(sm, "low_rank") == 0)
                    fc.storage.format = BlockFormat::LOW_RANK;
                else if (std::strcmp(sm, "sparse") == 0)
                    fc.storage.format = BlockFormat::SPARSE;
            }
            if (const char* st = std::getenv("BOLT_SOLVE_STORAGE_TOL")) {
                if (st[0] != '\0')
                    fc.storage.tolerance = static_cast<Real>(std::atof(st));
            }
            fc.emitter.pilot = rays;
            say_begin("the frame: assembly, builder, the stages, the loop");
            std::vector<Stage> stages = standard_stages(lamp);
            if (word("gather") == "split" && rk.key("leaves") > 0) {
                append_angular_stages(stages);
                append_projection_stages(stages, static_cast<int>(rk.key("leaves")), true);
            } else if (word("gather") == "angular") {
                append_angular_stages(stages);
                if (rk.key("push") == 2 && rk.key("leaves") > 0) {
                    append_projection_stages(stages, static_cast<int>(rk.key("leaves")));
                }
            }
            if (bound) {
                *bound = {fc, std::move(stages)};
                frame = std::make_unique<FrameResult>(bind_frame(std::move(cells), fc));
            } else {
                const auto warm = gpu::warm_frame();
                frame = std::make_unique<FrameResult>(run_frame(std::move(cells), fc, stages));
                if (measured_counts) {
                    *measured_counts = fc;
                }
            }
            if (frame->emitter_report.pieces > 0) {
                std::printf("emitter points: %ld pieces, %ld refined by their pilot, points %ld -> %ld, pilot lattice "
                            "points %ld; by count p:",
                            frame->emitter_report.pieces, frame->emitter_report.refined,
                            frame->emitter_report.points_before, frame->emitter_report.points_after,
                            frame->emitter_report.pilot_points);
                for (const auto& e : frame->emitter_report.by_count) {
                    std::printf(" p=%d x%ld", e.first, e.second);
                }
                std::printf("\n");
            }
            if (!bound) {
                std::printf("frame: %zu cells, %d entries, %.1f s; solve %d rounds, last change %.1e\n",
                            frame->cells().size(), frame->scene().numbering.entry_count, frame->seconds,
                            frame->solution().rounds, frame->solution().last_change);
            }
        } else {
            // Path tracing by the cells: the assembly (the entries the cells are bound to) and the binding the
            // frame does (a cell with a region and no ray part, or that gives the field part only, has the
            // framework's table ray part on its entries); no builder runs: nothing is made to be thrown away.
            say_begin("e = 0: assembly and binding (no builder, no solve)");
            assembled = std::make_unique<AssembledScene>(assemble(cells, hm, TABLE_S, table_c));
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
        if (solved && rf.frame->products.has(product::CHANNELS)) {
            inputs.channels = &rf.frame->products.get<Channels>(product::CHANNELS);
        }
        if (solved && rk.word("reader") == "flight" && rk.real("eshare") == 0 &&
            rf.frame->products.has(product::KEPT_RELATION)) {
            inputs.flight_relation = &rf.frame->products.get<EntryRelation>(product::KEPT_RELATION);
        }
        if (solved && rf.frame->products.has("angular_field")) {
            inputs.angular = &rf.frame->products.get<AngularField>("angular_field");
            if (rk.word("gather") == "split" && rk.key("leaves") > 0 && rf.frame->products.has("split_projection")) {
                inputs.split = rf.frame->products.get<std::shared_ptr<const SplitProjection>>("split_projection").get();
            }
            if (rf.frame->products.has("projection")) {
                inputs.projection =
                    rf.frame->products.get<std::shared_ptr<const AngularProjection>>("projection").get();
            }
        }
        if (solved) {
            // (The read no longer looks at the sources' carriers: every source with `toward` is taken at a pushed
            // event whatever form its light enters the solve by, so ReadInputs::source_in_field is not filled.)
            if (rf.frame->products.has(product::LIGHT_MAPS)) {
                for (const LampSide::LightMap& l :
                     rf.frame->products.get<std::vector<LampSide::LightMap>>(product::LIGHT_MAPS)) {
                    inputs.light_maps.push_back({l.cell, &l.map});
                    if (print) {
                        std::printf("light map of cell %d: by %s, %zu view(s) of %d x %d, %zu lattice cells kept\n",
                                    l.cell, l.map.mode == PencilMode::RASTER ? "raster" : "lines",
                                    l.map.pencil.views.size(),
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

    inline bool report_direct_samples(const char* group, const ReadStats& stats, long count) {
        const auto tried = stats.observation_candidates;
        const auto used = stats.observation_used;
        const auto fallback = stats.observation_fallback;
        std::printf("DIRECT_%s calls=%ld ineligible=%ld rejected=%ld used=%ld fallback=%ld\n", group, count,
                    count - tried, tried - used, used, fallback);
        return used <= tried && tried <= count && used + fallback == count;
    }

    // The read's options from the keys on the frame's resolved walk counts and stream.
    inline ReadOptions make_read_options(const ReadFrame& rf, const ReadKeys& rk) {
        const std::string arrival = rk.word("arrival");
        const int recon_value = static_cast<int>(rk.key("recon"));
        ReadOptions options;
        const std::string reader = rk.word("reader");
        options.strategy = reader == "flight"   ? ReadStrategy::FLIGHT
                           : reader == "field"  ? ReadStrategy::FIELD
                           : reader == "hybrid" ? ReadStrategy::HYBRID
                                                : ReadStrategy::RAY;
        options.flight_lines = rk.key("chart") == 1;
        options.chart_read = rk.key("chart") != 0;
        options.spatial = rk.key("spatial") != 0;
        options.e = static_cast<Real>(rk.real("e"));
        options.g = static_cast<int>(rk.key("g"));
        options.g_direct = static_cast<int>(rk.key("gd"));
        options.g_direct_surface = static_cast<int>(rk.key("gs"));
        options.sky_draws = static_cast<int>(rk.key("skyn"));
        options.push = static_cast<int>(rk.key("push"));
        const std::string gather = rk.word("gather");
        options.gather = gather == "split"     ? GatherMode::SPLIT
                         : gather == "shared"  ? GatherMode::SHARED
                         : gather == "angular" ? GatherMode::ANGULAR
                         : gather == "raster"  ? GatherMode::RASTER
                         : gather == "rank"    ? GatherMode::RANK
                                               : GatherMode::LINES;
        options.shell = static_cast<int>(rk.key("shell"));
        options.spacing = static_cast<int>(rk.key("spacing"));
        options.exchange = rk.key("exchange") != 0;
        options.lobes = static_cast<int>(rk.key("lobes"));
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
        options.direct.queries = static_cast<int>(rk.key("dq"));
        options.gather_cells = static_cast<int>(rk.key("gr"));
        options.nodes = static_cast<int>(rk.key("nodes"));
        options.max_events = rf.events;
        options.max_read_events = static_cast<int>(rk.key("me"));
        options.max_steps = rf.steps;
        options.stream = rf.stream;
        options.arrival = arrival == "map" ? ArrivalMode::MAP : ArrivalMode::CONNECT;
        options.reconstruct = recon_value != 0;
        options.edge = recon_value == 2 ? Reconstruction::EdgeMode::HELD : Reconstruction::EdgeMode::EXTRAPOLATED;
        if (reader == "direct") {
            if (!rf.solved) {
                throw std::invalid_argument("direct needs a retained solution");
            }
            options.observation = make_observation(*rf.frame);
            if (!options.observation) {
                throw std::runtime_error("direct observation unavailable");
            }
        }
        options.skip_ray_only = false;
        return options;
    }

}  // namespace bolt::setup
