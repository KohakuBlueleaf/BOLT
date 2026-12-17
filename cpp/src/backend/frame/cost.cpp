#include "bolt/backend/frame/cost.hpp"

#include <cinttypes>
#include <string>
#include <vector>

namespace bolt {

    namespace {

        OpCount area_geometry(const ReadStats& s) {
            return s.support_triangles + s.shadow_clip_edges + s.support_bounds + s.index_vertices + s.index_boxes +
                   s.box_tests;
        }

        OpCount area_samples(const ReadStats& s) {
            // A split draws twice. Each call returns one sample (accepted or
            // fresh uniform); count rejected proposals as additional work.
            return s.area_draws + s.area_splits + (s.area_proposals - s.area_accepted);
        }

        long long segments_of(const ReadStats& s) {
            return static_cast<long long>(s.steps) + s.bare_steps + s.empty_stretches + s.connections + s.map_unsure +
                   s.bin_visibility;
        }

        // The field's look-ups of a read (an in-entry's, a table's, a row's, a lamp map's answer): ONE
        // booking, the class "look-ups"; the multiply-adds of the rows' entries are the matrix class.
        long long lookups_of(const ReadStats& s) {
            return static_cast<long long>(s.reads) + s.table_reads + s.row_reads + s.lookup_events + s.segment_rows +
                   s.map_asked + s.gather_lookups + s.gather_node_lookups + s.observation_query.node_reads;
        }

    }  // namespace

    ReadSegments read_segments(const ReadCost& read) {
        return {segments_of(read.built), segments_of(read.stats)};
    }

    StageCost read_row(const ReadCost& read) {
        ReadStats s = read.stats;
        s.add(read.built);
        StageCost row;
        row.name = "read";
        row.lines = read.primary_lines + s.lattice_lines + s.connections;
        row.segments = read_segments(read).total();
        row.events = s.camera_events + s.reader_events;
        row.draws = s.lattice_lines + s.reader_events + area_samples(s);
        row.geometric.push_back({"area visibility tests", area_geometry(s)});
        // The rows' entries are the read's matrix multiply-adds; the field's look-ups are the class
        // table's own column and are in the note.
        row.matrices.push_back({"rows' entries", 0, 0, static_cast<OpCount>(s.row_entries)});
        if (read.observation.nodes) {
            const auto& q = s.observation_query;
            row.geometric.push_back({"observation: support and visibility", read.observation.geometry()});
            row.geometric.push_back({"observation: entries and polygon tests", q.entries + q.polygon_tests});
            row.matrices.push_back({"observation: materialization", 0, 0, read.observation.multiply_adds()});
            row.matrices.push_back({"observation: interpolation", 0, 0, q.products});
            row.stored.push_back({"observation: nodes (load and mass)", 2 * read.observation.nodes});
            row.stored.push_back({"observation: region vertices", read.observation.region_vertices});
        }
        row.seconds = read.seconds;
        row.note = "primary lines " + std::to_string(read.primary_lines) + ", lattice lines " +
                   std::to_string(s.lattice_lines) + ", connections " + std::to_string(s.connections) + " (blocked " +
                   std::to_string(s.blocked) + "), refused " + std::to_string(s.refused) + ", look-ups of the field " +
                   std::to_string(lookups_of(s));
        settle_cost(row);
        return row;
    }

    void settle_cost(StageCost& c) {
        const ChannelCounts& n = c.channel;
        if (n.faces_tested + n.live_faces_tested > 0) {
            c.geometric.push_back({"faces tested by the lines' steps (channels)",
                                   static_cast<OpCount>(n.faces_tested + n.live_faces_tested)});
        }
        if (!c.matrices.empty()) {
            c.multiply_adds = 0;
            for (const MatrixCount& m : c.matrices) {
                c.multiply_adds += m.total();
            }
        }
        if (!c.stored.empty()) {
            c.stored_values = 0;
            for (const NamedCount& h : c.stored) {
                c.stored_values += h.count;
            }
        }
    }

    namespace {

        // The sums of rows, by class; the geometric operations by unit in the order met.
        struct Totals {
            OpCount lines = 0, segments = 0, events = 0, draws = 0;
            OpCount geometric = 0, multiply_adds = 0, stored = 0;
            Real seconds = 0.0;
            std::vector<NamedCount> by_unit;

            void add(const StageCost& c) {
                lines += c.lines;
                segments += c.segments;
                events += c.events;
                draws += c.draws;
                geometric += c.geometric_total();
                multiply_adds += c.multiply_adds;
                stored += c.stored_values;
                seconds += c.seconds;
                for (const NamedCount& g : c.geometric) {
                    by_unit.push_back({c.name + ": " + g.name, g.count});
                }
            }
        };

        // A count is printed whole, every digit.
        constexpr const char* HEAD = "%-16s %-7s %12s %12s %12s %12s %14s %14s %12s %10s %7s %8s  %s\n";
        constexpr const char* SUB = "%-16s %-7s   ";
        constexpr const char* COUNTS =
            "%-16s %-7s %12" PRId64 " %12" PRId64 " %12" PRId64 " %12" PRId64 " %14" PRId64 " %14" PRId64 " %12" PRId64;

        void print_row(std::FILE* out, const StageCost& c, const char* when) {
            std::fprintf(out, COUNTS, c.name.c_str(), when, c.lines, c.segments, c.events, c.draws, c.geometric_total(),
                         c.multiply_adds, c.stored_values);
            std::fprintf(out, " %10" PRId64 " %7" PRId64 " %8.2f  %s\n", c.entries, c.rounds,
                         static_cast<double>(c.seconds), c.note.c_str());
            if (!c.geometric.empty()) {
                std::fprintf(out, SUB, "", "");
                std::fprintf(out, "geometric:");
                for (std::size_t k = 0; k < c.geometric.size(); ++k) {
                    std::fprintf(out, "%s %s %" PRId64, k ? "," : "", c.geometric[k].name.c_str(),
                                 c.geometric[k].count);
                }
                std::fprintf(out, "\n");
            }
            for (const MatrixCount& m : c.matrices) {
                std::fprintf(out, SUB, "", "");
                std::fprintf(out, "mult-adds of %s: ", m.matrix.c_str());
                if (m.applications > 0) {
                    std::fprintf(out, "%" PRId64 " a round x %" PRId64 " + ", m.per_round, m.applications);
                }
                std::fprintf(out, "%" PRId64 " once = %" PRId64 "\n", m.once, m.total());
            }
            if (!c.stored.empty()) {
                std::fprintf(out, SUB, "", "");
                std::fprintf(out, "stored:");
                for (std::size_t k = 0; k < c.stored.size(); ++k) {
                    std::fprintf(out, "%s %s %" PRId64, k ? "," : "", c.stored[k].name.c_str(), c.stored[k].count);
                }
                std::fprintf(out, "\n");
            }
            if (c.channel.steps > 0) {
                // The channels: the faces tested a line, over the cell-to-cell steps.
                const ChannelCounts& n = c.channel;
                std::fprintf(out, SUB, "", "");
                std::fprintf(out,
                             "faces tested a step %.3f over %ld steps (shared %ld, listed %ld, "
                             "sink %ld, no bundle %ld, fallbacks %ld)\n",
                             static_cast<double>(n.faces_a_step()), n.steps, n.shared, n.listed, n.stored_sink,
                             n.no_bundle, n.fallbacks);
            }
        }

        void print_totals(std::FILE* out, const char* name, const Totals& t) {
            std::fprintf(out, COUNTS, name, "", t.lines, t.segments, t.events, t.draws, t.geometric, t.multiply_adds,
                         t.stored);
            std::fprintf(out, " %10s %7s %8.2f\n", "", "", static_cast<double>(t.seconds));
        }

    }  // namespace

    void print_cost_table(std::FILE* out, const FrameResult& frame, const ReadCost* read) {
        std::fprintf(out, HEAD, "stage", "when", "lines", "segments", "events", "draws", "geometric", "mult-adds",
                     "stored", "entries", "rounds", "seconds", "note");
        Totals totals;
        for (const StageCost& c : frame.costs) {
            const bool is_loop = c.name == "loop";
            const bool frame_row = c.name == "assembly" || c.name == "builder" || c.name == "channels";
            print_row(out, c, frame_row ? "bind" : is_loop ? "loop" : c.when == When::BEFORE_LOOP ? "before" : "after");
            totals.add(c);
        }
        print_totals(out, "frame total", totals);
        if (!totals.by_unit.empty()) {
            std::fprintf(out, SUB, "", "");
            std::fprintf(out, "geometric by unit:");
            for (std::size_t k = 0; k < totals.by_unit.size(); ++k) {
                std::fprintf(out, "%s %s %" PRId64, k ? ";" : "", totals.by_unit[k].name.c_str(),
                             totals.by_unit[k].count);
            }
            std::fprintf(out, "\n");
        }
        if (read) {
            const StageCost r = read_row(*read);
            print_row(out, r, "read");
            totals.add(r);
            print_totals(out, "with the read", totals);
        }
        std::fprintf(out, "total of the frame %.2f s\n", static_cast<double>(frame.seconds));
    }

    namespace {

        // The conversion of every class to ONE vector operation (a fused multiply-add on a
        // three-vector, six flops): a raster cell (the edge functions of a lattice point) 2, a
        // geometric unit (a plane, face or polygon test) 3, an event 33, a drawn sample 17, a
        // matrix multiply-add of a colour 1, a line segment (a cell's answer) 170, a look-up of a
        // value 1. The numbers are written beside the table.
        constexpr OpCount W_RASTER = 2, W_VECTOR = 3, W_EVENT = 33, W_DRAW = 17, W_MADD = 1, W_SEGMENT = 170,
                          W_LOOKUP = 1;

        struct ClassRow {
            std::string name;
            OpCount raster = 0, vector = 0, events = 0, draws = 0, madds = 0;
            OpCount segments_space = 0, segments_pixel = 0, lookups_space = 0, lookups_pixel = 0;
            OpCount stored = 0, fit_scalar_ops = 0;
            bool per_pixel = false, cacheable = true;
            bool mixed = false;  // the TOTAL row: it adds rows of every kind

            OpCount combined() const {
                return W_RASTER * raster + W_VECTOR * vector + W_EVENT * events + W_DRAW * draws + W_MADD * madds +
                       W_SEGMENT * (segments_space + segments_pixel) + W_LOOKUP * (lookups_space + lookups_pixel) +
                       (fit_scalar_ops + 5) / 6;
            }
        };

        // A stage of the frame as a row: its lattice points tested are raster cells, its other
        // geometric units vector operations, its segments SPACE segments. Every stage before the read
        // is FIXED; it is CACHEABLE while the scene and the lamps stand (all of them: none reads the
        // camera).
        ClassRow row_of_stage(const StageCost& c) {
            ClassRow r;
            r.name = c.name;
            OpCount raster = 0;
            for (const NamedCount& g : c.geometric) {
                if (g.name.find("lattice points tested") != std::string::npos) {
                    raster += g.count;
                }
            }
            r.raster = raster;
            r.vector = c.geometric_total() - raster;
            r.events = c.events;
            r.draws = c.draws;
            r.madds = c.multiply_adds;
            r.segments_space = c.segments;
            r.stored = c.stored_values;
            return r;
        }

        void print_class_row(std::FILE* out, const ClassRow& r) {
            std::fprintf(out,
                         "%-26s %-9s %-9s %12" PRId64 " %14" PRId64 " %11" PRId64 " %11" PRId64 " %14" PRId64
                         " %13" PRId64 " %13" PRId64 " %11" PRId64 " %11" PRId64 " %13" PRId64 " %16" PRId64 "\n",
                         r.name.c_str(),
                         r.mixed       ? "ALL"
                         : r.per_pixel ? "PER PIXEL"
                                       : "FIXED",
                         r.mixed       ? "mixed"
                         : r.cacheable ? "cacheable"
                                       : "not",
                         r.raster, r.vector, r.events, r.draws, r.madds, r.segments_space, r.segments_pixel,
                         r.lookups_space, r.lookups_pixel, r.stored, r.combined());
        }

    }  // namespace

    void print_spatial_work(std::FILE* out, const ReadStats& s) {
        if (s.edge_search_reads || s.edge_area_reads)
            std::fprintf(out, "EDGE search_reads=%lld area_reads=%lld\n", s.edge_search_reads, s.edge_area_reads);
        if (s.sky.events) {
            const SkyCounts& k = s.sky;
            std::fprintf(out,
                         "SKY events=%lld entered=%lld both=%lld centre_only=%lld clear_only=%lld undecided=%lld "
                         "centre=%lld clear=%lld\n",
                         k.events, k.entered, k.both, k.centre_only, k.clear_only,
                         k.entered - k.both - k.centre_only - k.clear_only, k.centre, k.clear);
            std::fprintf(out, "SKY_GROUPS proven=%lld small=%lld refused=%lld pairs_left_out=%lld\n", k.groups,
                         k.groups_small, k.groups_refused, k.pairs_left_out);
            std::fprintf(out,
                         "SKY_WORK depth_reads=%lld edges=%lld rectangles=%lld prefix_cells=%lld buckets=%lld "
                         "planes=%lld\n",
                         k.depth_reads, k.edges, k.rectangles, k.prefix_cells, k.buckets, k.planes);
            std::fprintf(out, "SKY_TIME walk_s=%.3f stage_s=%.3f\n", Real(k.walk_nanoseconds) * Real(1e-9),
                         Real(k.stage_nanoseconds) * Real(1e-9));
        }
        if (s.sky.asked) {
            std::fprintf(out, "SKY_READ asked=%lld covered=%lld centre=%lld clear=%lld both=%lld\n", s.sky.asked,
                         s.sky.asked_covered, s.sky.asked_centre, s.sky.asked_clear, s.sky.asked_both);
        }
        if (s.broad_draws) {
            std::fprintf(out, "BROAD draws=%ld walks=%ld blocked=%ld\n", s.broad_draws, s.broad_walks, s.broad_blocked);
        }
        if (s.own_shadow.requests || s.own_shadow.dark_skipped) {
            const OwnShadowCounts& o = s.own_shadow;
            std::fprintf(out,
                         "OWN requests=%lld away=%lld support_clear=%lld no_cone=%lld with_cones=%lld cones=%lld "
                         "dark_skipped=%lld\n",
                         o.requests, o.away, o.support_clear, o.requests - o.away - o.support_clear - o.with_cones,
                         o.with_cones, o.cones, o.dark_skipped);
            std::fprintf(out,
                         "OWN_WORK support_triangles=%lld support_events=%lld support_events_clear=%lld "
                         "mask_rows=%lld mask_reads=%lld floored=%lld floor_excess=%s\n",
                         o.support_triangles, o.support_events, o.support_events_clear, o.mask_rows, o.mask_reads,
                         o.floored, std::to_string(o.floor_excess.value()).c_str());
        }
        if (s.projected)
            std::fprintf(out, "PROJECT query=%lld mac=%lld response=%lld\n", (long long)s.projected,
                         (long long)s.projection_mac, (long long)s.projection_response);
        if (s.flight_lines)
            std::fprintf(out, "FLIGHT_LINES roots=%lld\n", (long long)s.flight_lines);
        if (s.flight_hits || s.flight_refused || s.flight_chain)
            std::fprintf(out, "FLIGHT hits=%lld refused=%lld chain=%lld\n", (long long)s.flight_hits,
                         (long long)s.flight_refused, (long long)s.flight_chain);
        if (s.spatial_queries > 0) {
            std::fprintf(out,
                         "SPATIAL samples=%" PRId64 " field=%" PRId64 " mixed=%" PRId64 " unfitted=%" PRId64
                         " rejected=%" PRId64 " pilots=%" PRId64 " links=%" PRId64 " nodes=%" PRId64
                         " rotations=%" PRId64 " fit_scalar_ops=%" PRId64 "\n",
                         s.spatial_queries, s.spatial_field, s.spatial_mixed,
                         s.spatial_queries - s.spatial_field - s.spatial_mixed, s.spatial_rejected, s.spatial_pilots,
                         s.spatial_links, s.spatial_nodes, s.spatial_rotations, s.spatial_operations);
        }
    }

    void print_cost_classes(std::FILE* out, const FrameResult& frame, const ReadCost* read) {
        std::vector<ClassRow> rows;
        long long fixed = 0;
        for (const StageCost& c : frame.costs) {
            fixed += c.dispatched;
            std::fprintf(out, "FRAME DISPATCH %s: pilots_included %lld TOTAL %lld\n", c.name.c_str(),
                         static_cast<long long>(c.dispatch_pilots), static_cast<long long>(c.dispatched));
            if (c.name == "correction") {
                std::fprintf(out, "FRAME CORRECTION: %s\n", c.note.c_str());
            }
            rows.push_back(row_of_stage(c));
        }
        if (read) {
            const ReadStats& s = read->stats;
            const ReadStats& b = read->built;
            const auto launches = [&](const char* part, const ReadStats& v) {
                std::fprintf(out,
                             "READ DISPATCH %s: primary_walk %lld outgoing %lld bare %lld connect %ld map_fallback %ld "
                             "bin %lld medium %lld TOTAL %lld\n",
                             part, v.primary_walks, v.outgoing_walks, v.bare_walks, v.connections, v.map_unsure,
                             v.bin_visibility, v.medium_probes, v.read_launches());
            };
            launches("BUILD", b);
            launches("PIXEL", s);
            const long long reuse = b.read_launches() + s.read_launches();
            const long long camera_extra = std::max(0LL, static_cast<long long>(read->primary_lines) - s.primary_walks);
            std::fprintf(
                out, "DISPATCH: FRAME %lld REUSE %lld FIRST %lld CAMERA_EXTRA %lld FIRST_WITH_CAMERA %lld PIXELS %ld\n",
                fixed, reuse, fixed + reuse, camera_extra, fixed + reuse + camera_extra, read->pixels);
            std::fprintf(out,
                         "AREA VISIBILITY WORK: candidate triangles SPACE %lld PIXEL %lld; shadow clip edges SPACE "
                         "%lld PIXEL %lld\n",
                         b.support_triangles, s.support_triangles, b.shadow_clip_edges, s.shadow_clip_edges);
            std::fprintf(out,
                         "AREA INDEX: vertices %lld boxes %lld bytes %lld; tests SPACE %lld PIXEL %lld; skipped "
                         "triangles SPACE %lld PIXEL %lld\n",
                         b.index_vertices, b.index_boxes, b.index_bytes, b.box_tests, s.box_tests, b.box_skipped,
                         s.box_skipped);
            std::fprintf(out,
                         "AREA VISIBILITY BOUNDS: SPACE %lld PIXEL %lld; resolved SPACE %lld/%lld PIXEL %lld/%lld\n",
                         b.support_bounds, s.support_bounds, b.support_success, b.support_requests, s.support_success,
                         s.support_requests);
            std::fprintf(out, "AREA PROPOSALS: SPACE %lld PIXEL %lld; accepted SPACE %lld PIXEL %lld\n",
                         b.area_proposals, s.area_proposals, b.area_accepted, s.area_accepted);
            std::fprintf(out, "AREA SPLITS: SPACE %lld PIXEL %lld\n", b.area_splits, s.area_splits);
            std::fprintf(out, "AREA SAMPLES: SPACE %lld PIXEL %lld (including rejected proposals)\n",
                         static_cast<long long>(area_samples(b)), static_cast<long long>(area_samples(s)));
            // The gather's build: made once for the frame (SPACE) from the camera's size, so not
            // cacheable across cameras: its raster cells, its events and draws, its look-ups, its segments.
            ClassRow build;
            build.name = "read: gather build";
            build.raster = b.gather_tests;
            build.events = b.camera_events + b.reader_events;
            build.vector = area_geometry(b);
            build.draws = b.lattice_lines + b.reader_events + area_samples(b);
            build.madds = b.row_entries;
            build.lookups_space = lookups_of(b);
            build.segments_space = segments_of(b);
            build.cacheable = false;
            rows.push_back(build);
            if (s.spatial_queries) {
                ClassRow fit;
                fit.name = "read: spatial fit";
                fit.per_pixel = true;
                fit.cacheable = false;
                fit.fit_scalar_ops = s.spatial_operations;
                rows.push_back(fit);
            }
            const auto& o = read->observation;
            if (o.nodes) {
                const auto& q = s.observation_query;
                ClassRow material;
                material.name = "read: materialize";
                material.cacheable = true;
                material.vector = o.geometry();
                material.madds = o.multiply_adds();
                material.stored = 2 * o.nodes + o.region_vertices;
                rows.push_back(material);
                ClassRow query;
                query.name = "read: observation";
                query.per_pixel = true;
                query.cacheable = false;
                query.vector = q.entries + q.polygon_tests;
                query.madds = q.products;
                // Node reads are already in lookups_of(s).
                rows.push_back(query);
                std::fprintf(out,
                             "OBSERVATION: materialize_s=%.9g nodes=%lld query_entries=%lld node_reads=%lld "
                             "products=%lld source_blocks=%lld source_H=%lld packets=%lld transfers=%lld "
                             "cover=%lld samples=%lld gram=%lld node_sums=%lld\n",
                             o.seconds, o.nodes, q.entries, q.node_reads, q.products, o.source_blocks,
                             o.source_transport, o.packets, o.transfers, o.cover_products, o.sample_weights,
                             o.gram_products, o.node_sums);
            }
            // Pixel-dependent work, not cacheable: finite-light visibility, the raster
            // (point tests of the camera's content and region faces), its events and the lines drawn at them,
            // its look-ups (the field's reads and the lamps' maps' answers; the row entries are
            // matrix multiply-adds), its lines (the answers asked: the segments of the pixel).
            ClassRow area;
            area.name = "read: area visibility";
            area.vector = area_geometry(s);
            if (s.angular_prepares || s.angular_pairs || s.angular_edges || s.angular_cuts || s.angular_splits ||
                s.angular_masses) {
                ClassRow projection;
                projection.name = "read: angular projection";
                projection.per_pixel = true;
                projection.cacheable = false;
                projection.vector =
                    s.angular_pairs + s.angular_edges + s.angular_cuts + s.angular_splits + s.angular_masses;
                rows.push_back(projection);
            }
            area.draws = area_samples(s);
            ClassRow raster;
            raster.name = "read: camera raster";
            raster.raster = read->camera_tests;
            ClassRow events;
            events.name = "read: events";
            events.events = s.camera_events + s.reader_events;
            events.draws = s.lattice_lines + s.reader_events;
            ClassRow lookups;
            lookups.name = "read: look-ups";
            lookups.lookups_pixel = lookups_of(s);
            lookups.madds = s.row_entries;
            ClassRow lines;
            lines.name = "read: lines";
            lines.segments_pixel = segments_of(s);
            for (ClassRow* r : {&raster, &events, &lookups, &lines, &area}) {
                r->per_pixel = true;
                r->cacheable = false;
                rows.push_back(*r);
            }
        }
        std::fprintf(out, "COST BY CLASS (weighted model, not trace counts; SPACE segments are "
                          "made once for the "
                          "scene, PIXEL segments grow with the pixels)\n");
        std::fprintf(out, "%-26s %-9s %-9s %12s %14s %11s %11s %14s %13s %13s %11s %11s %13s %16s\n", "stage",
                     "grows with", "frames", "raster cells", "vector ops", "events", "drawn", "mult-adds",
                     "segments SPACE", "segments PIXEL", "look-ups SP", "look-ups PX", "stored values",
                     "combined (vec ops)");
        OpCount sums[2][2] = {{0, 0}, {0, 0}};
        ClassRow total;
        total.name = "TOTAL";
        for (const ClassRow& r : rows) {
            print_class_row(out, r);
            sums[r.per_pixel ? 1 : 0][r.cacheable ? 0 : 1] += r.combined();
            total.raster += r.raster;
            total.vector += r.vector;
            total.events += r.events;
            total.draws += r.draws;
            total.madds += r.madds;
            total.segments_space += r.segments_space;
            total.segments_pixel += r.segments_pixel;
            total.lookups_space += r.lookups_space;
            total.lookups_pixel += r.lookups_pixel;
            total.stored += r.stored;
            total.fit_scalar_ops += r.fit_scalar_ops;
        }
        total.mixed = true;
        print_class_row(out, total);
        std::fprintf(out,
                     "conversion to one vector operation (a multiply-add on a three-vector): raster cell %" PRId64
                     ", vector operation (a geometric unit) %" PRId64 ", event %" PRId64 ", drawn sample %" PRId64
                     ", matrix multiply-add %" PRId64 ", line segment %" PRId64 ", look-up %" PRId64
                     "; stored values are memory and are not added\n",
                     W_RASTER, W_VECTOR, W_EVENT, W_DRAW, W_MADD, W_SEGMENT, W_LOOKUP);
        std::fprintf(out, "SUMS in vector operations: %-10s %16s %16s\n", "", "cacheable", "not cacheable");
        std::fprintf(out, "SUMS in vector operations: %-10s %16" PRId64 " %16" PRId64 "\n", "FIXED", sums[0][0],
                     sums[0][1]);
        std::fprintf(out, "SUMS in vector operations: %-10s %16" PRId64 " %16" PRId64 "\n", "PER PIXEL", sums[1][0],
                     sums[1][1]);
        if (total.fit_scalar_ops) {
            std::fprintf(out,
                         "spatial fit: %" PRId64 " estimated scalar operations (six per combined vector operation)\n",
                         total.fit_scalar_ops);
        }
        // A comparison requires a separate path walk, not an estimate from this reader's events.
        std::fprintf(out, "MEASURED SEGMENTS: SPACE %" PRId64 " PIXEL %" PRId64 " TOTAL %" PRId64 "\n",
                     total.segments_space, total.segments_pixel, total.segments_space + total.segments_pixel);
    }

}  // namespace bolt
