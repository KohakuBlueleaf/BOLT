// The whole chain on a bound arrangement, for the programs that show a kind of cell in
// a scene (apps/frontend/<kind>/render_*.cpp): the lamp side, the solve, the
// differences and the read at e = 0, at the default e and at e = infinity, each against
// a truth picture, by blocks with standard errors; the pictures are written under out/.
#pragma once

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/io/npy.hpp"

namespace chain_run {

    using namespace bolt;

    // Every count of the run is an argument; the values not given are these, and the
    // first line of a program prints them all.
    struct Options {
        // The default e (the back end has none: the read's first run-through decides).
        Real e = 0.02;
        // The read's lattices of lines and of points of a source, the samples of a
        // pixel, the samples of the truth.
        int g = 4, gd = 4, samples = 16, truth = 64;
        // The lamp side's lines and direction side; the cuts of every walk.
        int lines = 400000, d = 8, events = 128, steps = 1024;
        // 1: the sources that have both forms are carried by their field form (the lamp
        // end's field_sources); 0: by their rays.
        int field_sources = 0;
        // The cells' bins and the assembly's lattices.
        int n = 6, K = 4, hm = 4, q = 4, s = 8;
        std::vector<std::string> positional;
    };

    inline Options parse(int argc, char** argv) {
        Options o;
        std::map<std::string, std::string> keys;
        for (int k = 1; k < argc; ++k) {
            const char* eq = std::strchr(argv[k], '=');
            if (eq) {
                keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] =
                    eq + 1;
            } else {
                o.positional.push_back(argv[k]);
            }
        }
        const auto get = [&](const char* name, int& value) {
            const auto it = keys.find(name);
            if (it != keys.end()) {
                value = std::atoi(it->second.c_str());
            }
        };
        const auto it = keys.find("e");
        if (it != keys.end()) {
            o.e = static_cast<Real>(std::atof(it->second.c_str()));
        }
        get("g", o.g);
        get("gd", o.gd);
        get("samples", o.samples);
        get("truth", o.truth);
        get("lines", o.lines);
        get("d", o.d);
        get("events", o.events);
        get("steps", o.steps);
        get("field_sources", o.field_sources);
        get("n", o.n);
        get("K", o.K);
        get("hm", o.hm);
        get("q", o.q);
        get("s", o.s);
        return o;
    }

    inline ArrangementCounts counts_of(const Options& o) {
        ArrangementCounts c;
        c.n = o.n;
        c.K = o.K;
        c.passage = {3, 3, 64, 1};
        c.handover_m = o.hm;
        c.table_q = o.q;
        c.table_s = o.s;
        return c;
    }

    inline void print_counts(const Options& o) {
        std::printf("counts: e %g, g %d, gd %d, samples %d, truth %d, lamp lines %d "
                    "(d %d), n %d, K %d, assembly m %d q %d s %d, cuts %d events %d "
                    "steps, sources carried by %s\n",
                    static_cast<double>(o.e), o.g, o.gd, o.samples, o.truth, o.lines,
                    o.d, o.n, o.K, o.hm, o.q, o.s, o.events, o.steps,
                    o.field_sources ? "their field form" : "their rays");
    }

    inline Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0)
            .count();
    }

    inline Real sum3(Colour c) {
        return c.x + c.y + c.z;
    }

    inline WalkOptions walk_of(const Options& o, std::uint64_t stream) {
        WalkOptions w;
        w.max_events = o.events;
        w.max_steps = o.steps;
        w.stream = stream;
        return w;
    }

    // The rays-only truth of a bound arrangement.
    inline CarryPicture truth_of(const BoundArrangement& b, const Options& o) {
        const Carrier carrier(b.pointers());
        const auto t0 = std::chrono::steady_clock::now();
        const CarryPicture t =
            carry_render(carrier, b.camera, o.truth, walk_of(o, 7));
        std::printf("truth (the rays-only walk) %d spp: %.1f s\n", o.truth,
                    seconds_since(t0));
        return t;
    }

    // The root mean square of the 8 x 8 blocks' mean difference over the mean of the
    // truth, and the same for the noise alone (the blocks' standard errors): what is
    // left after the noise is the deviation.
    struct BlockRms {
        Real difference = 0.0, noise = 0.0;
    };

    inline BlockRms block_rms(const PictureData& a, const PictureData& b, int block) {
        Real mean_b = 0.0, sum_d2 = 0.0, sum_s2 = 0.0;
        const int pixels = a.width * a.height;
        for (int p = 0; p < pixels; ++p) {
            mean_b += (b.mean[3 * p] + b.mean[3 * p + 1] + b.mean[3 * p + 2]) / 3.0;
        }
        mean_b /= pixels;
        long blocks = 0;
        for (int by = 0; by + block <= a.height; by += block) {
            for (int bx = 0; bx + block <= a.width; bx += block) {
                Real d = 0.0, s2 = 0.0;
                for (int j = by; j < by + block; ++j) {
                    for (int i = bx; i < bx + block; ++i) {
                        const std::size_t p = static_cast<std::size_t>(3
                                * (j * a.width + i));
                        d += ((a.mean[p] + a.mean[p + 1] + a.mean[p + 2]) -
                              (b.mean[p] + b.mean[p + 1] + b.mean[p + 2])) / 3.0;
                        const Real ea = (a.error[p] + a.error[p + 1]
                                         + a.error[p + 2]) / 3.0;
                        const Real eb = (b.error[p] + b.error[p + 1]
                                         + b.error[p + 2]) / 3.0;
                        s2 += ea * ea + eb * eb;
                    }
                }
                const Real n = static_cast<Real>(block * block);
                sum_d2 += (d / n) * (d / n);
                sum_s2 += s2 / (n * n);
                ++blocks;
            }
        }
        return {std::sqrt(sum_d2 / blocks) / mean_b,
                std::sqrt(sum_s2 / blocks) / mean_b};
    }

    // The frame (backend/frame) on the bound arrangement: the lamp end, the loop and
    // the differences. The cells, the assembly and the operators are moved into the
    // result; the arrangement's camera stays with the arrangement.
    inline FrameResult solve_chain(BoundArrangement& b, const Options& o) {
        FrameCounts counts;
        counts.handover_m = o.hm;
        counts.table_q = o.q;
        counts.table_s = o.s;
        counts.builder = counts_of(o).passage;
        counts.solve.max_rounds = 400;
        LampCounts lc;
        lc.lines = o.lines;
        lc.direction_side = o.d;
        lc.max_events = o.events;
        lc.max_steps = o.steps;
        lc.stream = 1;
        lc.field_sources = o.field_sources != 0;
        FrameResult frame =
            run_frame_bound(std::move(b.cells), std::move(b.scene),
                            std::move(b.operators), counts, standard_stages(lc));
        const LampLedger& L = frame.products.get<LampLedger>(product::LAMP_LEDGER);
        const Real em = sum3(L.emitted);
        std::printf("lamp side: %ld lines, emitted %.4e: sink %.3f absorbed %.3f cut "
                    "%.3f lost %.3f S %.3f laid %.3f (closes to %+.1e)\n",
                    L.lines, em, sum3(L.sink) / em, sum3(L.absorbed) / em,
                    sum3(L.cut) / em, sum3(L.lost) / em, sum3(L.s_power()) / em,
                    sum3(L.laid_in) / em, sum3(L.out() - L.emitted) / em);
        const FieldSolution& solution = frame.solution();
        const FieldLedger& F = solution.ledger;
        const Real in = sum3(F.S + F.laid_in);
        const DifferenceReport& report =
            frame.products.get<DifferenceReport>(product::DIFFERENCES);
        std::printf("solve: %d rounds, coarse block %d, residual %+.2e of the put in "
                    "%.4e; sink %.3f absorbed or taken %.3f; differences: %ld entries "
                    "overfilled (%ld beyond noise), %ld unreadable\n",
                    solution.rounds, solution.coarse_block, sum3(F.residual) / in, in,
                    sum3(F.sink) / in, sum3(F.absorbed + F.taken) / in,
                    report.overfilled, report.beyond_noise, report.unreadable);
        return frame;
    }

    // One read of the solved field at e.
    inline ReadPicture read_at(const FrameResult& frame, const CarryCamera& camera,
                               Real e, const Options& o) {
        ReadInputs inputs;
        inputs.scene = &frame.scene();
        inputs.solution = &frame.solution();
        // The carrier of each cell's source light is the lamp end's: the read gets it.
        const auto& carriers = frame.products.get<std::vector<SourceCarrier>>(
            product::SOURCE_CARRIERS);
        for (const SourceCarrier c : carriers) {
            inputs.source_in_field.push_back(c == SourceCarrier::FIELD ? 1 : 0);
        }
        ReadOptions options;
        options.e = e;
        options.g = o.g;
        options.g_direct = o.gd;
        options.max_events = o.events;
        options.max_steps = o.steps;
        options.stream = 11;
        const Reader reader(frame.carrier(), inputs, options);
        return read_render(reader, camera, o.samples);
    }

    // The read at e = 0, the default e and infinity against `truth`; the pictures go to
    // out/NAME_{truth,e0,edefault,einf}. The cost table of the frame is printed after
    // them with the read of the default e as its read row.
    inline void read_chain(const FrameResult& frame, const CarryCamera& camera,
                           const CarryPicture& truth, const std::string& name,
                           const Options& o) {
        const int width = camera.width, height = camera.height;
        const std::vector<std::size_t> shape{static_cast<std::size_t>(height),
                                             static_cast<std::size_t>(width), 3};
        const std::string out = std::string(BOLT_OUT_DIR) + "/" + name;
        write_picture(out + "_truth", width, height, truth.mean);
        write_npy(out + "_truth_error.npy", truth.error, shape);
        std::printf("%-15s %7s %10s %9s %8s %16s %7s %9s %10s %9s\n", "read", "time s",
                    "dev", "dev/mean", "z (se)", "blocks > 3 se", "worst", "block rms",
                    "(noise)", "reads");
        const Real inf = std::numeric_limits<Real>::infinity();
        const std::pair<std::string, Real> reads[] = {
            {"e0", 0.0}, {"edefault", o.e}, {"einf", inf}};
        ReadCost cost;
        for (const auto& [tag, e] : reads) {
            const auto t0 = std::chrono::steady_clock::now();
            const ReadPicture picture = read_at(frame, camera, e, o);
            const Real t = seconds_since(t0);
            if (tag == "edefault") {
                cost.stats = picture.stats;
                cost.primary_lines = static_cast<long>(width) * height * o.samples;
                cost.seconds = t;
            }
            const PictureData a{width, height, picture.mean, picture.error};
            const PictureData ref{width, height, truth.mean, truth.error};
            const PictureComparison c = compare_pictures(a, ref, 8);
            const BlockRms rms = block_rms(a, ref, 8);
            char label[32];
            if (tag == "edefault") {
                std::snprintf(label, sizeof label, "e=%g", static_cast<double>(e));
            } else {
                std::snprintf(label, sizeof label, "%s", tag.c_str());
            }
            std::printf("%-15s %7.1f %+10.2e %+8.3f%% %+8.2f %8d of %-5d %7.2f %8.3f%% "
                        "%8.3f%% %9ld\n",
                        label, t, c.deviation, 100.0 * c.relative, c.z, c.beyond3,
                        c.blocks, c.worst, 100.0 * rms.difference, 100.0 * rms.noise,
                        picture.stats.reads);
            write_picture(out + "_" + tag, width, height, picture.mean);
            write_npy(out + "_" + tag + "_error.npy", picture.error, shape);
        }
        std::printf("pictures under %s_*\n\ncost by stage (the read row: e = %g)\n",
                    out.c_str(), static_cast<double>(o.e));
        print_cost_table(stdout, frame, &cost);
    }

}  // namespace chain_run
