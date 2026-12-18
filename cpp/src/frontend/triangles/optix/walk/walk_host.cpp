// The host side of the device walks: the run's numbering, starting lines' plans and locator grids as flat arrays
// (walk_arrays.hpp, start_lines.hpp) in one block beside the scene's inputs already on the device (walk_inputs.hpp),
// one copy to the device, the starting lines drawn there, one launch over all the cells' in-entries, one copy back,
// and the walks put back by cell in each in-entry's own order.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/walk/device_walks.hpp"
#include "bolt/frontend/triangles/optix/walk/walk_inputs.hpp"
#include "bolt/frontend/triangles/optix/walk/walk_structures.hpp"
#include "../device_memory.hpp"
#include "resident_inputs.hpp"
#include "start_lines.hpp"
#include "walk_arrays.hpp"
#include "walked_run.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using dw::check;
        using dw::Clock;
        using dw::DeviceBlock;
        using dw::HostBlock;
        using dw::Layout;
        using dw::ms_since;
        using dw::Timer;

        dw::V2 v2(Vec2 a) {
            return {a.x, a.y};
        }

        template <class T> const T* on_device(char* base, std::size_t at) {
            return reinterpret_cast<const T*>(base + at);
        }

    }  // namespace

    Real device_start() {
        const auto t0 = std::chrono::steady_clock::now();
        check(cudaFree(nullptr), "the device's context");
        return std::chrono::duration<Real, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    DeviceFacts device_facts() {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        cudaDeviceProp p{};
        check(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
        return {p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.regsPerMultiprocessor, p.warpSize};
    }

    std::string device_walk_refusal(const RegionArrays& region) {
        if (region.bodies) {
            return "a glass body reaching a face";
        }
        return "";
    }

    namespace {

        // device_walk::walk_cells.
        void walk_run(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                      const WalkInputs& inputs, const FieldBuildCounts& counts, DeviceWalkTimes* times,
                      const std::function<void(dw::WalkedRun&)>& then) {
            nvtxRangePushA("prepare the arrays");
            const auto t_prepare = Clock::now();
            const dw::ResidentInputs& resident = inputs.arrays();
            const long n_cells = static_cast<long>(jobs.size());
            if (structures.cells() != jobs.size() || inputs.cells() != jobs.size()) {
                throw std::invalid_argument("device_walks: the structures are not of the run's cells");
            }
            for (std::size_t c = 0; c < jobs.size(); ++c) {
                if (structures.pieces(c) != jobs[c].region->pieces.size()) {
                    throw std::invalid_argument("device_walks: the structures are not of the run's cells");
                }
                const FieldStarts* starts = jobs[c].starts;
                if (!starts || starts->base.size() != jobs[c].entries->pieces.size()) {
                    throw std::invalid_argument("device_walks: the starting lines' plans are not one an entry piece");
                }
            }
            const int l_d = counts.l_d;
            // The run's numbering: cell c's in-entries from entry_first[c], its entry pieces from piece_first[c],
            // its strata and fan triangles from strata_first[c] and fan_first[c], its locator's grid cells from
            // grid_first[c].
            const std::size_t nc = static_cast<std::size_t>(n_cells);
            std::vector<int> entry_first(nc + 1, 0), piece_first(nc + 1, 0), strata_first(nc + 1, 0),
                fan_first(nc + 1, 0), grid_first(nc + 1, 0);
            for (std::size_t c = 0; c < nc; ++c) {
                const DeviceWalkCell& job = jobs[c];
                int grid_cells = 0;
                for (const FaceGeometry& g : job.geometry->faces) {
                    grid_cells += g.grid.nu * g.grid.nv;
                }
                entry_first[c + 1] = entry_first[c] + job.entries->in_count();
                piece_first[c + 1] = piece_first[c] + static_cast<int>(job.entries->pieces.size());
                strata_first[c + 1] = strata_first[c] + static_cast<int>(job.starts->strata.size());
                fan_first[c + 1] = fan_first[c] + static_cast<int>(job.starts->fan.size());
                grid_first[c + 1] = grid_first[c] + grid_cells + 1;
            }
            const int n_entries = entry_first.back();
            const std::size_t n_in = static_cast<std::size_t>(n_entries);
            // By in-entry its lines' count (l_d^2 a stratum of its piece) and its cell, then the counts summed.
            std::vector<int> line_start(n_in + 1, -1), cell_of_entry(n_in);
            line_start[0] = 0;
            bool foreign = false;
#pragma omp parallel for schedule(dynamic, 1) reduction(|| : foreign)
            for (long c = 0; c < n_cells; ++c) {
                const DeviceWalkCell& job = jobs[static_cast<std::size_t>(c)];
                const FieldStarts& starts = *job.starts;
                const int K = job.geometry->K, in_count = job.entries->in_count();
                for (std::size_t p = 0; p < job.entries->pieces.size(); ++p) {
                    const int n = (starts.strata_start[p + 1] - starts.strata_start[p]) * l_d * l_d;
                    const int first = job.entries->in_group[p].first;
                    for (int k = 0; k < K * K; ++k) {
                        if (first + k < 0 || first + k >= in_count) {
                            foreign = true;
                            continue;
                        }
                        const std::size_t e =
                            static_cast<std::size_t>(entry_first[static_cast<std::size_t>(c)] + first + k);
                        line_start[e + 1] = n;
                        cell_of_entry[e] = static_cast<int>(c);
                    }
                }
            }
            if (foreign) {
                throw std::invalid_argument("device_walks: an entry piece's in-entries are not the cell's");
            }
            for (std::size_t e = 0; e < n_in; ++e) {
                if (line_start[e + 1] < 0) {
                    throw std::invalid_argument("device_walks: an in-entry has no starting lines' plan");
                }
                line_start[e + 1] += line_start[e];
            }
            const std::size_t n_lines = static_cast<std::size_t>(line_start.back());
            // The input block: the run's arrays, the cells' locator grids; the lines last (drawn on the device, not
            // copied).
            const std::size_t n_pieces = static_cast<std::size_t>(piece_first.back());
            Layout in;
            const std::size_t at_cells = in.place<dw::Cell>(nc);
            const std::size_t at_cell_of = in.place<int>(n_in);
            const std::size_t at_line_start = in.place<int>(n_in + 1);
            const std::size_t at_line_pieces = in.place<dw::LinePiece>(n_pieces);
            const std::size_t at_strata = in.place<dw::LineStratum>(static_cast<std::size_t>(strata_first.back()));
            const std::size_t at_fan = in.place<dw::LineFan>(static_cast<std::size_t>(fan_first.back()));
            const std::size_t at_cell_start = in.place<int>(static_cast<std::size_t>(grid_first.back()));
            const std::size_t at_cell_pieces = in.place<int>(n_pieces);
            const std::size_t up_size = in.size;
            const std::size_t at_lines = in.place<dw::StartLine>(n_lines);
            // The output block: by line, by entry, the exits' count.
            Layout out;
            const std::size_t at_exits_after = out.place<int>(n_lines);
            const std::size_t at_landed = out.place<dw::V3>(n_lines);
            const std::size_t at_passes = out.place<int>(n_lines);
            const std::size_t at_blocks = out.place<int>(n_lines);
            const std::size_t at_ledgers = out.place<dw::Ledger>(n_in);
            const std::size_t at_count = out.place<unsigned long long>(1);
            const Real prepare_arrays_ms = ms_since(t_prepare);
            nvtxRangePop();

            const auto t_device = Clock::now();
            HostBlock host_in;
            DeviceBlock dev_in, dev_out, dev_exits;
            host_in.allocate(up_size);
            dev_in.allocate(in.size);
            dev_out.allocate(out.size);
            const Real device_alloc_ms = ms_since(t_device);

            // Fill the input block (the cells' device pointers point into the resident block and dev_in).
            nvtxRangePushA("fill the input block");
            const auto t_fill = Clock::now();
            dw::Cell* cells = reinterpret_cast<dw::Cell*>(host_in.data + at_cells);
            dw::LinePiece* line_pieces = reinterpret_cast<dw::LinePiece*>(host_in.data + at_line_pieces);
            dw::LineStratum* strata = reinterpret_cast<dw::LineStratum*>(host_in.data + at_strata);
            dw::LineFan* fan = reinterpret_cast<dw::LineFan*>(host_in.data + at_fan);
            std::memcpy(host_in.data + at_cell_of, cell_of_entry.data(), n_in * sizeof(int));
            std::memcpy(host_in.data + at_line_start, line_start.data(), (n_in + 1) * sizeof(int));
            std::vector<int> thread_first(nc + 1, 0);
            for (std::size_t c = 0; c < nc; ++c) {
                const int K = jobs[c].geometry->K;
                thread_first[c + 1] = thread_first[c] + static_cast<int>(jobs[c].entries->pieces.size()) * K * K;
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                const std::size_t cc = static_cast<std::size_t>(c);
                const DeviceWalkCell& job = jobs[cc];
                const CellGeometry& geometry = *job.geometry;
                const CellEntries& entries = *job.entries;
                const FieldStarts& starts = *job.starts;
                const int K = geometry.K;
                // The starting lines' plans: by entry piece, its stream's base, strata and fan (run-wide).
                for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                    const EntryPiece& pc = entries.pieces[p];
                    dw::LinePiece& d = line_pieces[static_cast<std::size_t>(piece_first[cc]) + p];
                    d.base = starts.base[p];
                    d.K = K;
                    d.face = pc.face;
                    d.line_face = resident.line_face_first[cc] + pc.face;
                    d.in_first = entry_first[cc] + entries.in_group[p].first;
                    d.strata_first = strata_first[cc] + starts.strata_start[p];
                    d.strata_count = starts.strata_start[p + 1] - starts.strata_start[p];
                    d.fan_first = fan_first[cc] + starts.fan_start[p];
                    d.fan_count = starts.fan_start[p + 1] - starts.fan_start[p];
                    d.thread_first = thread_first[cc] + static_cast<int>(p) * K * K;
                }
                for (std::size_t i = 0; i < starts.strata.size(); ++i) {
                    const StartStratum& t = starts.strata[i];
                    strata[static_cast<std::size_t>(strata_first[cc]) + i] = {v2(t.a), v2(t.b), v2(t.c), t.x, t.y,
                                                                              t.k,     t.each,  t.s,     t.of};
                }
                for (std::size_t i = 0; i < starts.fan.size(); ++i) {
                    const StartFan& f = starts.fan[i];
                    fan[static_cast<std::size_t>(fan_first[cc]) + i] = {v2(f.a), v2(f.b), v2(f.c), f.before, f.area};
                }
                // The locator: the entry pieces of each grid cell, in the entries' order (a counting sort).
                int* cell_start = reinterpret_cast<int*>(host_in.data + at_cell_start) + grid_first[cc];
                int* cell_pieces = reinterpret_cast<int*>(host_in.data + at_cell_pieces) + piece_first[cc];
                const int grid_cells = grid_first[cc + 1] - grid_first[cc] - 1;
                std::vector<int> face_first(geometry.faces.size()), grid_of(entries.pieces.size());
                int at = 0;
                for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
                    face_first[f] = at;
                    at += geometry.faces[f].grid.nu * geometry.faces[f].grid.nv;
                }
                std::fill(cell_start, cell_start + grid_cells + 1, 0);
                for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                    const EntryPiece& pc = entries.pieces[p];
                    const FaceGeometry& g = geometry.faces[static_cast<std::size_t>(pc.face)];
                    grid_of[p] = face_first[static_cast<std::size_t>(pc.face)] + pc.iu + g.grid.nu * pc.iv;
                    ++cell_start[grid_of[p] + 1];
                }
                for (int i = 0; i < grid_cells; ++i) {
                    cell_start[i + 1] += cell_start[i];
                }
                std::vector<int> next(cell_start, cell_start + grid_cells);
                for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                    cell_pieces[next[static_cast<std::size_t>(grid_of[p])]++] = static_cast<int>(p);
                }
                dw::Cell d = resident.cells[cc];
                d.cell_start =
                    on_device<int>(dev_in.data, at_cell_start + static_cast<std::size_t>(grid_first[cc]) * sizeof(int));
                d.cell_pieces = on_device<int>(dev_in.data, at_cell_pieces + static_cast<std::size_t>(piece_first[cc]) *
                                                                                 sizeof(int));
                cells[c] = d;
            }
            const Real fill_ms = ms_since(t_fill);
            nvtxRangePop();

            const auto t_run = Clock::now();
            cudaStream_t stream = nullptr;
            check(cudaStreamCreate(&stream), "cudaStreamCreate");
            struct StreamOwner {
                cudaStream_t s;
                ~StreamOwner() { cudaStreamDestroy(s); }
            } stream_owner{stream};
            Timer upload, walk;
            check(cudaEventRecord(upload.begin, stream), "cudaEventRecord");
            check(cudaMemcpyAsync(dev_in.data, host_in.data, up_size, cudaMemcpyHostToDevice, stream),
                  "copy to the device");
            check(cudaEventRecord(upload.end, stream), "cudaEventRecord");
            // The starting lines, drawn on the device.
            Timer draw;
            check(cudaEventRecord(draw.begin, stream), "cudaEventRecord");
            dw::LineDraw line_draw{};
            line_draw.pieces = on_device<dw::LinePiece>(dev_in.data, at_line_pieces);
            line_draw.piece_count = static_cast<int>(n_pieces);
            line_draw.threads = thread_first.back();
            line_draw.l_d = l_d;
            line_draw.strata = on_device<dw::LineStratum>(dev_in.data, at_strata);
            line_draw.fan = on_device<dw::LineFan>(dev_in.data, at_fan);
            line_draw.faces = resident.line_faces;
            line_draw.line_start = on_device<int>(dev_in.data, at_line_start);
            line_draw.lines = reinterpret_cast<dw::StartLine*>(dev_in.data + at_lines);
            dw::draw_start_lines(line_draw, stream);
            check(cudaGetLastError(), "the starting lines");
            check(cudaEventRecord(draw.end, stream), "cudaEventRecord");

            dw::Run run{};
            run.cells = on_device<dw::Cell>(dev_in.data, at_cells);
            run.cell_of_entry = on_device<int>(dev_in.data, at_cell_of);
            run.entries = n_entries;
            run.max_events = counts.max_events;
            run.cut_weight = numerics().builder_cut_weight;
            run.entry_settle = numerics().entry_settle;
            run.chain_budget = static_cast<int>(numerics().glass_chain_budget);
            run.bend_cosine = numerics().shading_bend_cosine;
            run.raise_fraction = numerics().shading_raise_fraction;
            run.raise_height = numerics().shading_raise_height;
            run.alpha_min = numerics().rough_alpha_min;
            run.textures = resident.textures;
            run.texels = resident.texels;
            run.srgb = resident.srgb;
            run.a1 = resident.tables[0];
            run.a5 = resident.tables[1];
            run.mean1 = resident.tables[2];
            run.mean5 = resident.tables[3];
            run.cumulative = resident.tables[4];
            run.total = resident.tables[5];
            run.lines = on_device<dw::StartLine>(dev_in.data, at_lines);
            run.line_start = on_device<int>(dev_in.data, at_line_start);
            run.exit_count = reinterpret_cast<unsigned long long*>(dev_out.data + at_count);
            run.exits_after = reinterpret_cast<int*>(dev_out.data + at_exits_after);
            run.landed_after = reinterpret_cast<dw::V3*>(dev_out.data + at_landed);
            run.passes_after = reinterpret_cast<int*>(dev_out.data + at_passes);
            run.blocks_after = reinterpret_cast<int*>(dev_out.data + at_blocks);
            run.ledgers = reinterpret_cast<dw::Ledger*>(dev_out.data + at_ledgers);
            // The walks in tiers. Tier 0 walks every in-entry with a thread's own stack of LOCAL_PENDING lines; an
            // in-entry whose walk outgrows its stack stops and is listed, and the next tier walks the listed ones again
            // from their start with a stack eight times deeper in the device's memory (`room` lines an in-entry), up to
            // the bound no walk exceeds: a line popped at its d-th event leaves at most C - 1 of its event's lines on
            // the stack at each of the d levels below it (C the most lines of weight above 0 an event makes), and its
            // own C children have d + 1 < max_events events (a line of max_events is cut, never pushed), so the stack
            // holds at most (C - 1) (max_events - 1) + 1 lines. A walk again writes all its in-entry's exits anew
            // (marked with its launch) and its ledger and lines' counts over the earlier ones; the exits of an earlier
            // launch of an in-entry walked again are left out at the unpack.
            const int most_lines = resident.most_lines;
            const int bound = (most_lines - 1) * (std::max(counts.max_events, 1) - 1) + 1;
            DeviceBlock dev_tiers, dev_stacks;
            const std::size_t n_e = static_cast<std::size_t>(n_entries);
            dev_tiers.allocate(sizeof(unsigned long long) + 2 * sizeof(unsigned int) + 4 * n_e * sizeof(int));
            unsigned long long* short_need = reinterpret_cast<unsigned long long*>(dev_tiers.data);
            unsigned int* overflowed = reinterpret_cast<unsigned int*>(dev_tiers.data + sizeof(unsigned long long));
            unsigned int* shorted = overflowed + 1;
            int* lists = reinterpret_cast<int*>(dev_tiers.data + sizeof(unsigned long long) + 2 * sizeof(unsigned int));
            int* overflow_lists[2] = {lists, lists + n_e};
            int* short_list = lists + 2 * n_e;
            int* again_list = lists + 3 * n_e;
            std::vector<int> launch_of(n_e, 0), listed;
            std::size_t walked_again = 0;
            run.overflowed = overflowed;
            run.shorted = shorted;
            run.short_need = short_need;
            run.short_list = short_list;
            run.tier = 0;
            run.launch = 0;
            run.walked = n_entries;
            run.room = dw::LOCAL_PENDING;
            run.list = nullptr;
            run.stacks = nullptr;
            run.overflow = overflow_lists[0];
            // The most memory of the device the call holds at once.
            std::size_t peak = 0;
            const auto held = [&](std::size_t besides) {
                peak = std::max(peak, dev_in.size + dev_out.size + dev_exits.size + dev_tiers.size + dev_stacks.size +
                                          besides);
            };
            // The exits' room: `made` of `capacity` written. Tier 0 starts with two exits a line, a later tier adds one
            // a line its stacks hold; an in-entry whose exits did not all fit is walked again, alone, once the room
            // holds the exits it needs (the in-entries that fitted keep theirs).
            unsigned long long made = 0;
            std::size_t capacity = 0;
            Real alloc_ms = 0.0;
            const auto grow = [&](std::size_t want) {
                if (want <= capacity) {
                    return;
                }
                const auto t_alloc = Clock::now();
                DeviceBlock larger;
                larger.allocate(want * sizeof(dw::Exit));
                held(larger.size);
                if (made > 0) {
                    check(cudaMemcpyAsync(larger.data, dev_exits.data,
                                          static_cast<std::size_t>(made) * sizeof(dw::Exit), cudaMemcpyDeviceToDevice,
                                          stream),
                          "copy on the device");
                    check(cudaStreamSynchronize(stream), "the exits' room");
                }
                std::swap(larger.data, dev_exits.data);
                std::swap(larger.size, dev_exits.size);
                capacity = want;
                alloc_ms += ms_since(t_alloc);
            };
            grow(2 * n_lines + 1024);
            held(0);
            check(cudaMemsetAsync(run.exit_count, 0, sizeof(unsigned long long), stream), "cudaMemset");
            check(cudaEventRecord(walk.begin, stream), "cudaEventRecord");
            // One launch of the run as it stands: the exits made, the in-entries listed for the next tier and those
            // short of room.
            struct Counts {
                unsigned long long need;
                unsigned int overflowed, shorted;
            };
            unsigned long long tier_made = 0;
            const auto walk_once = [&](bool fresh_overflow) {
                run.exits = reinterpret_cast<dw::Exit*>(dev_exits.data);
                run.exit_capacity = capacity;
                // The short in-entries counted anew; the tier's overflowing ones kept over its launches again.
                check(cudaMemsetAsync(short_need, 0, sizeof(unsigned long long), stream), "cudaMemset");
                check(cudaMemsetAsync(shorted, 0, sizeof(unsigned int), stream), "cudaMemset");
                if (fresh_overflow) {
                    check(cudaMemsetAsync(overflowed, 0, sizeof(unsigned int), stream), "cudaMemset");
                }
                structures.launch_walks(run, stream);
                check(cudaGetLastError(), "the walks' launch");
                Counts k{};
                check(cudaMemcpyAsync(&tier_made, run.exit_count, sizeof tier_made, cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(&k, dev_tiers.data, sizeof k, cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaStreamSynchronize(stream), "the walks");
                return k;
            };
            for (;;) {
                Counts k = walk_once(true);
                while (k.shorted > 0) {
                    // Short of room: every place up to the capacity written; the short in-entries again, alone, past
                    // them.
                    made = capacity;
                    listed.resize(k.shorted);
                    check(cudaMemcpyAsync(listed.data(), short_list, k.shorted * sizeof(int), cudaMemcpyDeviceToHost,
                                          stream),
                          "copy from the device");
                    check(cudaStreamSynchronize(stream), "the short in-entries");
                    grow(capacity + static_cast<std::size_t>(k.need));
                    run.launch += 1;
                    for (const int e : listed) {
                        launch_of[static_cast<std::size_t>(e)] = run.launch;
                    }
                    check(cudaMemcpyAsync(again_list, listed.data(), k.shorted * sizeof(int), cudaMemcpyHostToDevice,
                                          stream),
                          "copy to the device");
                    check(cudaMemcpyAsync(run.exit_count, &made, sizeof made, cudaMemcpyHostToDevice, stream),
                          "copy to the device");
                    const int walked = run.walked;
                    const int* list = run.list;
                    run.walked = static_cast<int>(k.shorted);
                    run.list = again_list;
                    k = walk_once(false);
                    run.walked = walked;
                    run.list = list;
                }
                made = tier_made;
                if (k.overflowed == 0) {
                    break;
                }
                if (run.room >= bound) {
                    throw std::runtime_error(
                        "device_walks: an in-entry's walk outgrew the bound of its stack of pending "
                        "lines");
                }
                // The next tier: the listed in-entries, a deeper stack.
                listed.resize(k.overflowed);
                check(cudaMemcpyAsync(listed.data(), run.overflow, k.overflowed * sizeof(int), cudaMemcpyDeviceToHost,
                                      stream),
                      "copy from the device");
                check(cudaStreamSynchronize(stream), "the listed in-entries");
                // In the in-entries' order: neighbours, whose walks are alike, share a warp.
                std::sort(listed.begin(), listed.end());
                check(cudaMemcpyAsync(run.overflow, listed.data(), k.overflowed * sizeof(int), cudaMemcpyHostToDevice,
                                      stream),
                      "copy to the device");
                run.tier += 1;
                run.launch += 1;
                walked_again += listed.size();
                for (const int e : listed) {
                    launch_of[static_cast<std::size_t>(e)] = run.launch;
                }
                run.room = std::min(8 * run.room, bound);
                run.walked = static_cast<int>(k.overflowed);
                run.list = run.overflow;
                run.overflow = overflow_lists[run.tier % 2];
                const auto t_alloc = Clock::now();
                dev_stacks.allocate(static_cast<std::size_t>(run.walked) * static_cast<std::size_t>(run.room) *
                                    sizeof(dw::Pending));
                alloc_ms += ms_since(t_alloc);
                held(0);
                run.stacks = reinterpret_cast<dw::Pending*>(dev_stacks.data);
                // The tier's exits: room for as many as its stacks hold lines.
                grow(static_cast<std::size_t>(made) +
                     static_cast<std::size_t>(run.walked) * static_cast<std::size_t>(run.room));
            }
            check(cudaEventRecord(walk.end, stream), "cudaEventRecord");
            check(cudaEventRecord(walk.end, stream), "cudaEventRecord");
            check(cudaStreamSynchronize(stream), "the walks");
            const Real run_ms = ms_since(t_run);
            dw::WalkedRun walked;
            walked.jobs = &jobs;
            walked.stream = stream;
            walked.entry_first = std::move(entry_first);
            walked.line_start = std::move(line_start);
            walked.cell_of_entry = std::move(cell_of_entry);
            walked.launch_of = std::move(launch_of);
            walked.entries = n_entries;
            walked.lines = n_lines;
            walked.run = run;
            walked.exits = reinterpret_cast<const dw::Exit*>(dev_exits.data);
            walked.made = made;
            walked.out = dev_out.data;
            walked.out_size = out.size;
            walked.held = dev_in.size + dev_out.size + dev_exits.size + dev_tiers.size + dev_stacks.size;
            walked.peak = &peak;
            if (times) {
                times->prepare += prepare_arrays_ms + fill_ms;
                times->device += device_alloc_ms + alloc_ms + run_ms;
                times->allocate += device_alloc_ms + alloc_ms;
                times->upload += upload.elapsed();
                times->lines += draw.elapsed();
                times->walk += walk.elapsed();
                times->tiers = std::max(times->tiers, run.tier + 1);
                times->walked_again += static_cast<long>(walked_again);
            }
            then(walked);
            if (times) {
                times->device_bytes = std::max<long long>(times->device_bytes, static_cast<long long>(peak));
            }
        }


    }  // namespace

    namespace device_walk {

        std::vector<FieldWalks> download_walks(WalkedRun& w, DeviceWalkTimes* times) {
            const std::vector<int>& entry_first = w.entry_first;
            const std::vector<int>& line_start = w.line_start;
            const std::vector<int>& cell_of_entry = w.cell_of_entry;
            const std::vector<int>& launch_of = w.launch_of;
            const long n_cells = static_cast<long>(w.jobs->size());
            const unsigned long long made = w.made;
            const auto at_out = [&](const void* p) {
                return static_cast<std::size_t>(static_cast<const char*>(p) - w.out);
            };
            const auto t_alloc = Clock::now();
            HostBlock host_out, host_exits;
            host_out.allocate(w.out_size);
            host_exits.allocate(static_cast<std::size_t>(made) * sizeof(Exit));
            const Real alloc_ms = ms_since(t_alloc);
            const auto t_run = Clock::now();
            Timer download;
            check(cudaEventRecord(download.begin, w.stream), "cudaEventRecord");
            check(cudaMemcpyAsync(host_out.data, w.out, w.out_size, cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            check(cudaMemcpyAsync(host_exits.data, w.exits, static_cast<std::size_t>(made) * sizeof(Exit),
                                  cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            check(cudaEventRecord(download.end, w.stream), "cudaEventRecord");
            check(cudaStreamSynchronize(w.stream), "the copies back");
            const Real run_ms = ms_since(t_run);
            const std::size_t at_exits_after = at_out(w.run.exits_after), at_landed = at_out(w.run.landed_after),
                              at_passes = at_out(w.run.passes_after), at_blocks = at_out(w.run.blocks_after),
                              at_ledgers = at_out(w.run.ledgers);
            // The walks by cell, each entry's exits in the order its thread made them.
            nvtxRangePushA("unpack");
            const auto t_unpack = Clock::now();
            const int* exits_after = reinterpret_cast<const int*>(host_out.data + at_exits_after);
            const V3* landed = reinterpret_cast<const V3*>(host_out.data + at_landed);
            const int* passes = reinterpret_cast<const int*>(host_out.data + at_passes);
            const int* blocks = reinterpret_cast<const int*>(host_out.data + at_blocks);
            const Ledger* ledgers = reinterpret_cast<const Ledger*>(host_out.data + at_ledgers);
            const Exit* exits = reinterpret_cast<const Exit*>(host_exits.data);
            std::vector<FieldWalks> walks(static_cast<std::size_t>(n_cells));
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                FieldWalks& w = walks[static_cast<std::size_t>(c)];
                const int e0 = entry_first[static_cast<std::size_t>(c)],
                          e1 = entry_first[static_cast<std::size_t>(c) + 1];
                const std::size_t n = static_cast<std::size_t>(e1 - e0);
                const int l0 = line_start[static_cast<std::size_t>(e0)], l1 = line_start[static_cast<std::size_t>(e1)];
                w.line_start.resize(n + 1);
                w.exit_start.resize(n + 1);
                w.exit_start[0] = 0;
                for (std::size_t i = 0; i <= n; ++i) {
                    w.line_start[i] = line_start[static_cast<std::size_t>(e0) + i] - l0;
                    if (i < n) {
                        w.exit_start[i + 1] = w.exit_start[i] + ledgers[static_cast<std::size_t>(e0) + i].exits;
                    }
                }
                w.exits.resize(static_cast<std::size_t>(w.exit_start[n]));
                w.reach.resize(w.exits.size());
                w.exits_after.assign(exits_after + l0, exits_after + l1);
                w.landed_after.resize(static_cast<std::size_t>(l1 - l0));
                for (int li = l0; li < l1; ++li) {
                    const V3 x = landed[li];
                    w.landed_after[static_cast<std::size_t>(li - l0)] = {x.x, x.y, x.z};
                }
                w.passes_after.assign(passes + l0, passes + l1);
                w.blocks_after.assign(blocks + l0, blocks + l1);
                w.absorbed.resize(n);
                w.cut.resize(n);
                w.lost.resize(n);
                w.unresolved.resize(n);
                w.answers.resize(n);
                w.events.resize(n);
                w.draws.resize(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const Ledger& L = ledgers[static_cast<std::size_t>(e0) + i];
                    w.absorbed[i] = {L.absorbed.x, L.absorbed.y, L.absorbed.z};
                    w.cut[i] = {L.cut.x, L.cut.y, L.cut.z};
                    w.lost[i] = {L.lost.x, L.lost.y, L.lost.z};
                    w.unresolved[i] = {L.unresolved.x, L.unresolved.y, L.unresolved.z};
                    w.answers[i] = static_cast<long>(L.answers);
                    w.events[i] = static_cast<long>(L.events);
                    w.draws[i] = static_cast<long>(L.draws);
                }
            }
            // The exits to their places (a counting sort by entry and order: every place of an in-entry's last walk is
            // written once; an earlier launch's exits of an in-entry walked again are left out).
            const long n_made = static_cast<long>(made);
#pragma omp parallel for schedule(static)
            for (long k = 0; k < n_made; ++k) {
                const Exit& x = exits[k];
                if (x.launch != launch_of[static_cast<std::size_t>(x.entry)]) {
                    continue;
                }
                const std::size_t c = static_cast<std::size_t>(cell_of_entry[static_cast<std::size_t>(x.entry)]);
                FieldWalks& w = walks[c];
                const std::size_t i = static_cast<std::size_t>(x.entry - entry_first[c]);
                const std::size_t at = static_cast<std::size_t>(w.exit_start[i] + x.seq);
                BuiltExit& b = w.exits[at];
                b.out = x.out;
                b.face = x.face;
                b.st = {x.st.x, x.st.y};
                b.direction = {x.direction.x, x.direction.y, x.direction.z};
                b.weight = {x.weight.x, x.weight.y, x.weight.z};
                b.start = x.start;
                b.key = x.key;
                b.field_law = x.field_law != 0;
                w.reach[at] = x.reach;
            }
            const Real unpack_ms = ms_since(t_unpack);
            nvtxRangePop();
            if (times) {
                times->device += alloc_ms + run_ms;
                times->allocate += alloc_ms;
                times->unpack += unpack_ms;
                times->download += download.elapsed();
                for (const FieldWalks& fw : walks) {
                    times->exits += static_cast<long>(fw.exits.size());
                }
            }
            return walks;
        }

        void walk_cells(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                        const WalkInputs& inputs, const FieldBuildCounts& counts, DeviceWalkTimes* times,
                        const std::function<void(WalkedRun&)>& then) {
            walk_run(jobs, structures, inputs, counts, times, then);
        }

    }  // namespace device_walk

    std::vector<FieldWalks> device_walks(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                                         const WalkInputs& inputs, const FieldBuildCounts& counts,
                                         DeviceWalkTimes* times) {
        std::vector<FieldWalks> walks;
        dw::walk_cells(jobs, structures, inputs, counts, times,
                       [&](dw::WalkedRun& w) { walks = dw::download_walks(w, times); });
        return walks;
    }

}  // namespace bolt
