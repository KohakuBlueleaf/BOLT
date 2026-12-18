// The host side of the device walks: the run's numbering, starting lines' plans and locator grids as flat arrays
// (walk_arrays.hpp, start_lines.hpp) in one block beside the scene's inputs already on the device (walk_inputs.hpp),
// one copy to the device, the starting lines drawn there, a launch over all the cells' in-entries and one over each
// queue of their lines after, one copy back, and the walks put back by cell in each in-entry's own order.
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
        using dw::HostBlock;
        using dw::Layout;
        using dw::ms_since;
        using dw::PoolBlock;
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

        // A run's counts: its cells, in-entries, starting lines, entry pieces, lines' strata and fan triangles, and
        // locator grid cells (one more a cell).
        struct RunExtent {
            std::size_t cells = 0, entries = 0, lines = 0, pieces = 0, strata = 0, fan = 0, grid = 0;
        };

        // The counts of a run over `jobs` (each in-entry l_d^2 lines a stratum of its piece).
        RunExtent run_extent(const std::vector<DeviceWalkCell>& jobs, int l_d) {
            RunExtent x;
            x.cells = jobs.size();
            for (const DeviceWalkCell& job : jobs) {
                const FieldStarts& starts = *job.starts;
                const std::size_t K = static_cast<std::size_t>(job.geometry->K);
                x.entries += static_cast<std::size_t>(job.entries->in_count());
                x.pieces += job.entries->pieces.size();
                x.strata += starts.strata.size();
                x.fan += starts.fan.size();
                for (std::size_t p = 0; p + 1 < starts.strata_start.size(); ++p) {
                    x.lines += static_cast<std::size_t>(starts.strata_start[p + 1] - starts.strata_start[p]) *
                               static_cast<std::size_t>(l_d * l_d) * K * K;
                }
                for (const FaceGeometry& g : job.geometry->faces) {
                    x.grid += static_cast<std::size_t>(g.grid.nu * g.grid.nv);
                }
                x.grid += 1;
            }
            return x;
        }

        // A run's two blocks: the input block (the run's arrays, the cells' locator grids; the lines last, drawn on
        // the device, not copied), the output block (by line, by entry, the exits' count).
        struct RunBlocks {
            Layout in, out;
            std::size_t at_cells, at_cell_of, at_line_start, at_line_pieces, at_strata, at_fan, at_cell_start,
                at_cell_pieces, up_size, at_lines;
            std::size_t at_exits_after, at_landed, at_passes, at_blocks, at_ledgers, at_count;
            explicit RunBlocks(const RunExtent& x) {
                at_cells = in.place<dw::Cell>(x.cells);
                at_cell_of = in.place<int>(x.entries);
                at_line_start = in.place<int>(x.entries + 1);
                at_line_pieces = in.place<dw::LinePiece>(x.pieces);
                at_strata = in.place<dw::LineStratum>(x.strata);
                at_fan = in.place<dw::LineFan>(x.fan);
                at_cell_start = in.place<int>(x.grid);
                at_cell_pieces = in.place<int>(x.pieces);
                up_size = in.size;
                at_lines = in.place<dw::StartLine>(x.lines);
                at_exits_after = out.place<int>(x.lines);
                at_landed = out.place<dw::V3>(x.lines);
                at_passes = out.place<int>(x.lines);
                at_blocks = out.place<int>(x.lines);
                at_ledgers = out.place<dw::Ledger>(x.entries);
                at_count = out.place<unsigned long long>(1);
            }
        };

        // The first room of a run's queues (lines, a power of two: an eighth of the in-entries, 4096 at least) and of
        // its exits (two a line).
        std::size_t first_queue(std::size_t entries) {
            std::size_t capacity = 1;
            while (capacity < std::max<std::size_t>(entries / 8, 4096)) {
                capacity *= 2;
            }
            return capacity;
        }
        std::size_t first_exits(std::size_t lines) {
            return 2 * lines + 1024;
        }

        // The launches of the walks put on the stream ahead of the one the host has seen end (the one running and the
        // next ones), so that the device does not wait for the host between them: of the scheduling only, not of the
        // results.
        constexpr int LAUNCHES_AHEAD = 3;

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
            const std::size_t n_pieces = static_cast<std::size_t>(piece_first.back());
            RunExtent extent;
            extent.cells = nc;
            extent.entries = n_in;
            extent.lines = n_lines;
            extent.pieces = n_pieces;
            extent.strata = static_cast<std::size_t>(strata_first.back());
            extent.fan = static_cast<std::size_t>(fan_first.back());
            extent.grid = static_cast<std::size_t>(grid_first.back());
            const RunBlocks blocks(extent);
            const Layout& in = blocks.in;
            const Layout& out = blocks.out;
            const std::size_t at_cells = blocks.at_cells, at_cell_of = blocks.at_cell_of,
                              at_line_start = blocks.at_line_start, at_line_pieces = blocks.at_line_pieces,
                              at_strata = blocks.at_strata, at_fan = blocks.at_fan,
                              at_cell_start = blocks.at_cell_start, at_cell_pieces = blocks.at_cell_pieces,
                              up_size = blocks.up_size, at_lines = blocks.at_lines;
            const Real prepare_arrays_ms = ms_since(t_prepare);
            nvtxRangePop();

            // The run's stream, and its device memory from the kept pool (reserve_device_walks set it aside before
            // the runs), given back on the stream.
            const auto t_device = Clock::now();
            cudaStream_t stream = nullptr;
            check(cudaStreamCreate(&stream), "cudaStreamCreate");
            struct StreamOwner {
                cudaStream_t s;
                ~StreamOwner() { cudaStreamDestroy(s); }
            } stream_owner{stream};
            dw::kept_pool();
            HostBlock host_in;
            PoolBlock dev_in(stream), dev_out(stream), dev_exits(stream);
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
            Timer upload, draw, walk;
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
            run.exit_count = reinterpret_cast<unsigned long long*>(dev_out.data + blocks.at_count);
            run.exits_after = reinterpret_cast<int*>(dev_out.data + blocks.at_exits_after);
            run.landed_after = reinterpret_cast<dw::V3*>(dev_out.data + blocks.at_landed);
            run.passes_after = reinterpret_cast<int*>(dev_out.data + blocks.at_passes);
            run.blocks_after = reinterpret_cast<int*>(dev_out.data + blocks.at_blocks);
            run.ledgers = reinterpret_cast<dw::Ledger*>(dev_out.data + blocks.at_ledgers);
            // The walks: the first launch walks every in-entry, a thread each; a line its thread's stack has no room
            // for goes to the next launch's queue, and a walk still going after HAND_ON_TURNS turns of its loop is
            // handed on to the next launch as it stands (its ledger's weights added to in the same order: the
            // results do not change, only which thread and launch walks what). Each launch after walks the walks the
            // one before handed on and the lines it queued, a thread each, their warps spread over the launch's: the
            // long walks packed in full warps on all the SMs.
            // The launches are put on the stream LAUNCHES_AHEAD ahead of the one the host has seen end, each as wide
            // as its works can be and reading their count from the state of the one before (two states, two queues
            // and two rooms of handed walks and their lines, by turns); the host reads each launch's state when it ends
            // and stops when a launch queued and handed on nothing. A launch is full when a line finds no room in the
            // queue or the exits: a thread running then parks what it holds (PARK_ROOM lines at most, of
            // `resident_threads` threads at most), a thread not begun keeps its work, the launches after it walk
            // nothing, and the host grows the full room twice as large and gives the next launch the handed and kept
            // walks and the queued and parked lines: nothing is walked twice or lost. The queue starts with room for a
            // line an eighth of the in-entries, the handed walks as many (a walk that finds their room full goes on),
            // the exits with two a line.
            const int resident_threads = structures.resident_threads();
            const unsigned int park_capacity = static_cast<unsigned int>(resident_threads) * dw::PARK_ROOM;
            PoolBlock dev_state(stream), dev_parked(stream), dev_skipped(stream), queue_a(stream), queue_b(stream),
                handed_a(stream), handed_b(stream), lines_a(stream), lines_b(stream);
            PoolBlock* const queues[2] = {&queue_a, &queue_b};
            PoolBlock* const handed[2] = {&handed_a, &handed_b};
            PoolBlock* const handed_lines[2] = {&lines_a, &lines_b};
            dev_state.allocate(2 * sizeof(dw::WalkState));
            dev_parked.allocate(park_capacity * sizeof(dw::Item));
            std::size_t queue_capacity = first_queue(n_in);
            const std::size_t handed_capacity = first_queue(n_in), lines_capacity = dw::HANDED_LINES * handed_capacity;
            dw::WalkState* const states = reinterpret_cast<dw::WalkState*>(dev_state.data);
            run.parked = reinterpret_cast<dw::Item*>(dev_parked.data);
            run.park_capacity = park_capacity;
            run.handed_capacity = static_cast<unsigned int>(handed_capacity);
            run.handed_lines_capacity = static_cast<unsigned int>(lines_capacity);
            // The most memory of the device the call holds at once.
            std::size_t peak = 0;
            const auto held = [&](std::size_t besides) {
                peak = std::max(peak, dev_in.size + dev_out.size + dev_exits.size + dev_state.size + dev_parked.size +
                                          dev_skipped.size + queue_a.size + queue_b.size + handed_a.size +
                                          handed_b.size + lines_a.size + lines_b.size + besides);
            };
            // The exits' room: `made` of `capacity` written.
            unsigned long long made = 0;
            std::size_t capacity = 0;
            Real alloc_ms = 0.0;
            const auto grow = [&](std::size_t want) {
                if (want <= capacity) {
                    return;
                }
                const auto t_alloc = Clock::now();
                PoolBlock larger(stream);
                larger.allocate(want * sizeof(dw::Exit));
                held(larger.size);
                if (made > 0) {
                    check(cudaMemcpyAsync(larger.data, dev_exits.data,
                                          static_cast<std::size_t>(made) * sizeof(dw::Exit), cudaMemcpyDeviceToDevice,
                                          stream),
                          "copy on the device");
                }
                std::swap(larger.data, dev_exits.data);
                std::swap(larger.size, dev_exits.size);
                capacity = want;
                alloc_ms += ms_since(t_alloc);
            };
            // A block of at least `bytes`, its content not kept.
            const auto at_least = [&](PoolBlock& b, std::size_t bytes) {
                if (b.size < bytes) {
                    b.allocate(bytes);
                }
            };
            // The launches' parameters: the launch of parity p (slot p) reads states[1 - p], queues[1 - p] and
            // handed[1 - p] (their lines in handed_lines[1 - p]) and writes states[p], queues[p] and handed[p]; slot 2
            // a launch of parity `p` whose works the host gives (`given` of which `given_handed` handed walks of
            // `given_lines` lines; the first reads the in-entries).
            const auto set_launches = [&](int p, std::size_t given, std::size_t given_handed, std::size_t given_lines,
                                          bool first) {
                const std::size_t widest = std::max(given, queue_capacity + handed_capacity);
                for (int k = 0; k < 2; ++k) {
                    const std::size_t read = k == 1 - p && !first ? given - given_handed : 0;
                    at_least(*queues[k], std::max(queue_capacity, read) * sizeof(dw::Item));
                    at_least(*handed[k], std::max(handed_capacity, k == 1 - p ? given_handed : 0) * sizeof(dw::Handed));
                    at_least(*handed_lines[k],
                             std::max(lines_capacity, k == 1 - p ? given_lines : 0) * sizeof(dw::Pending));
                }
                at_least(dev_skipped, widest * sizeof(int));
                held(0);
                run.exits = reinterpret_cast<dw::Exit*>(dev_exits.data);
                run.exit_capacity = capacity;
                run.queue_capacity = queue_capacity;
                run.skipped = reinterpret_cast<int*>(dev_skipped.data);
                for (int k = 0; k < WalkStructures::WALK_SLOTS; ++k) {
                    const int q = k < 2 ? k : p;
                    dw::Run r = run;
                    r.state = states + q;
                    r.before = k < 2 ? states + (1 - q) : nullptr;
                    r.works = k < 2 ? 0 : static_cast<int>(given);
                    r.handed = k < 2 ? 0 : static_cast<int>(given_handed);
                    r.queue_in = k == 2 && first ? nullptr : reinterpret_cast<const dw::Item*>(queues[1 - q]->data);
                    r.queue_out = reinterpret_cast<dw::Item*>(queues[q]->data);
                    r.handed_in = reinterpret_cast<const dw::Handed*>(handed[1 - q]->data);
                    r.handed_out = reinterpret_cast<dw::Handed*>(handed[q]->data);
                    r.handed_lines_in = reinterpret_cast<const dw::Pending*>(handed_lines[1 - q]->data);
                    r.handed_lines_out = reinterpret_cast<dw::Pending*>(handed_lines[q]->data);
                    structures.set_walks(r, k, stream);
                }
            };
            // The host's page-locked copies of the launches' states, and an event at each launch's end, by turns.
            dw::PinnedBlock seen_states;
            seen_states.allocate(LAUNCHES_AHEAD * sizeof(dw::WalkState));
            dw::WalkState* const seen_state = reinterpret_cast<dw::WalkState*>(seen_states.data);
            const dw::Events ends(LAUNCHES_AHEAD);
            grow(first_exits(n_lines));
            {
                const auto t_alloc = Clock::now();
                set_launches(0, n_in, 0, 0, true);
                alloc_ms += ms_since(t_alloc);
            }
            // The input block up and the starting lines drawn, put on the stream once the host has made the
            // launches ready: the launches follow them on the device with no wait for the host.
            check(cudaEventRecord(upload.begin, stream), "cudaEventRecord");
            check(cudaMemcpyAsync(dev_in.data, host_in.data, up_size, cudaMemcpyHostToDevice, stream),
                  "copy to the device");
            check(cudaEventRecord(upload.end, stream), "cudaEventRecord");
            // The starting lines, drawn on the device.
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

            // The lines' counts and the ledgers are sums the threads add to.
            check(cudaMemsetAsync(dev_out.data, 0, out.size, stream), "cudaMemset");
            check(cudaEventRecord(walk.begin, stream), "cudaEventRecord");
            int launches = 1;
            unsigned long long queued_most = 0;
            // Launches put on the stream (`issued`, the next of parity issued % 2) and read by the host (`seen`); the
            // works of the launch `seen` (of them handed walks, of `works_lines` lines), and whether the next put is
            // one the host gives.
            long issued = 0, seen = 0;
            std::size_t works = n_in, works_handed = 0, works_lines = 0;
            bool given = true, first = true, done = false;
            while (!done) {
                while (issued < seen + LAUNCHES_AHEAD) {
                    const int p = static_cast<int>(issued % 2);
                    check(cudaMemsetAsync(states + p, 0, sizeof(dw::WalkState), stream), "cudaMemset");
                    structures.launch_walks(given ? 2 : p,
                                            static_cast<int>(given ? works : queue_capacity + handed_capacity), stream);
                    check(cudaGetLastError(), "the walks' launch");
                    const std::size_t at = static_cast<std::size_t>(issued % LAUNCHES_AHEAD);
                    check(cudaMemcpyAsync(seen_state + at, states + p, sizeof(dw::WalkState), cudaMemcpyDeviceToHost,
                                          stream),
                          "copy from the device");
                    check(cudaEventRecord(ends[at], stream), "cudaEventRecord");
                    given = false;
                    ++issued;
                }
                const std::size_t at = static_cast<std::size_t>(seen % LAUNCHES_AHEAD);
                check(cudaEventSynchronize(ends[at]), "the walks");
                const dw::WalkState state = seen_state[at];
                const int pf = static_cast<int>(seen % 2);
                ++seen;
                if (state.parked > park_capacity) {
                    throw std::runtime_error(
                        "the walks parked more lines than the room of the threads running at once");
                }
                queued_most = std::max(queued_most, state.queued);
                const std::size_t put = std::min<std::size_t>(state.queued, queue_capacity);
                const std::size_t put_handed = std::min<std::size_t>(state.handed, handed_capacity);
                const std::size_t put_lines = std::min<std::size_t>(state.handed_lines, lines_capacity);
                if (state.full == 0) {
                    // The next launch's works: the handed walks and the queued lines.
                    works = put + put_handed;
                    works_handed = put_handed;
                    works_lines = put_lines;
                    first = false;
                    if (works == 0) {
                        done = true;
                    } else {
                        ++launches;
                    }
                    continue;
                }
                // Full: the launches after it stopped; every exit below the room written; the handed and kept walks,
                // and the queued, parked and kept lines, the next launch's works.
                const auto t_alloc = Clock::now();
                unsigned long long count = 0;
                check(cudaMemcpyAsync(&count, run.exit_count, sizeof count, cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                std::vector<dw::Item> items(put + state.parked);
                std::vector<dw::Handed> walks(put_handed), was_handed(works_handed);
                std::vector<dw::Pending> lines(put_lines), was_lines(works_lines);
                std::vector<int> skipped(state.skipped);
                check(cudaMemcpyAsync(items.data(), queues[pf]->data, put * sizeof(dw::Item), cudaMemcpyDeviceToHost,
                                      stream),
                      "copy from the device");
                check(cudaMemcpyAsync(items.data() + put, dev_parked.data, state.parked * sizeof(dw::Item),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(walks.data(), handed[pf]->data, put_handed * sizeof(dw::Handed),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(lines.data(), handed_lines[pf]->data, put_lines * sizeof(dw::Pending),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(skipped.data(), dev_skipped.data, skipped.size() * sizeof(int),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                std::vector<dw::Item> was;
                if (!first) {
                    was.resize(works - works_handed);
                    check(cudaMemcpyAsync(was.data(), queues[1 - pf]->data, was.size() * sizeof(dw::Item),
                                          cudaMemcpyDeviceToHost, stream),
                          "copy from the device");
                }
                check(cudaMemcpyAsync(was_handed.data(), handed[1 - pf]->data, works_handed * sizeof(dw::Handed),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(was_lines.data(), handed_lines[1 - pf]->data, works_lines * sizeof(dw::Pending),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaStreamSynchronize(stream), "the queue");
                made = std::min<unsigned long long>(count, capacity);
                for (const int w : skipped) {
                    const std::size_t k = static_cast<std::size_t>(w);
                    if (first) {
                        const int start = line_start[k];
                        items.push_back(dw::Item{dw::Pending{}, w, start, line_start[k + 1] - start, 0});
                    } else if (k < works_handed) {
                        // A walk kept, its lines put after the handed ones.
                        dw::Handed h = was_handed[k];
                        const auto from = was_lines.begin() + h.first;
                        h.first = static_cast<int>(lines.size());
                        lines.insert(lines.end(), from, from + h.top);
                        walks.push_back(h);
                    } else {
                        items.push_back(was[k - works_handed]);
                    }
                }
                if (state.full & dw::FULL_QUEUE) {
                    queue_capacity *= 2;
                }
                if (state.full & dw::FULL_EXITS) {
                    grow(2 * capacity);
                }
                // The next launch, of parity p, reads queues[1 - p] and handed[1 - p].
                const int p = static_cast<int>(issued % 2);
                works = walks.size() + items.size();
                works_handed = walks.size();
                works_lines = lines.size();
                first = false;
                given = true;
                set_launches(p, works, works_handed, works_lines, false);
                check(cudaMemcpyAsync(queues[1 - p]->data, items.data(), items.size() * sizeof(dw::Item),
                                      cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaMemcpyAsync(handed[1 - p]->data, walks.data(), walks.size() * sizeof(dw::Handed),
                                      cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaMemcpyAsync(handed_lines[1 - p]->data, lines.data(), lines.size() * sizeof(dw::Pending),
                                      cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaMemcpyAsync(run.exit_count, &made, sizeof made, cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaStreamSynchronize(stream), "the walks' room");
                ++launches;
                seen = issued;
                alloc_ms += ms_since(t_alloc);
            }
            // The launches after the last one walked nothing; every exit below the room written, their count on the
            // device (a launch that found the room full was read above): the exits are put in order behind them on
            // the stream, and the work that follows behind that, the host not waiting.
            run.exits = reinterpret_cast<dw::Exit*>(dev_exits.data);
            held(dw::order_exits(run, n_lines, capacity, stream));
            check(cudaEventRecord(walk.end, stream), "cudaEventRecord");
            // The queues let go on the stream (their memory taken again only by work behind the walks).
            queue_a.release();
            queue_b.release();
            handed_a.release();
            handed_b.release();
            lines_a.release();
            lines_b.release();
            dev_parked.release();
            dev_skipped.release();
            const Real run_ms = ms_since(t_run);
            dw::WalkedRun walked;
            walked.jobs = &jobs;
            walked.stream = stream;
            walked.entry_first = std::move(entry_first);
            walked.line_start = std::move(line_start);
            walked.cell_of_entry = std::move(cell_of_entry);
            walked.entries = n_entries;
            walked.lines = n_lines;
            walked.run = run;
            walked.exits = reinterpret_cast<const dw::Exit*>(dev_exits.data);
            walked.exit_room = capacity;
            walked.made_count = run.exit_count;
            // The count on the host: read behind the exits' order (the device's work up to it put on the stream
            // without a wait), then waited for.
            check(cudaMemcpyAsync(seen_states.data, run.exit_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                                  stream),
                  "copy from the device");
            check(cudaStreamSynchronize(stream), "the walks");
            std::memcpy(&walked.made, seen_states.data, sizeof walked.made);
            walked.out = dev_out.data;
            walked.out_size = out.size;
            walked.held = dev_in.size + dev_out.size + dev_exits.size + dev_state.size;
            walked.peak = &peak;
            if (times) {
                times->prepare += prepare_arrays_ms + fill_ms;
                times->device += device_alloc_ms + alloc_ms + run_ms;
                times->allocate += device_alloc_ms + alloc_ms;
                times->launches = std::max(times->launches, launches);
                times->threads = n_entries;
                times->queued_most = std::max(times->queued_most, static_cast<long>(queued_most));
            }
            then(walked);
            // The device's times, once the walks have ended (the work behind them may not have waited).
            check(cudaEventSynchronize(walk.end), "the walks");
            if (times) {
                times->upload += upload.elapsed();
                times->lines += draw.elapsed();
                times->walk += walk.elapsed();
                times->device_bytes = std::max<long long>(times->device_bytes, static_cast<long long>(peak));
            }
        }


    }  // namespace

    namespace device_walk {

        std::vector<FieldWalks> download_walks(WalkedRun& w, DeviceWalkTimes* times) {
            const std::vector<int>& entry_first = w.entry_first;
            const std::vector<int>& line_start = w.line_start;
            const std::vector<int>& cell_of_entry = w.cell_of_entry;
            const long n_cells = static_cast<long>(w.jobs->size());
            // The exits' count, the walks waited for.
            unsigned long long made = 0;
            check(cudaMemcpyAsync(&made, w.made_count, sizeof made, cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            check(cudaStreamSynchronize(w.stream), "the walks");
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
            // The walks by cell, each entry's exits in their order.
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
            // written once).
            const long n_made = static_cast<long>(made);
#pragma omp parallel for schedule(static)
            for (long k = 0; k < n_made; ++k) {
                const Exit& x = exits[k];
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

    WalkRoom reserve_device_walks(const std::vector<DeviceWalkCell>& cells, const WalkStructures& structures,
                                  const FieldBuildCounts& counts) {
        const auto t0 = Clock::now();
        const RunExtent x = run_extent(cells, counts.l_d);
        const RunBlocks blocks(x);
        const std::size_t exits = first_exits(x.lines),
                          parked = static_cast<std::size_t>(structures.resident_threads()) * dw::PARK_ROOM;
        // The run's blocks as it takes them, each rounded up to 64 KiB (room for the pool's alignment of a block): its
        // input and output blocks, its exits' first room, its two states, parked lines, skipped works, its two queues,
        // its two rooms of handed walks and of their lines, and the exits' order.
        const std::size_t sizes[] = {blocks.in.size,
                                     blocks.out.size,
                                     exits * sizeof(dw::Exit),
                                     2 * sizeof(dw::WalkState),
                                     parked * sizeof(dw::Item),
                                     std::max(x.entries, 2 * first_queue(x.entries)) * sizeof(int),
                                     first_queue(x.entries) * sizeof(dw::Item),
                                     first_queue(x.entries) * sizeof(dw::Item),
                                     first_queue(x.entries) * sizeof(dw::Handed),
                                     first_queue(x.entries) * sizeof(dw::Handed),
                                     dw::HANDED_LINES * first_queue(x.entries) * sizeof(dw::Pending),
                                     dw::HANDED_LINES * first_queue(x.entries) * sizeof(dw::Pending),
                                     dw::order_bytes(x.entries, x.lines, exits)};
        constexpr std::size_t GRANULE = std::size_t{64} << 10;
        WalkRoom room;
        for (const std::size_t b : sizes) {
            room.bytes += (b + GRANULE - 1) / GRANULE * GRANULE;
        }
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        dw::kept_pool();
        {
            PoolBlock all(stream);
            all.allocate(room.bytes);
        }
        check(cudaStreamSynchronize(stream), "the walks' room");
        check(cudaStreamDestroy(stream), "cudaStreamDestroy");
        room.ms = ms_since(t0);
        return room;
    }

}  // namespace bolt
