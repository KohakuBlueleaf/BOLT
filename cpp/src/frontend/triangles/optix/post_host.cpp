// The host side of the field parts made on the device: the pieces' sub-cells and start grids (SubCells) and the
// run's numbering made before the walks, the post's arrays up after them, the pooled grids made here between the
// device's two passes (their sides down, their cuts and measures up), and the product, made on the device in the
// host's types, copied by cell into each cell's part.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bolt/frontend/triangles/optix/device_fields.hpp"
#include "bolt/unified/ray_share.hpp"
#include "device_memory.hpp"
#include "post_arrays.hpp"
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

        // The post's arrays the host makes before the walks: by cell its sub-cells, numbering and counts; by piece,
        // in-entry and out-entry (run-wide) what the device reads; the start grids' cuts.
        struct HostPost {
            std::vector<std::unique_ptr<SubCells>> sub;
            std::vector<dw::PostCell> cells;
            std::vector<dw::PostPiece> pieces;
            std::vector<int> in_piece, in_square, out_piece, out_square;
            std::vector<Real> start_cuts;
            long long tables = 0;
            int pooled = 0, own = 0;
        };

        HostPost host_post(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts) {
            HostPost h;
            const long n_cells = static_cast<long>(jobs.size());
            h.sub.resize(jobs.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                const DeviceWalkCell& job = jobs[static_cast<std::size_t>(c)];
                h.sub[static_cast<std::size_t>(c)] = std::make_unique<SubCells>(*job.geometry, *job.entries);
            }
            int piece_first = 0, out_first = 0, pooled_first = 0, own_first = 0, entry_first = 0, cut_first = 0;
            long long table_first = 0;
            std::vector<int> piece_job;
            for (long c = 0; c < n_cells; ++c) {
                const DeviceWalkCell& job = jobs[static_cast<std::size_t>(c)];
                const CellEntries& entries = *job.entries;
                const int faces = static_cast<int>(job.geometry->faces.size());
                const int slots = faces + 1, classes = 2 + faces;
                if (classes > dw::MAX_CLASSES) {
                    throw std::invalid_argument("device_fields: a cell has more faces than the device's tables hold");
                }
                const int n_pieces = static_cast<int>(entries.pieces.size());
                h.cells.push_back({piece_first, out_first, pooled_first, own_first, slots, classes});
                for (const EntryRef& r : entries.in_ref) {
                    h.in_piece.push_back(piece_first + r.piece);
                    h.in_square.push_back(r.square);
                }
                for (const EntryRef& r : entries.out_ref) {
                    h.out_piece.push_back(piece_first + r.piece);
                    h.out_square.push_back(r.square);
                }
                const int K = job.geometry->K;
                for (int p = 0; p < n_pieces; ++p) {
                    const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(p)];
                    const int first = entries.in_group[static_cast<std::size_t>(p)].first;
                    // The piece's strata: its in-entries' lines over l_d^2 (entry_lines).
                    const std::size_t strata = (*job.lines)[static_cast<std::size_t>(first)].size() /
                                               static_cast<std::size_t>(counts.l_d * counts.l_d);
                    const int side =
                        grid_side(static_cast<Real>(K) * K * static_cast<Real>(strata) * counts.l_d * counts.l_d, 4);
                    dw::PostPiece d{};
                    d.area = pc.area;
                    d.face = pc.face;
                    d.cell = static_cast<int>(c);
                    d.in_first = entry_first + first;
                    d.start_side = side;
                    d.start_cut = cut_first;
                    d.table_first = static_cast<int>(table_first);
                    h.pieces.push_back(d);
                    piece_job.push_back(p);
                    cut_first += 2 * (side - 1);
                    table_first += 4LL * side * side * classes;
                }
                piece_first += n_pieces;
                out_first += entries.out_count();
                entry_first += entries.in_count();
                pooled_first += n_pieces * slots;
                own_first += entries.out_count() * slots;
            }
            if (table_first > 2147483647LL) {
                throw std::invalid_argument("device_fields: the run's outcome tables outgrow an int's numbering");
            }
            h.tables = table_first;
            h.pooled = pooled_first;
            h.own = own_first;
            h.start_cuts.assign(static_cast<std::size_t>(cut_first), 0.0);
            const long n_pieces = static_cast<long>(h.pieces.size());
#pragma omp parallel for schedule(dynamic, 16)
            for (long q = 0; q < n_pieces; ++q) {
                dw::PostPiece& d = h.pieces[static_cast<std::size_t>(q)];
                const SubCells& sub = *h.sub[static_cast<std::size_t>(d.cell)];
                const int p = piece_job[static_cast<std::size_t>(q)];
                const Vec2 m = sub.median(p);
                d.median = {m.x, m.y};
                for (int k = 0; k < 4; ++k) {
                    d.quarter[k] = sub.quarters(p)[static_cast<std::size_t>(k)];
                }
                const PieceGrid& g = sub.grid(p, d.start_side);
                Real* cuts = h.start_cuts.data() + d.start_cut;
                for (int i = 0; i + 1 < d.start_side; ++i) {
                    cuts[i] = g.s_cut[static_cast<std::size_t>(i)];
                    cuts[d.start_side - 1 + i] = g.t_cut[static_cast<std::size_t>(i)];
                }
            }
            return h;
        }

        // The device's product lies as the host's types do (copied byte for byte).
        static_assert(sizeof(dw::ProductExit) == sizeof(BuiltExit) &&
                      offsetof(dw::ProductExit, out) == offsetof(BuiltExit, out) &&
                      offsetof(dw::ProductExit, face) == offsetof(BuiltExit, face) &&
                      offsetof(dw::ProductExit, st) == offsetof(BuiltExit, st) &&
                      offsetof(dw::ProductExit, direction) == offsetof(BuiltExit, direction) &&
                      offsetof(dw::ProductExit, weight) == offsetof(BuiltExit, weight) &&
                      offsetof(dw::ProductExit, start) == offsetof(BuiltExit, start) &&
                      offsetof(dw::ProductExit, key) == offsetof(BuiltExit, key) &&
                      offsetof(dw::ProductExit, field_law) == offsetof(BuiltExit, field_law));
        static_assert(sizeof(dw::ProductBeam) == sizeof(BeamStat) &&
                      offsetof(dw::ProductBeam, spread) == offsetof(BeamStat, spread));
        static_assert(sizeof(dw::V3) == sizeof(Colour) && sizeof(long) == sizeof(long long));

        template <class T> T* in_block(char* base, std::size_t at) {
            return reinterpret_cast<T*>(base + at);
        }

        template <class T> void put(char* block, std::size_t at, const std::vector<T>& v) {
            if (!v.empty()) {
                std::memcpy(block + at, v.data(), v.size() * sizeof(T));
            }
        }

    }  // namespace

    std::vector<BuiltFieldPart> device_fields(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts,
                                              DeviceWalkTimes* times, DeviceFieldTimes* field_times,
                                              std::vector<FieldWalks>* walks) {
        DeviceFieldTimes ft;
        nvtxRangePushA("post: host arrays");
        auto t0 = Clock::now();
        HostPost h = host_post(jobs, counts);
        ft.host_arrays = ms_since(t0);
        nvtxRangePop();
        const int n_pieces = static_cast<int>(h.pieces.size());
        std::vector<BuiltFieldPart> built(jobs.size());
        dw::walk_cells(jobs, counts, times, [&](dw::WalkedRun& w) {
            const cudaStream_t stream = w.stream;
            ft.walk_device_bytes = static_cast<long long>(*w.peak);
            const int n_entries = w.entries;
            const std::size_t n_e = static_cast<std::size_t>(n_entries);
            const auto sync = [&](const char* what) { check(cudaStreamSynchronize(stream), what); };
            // The post's input up, its work arrays zeroed.
            nvtxRangePushA("post: upload");
            t0 = Clock::now();
            Layout in;
            const std::size_t at_cells = in.place<dw::PostCell>(h.cells.size());
            const std::size_t at_pieces = in.place<dw::PostPiece>(h.pieces.size());
            const std::size_t at_in_piece = in.place<int>(n_e), at_in_square = in.place<int>(n_e);
            const std::size_t at_out_piece = in.place<int>(h.out_piece.size()),
                              at_out_square = in.place<int>(h.out_square.size());
            const std::size_t at_cuts = in.place<Real>(h.start_cuts.size());
            const std::size_t at_launch = in.place<int>(n_e);
            const std::size_t made = static_cast<std::size_t>(w.made);
            Layout work;
            const std::size_t at_exit_start = work.place<int>(n_e + 1);
            const std::size_t at_order = work.place<int>(made);
            const std::size_t at_tables = work.place<Real>(static_cast<std::size_t>(h.tables));
            const std::size_t at_fine = work.place<unsigned int>(4 * static_cast<std::size_t>(n_pieces));
            const std::size_t at_entry = work.place<dw::EntryProduct>(n_e);
            const std::size_t at_hand_start = work.place<int>(n_e + 1);
            const std::size_t n_pooled = static_cast<std::size_t>(h.pooled), n_own = static_cast<std::size_t>(h.own);
            const std::size_t at_psum = work.place<Real>(n_pooled), at_psq = work.place<Real>(n_pooled);
            const std::size_t at_side = work.place<int>(n_pooled);
            const std::size_t at_own_has = work.place<int>(n_own + 1), at_own_slot = work.place<int>(n_own + 1);
            const std::size_t scratch_bytes = dw::post_scan_bytes(std::max(n_entries, h.own));
            const std::size_t at_scratch = work.place<char>(scratch_bytes);
            HostBlock host_in;
            host_in.allocate(in.size);
            put(host_in.data, at_cells, h.cells);
            put(host_in.data, at_pieces, h.pieces);
            put(host_in.data, at_in_piece, h.in_piece);
            put(host_in.data, at_in_square, h.in_square);
            put(host_in.data, at_out_piece, h.out_piece);
            put(host_in.data, at_out_square, h.out_square);
            put(host_in.data, at_cuts, h.start_cuts);
            put(host_in.data, at_launch, w.launch_of);
            DeviceBlock dev_in, dev_work;
            dev_in.allocate(in.size);
            dev_work.allocate(work.size);
            check(cudaMemcpyAsync(dev_in.data, host_in.data, in.size, cudaMemcpyHostToDevice, stream),
                  "copy to the device");
            check(cudaMemsetAsync(dev_work.data, 0, work.size, stream), "cudaMemset");
            sync("the post's arrays");
            ft.upload = ms_since(t0);
            nvtxRangePop();
            char* const iw = dev_in.data;
            char* const ww = dev_work.data;
            dw::Post p{};
            p.cells = w.run.cells;
            p.cell_of_entry = w.run.cell_of_entry;
            p.entries = n_entries;
            p.line_count = static_cast<long long>(w.lines);
            p.lines = w.run.lines;
            p.line_start = w.run.line_start;
            p.exits_after = w.run.exits_after;
            p.landed_after = w.run.landed_after;
            p.passes_after = w.run.passes_after;
            p.blocks_after = w.run.blocks_after;
            p.ledgers = w.run.ledgers;
            p.made = w.exits;
            p.made_count = static_cast<long long>(w.made);
            p.launch_of = in_block<int>(iw, at_launch);
            p.post_cells = in_block<dw::PostCell>(iw, at_cells);
            p.cell_count = static_cast<int>(h.cells.size());
            p.pieces = in_block<dw::PostPiece>(iw, at_pieces);
            p.piece_count = n_pieces;
            p.in_piece = in_block<int>(iw, at_in_piece);
            p.in_square = in_block<int>(iw, at_in_square);
            p.out_piece = in_block<int>(iw, at_out_piece);
            p.out_square = in_block<int>(iw, at_out_square);
            p.start_cuts = in_block<Real>(iw, at_cuts);
            p.hand_on = counts.hand_on == HandOn::NONE ? 0 : counts.hand_on == HandOn::BOUND ? 1 : 2;
            p.exit_start = in_block<int>(ww, at_exit_start);
            p.order = in_block<int>(ww, at_order);
            p.tables = in_block<Real>(ww, at_tables);
            p.fine = in_block<unsigned int>(ww, at_fine);
            p.entry = in_block<dw::EntryProduct>(ww, at_entry);
            p.hand_start = in_block<int>(ww, at_hand_start);
            p.pooled_count = h.pooled;
            p.pooled_sum = in_block<Real>(ww, at_psum);
            p.pooled_square = in_block<Real>(ww, at_psq);
            p.side = in_block<int>(ww, at_side);
            p.own_count = h.own;
            p.own_has = in_block<int>(ww, at_own_has);
            p.own_slot = in_block<int>(ww, at_own_slot);
            void* scratch = ww + at_scratch;
            // The exits by in-entry, and their number.
            nvtxRangePushA("post: exits by in-entry");
            t0 = Clock::now();
            dw::post_sort(p, scratch, scratch_bytes, stream);
            check(cudaGetLastError(), "the exits' sort");
            int exit_count = 0;
            check(cudaMemcpyAsync(&exit_count, p.exit_start + n_entries, sizeof(int), cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            sync("the exits' sort");
            p.exit_count = exit_count;
            ft.sort = ms_since(t0);
            nvtxRangePop();
            nvtxRangePushA("post: before the grids");
            t0 = Clock::now();
            dw::post_before_grids(p, scratch, scratch_bytes, stream);
            check(cudaGetLastError(), "the post's first kernels");
            sync("the post's first kernels");
            ft.before_grids = ms_since(t0);
            nvtxRangePop();
            // The pooled grids: their sides down, made here, up.
            nvtxRangePushA("post: grids down");
            t0 = Clock::now();
            std::vector<int> side(n_pooled);
            int hand_count = 0;
            if (n_pooled > 0) {
                check(cudaMemcpyAsync(side.data(), p.side, n_pooled * sizeof(int), cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
            }
            check(cudaMemcpyAsync(&hand_count, p.hand_start + n_entries, sizeof(int), cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            int own_lines = 0;
            check(cudaMemcpyAsync(&own_lines, p.own_slot + n_own, sizeof(int), cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            sync("the grids' sides");
            ft.grids_download = ms_since(t0);
            nvtxRangePop();
            nvtxRangePushA("post: grids on the host");
            t0 = Clock::now();
            std::vector<int> cut_first(n_pooled, 0), bin_first(n_pooled, 0);
            long long cuts_total = 0, bins_total = 0;
            for (std::size_t k = 0; k < n_pooled; ++k) {
                cut_first[k] = static_cast<int>(cuts_total);
                bin_first[k] = static_cast<int>(bins_total);
                if (side[k] > 0) {
                    cuts_total += 2 * (side[k] - 1);
                    bins_total += static_cast<long long>(side[k]) * side[k];
                }
            }
            if (bins_total > 2147483647LL || cuts_total > 2147483647LL) {
                throw std::runtime_error("device_fields: the pooled grids outgrow an int's numbering");
            }
            std::vector<Real> cuts(static_cast<std::size_t>(cuts_total)), measure(static_cast<std::size_t>(bins_total));
#pragma omp parallel for schedule(dynamic, 16)
            for (int q = 0; q < n_pieces; ++q) {
                const dw::PostPiece& d = h.pieces[static_cast<std::size_t>(q)];
                const dw::PostCell& pc = h.cells[static_cast<std::size_t>(d.cell)];
                const SubCells& sub = *h.sub[static_cast<std::size_t>(d.cell)];
                for (int f = 0; f < pc.slots; ++f) {
                    const std::size_t key =
                        static_cast<std::size_t>(pc.pooled_first + (q - pc.piece_first) * pc.slots + f);
                    const int s = side[key];
                    if (s < 1) {
                        continue;
                    }
                    const PieceGrid& g = sub.grid(q - pc.piece_first, s);
                    Real* c = cuts.data() + cut_first[key];
                    for (int i = 0; i + 1 < s; ++i) {
                        c[i] = g.s_cut[static_cast<std::size_t>(i)];
                        c[s - 1 + i] = g.t_cut[static_cast<std::size_t>(i)];
                    }
                    std::copy(g.measure.begin(), g.measure.end(), measure.begin() + bin_first[key]);
                }
            }
            ft.grids_host = ms_since(t0);
            nvtxRangePop();
            nvtxRangePushA("post: grids up");
            t0 = Clock::now();
            // The grids' cuts and measures up; their counts, the own sums and the cells' totals zeroed; the hand-on
            // lists and the product after them (written whole, not zeroed).
            Layout grid;
            const std::size_t at_cut_first = grid.place<int>(n_pooled), at_bin_first = grid.place<int>(n_pooled);
            const std::size_t at_grid_cuts = grid.place<Real>(cuts.size()),
                              at_measure = grid.place<Real>(measure.size());
            const std::size_t up = grid.size;
            const std::size_t at_bins = grid.place<Real>(measure.size());
            const std::size_t at_bin_sum = grid.place<Real>(n_pooled), at_bin_square = grid.place<Real>(n_pooled);
            const std::size_t at_own = grid.place<Real>(dw::OWN_SUMS * static_cast<std::size_t>(own_lines));
            const std::size_t at_totals = grid.place<unsigned long long>(dw::CELL_TOTALS * h.cells.size());
            const std::size_t n_x = static_cast<std::size_t>(exit_count);
            const std::size_t at_p_exits = grid.place<dw::ProductExit>(n_x);
            const std::size_t n_hands = static_cast<std::size_t>(hand_count);
            const std::size_t at_hand_out = grid.place<int>(n_hands), at_hand_value = grid.place<Real>(n_hands);
            const std::size_t at_p_beam = grid.place<dw::ProductBeam>(n_own), at_p_beam_side = grid.place<int>(n_own);
            const std::size_t at_p_absorbed = grid.place<dw::V3>(n_e), at_p_cut = grid.place<dw::V3>(n_e),
                              at_p_lost = grid.place<dw::V3>(n_e), at_p_unresolved = grid.place<dw::V3>(n_e),
                              at_p_column_se = grid.place<dw::V3>(n_e);
            const std::size_t at_p_rays = grid.place<int>(n_e), at_p_answers = grid.place<long long>(n_e);
            const std::size_t at_p_spread = grid.place<Real>(n_e), at_p_spread_noise = grid.place<Real>(n_e),
                              at_p_fine = grid.place<Real>(n_e), at_p_fine_noise = grid.place<Real>(n_e),
                              at_p_holes = grid.place<Real>(n_e), at_p_side = grid.place<int>(n_e);
            HostBlock host_grid;
            host_grid.allocate(up);
            put(host_grid.data, at_cut_first, cut_first);
            put(host_grid.data, at_bin_first, bin_first);
            put(host_grid.data, at_grid_cuts, cuts);
            put(host_grid.data, at_measure, measure);
            DeviceBlock dev_grid;
            dev_grid.allocate(grid.size);
            check(cudaMemcpyAsync(dev_grid.data, host_grid.data, up, cudaMemcpyHostToDevice, stream),
                  "copy to the device");
            check(cudaMemsetAsync(dev_grid.data + up, 0, at_p_exits - up, stream), "cudaMemset");
            sync("the grids up");
            ft.grids_upload = ms_since(t0);
            nvtxRangePop();
            p.cut_first = in_block<int>(dev_grid.data, at_cut_first);
            p.bin_first = in_block<int>(dev_grid.data, at_bin_first);
            p.cuts = in_block<Real>(dev_grid.data, at_grid_cuts);
            p.measure = in_block<Real>(dev_grid.data, at_measure);
            p.bins = in_block<Real>(dev_grid.data, at_bins);
            p.bin_sum = in_block<Real>(dev_grid.data, at_bin_sum);
            p.bin_square = in_block<Real>(dev_grid.data, at_bin_square);
            p.own = in_block<Real>(dev_grid.data, at_own);
            p.hand_out = in_block<int>(dev_grid.data, at_hand_out);
            p.hand_value = in_block<Real>(dev_grid.data, at_hand_value);
            char* const pw = dev_grid.data;
            dw::Product& pd = p.product;
            pd.exits = in_block<dw::ProductExit>(pw, at_p_exits);
            pd.beam = in_block<dw::ProductBeam>(pw, at_p_beam);
            pd.beam_side = in_block<int>(pw, at_p_beam_side);
            pd.absorbed = in_block<dw::V3>(pw, at_p_absorbed);
            pd.cut = in_block<dw::V3>(pw, at_p_cut);
            pd.lost = in_block<dw::V3>(pw, at_p_lost);
            pd.unresolved = in_block<dw::V3>(pw, at_p_unresolved);
            pd.column_se = in_block<dw::V3>(pw, at_p_column_se);
            pd.rays = in_block<int>(pw, at_p_rays);
            pd.answers = in_block<long long>(pw, at_p_answers);
            pd.spread = in_block<Real>(pw, at_p_spread);
            pd.spread_noise = in_block<Real>(pw, at_p_spread_noise);
            pd.fine = in_block<Real>(pw, at_p_fine);
            pd.fine_noise = in_block<Real>(pw, at_p_fine_noise);
            pd.holes = in_block<Real>(pw, at_p_holes);
            pd.side = in_block<int>(pw, at_p_side);
            pd.totals = in_block<unsigned long long>(pw, at_totals);
            const std::size_t post_bytes = dev_in.size + dev_work.size + dev_grid.size;
            *w.peak = std::max(*w.peak, w.held + post_bytes);
            ft.device_bytes = static_cast<long long>(post_bytes);
            nvtxRangePushA("post: after the grids");
            t0 = Clock::now();
            dw::post_after_grids(p, stream);
            check(cudaGetLastError(), "the post's second kernels");
            sync("the post's second kernels");
            ft.after_grids = ms_since(t0);
            nvtxRangePop();
            // The product down, into each cell's part: the in-entries' starts and the cells' totals first, then by
            // cell its arrays, each made and copied into.
            nvtxRangePushA("post: product down");
            t0 = Clock::now();
            std::vector<int> exit_start(n_e + 1), hand_start(n_e + 1);
            std::vector<unsigned long long> totals(dw::CELL_TOTALS * h.cells.size());
            const auto down = [&](void* to, const void* from, std::size_t bytes) {
                if (bytes > 0) {
                    check(cudaMemcpy(to, from, bytes, cudaMemcpyDeviceToHost), "copy from the device");
                }
            };
            down(exit_start.data(), p.exit_start, exit_start.size() * sizeof(int));
            down(hand_start.data(), p.hand_start, hand_start.size() * sizeof(int));
            down(totals.data(), pd.totals, totals.size() * sizeof(unsigned long long));
            ft.product_download = ms_since(t0);
            nvtxRangePop();
            nvtxRangePushA("post: by cell");
            t0 = Clock::now();
            // Each cell's arrays, given to `f` with their length and where they lie on the device.
            const auto arrays = [&](long c, const auto& f) {
                const CellEntries& entries = *jobs[static_cast<std::size_t>(c)].entries;
                const dw::PostCell& pc = h.cells[static_cast<std::size_t>(c)];
                BuiltFieldPart& b = built[static_cast<std::size_t>(c)];
                const std::size_t e0 = static_cast<std::size_t>(w.entry_first[static_cast<std::size_t>(c)]);
                const std::size_t n = static_cast<std::size_t>(entries.in_count());
                const std::size_t x0 = static_cast<std::size_t>(exit_start[e0]);
                const std::size_t h0 = static_cast<std::size_t>(hand_start[e0]);
                const std::size_t exits = static_cast<std::size_t>(exit_start[e0 + n]) - x0;
                const std::size_t hands = static_cast<std::size_t>(hand_start[e0 + n]) - h0;
                const std::size_t keys = static_cast<std::size_t>(entries.out_count()) * pc.slots;
                f(b.losses.absorbed, n, pd.absorbed + e0);
                f(b.losses.cut, n, pd.cut + e0);
                f(b.losses.lost, n, pd.lost + e0);
                f(b.losses.unresolved, n, pd.unresolved + e0);
                f(b.column_se, n, pd.column_se + e0);
                f(b.rays, n, pd.rays + e0);
                f(b.answers, n, pd.answers + e0);
                f(b.in_spread, n, pd.spread + e0);
                f(b.in_spread_noise, n, pd.spread_noise + e0);
                f(b.in_fine, n, pd.fine + e0);
                f(b.in_fine_noise, n, pd.fine_noise + e0);
                f(b.in_holes, n, pd.holes + e0);
                f(b.in_side, n, pd.side + e0);
                f(b.exits, exits, pd.exits + x0);
                f(b.hand_out, hands, p.hand_out + h0);
                f(b.hand_value, hands, p.hand_value + h0);
                f(b.beam, keys, pd.beam + pc.own_first);
                f(b.beam_side, keys, pd.beam_side + pc.own_first);
            };
            // A cell's part made: its arrays at their length (the host's memory touched for the first time), its
            // starts and totals.
            const auto make = [&](long c) {
                arrays(c, [](auto& v, std::size_t count, const auto*) { v.resize(count); });
                const std::size_t e0 = static_cast<std::size_t>(w.entry_first[static_cast<std::size_t>(c)]);
                const std::size_t n = static_cast<std::size_t>(jobs[static_cast<std::size_t>(c)].entries->in_count());
                BuiltFieldPart& b = built[static_cast<std::size_t>(c)];
                b.exit_start.resize(n + 1);
                b.hand_start.resize(n + 1);
                for (std::size_t i = 0; i <= n; ++i) {
                    b.exit_start[i] = exit_start[e0 + i] - exit_start[e0];
                    b.hand_start[i] = hand_start[e0 + i] - hand_start[e0];
                }
                b.slots = h.cells[static_cast<std::size_t>(c)].slots;
                const unsigned long long* t = totals.data() + dw::CELL_TOTALS * c;
                b.total_rays = static_cast<long>(t[0]);
                b.total_answers = static_cast<long>(t[1]);
                b.total_events = static_cast<long>(t[2]);
                b.total_line_draws = static_cast<long>(t[3]);
            };
            // A made cell's arrays copied from the device.
            const auto fill = [&](long c) {
                arrays(c, [&](auto& v, std::size_t count, const auto* from) {
                    static_assert(sizeof(v[0]) == sizeof(from[0]), "the host's and the device's product differ");
                    down(v.data(), from, count * sizeof(v[0]));
                });
            };
            // Two threads: one makes the cells' parts, the other copies into each once it is made (the host's
            // memory touched for the first time and the copies, which the driver takes one at a time, do not
            // gain from more threads).
            const long n_cells = static_cast<long>(jobs.size());
            std::vector<std::atomic<bool>> ready(static_cast<std::size_t>(n_cells));
#pragma omp parallel num_threads(2)
            {
                if (omp_get_thread_num() == 0) {
                    const bool alone = omp_get_num_threads() == 1;
                    for (long c = 0; c < n_cells; ++c) {
                        make(c);
                        if (alone) {
                            fill(c);
                        } else {
                            ready[static_cast<std::size_t>(c)].store(true, std::memory_order_release);
                        }
                    }
                } else {
                    for (long c = 0; c < n_cells; ++c) {
                        while (!ready[static_cast<std::size_t>(c)].load(std::memory_order_acquire)) {
                            std::this_thread::yield();
                        }
                        fill(c);
                    }
                }
            }
            ft.assemble = ms_since(t0);
            nvtxRangePop();
            if (walks) {
                *walks = dw::download_walks(w, times);
            }
            if (times && !walks) {
                times->exits += exit_count;
            }
        });
        if (field_times) {
            *field_times = ft;
        }
        return built;
    }

}  // namespace bolt
