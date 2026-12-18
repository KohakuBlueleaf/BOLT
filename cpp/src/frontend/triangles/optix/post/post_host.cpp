// The host side of the field parts made on the device: the run's numbering made before the walks, the post's arrays
// up after them (the pieces' sub-cells and start grids made on the device, piece_grids.cu), the pooled grids' room
// between the device's two passes (their totals down, the grids made on the device), and the product, made on the
// device in the host's types, copied by cell into each cell's part.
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

#include "bolt/frontend/triangles/optix/post/device_fields.hpp"
#include "bolt/unified/ray_share.hpp"
#include "../device_memory.hpp"
#include "post_arrays.hpp"
#include "../walk/walked_run.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using dw::check;
        using dw::Clock;
        using dw::DeviceBlock;
        using dw::HostBlock;
        using dw::Layout;
        using dw::ms_since;

        // The post's arrays the host makes before the walks: by cell its numbering and counts; by piece, in-entry and
        // out-entry (run-wide) what the device reads; the start grids' cuts' number.
        struct HostPost {
            std::vector<dw::PostCell> cells;
            std::vector<dw::PostPiece> pieces;
            std::vector<int> in_piece, in_square, out_piece, out_square;
            int start_cuts = 0;
            long long tables = 0;
            int pooled = 0, own = 0;
        };

        HostPost host_post(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts) {
            HostPost h;
            const long n_cells = static_cast<long>(jobs.size());
            const std::size_t nc = static_cast<std::size_t>(n_cells);
            // By cell: its pieces' start grids' sides, its start cuts and outcome tables in all (the cells in
            // parallel); then the run's numbering of the cells one after another.
            std::vector<std::vector<int>> sides(nc);
            std::vector<long long> cell_cuts(nc, 0), cell_tables(nc, 0);
            for (std::size_t c = 0; c < nc; ++c) {
                const int classes = 2 + static_cast<int>(jobs[c].geometry->faces.size());
                if (classes > dw::MAX_CLASSES) {
                    throw std::invalid_argument("device_fields: a cell has more faces than the device's tables hold");
                }
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                const std::size_t cc = static_cast<std::size_t>(c);
                const DeviceWalkCell& job = jobs[cc];
                const CellEntries& entries = *job.entries;
                const FieldStarts& starts = *job.starts;
                const int classes = 2 + static_cast<int>(job.geometry->faces.size());
                const int K = job.geometry->K;
                sides[cc].resize(entries.pieces.size());
                for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                    // The piece's strata: its in-entries' lines over l_d^2 (entry_lines).
                    const int strata = starts.strata_start[p + 1] - starts.strata_start[p];
                    const int side =
                        grid_side(static_cast<Real>(K) * K * static_cast<Real>(strata) * counts.l_d * counts.l_d, 4);
                    sides[cc][p] = side;
                    cell_cuts[cc] += 2 * (side - 1);
                    cell_tables[cc] += 4LL * side * side * classes;
                }
            }
            std::vector<int> piece_first(nc + 1, 0), out_first(nc + 1, 0), pooled_first(nc + 1, 0),
                own_first(nc + 1, 0), entry_first(nc + 1, 0);
            std::vector<long long> cut_first(nc + 1, 0), table_first(nc + 1, 0);
            for (std::size_t c = 0; c < nc; ++c) {
                const CellEntries& entries = *jobs[c].entries;
                const int slots = static_cast<int>(jobs[c].geometry->faces.size()) + 1;
                const int n_pieces = static_cast<int>(entries.pieces.size());
                piece_first[c + 1] = piece_first[c] + n_pieces;
                out_first[c + 1] = out_first[c] + entries.out_count();
                entry_first[c + 1] = entry_first[c] + entries.in_count();
                pooled_first[c + 1] = pooled_first[c] + n_pieces * slots;
                own_first[c + 1] = own_first[c] + entries.out_count() * slots;
                cut_first[c + 1] = cut_first[c] + cell_cuts[c];
                table_first[c + 1] = table_first[c] + cell_tables[c];
            }
            if (table_first.back() > 2147483647LL || cut_first.back() > 2147483647LL) {
                throw std::invalid_argument("device_fields: the run's outcome tables outgrow an int's numbering");
            }
            h.cells.resize(nc);
            h.pieces.resize(static_cast<std::size_t>(piece_first.back()));
            h.in_piece.resize(static_cast<std::size_t>(entry_first.back()));
            h.in_square.resize(h.in_piece.size());
            h.out_piece.resize(static_cast<std::size_t>(out_first.back()));
            h.out_square.resize(h.out_piece.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                const std::size_t cc = static_cast<std::size_t>(c);
                const CellEntries& entries = *jobs[cc].entries;
                const int faces = static_cast<int>(jobs[cc].geometry->faces.size());
                const int slots = faces + 1, classes = 2 + faces;
                h.cells[cc] = {piece_first[cc], out_first[cc], pooled_first[cc], own_first[cc], slots, classes};
                for (std::size_t i = 0; i < entries.in_ref.size(); ++i) {
                    const EntryRef& r = entries.in_ref[i];
                    const std::size_t e = static_cast<std::size_t>(entry_first[cc]) + i;
                    h.in_piece[e] = piece_first[cc] + r.piece;
                    h.in_square[e] = r.square;
                }
                for (std::size_t i = 0; i < entries.out_ref.size(); ++i) {
                    const EntryRef& r = entries.out_ref[i];
                    const std::size_t o = static_cast<std::size_t>(out_first[cc]) + i;
                    h.out_piece[o] = piece_first[cc] + r.piece;
                    h.out_square[o] = r.square;
                }
                long long cut = cut_first[cc], table = table_first[cc];
                for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                    const EntryPiece& pc = entries.pieces[p];
                    const int side = sides[cc][p];
                    dw::PostPiece d{};
                    d.area = pc.area;
                    d.face = pc.face;
                    d.cell = static_cast<int>(c);
                    d.in_first = entry_first[cc] + entries.in_group[p].first;
                    d.start_side = side;
                    d.start_cut = static_cast<int>(cut);
                    d.table_first = static_cast<int>(table);
                    h.pieces[static_cast<std::size_t>(piece_first[cc]) + p] = d;
                    cut += 2 * (side - 1);
                    table += 4LL * side * side * classes;
                }
            }
            h.tables = table_first.back();
            h.pooled = pooled_first.back();
            h.own = own_first.back();
            h.start_cuts = static_cast<int>(cut_first.back());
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

    std::vector<BuiltFieldPart> device_fields(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                                              const WalkInputs& inputs, const FieldBuildCounts& counts,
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
        const auto post = [&](dw::WalkedRun& w) {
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
            const std::size_t at_cuts = in.place<Real>(static_cast<std::size_t>(h.start_cuts));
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
            const std::size_t at_cut_first = work.place<long long>(n_pooled + 1),
                              at_bin_first = work.place<long long>(n_pooled + 1);
            const std::size_t at_own_has = work.place<int>(n_own + 1), at_own_slot = work.place<int>(n_own + 1);
            const std::size_t scratch_bytes =
                std::max(dw::post_scan_bytes(std::max(n_entries, h.own)), dw::pooled_scan_bytes(h.pooled));
            const std::size_t at_scratch = work.place<char>(scratch_bytes);
            HostBlock host_in;
            host_in.allocate(in.size);
            put(host_in.data, at_cells, h.cells);
            put(host_in.data, at_pieces, h.pieces);
            put(host_in.data, at_in_piece, h.in_piece);
            put(host_in.data, at_in_square, h.in_square);
            put(host_in.data, at_out_piece, h.out_piece);
            put(host_in.data, at_out_square, h.out_square);
            put(host_in.data, at_launch, w.launch_of);
            DeviceBlock dev_in, dev_work;
            dev_in.allocate(in.size);
            dev_work.allocate(work.size);
            check(cudaMemcpyAsync(dev_in.data, host_in.data, in.size, cudaMemcpyHostToDevice, stream),
                  "copy to the device");
            check(cudaMemsetAsync(dev_work.data, 0, work.size, stream), "cudaMemset");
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
            p.start_cut_count = h.start_cuts;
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
            p.cut_first = in_block<long long>(ww, at_cut_first);
            p.bin_first = in_block<long long>(ww, at_bin_first);
            p.own_count = h.own;
            p.own_has = in_block<int>(ww, at_own_has);
            p.own_slot = in_block<int>(ww, at_own_slot);
            void* scratch = ww + at_scratch;
            // The pieces' medians, quarters and start grids, made on the device from the walk's polygons.
            dw::post_pieces(p, in_block<dw::PostPiece>(iw, at_pieces), in_block<Real>(iw, at_cuts), stream);
            check(cudaGetLastError(), "the pieces' grids");
            sync("the post's arrays");
            ft.upload = ms_since(t0);
            nvtxRangePop();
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
            dw::post_grid_places(p, scratch, scratch_bytes, stream);
            check(cudaGetLastError(), "the post's first kernels");
            sync("the post's first kernels");
            ft.before_grids = ms_since(t0);
            nvtxRangePop();
            // The pooled grids: their totals down, their room made, the grids made on the device.
            nvtxRangePushA("post: grids down");
            t0 = Clock::now();
            long long cuts_total = 0, bins_total = 0;
            check(
                cudaMemcpyAsync(&cuts_total, p.cut_first + n_pooled, sizeof(long long), cudaMemcpyDeviceToHost, stream),
                "copy from the device");
            check(
                cudaMemcpyAsync(&bins_total, p.bin_first + n_pooled, sizeof(long long), cudaMemcpyDeviceToHost, stream),
                "copy from the device");
            int hand_count = 0;
            check(cudaMemcpyAsync(&hand_count, p.hand_start + n_entries, sizeof(int), cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            int own_lines = 0;
            check(cudaMemcpyAsync(&own_lines, p.own_slot + n_own, sizeof(int), cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            sync("the grids' sides");
            ft.grids_download = ms_since(t0);
            nvtxRangePop();
            nvtxRangePushA("post: grids up");
            t0 = Clock::now();
            // The grids' cuts and measures (made on the device); their counts, the own sums and the cells' totals
            // zeroed; the hand-on lists and the product after them (written whole, not zeroed).
            Layout grid;
            const std::size_t at_grid_cuts = grid.place<Real>(static_cast<std::size_t>(cuts_total)),
                              at_measure = grid.place<Real>(static_cast<std::size_t>(bins_total));
            const std::size_t up = grid.size;
            const std::size_t at_bins = grid.place<Real>(static_cast<std::size_t>(bins_total));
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
            DeviceBlock dev_grid;
            dev_grid.allocate(grid.size);
            check(cudaMemsetAsync(dev_grid.data + up, 0, at_p_exits - up, stream), "cudaMemset");
            ft.grids_upload = ms_since(t0);
            nvtxRangePop();
            p.cuts = in_block<Real>(dev_grid.data, at_grid_cuts);
            p.measure = in_block<Real>(dev_grid.data, at_measure);
            p.pooled_cut_count = cuts_total;
            nvtxRangePushA("post: grids on the device");
            t0 = Clock::now();
            dw::post_grids(p, stream);
            check(cudaGetLastError(), "the pooled grids");
            sync("the pooled grids");
            ft.grids_host = ms_since(t0);
            nvtxRangePop();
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
        };
        dw::walk_cells(jobs, structures, inputs, counts, times, post);
        if (field_times) {
            *field_times = ft;
        }
        return built;
    }

}  // namespace bolt
