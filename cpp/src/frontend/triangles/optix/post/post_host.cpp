// The host side of the field parts made on the device: the post's work arrays from the device's kept pool after the
// walks (its inputs are the scene's, post_inputs.cpp), the pooled grids' room between the device's two passes (their
// totals down, the grids made on the device), and the product, made on the device in the host's types, brought down
// through the host's page-locked slots in turn and appended by cell to each cell's part.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "bolt/frontend/triangles/optix/post/device_fields.hpp"
#include "bolt/frontend/triangles/optix/post/post_inputs.hpp"
#include "../device_memory.hpp"
#include "post_arrays.hpp"
#include "resident_post.hpp"
#include "../walk/walked_run.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using dw::check;
        using dw::Clock;
        using dw::Layout;
        using dw::ms_since;
        using dw::PoolBlock;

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

        // The post's work arrays (zeroed before the post), for `made` exits of the walks.
        struct WorkBlock {
            Layout work;
            std::size_t at_exit_start, at_order, at_tables, at_fine, at_entry, at_hand_start, at_psum, at_psq, at_side,
                at_cut_first, at_bin_first, at_own_has, at_own_slot, scratch_bytes, at_scratch;
            WorkBlock(const dw::ResidentPost& r, std::size_t made) {
                const std::size_t n_e = static_cast<std::size_t>(r.entries);
                const std::size_t n_pooled = static_cast<std::size_t>(r.pooled),
                                  n_own = static_cast<std::size_t>(r.own);
                at_exit_start = work.place<int>(n_e + 1);
                at_order = work.place<int>(made);
                at_tables = work.place<Real>(static_cast<std::size_t>(r.tables));
                at_fine = work.place<unsigned int>(4 * static_cast<std::size_t>(r.pieces_count));
                at_entry = work.place<dw::EntryProduct>(n_e);
                at_hand_start = work.place<int>(n_e + 1);
                at_psum = work.place<Real>(n_pooled);
                at_psq = work.place<Real>(n_pooled);
                at_side = work.place<int>(n_pooled);
                at_cut_first = work.place<long long>(n_pooled + 1);
                at_bin_first = work.place<long long>(n_pooled + 1);
                at_own_has = work.place<int>(n_own + 1);
                at_own_slot = work.place<int>(n_own + 1);
                scratch_bytes =
                    std::max(dw::post_scan_bytes(std::max(r.entries, r.own)), dw::pooled_scan_bytes(r.pooled));
                at_scratch = work.place<char>(scratch_bytes);
            }
        };

        // The pooled grids' cuts and measures (made on the device), their counts, the own sums and the cells' totals
        // (zeroed: from `up` to `at_p_exits`), the hand-on lists and the product (written whole), for the counts the
        // device gave after its first pass.
        struct GridBlock {
            Layout grid;
            std::size_t at_grid_cuts, at_measure, up, at_bins, at_bin_sum, at_bin_square, at_own, at_totals, at_p_exits,
                at_hand_out, at_hand_value, at_p_beam, at_p_beam_side, at_p_absorbed, at_p_cut, at_p_lost,
                at_p_unresolved, at_p_column_se, at_p_rays, at_p_answers, at_p_spread, at_p_spread_noise, at_p_fine,
                at_p_fine_noise, at_p_holes, at_p_side;
            GridBlock(const dw::ResidentPost& r, std::size_t cuts_total, std::size_t bins_total, std::size_t own_lines,
                      std::size_t n_x, std::size_t n_hands) {
                const std::size_t n_e = static_cast<std::size_t>(r.entries);
                const std::size_t n_pooled = static_cast<std::size_t>(r.pooled),
                                  n_own = static_cast<std::size_t>(r.own);
                at_grid_cuts = grid.place<Real>(cuts_total);
                at_measure = grid.place<Real>(bins_total);
                up = grid.size;
                at_bins = grid.place<Real>(bins_total);
                at_bin_sum = grid.place<Real>(n_pooled);
                at_bin_square = grid.place<Real>(n_pooled);
                at_own = grid.place<Real>(dw::OWN_SUMS * own_lines);
                at_totals = grid.place<unsigned long long>(dw::CELL_TOTALS * r.host_cells.size());
                at_p_exits = grid.place<dw::ProductExit>(n_x);
                at_hand_out = grid.place<int>(n_hands);
                at_hand_value = grid.place<Real>(n_hands);
                at_p_beam = grid.place<dw::ProductBeam>(n_own);
                at_p_beam_side = grid.place<int>(n_own);
                at_p_absorbed = grid.place<dw::V3>(n_e);
                at_p_cut = grid.place<dw::V3>(n_e);
                at_p_lost = grid.place<dw::V3>(n_e);
                at_p_unresolved = grid.place<dw::V3>(n_e);
                at_p_column_se = grid.place<dw::V3>(n_e);
                at_p_rays = grid.place<int>(n_e);
                at_p_answers = grid.place<long long>(n_e);
                at_p_spread = grid.place<Real>(n_e);
                at_p_spread_noise = grid.place<Real>(n_e);
                at_p_fine = grid.place<Real>(n_e);
                at_p_fine_noise = grid.place<Real>(n_e);
                at_p_holes = grid.place<Real>(n_e);
                at_p_side = grid.place<int>(n_e);
            }
        };

        // An array of the product on the device: its element's bytes, where each cell's part starts (cells + 1
        // places, in elements), and the cell's vector it goes to (room made for `n`; `n` elements appended).
        struct DownArray {
            const char* from = nullptr;
            std::size_t size = 0;
            std::vector<std::size_t> first;
            std::function<void(BuiltFieldPart&, std::size_t)> reserve;
            std::function<void(BuiltFieldPart&, const char*, std::size_t)> append;
        };

        template <class T, class Field>
        DownArray down_array(const T* from, const std::vector<std::size_t>& first, Field field) {
            DownArray a;
            a.from = reinterpret_cast<const char*>(from);
            a.size = sizeof(T);
            a.first = first;
            a.reserve = [field](BuiltFieldPart& b, std::size_t n) { field(b).reserve(n); };
            a.append = [field](BuiltFieldPart& b, const char* data, std::size_t n) {
                auto& v = field(b);
                using U = typename std::remove_reference_t<decltype(v)>::value_type;
                static_assert(sizeof(U) == sizeof(T), "the host's and the device's product differ");
                const U* d = reinterpret_cast<const U*>(data);
                v.insert(v.end(), d, d + n);
            };
            return a;
        }

        // A piece of an array in a slot: its first element and count, where it lies in the slot.
        struct DownPiece {
            std::size_t array, first, count, at;
        };

        // The arrays' pieces slot after slot, each slot at most SLOT_BYTES (an array a piece a slot at most, each
        // piece on a 64-byte boundary).
        std::vector<std::vector<DownPiece>> down_slots(const std::vector<DownArray>& arrays) {
            std::vector<std::vector<DownPiece>> slots(1);
            std::size_t at = 0;
            for (std::size_t a = 0; a < arrays.size(); ++a) {
                const std::size_t size = arrays[a].size, count = arrays[a].first.back();
                std::size_t done = 0;
                while (done < count) {
                    at = (at + 63) / 64 * 64;
                    if (at + size > dw::SLOT_BYTES) {
                        slots.emplace_back();
                        at = 0;
                    }
                    const std::size_t n = std::min(count - done, (dw::SLOT_BYTES - at) / size);
                    slots.back().push_back({a, done, n, at});
                    at += n * size;
                    done += n;
                }
            }
            if (slots.back().empty()) {
                slots.pop_back();
            }
            return slots;
        }

    }  // namespace

    WalkRoom reserve_device_fields(const std::vector<DeviceWalkCell>& cells, const WalkStructures& structures,
                                   const PostInputs& post, const FieldBuildCounts& counts) {
        const auto t0 = Clock::now();
        WalkRoom room = reserve_device_walks(cells, structures, counts);
        // The post's blocks for the walks' first room of exits (walk_host.cpp: two a starting line and 1024; the
        // pooled grids, own sums and hand-on lists, whose sizes the device gives, are not counted), taken while the
        // walks' room is held so that the pool keeps both.
        std::size_t lines = 0;
        for (const DeviceWalkCell& job : cells) {
            const FieldStarts& starts = *job.starts;
            const std::size_t K = static_cast<std::size_t>(job.geometry->K);
            for (std::size_t p = 0; p + 1 < starts.strata_start.size(); ++p) {
                lines += static_cast<std::size_t>(starts.strata_start[p + 1] - starts.strata_start[p]) *
                         static_cast<std::size_t>(counts.l_d * counts.l_d) * K * K;
            }
        }
        const std::size_t exits = 2 * lines + 1024;
        const dw::ResidentPost& r = post.arrays();
        const std::size_t post_bytes = WorkBlock(r, exits).work.size + GridBlock(r, 0, 0, 0, exits, 0).grid.size;
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        {
            PoolBlock walks(stream), after(stream);
            walks.allocate(room.bytes);
            after.allocate(post_bytes);
        }
        check(cudaStreamSynchronize(stream), "the post's room");
        check(cudaStreamDestroy(stream), "cudaStreamDestroy");
        room.bytes += post_bytes;
        room.ms = ms_since(t0);
        return room;
    }

    std::vector<BuiltFieldPart> device_fields(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                                              const WalkInputs& inputs, const PostInputs& post_inputs,
                                              const FieldBuildCounts& counts, DeviceWalkTimes* times,
                                              DeviceFieldTimes* field_times, std::vector<FieldWalks>* walks) {
        DeviceFieldTimes ft;
        const dw::ResidentPost& r = post_inputs.arrays();
        if (r.host_cells.size() != jobs.size()) {
            throw std::invalid_argument("device_fields: the post's inputs are not of these cells");
        }
        std::vector<BuiltFieldPart> built(jobs.size());
        const auto post = [&](dw::WalkedRun& w) {
            const cudaStream_t stream = w.stream;
            ft.walk_device_bytes = static_cast<long long>(*w.peak);
            const int n_entries = w.entries;
            const std::size_t n_e = static_cast<std::size_t>(n_entries);
            if (n_entries != r.entries) {
                throw std::invalid_argument("device_fields: the post's inputs are not of these cells");
            }
            const auto sync = [&](const char* what) { check(cudaStreamSynchronize(stream), what); };
            // The post's work arrays from the kept pool, zeroed.
            nvtxRangePushA("post: upload");
            auto t0 = Clock::now();
            const WorkBlock wb(r, static_cast<std::size_t>(w.made));
            PoolBlock dev_work(stream);
            dev_work.allocate(wb.work.size);
            check(cudaMemsetAsync(dev_work.data, 0, wb.work.size, stream), "cudaMemset");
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
            p.post_cells = r.cells;
            p.cell_count = static_cast<int>(r.host_cells.size());
            p.pieces = r.pieces;
            p.piece_count = r.pieces_count;
            p.in_piece = r.in_piece;
            p.in_square = r.in_square;
            p.out_piece = r.out_piece;
            p.out_square = r.out_square;
            p.start_cuts = r.start_cuts;
            p.start_cut_count = r.start_cut_count;
            p.hand_on = counts.hand_on == HandOn::NONE ? 0 : counts.hand_on == HandOn::BOUND ? 1 : 2;
            p.exit_start = in_block<int>(ww, wb.at_exit_start);
            p.order = in_block<int>(ww, wb.at_order);
            p.tables = in_block<Real>(ww, wb.at_tables);
            p.fine = in_block<unsigned int>(ww, wb.at_fine);
            p.entry = in_block<dw::EntryProduct>(ww, wb.at_entry);
            p.hand_start = in_block<int>(ww, wb.at_hand_start);
            p.pooled_count = r.pooled;
            p.pooled_sum = in_block<Real>(ww, wb.at_psum);
            p.pooled_square = in_block<Real>(ww, wb.at_psq);
            p.side = in_block<int>(ww, wb.at_side);
            p.cut_first = in_block<long long>(ww, wb.at_cut_first);
            p.bin_first = in_block<long long>(ww, wb.at_bin_first);
            p.own_count = r.own;
            p.own_has = in_block<int>(ww, wb.at_own_has);
            p.own_slot = in_block<int>(ww, wb.at_own_slot);
            void* scratch = ww + wb.at_scratch;
            const std::size_t scratch_bytes = wb.scratch_bytes;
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
            const std::size_t n_pooled = static_cast<std::size_t>(r.pooled), n_own = static_cast<std::size_t>(r.own);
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
            const std::size_t n_x = static_cast<std::size_t>(exit_count),
                              n_hands = static_cast<std::size_t>(hand_count);
            const GridBlock gb(r, static_cast<std::size_t>(cuts_total), static_cast<std::size_t>(bins_total),
                               static_cast<std::size_t>(own_lines), n_x, n_hands);
            PoolBlock dev_grid(stream);
            dev_grid.allocate(gb.grid.size);
            check(cudaMemsetAsync(dev_grid.data + gb.up, 0, gb.at_p_exits - gb.up, stream), "cudaMemset");
            ft.grids_upload = ms_since(t0);
            nvtxRangePop();
            char* const pw = dev_grid.data;
            p.cuts = in_block<Real>(pw, gb.at_grid_cuts);
            p.measure = in_block<Real>(pw, gb.at_measure);
            p.pooled_cut_count = cuts_total;
            nvtxRangePushA("post: grids on the device");
            t0 = Clock::now();
            dw::post_grids(p, stream);
            check(cudaGetLastError(), "the pooled grids");
            sync("the pooled grids");
            ft.grids_host = ms_since(t0);
            nvtxRangePop();
            p.bins = in_block<Real>(pw, gb.at_bins);
            p.bin_sum = in_block<Real>(pw, gb.at_bin_sum);
            p.bin_square = in_block<Real>(pw, gb.at_bin_square);
            p.own = in_block<Real>(pw, gb.at_own);
            p.hand_out = in_block<int>(pw, gb.at_hand_out);
            p.hand_value = in_block<Real>(pw, gb.at_hand_value);
            dw::Product& pd = p.product;
            pd.exits = in_block<dw::ProductExit>(pw, gb.at_p_exits);
            pd.beam = in_block<dw::ProductBeam>(pw, gb.at_p_beam);
            pd.beam_side = in_block<int>(pw, gb.at_p_beam_side);
            pd.absorbed = in_block<dw::V3>(pw, gb.at_p_absorbed);
            pd.cut = in_block<dw::V3>(pw, gb.at_p_cut);
            pd.lost = in_block<dw::V3>(pw, gb.at_p_lost);
            pd.unresolved = in_block<dw::V3>(pw, gb.at_p_unresolved);
            pd.column_se = in_block<dw::V3>(pw, gb.at_p_column_se);
            pd.rays = in_block<int>(pw, gb.at_p_rays);
            pd.answers = in_block<long long>(pw, gb.at_p_answers);
            pd.spread = in_block<Real>(pw, gb.at_p_spread);
            pd.spread_noise = in_block<Real>(pw, gb.at_p_spread_noise);
            pd.fine = in_block<Real>(pw, gb.at_p_fine);
            pd.fine_noise = in_block<Real>(pw, gb.at_p_fine_noise);
            pd.holes = in_block<Real>(pw, gb.at_p_holes);
            pd.side = in_block<int>(pw, gb.at_p_side);
            pd.totals = in_block<unsigned long long>(pw, gb.at_totals);
            const std::size_t post_bytes = dev_work.size + dev_grid.size;
            *w.peak = std::max(*w.peak, w.held + post_bytes);
            ft.device_bytes = static_cast<long long>(post_bytes);
            nvtxRangePushA("post: after the grids");
            t0 = Clock::now();
            dw::post_after_grids(p, stream);
            check(cudaGetLastError(), "the post's second kernels");
            sync("the post's second kernels");
            ft.after_grids = ms_since(t0);
            nvtxRangePop();
            // The product down: the in-entries' starts and the cells' totals into the page-locked room, then the
            // product's arrays through its slots in turn, each slot's pieces appended by cell while the device copies
            // into the others.
            nvtxRangePushA("post: product down");
            t0 = Clock::now();
            const long n_cells = static_cast<long>(jobs.size());
            const std::size_t nc = jobs.size();
            check(cudaMemcpyAsync(r.exit_start, p.exit_start, (n_e + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            check(cudaMemcpyAsync(r.hand_start, p.hand_start, (n_e + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            check(cudaMemcpyAsync(r.totals, pd.totals, dw::CELL_TOTALS * nc * sizeof(unsigned long long),
                                  cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            dw::Events starts_down(1), slot_down(dw::DOWN_SLOTS);
            check(cudaEventRecord(starts_down[0], stream), "cudaEventRecord");
            // By cell where its part of each array starts: by in-entry, by exit, by hand-on entry, by own beam.
            std::vector<std::size_t> by_entry(nc + 1), by_exit(nc + 1), by_hand(nc + 1), by_key(nc + 1);
            for (std::size_t c = 0; c <= nc; ++c) {
                by_entry[c] = static_cast<std::size_t>(w.entry_first[c]);
                by_key[c] = c < nc ? static_cast<std::size_t>(r.host_cells[c].own_first) : n_own;
            }
            // The arrays' slots are planned on their lengths; the cells' parts of exits and hand-on lists are known
            // once the starts are down.
            by_exit[nc] = n_x;
            by_hand[nc] = n_hands;
            std::vector<DownArray> arrays;
            arrays.push_back(down_array(pd.exits, by_exit, [](BuiltFieldPart& b) -> auto& { return b.exits; }));
            arrays.push_back(down_array(p.hand_out, by_hand, [](BuiltFieldPart& b) -> auto& { return b.hand_out; }));
            arrays.push_back(
                down_array(p.hand_value, by_hand, [](BuiltFieldPart& b) -> auto& { return b.hand_value; }));
            arrays.push_back(down_array(pd.beam, by_key, [](BuiltFieldPart& b) -> auto& { return b.beam; }));
            arrays.push_back(down_array(pd.beam_side, by_key, [](BuiltFieldPart& b) -> auto& { return b.beam_side; }));
            arrays.push_back(
                down_array(pd.absorbed, by_entry, [](BuiltFieldPart& b) -> auto& { return b.losses.absorbed; }));
            arrays.push_back(down_array(pd.cut, by_entry, [](BuiltFieldPart& b) -> auto& { return b.losses.cut; }));
            arrays.push_back(down_array(pd.lost, by_entry, [](BuiltFieldPart& b) -> auto& { return b.losses.lost; }));
            arrays.push_back(
                down_array(pd.unresolved, by_entry, [](BuiltFieldPart& b) -> auto& { return b.losses.unresolved; }));
            arrays.push_back(
                down_array(pd.column_se, by_entry, [](BuiltFieldPart& b) -> auto& { return b.column_se; }));
            arrays.push_back(down_array(pd.rays, by_entry, [](BuiltFieldPart& b) -> auto& { return b.rays; }));
            arrays.push_back(down_array(pd.answers, by_entry, [](BuiltFieldPart& b) -> auto& { return b.answers; }));
            arrays.push_back(down_array(pd.spread, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_spread; }));
            arrays.push_back(
                down_array(pd.spread_noise, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_spread_noise; }));
            arrays.push_back(down_array(pd.fine, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_fine; }));
            arrays.push_back(
                down_array(pd.fine_noise, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_fine_noise; }));
            arrays.push_back(down_array(pd.holes, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_holes; }));
            arrays.push_back(down_array(pd.side, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_side; }));
            const std::vector<std::vector<DownPiece>> slots = down_slots(arrays);
            const auto copy_slot = [&](std::size_t k) {
                char* const to = r.slots + (k % dw::DOWN_SLOTS) * dw::SLOT_BYTES;
                for (const DownPiece& piece : slots[k]) {
                    const DownArray& a = arrays[piece.array];
                    check(cudaMemcpyAsync(to + piece.at, a.from + piece.first * a.size, piece.count * a.size,
                                          cudaMemcpyDeviceToHost, stream),
                          "copy from the device");
                }
                check(cudaEventRecord(slot_down[k % dw::DOWN_SLOTS], stream), "cudaEventRecord");
            };
            for (std::size_t k = 0; k < std::min<std::size_t>(dw::DOWN_SLOTS, slots.size()); ++k) {
                copy_slot(k);
            }
            check(cudaEventSynchronize(starts_down[0]), "the in-entries' starts");
            ft.product_download = ms_since(t0);
            nvtxRangePop();
            nvtxRangePushA("post: by cell");
            t0 = Clock::now();
            for (std::size_t c = 0; c < nc; ++c) {
                arrays[0].first[c] = static_cast<std::size_t>(r.exit_start[by_entry[c]]);
                arrays[1].first[c] = arrays[2].first[c] = static_cast<std::size_t>(r.hand_start[by_entry[c]]);
            }
            // Each cell's vectors given their room, one after another (the host's memory taken, not touched: its
            // pages are first touched by the appends, in parallel).
            for (std::size_t c = 0; c < nc; ++c) {
                BuiltFieldPart& b = built[c];
                const std::size_t n = by_entry[c + 1] - by_entry[c];
                b.exit_start.reserve(n + 1);
                b.hand_start.reserve(n + 1);
                for (const DownArray& a : arrays) {
                    a.reserve(b, a.first[c + 1] - a.first[c]);
                }
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                const std::size_t cc = static_cast<std::size_t>(c);
                BuiltFieldPart& b = built[cc];
                const std::size_t e0 = by_entry[cc], e1 = by_entry[cc + 1];
                for (std::size_t e = e0; e <= e1; ++e) {
                    b.exit_start.push_back(r.exit_start[e] - r.exit_start[e0]);
                    b.hand_start.push_back(r.hand_start[e] - r.hand_start[e0]);
                }
                b.slots = r.host_cells[cc].slots;
                const unsigned long long* t = r.totals + dw::CELL_TOTALS * cc;
                b.total_rays = static_cast<long>(t[0]);
                b.total_answers = static_cast<long>(t[1]);
                b.total_events = static_cast<long>(t[2]);
                b.total_line_draws = static_cast<long>(t[3]);
            }
            // The slots in turn: each one's pieces cut by cell and appended in parallel, then the slot copied into
            // again.
            struct Task {
                std::size_t array, cell, first, count;
                const char* data;
            };
            std::vector<Task> tasks;
            for (std::size_t k = 0; k < slots.size(); ++k) {
                check(cudaEventSynchronize(slot_down[k % dw::DOWN_SLOTS]), "the product's slot");
                const char* const from = r.slots + (k % dw::DOWN_SLOTS) * dw::SLOT_BYTES;
                tasks.clear();
                for (const DownPiece& piece : slots[k]) {
                    const DownArray& a = arrays[piece.array];
                    const std::size_t end = piece.first + piece.count;
                    std::size_t c = static_cast<std::size_t>(
                        std::upper_bound(a.first.begin(), a.first.end(), piece.first) - a.first.begin() - 1);
                    for (; c < nc && a.first[c] < end; ++c) {
                        const std::size_t lo = std::max(a.first[c], piece.first), hi = std::min(a.first[c + 1], end);
                        if (hi > lo) {
                            tasks.push_back(
                                {piece.array, c, lo, hi - lo, from + piece.at + (lo - piece.first) * a.size});
                        }
                    }
                }
                const long n_tasks = static_cast<long>(tasks.size());
#pragma omp parallel for schedule(dynamic, 1)
                for (long i = 0; i < n_tasks; ++i) {
                    const Task& task = tasks[static_cast<std::size_t>(i)];
                    arrays[task.array].append(built[task.cell], task.data, task.count);
                }
                if (k + dw::DOWN_SLOTS < slots.size()) {
                    copy_slot(k + dw::DOWN_SLOTS);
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
