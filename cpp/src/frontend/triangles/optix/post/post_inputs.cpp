// The post's inputs of the scene (post_inputs.hpp): the run's numbering of the cells, pieces and entries made on the
// host, copied once to the device, where the pieces' sub-cells and start grids are made from the walk's polygons
// (piece_grids.cu); and the host's page-locked room of the product's way down.
#include "bolt/frontend/triangles/optix/post/post_inputs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "bolt/unified/ray_share.hpp"
#include "../walk/resident_inputs.hpp"
#include "resident_post.hpp"

namespace bolt {

    namespace dw = device_walk;

    namespace {

        using dw::check;
        using dw::Clock;
        using dw::HostBlock;
        using dw::Layout;
        using dw::ms_since;

        template <class T> void put(char* block, std::size_t at, const std::vector<T>& v) {
            if (!v.empty()) {
                std::memcpy(block + at, v.data(), v.size() * sizeof(T));
            }
        }

        template <class T> T* in_block(char* base, std::size_t at) {
            return reinterpret_cast<T*>(base + at);
        }

        // The post's arrays the host makes: by cell its numbering and counts; by piece, in-entry and out-entry
        // (run-wide) what the device reads; the start grids' cuts' number.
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

    }  // namespace

    PostInputs::PostInputs(const std::vector<DeviceWalkCell>& jobs, const WalkInputs& inputs,
                           const FieldBuildCounts& counts)
        : impl_(std::make_unique<dw::ResidentPost>()) {
        dw::ResidentPost& r = *impl_;
        const auto t0 = Clock::now();
        const dw::ResidentInputs& walk = inputs.arrays();
        if (walk.cells.size() != jobs.size()) {
            throw std::invalid_argument("device_fields: the post's cells are not the walks' inputs' cells");
        }
        HostPost h = host_post(jobs, counts);
        const std::size_t n_e = h.in_piece.size();
        // The block: the numbering and the pieces up, the walk's cells (read by the pieces' grids only), the pieces'
        // medians, quarters and start grids made on the device.
        Layout in;
        const std::size_t at_cells = in.place<dw::PostCell>(h.cells.size());
        const std::size_t at_pieces = in.place<dw::PostPiece>(h.pieces.size());
        const std::size_t at_in_piece = in.place<int>(n_e), at_in_square = in.place<int>(n_e);
        const std::size_t at_out_piece = in.place<int>(h.out_piece.size()),
                          at_out_square = in.place<int>(h.out_square.size());
        const std::size_t at_walk_cells = in.place<dw::Cell>(walk.cells.size());
        const std::size_t up = in.size;
        const std::size_t at_cuts = in.place<Real>(static_cast<std::size_t>(h.start_cuts));
        HostBlock host_in;
        host_in.allocate(up);
        put(host_in.data, at_cells, h.cells);
        put(host_in.data, at_pieces, h.pieces);
        put(host_in.data, at_in_piece, h.in_piece);
        put(host_in.data, at_in_square, h.in_square);
        put(host_in.data, at_out_piece, h.out_piece);
        put(host_in.data, at_out_square, h.out_square);
        put(host_in.data, at_walk_cells, walk.cells);
        r.block.allocate(in.size);
        char* const b = r.block.data;
        check(cudaMemcpy(b, host_in.data, up, cudaMemcpyHostToDevice), "copy to the device");
        dw::Post p{};
        p.cells = in_block<dw::Cell>(b, at_walk_cells);
        p.post_cells = in_block<dw::PostCell>(b, at_cells);
        p.cell_count = static_cast<int>(h.cells.size());
        p.pieces = in_block<dw::PostPiece>(b, at_pieces);
        p.piece_count = static_cast<int>(h.pieces.size());
        dw::post_pieces(p, in_block<dw::PostPiece>(b, at_pieces), in_block<Real>(b, at_cuts), nullptr);
        check(cudaGetLastError(), "the pieces' grids");
        check(cudaDeviceSynchronize(), "the pieces' grids");
        r.cells = p.post_cells;
        r.pieces = p.pieces;
        r.in_piece = in_block<int>(b, at_in_piece);
        r.in_square = in_block<int>(b, at_in_square);
        r.out_piece = in_block<int>(b, at_out_piece);
        r.out_square = in_block<int>(b, at_out_square);
        r.start_cuts = in_block<Real>(b, at_cuts);
        r.host_cells = std::move(h.cells);
        r.entries = static_cast<int>(n_e);
        r.pieces_count = p.piece_count;
        r.start_cut_count = h.start_cuts;
        r.tables = h.tables;
        r.pooled = h.pooled;
        r.own = h.own;
        // The host's page-locked room of the product's way down.
        Layout down;
        const std::size_t at_exit_start = down.place<int>(n_e + 1), at_hand_start = down.place<int>(n_e + 1);
        const std::size_t at_totals = down.place<unsigned long long>(dw::CELL_TOTALS * r.host_cells.size());
        const std::size_t at_slots = down.place<char>(dw::DOWN_SLOTS * dw::SLOT_BYTES);
        r.host.allocate(down.size);
        r.host_size = down.size;
        r.exit_start = in_block<int>(r.host.data, at_exit_start);
        r.hand_start = in_block<int>(r.host.data, at_hand_start);
        r.totals = in_block<unsigned long long>(r.host.data, at_totals);
        r.slots = r.host.data + at_slots;
        r.ms = ms_since(t0);
    }

    PostInputs::~PostInputs() = default;

    std::size_t PostInputs::bytes() const {
        return impl_->block.size;
    }

    std::size_t PostInputs::host_bytes() const {
        return impl_->host_size;
    }

    Real PostInputs::setup_ms() const {
        return impl_->ms;
    }

    const dw::ResidentPost& PostInputs::arrays() const {
        return *impl_;
    }

}  // namespace bolt
