#include "bolt/frontend/table/table_cell.hpp"

#include <map>
#include <stdexcept>
#include <tuple>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/common/region_cell.hpp"

namespace bolt {

    struct TableCell::State {
        UnifiedCell cell;
        CellEntries entries;
        std::vector<Triplet> triplets;
        Kernel kernel;
        Arrival arrival = Arrival::MIXED;
    };

    namespace {

        TableEntry entry_of(const CellGeometry& g, const CellEntries& e, int index,
                            bool in) {
            const EntryRef ref = in ? e.in_ref[static_cast<std::size_t>(index)]
                                    : e.out_ref[static_cast<std::size_t>(index)];
            const EntryPiece& piece = e.pieces[static_cast<std::size_t>(ref.piece)];
            const FaceGeometry& face = g.faces[static_cast<std::size_t>(piece.face)];
            // The centroid of the piece's polygons by area.
            Vec2 c{};
            Real total = 0.0;
            for (const Polygon& poly : piece.polygons) {
                const Real a = area(poly);
                Vec2 m{};
                for (const Vec2& v : poly) {
                    m = m + v;
                }
                c = c + (a / static_cast<Real>(poly.size())) * m;
                total += a;
            }
            c = (1.0 / total) * c;
            const int K = g.K;
            TableEntry t;
            t.face = piece.face;
            t.st = c;
            t.position = face.point(c);
            t.direction = face_square_direction(
                face.frame(),
                {Real((ref.square % K + 0.5) / K), Real((ref.square / K + 0.5) / K)},
                !in);
            t.area = piece.area;
            t.measure = in ? e.in_measure[static_cast<std::size_t>(index)]
                           : e.out_measure[static_cast<std::size_t>(index)];
            return t;
        }

        // The block of triplets kept by the piece of the in-entry (the column's group).
        Block table_block(const std::vector<int>& rows, const std::vector<int>& cols,
                          const std::vector<Colour>& vals, const CellEntries& e,
                          Arrival arrival) {
            std::vector<int> group_of_column;
            for (int c = 0; c < e.in_count(); ++c) {
                group_of_column.push_back(e.in_ref[static_cast<std::size_t>(c)].piece);
            }
            Block block;
            block.from = {SetKind::IN, 0};
            block.to = {SetKind::OUT, 0};
            block.arrival = arrival;
            block.payload = make_sparse_block(rows, cols, vals, group_of_column,
                                              static_cast<int>(e.pieces.size()));
            return block;
        }

    }  // namespace

    // The cell of a region with no operator yet, and the entries of the region alone.
    std::shared_ptr<TableCell::State> TableCell::make_state(const Region& region, int n,
                                                            int K, Arrival arrival) {
        {
            auto s = std::make_shared<State>();
            const RegionCell rc = region_cell(region, n, K);
            s->cell.placement = rc.placement;
            s->cell.geometry = rc.geometry;
            s->cell.declaration.gives = Gives::FIELD_ONLY;
            s->cell.declaration.premise =
                "the cell has no ray part of its own: a line that reaches it lands in "
                "its "
                "bins";
            s->cell.declaration.premise_test = "none: the cell is a table";
            s->cell.declaration.premise_bound = 0.0;
            s->arrival = arrival;
            // The entries of the region alone: a lone cell through the assembly.
            std::vector<UnifiedCell> lone{s->cell};
            const AssembledScene scene = assemble(lone, 1, 1, 1);
            s->entries = scene.cell_entries[0];
            return s;
        }
    }

    TableCell TableCell::from_triplets(const Region& region, int n, int K,
                                       std::vector<Triplet> triplets, Arrival arrival) {
        TableCell t;
        t.state_ = make_state(region, n, K, arrival);
        const CellEntries& e = t.state_->entries;
        for (const Triplet& k : triplets) {
            if (k.out < 0 || k.out >= e.out_count() || k.in < 0
                || k.in >= e.in_count() ||
                k.value.x < 0.0 || k.value.y < 0.0 || k.value.z < 0.0) {
                throw std::invalid_argument(
                    "table: a triplet's entry is out of range or its value below 0");
            }
        }
        t.state_->triplets = std::move(triplets);
        return t;
    }

    TableCell TableCell::from_kernel(const Region& region, int n, int K, Kernel kernel,
                                     Arrival arrival) {
        if (!kernel) {
            throw std::invalid_argument("table: no kernel");
        }
        TableCell t;
        t.state_ = make_state(region, n, K, arrival);
        t.state_->kernel = std::move(kernel);
        return t;
    }

    const CellEntries& TableCell::own_entries() const {
        return state_->entries;
    }

    const CellGeometry& TableCell::geometry() const {
        return state_->cell.geometry;
    }

    FieldPart TableCell::express(const CellEntries& e) const {
        const State& s = *state_;
        std::vector<int> rows, cols;
        std::vector<Colour> vals;
        if (s.kernel) {
            std::vector<TableEntry> ins, outs;
            for (int i = 0; i < e.in_count(); ++i) {
                ins.push_back(entry_of(s.cell.geometry, e, i, true));
            }
            for (int o = 0; o < e.out_count(); ++o) {
                outs.push_back(entry_of(s.cell.geometry, e, o, false));
            }
            for (int i = 0; i < e.in_count(); ++i) {
                for (int o = 0; o < e.out_count(); ++o) {
                    const Colour k = s.kernel(ins[static_cast<std::size_t>(i)],
                                              outs[static_cast<std::size_t>(o)]);
                    const Colour v = outs[static_cast<std::size_t>(o)].measure * k;
                    if (v.x != 0.0 || v.y != 0.0 || v.z != 0.0) {
                        rows.push_back(o);
                        cols.push_back(i);
                        vals.push_back(v);
                    }
                }
            }
        } else {
            // By area: the bin a piece lies in is its (face, grid cell); an in-entry
            // takes
            // the column of its bin's in-entry of the same square, and each value is
            // shared
            // among the pieces of the out-entry's bin by their areas, so a column's sum
            // is
            // the own table's and the cut changes where, not how much.
            const CellEntries& own = s.entries;
            std::map<std::tuple<int, int, int>, int> own_piece;
            for (std::size_t p = 0; p < own.pieces.size(); ++p) {
                own_piece[{own.pieces[p].face, own.pieces[p].iu, own.pieces[p].iv}] =
                    static_cast<int>(p);
            }
            const auto bin_of = [&](const EntryPiece& pc) {
                const auto it = own_piece.find({pc.face, pc.iu, pc.iv});
                return it == own_piece.end() ? -1 : it->second;
            };
            // The own columns by own in-entry.
            std::vector<std::vector<std::pair<int, Colour>>> column(
                static_cast<std::size_t>(own.in_count()));
            for (const Triplet& k : s.triplets) {
                column[static_cast<std::size_t>(k.in)].push_back({k.out, k.value});
            }
            // The pieces of the given entries by bin.
            std::vector<std::vector<int>> pieces_of_bin(own.pieces.size());
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const int b = bin_of(e.pieces[p]);
                if (b >= 0) {
                    pieces_of_bin[static_cast<std::size_t>(b)].push_back(
                        static_cast<int>(p));
                }
            }
            for (int i = 0; i < e.in_count(); ++i) {
                const EntryRef ri = e.in_ref[static_cast<std::size_t>(i)];
                const int bin = bin_of(e.pieces[static_cast<std::size_t>(ri.piece)]);
                if (bin < 0) {
                    continue;
                }
                const int own_in = own.in_group[static_cast<std::size_t>(bin)].first
                        + ri.square;
                for (const auto& [own_out, value]
                     : column[static_cast<std::size_t>(own_in)]) {
                    const EntryRef ro = own.out_ref[static_cast<std::size_t>(own_out)];
                    const Real own_area =
                        own.pieces[static_cast<std::size_t>(ro.piece)].area;
                    for (const int q
                         : pieces_of_bin[static_cast<std::size_t>(ro.piece)]) {
                        const Real share =
                            e.pieces[static_cast<std::size_t>(q)].area / own_area;
                        rows.push_back(e.out_group[static_cast<std::size_t>(q)].first +
                                       ro.square);
                        cols.push_back(i);
                        vals.push_back(share * value);
                    }
                }
            }
        }
        FieldPart part;
        part.blocks.push_back(table_block(rows, cols, vals, e, s.arrival));
        return part;
    }

    UnifiedCell TableCell::unified() const {
        UnifiedCell c = state_->cell;
        const std::shared_ptr<State> state = state_;
        c.callbacks.express = [state](const CellEntries& e) {
            TableCell t;
            t.state_ = state;
            return t.express(e);
        };
        return c;
    }

}  // namespace bolt
