// Helper cells of the fieldsolve checks: boxes whose operator is written by formulas on
// the entries the assembly gives, in two forms that must agree (a SPARSE block and an
// APPLY block that adds the same triplets), and the independent expected output of the
// toy operator by its formulas alone. Not kinds of the front end.
#pragma once

#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

#include "bolt/frontend/handmade/box.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt::fieldsolve_cells {

    struct Triplet {
        int row = 0, col = 0;
        Colour val{};
    };

    // One block of triplets between two sets, as a SPARSE block (by group of column, one
    // group a piece for an IN column) or as an APPLY block that adds the same triplets.
    inline Block make_block(SetId from, SetId to, const std::vector<Triplet>& t, int columns,
                            bool as_apply, Arrival arrival = Arrival::MIXED) {
        Block b;
        b.from = from;
        b.to = to;
        b.arrival = arrival;
        if (as_apply) {
            ApplyBlock a;
            a.apply = [t](const std::vector<Colour>& x, std::vector<Colour>& y) {
                for (const Triplet& k : t) {
                    y.at(static_cast<std::size_t>(k.row)) =
                        y.at(static_cast<std::size_t>(k.row)) +
                        k.val * x.at(static_cast<std::size_t>(k.col));
                }
            };
            b.payload = a;
            return b;
        }
        std::vector<int> rows, cols;
        std::vector<Colour> vals;
        for (const Triplet& k : t) {
            rows.push_back(k.row);
            cols.push_back(k.col);
            vals.push_back(k.val);
        }
        b.payload = make_sparse_block(rows, cols, vals,
                                      std::vector<int>(static_cast<std::size_t>(columns), 0),
                                      1);
        return b;
    }

    // The toy operator on the entries `e`, as formulas of the entries' numbers:
    //   in -> out   in-entry i feeds every out-entry of its piece with c / K^2 each
    //               (c a colour of columns summing to at most 1);
    //   in -> a     in-entry i feeds private unknown i % 3 of set "a" with 0.05;
    //   a -> b      a_j feeds b_(j % 2) with 0.3 ("b" has 2 unknowns);
    //   b -> b      b_j feeds b_((j + 1) % 2) with 0.25;
    //   b -> out    b_j feeds every out-entry of piece 0 with 0.1 / K^2 (j = 0, 1).
    inline const Colour TOY_C{0.85, 0.80, 0.75};

    inline std::vector<Triplet> toy_in_out(const CellEntries& e, int K) {
        std::vector<Triplet> t;
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            for (int i = 0; i < e.in_group[p].count; ++i) {
                for (int o = 0; o < e.out_group[p].count; ++o) {
                    t.push_back({e.out_group[p].first + o, e.in_group[p].first + i,
                                 (1.0 / (K * K)) * TOY_C});
                }
            }
        }
        return t;
    }

    inline FieldPart toy_part(const CellEntries& e, int K, bool as_apply) {
        FieldPart part;
        part.sets = {{"a", 3, 1}, {"b", 2, 1}};
        const SetId IN{SetKind::IN, 0}, OUT{SetKind::OUT, 0}, A{SetKind::PRIVATE, 0},
            B{SetKind::PRIVATE, 1};
        part.blocks.push_back(make_block(IN, OUT, toy_in_out(e, K), e.in_count(), as_apply));
        std::vector<Triplet> in_a, a_b, b_b, b_out;
        for (int i = 0; i < e.in_count(); ++i) {
            in_a.push_back({i % 3, i, Colour{0.05, 0.05, 0.05}});
        }
        for (int j = 0; j < 3; ++j) {
            a_b.push_back({j % 2, j, Colour{0.3, 0.3, 0.3}});
        }
        for (int j = 0; j < 2; ++j) {
            b_b.push_back({(j + 1) % 2, j, Colour{0.25, 0.25, 0.25}});
            for (int o = 0; o < e.out_group[0].count; ++o) {
                b_out.push_back({e.out_group[0].first + o, j,
                                 Colour{0.1 / (K * K), 0.1 / (K * K), 0.1 / (K * K)}});
            }
        }
        part.blocks.push_back(make_block(IN, A, in_a, e.in_count(), as_apply));
        part.blocks.push_back(make_block(A, B, a_b, 3, as_apply));
        part.blocks.push_back(make_block(B, B, b_b, 2, as_apply));
        part.blocks.push_back(make_block(B, OUT, b_out, 2, as_apply));
        return part;
    }

    // A box cell of centre `centre` whose field part is `express`.
    inline UnifiedCell box_cell(Vec3 half, int n, int K, Vec3 centre,
                                std::function<FieldPart(const CellEntries&)> express) {
        UnifiedCell c;
        c.geometry = box_geometry(half, n, K);
        c.placement.origin = centre;
        c.callbacks.express = std::move(express);
        return c;
    }

    // The toy operator's output by its formulas alone, on the cell's own numbering: x_in
    // by in-entry, a and b by private unknown, to y_out by out-entry, y_a, y_b.
    struct ToyOutput {
        std::vector<Colour> out, a, b;
    };
    inline ToyOutput toy_expected(const CellEntries& e, int K, const std::vector<Colour>& x_in,
                                  const std::vector<Colour>& x_a,
                                  const std::vector<Colour>& x_b) {
        ToyOutput y;
        y.out.assign(static_cast<std::size_t>(e.out_count()), Colour{});
        y.a.assign(3, Colour{});
        y.b.assign(2, Colour{});
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            Colour sum{};
            for (int i = 0; i < e.in_group[p].count; ++i) {
                sum = sum + x_in[static_cast<std::size_t>(e.in_group[p].first + i)];
            }
            for (int o = 0; o < e.out_group[p].count; ++o) {
                y.out[static_cast<std::size_t>(e.out_group[p].first + o)] =
                    y.out[static_cast<std::size_t>(e.out_group[p].first + o)] +
                    (1.0 / (K * K)) * (TOY_C * sum);
            }
        }
        for (int i = 0; i < e.in_count(); ++i) {
            y.a[static_cast<std::size_t>(i % 3)] =
                y.a[static_cast<std::size_t>(i % 3)] +
                0.05 * x_in[static_cast<std::size_t>(i)];
        }
        for (int j = 0; j < 3; ++j) {
            y.b[static_cast<std::size_t>(j % 2)] =
                y.b[static_cast<std::size_t>(j % 2)] + 0.3 * x_a[static_cast<std::size_t>(j)];
        }
        for (int j = 0; j < 2; ++j) {
            y.b[static_cast<std::size_t>((j + 1) % 2)] =
                y.b[static_cast<std::size_t>((j + 1) % 2)] +
                0.25 * x_b[static_cast<std::size_t>(j)];
            for (int o = 0; o < e.out_group[0].count; ++o) {
                y.out[static_cast<std::size_t>(e.out_group[0].first + o)] =
                    y.out[static_cast<std::size_t>(e.out_group[0].first + o)] +
                    (0.1 / (K * K)) * x_b[static_cast<std::size_t>(j)];
            }
        }
        return y;
    }

}  // namespace bolt::fieldsolve_cells

namespace bolt::fieldsolve_cells {

    // A KEPT block: in-entry k of a piece sends the share `a` of its light to out-entry k
    // of the piece and the rest to out-entry (k + 1) mod K^2, both with the weight w (a
    // lossless passage for w = 1): an out-entry holds the lights of two in-entries.
    inline FieldPart kept_part(const CellEntries& e, int K, Real a, Colour w, bool as_apply) {
        FieldPart part;
        std::vector<Triplet> t;
        const int KK = K * K;
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            for (int k = 0; k < KK; ++k) {
                t.push_back({e.out_group[p].first + k, e.in_group[p].first + k, a * w});
                t.push_back({e.out_group[p].first + (k + 1) % KK, e.in_group[p].first + k,
                             (1.0 - a) * w});
            }
        }
        part.blocks.push_back(make_block({SetKind::IN, 0}, {SetKind::OUT, 0}, t, e.in_count(),
                                         as_apply, Arrival::KEPT));
        return part;
    }

}  // namespace bolt::fieldsolve_cells
