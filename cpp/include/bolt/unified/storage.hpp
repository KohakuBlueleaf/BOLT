// The storage formats of a field block (docs/implementation.md 5.1): conversions
// between the sparse table, the regrouped dense blocks and the low rank blocks, which
// are modes side by side of one structure, and what each costs. The groups are the
// cell's entries' groups: a column group is the in-entries of one piece, a row group
// the out-entries of one piece; a pair of groups holds values when the table has one.
#pragma once

#include "bolt/unified/entries.hpp"
#include "bolt/unified/field_part.hpp"

namespace bolt {

    // The mode a block is stored in. For LOW_RANK, `tolerance` is the one cost-against-
    // quality knob: the rank of a pair of groups is the least for which, in each
    // channel, the Frobenius norm of what is left out is at most `tolerance` times the
    // Frobenius norm of the pair's sub-block (0: the exact rank, in practice full). A
    // pair whose rank would not pay (rank x (rows + columns) not below rows x columns)
    // is kept dense. SPARSE and DENSE ignore it.
    struct StorageMode {
        BlockFormat format = BlockFormat::SPARSE;
        Real tolerance = 0.0;
    };

    // What a conversion did to LOW_RANK pairs (an optional report).
    struct ConversionReport {
        // Pairs kept as factor pairs (their columns brought back to the original
        // columns' sums, below); and pairs kept dense because a column was not
        // represented to the tolerance by the truncation (its L1 error above the
        // tolerance times the column's L1 norm, or a truncated sum of zero or of the
        // other sign) so that no scale could repair its sum: the pair stays exact.
        long factor_pairs = 0, kept_dense_for_sum = 0;
        // The largest |factor - 1| a column's right factor was scaled by (a column with
        // nothing to carry is emptied: factor 0, not counted).
        Real largest_scale_change = 0.0;
    };

    // A block from the in-entries to the out-entries of the cell whose entries are
    // given, of any format but APPLY, in the mode: the same operator (to the tolerance,
    // for LOW_RANK), the same arrival. A LOW_RANK pair of groups keeps, column by
    // column and channel by channel, the sum of the original column (a truncation may
    // move light between the rows of a column within the tolerance, never change its
    // sum: the columns of a converted block sum to the SPARSE block's to rounding).
    // Throws std::invalid_argument for a block that is not from IN to OUT or whose
    // format is APPLY, and for an SVD that does not converge (std::runtime_error).
    Block convert_block(const Block& block, const CellEntries& entries,
                        const StorageMode& mode, ConversionReport* report = nullptr);

    // The part with every IN -> OUT block that has stored values (not APPLY) in the
    // mode; the other blocks (a private set's, a read's row, an APPLY) as the cell gave
    // them.
    FieldPart convert_field_part(const FieldPart& part, const CellEntries& entries,
                                 const StorageMode& mode,
                                 ConversionReport* report = nullptr);

    // What a block stores and what one application of it costs.
    struct BlockCost {
        // The values stored (the triplets, the matrices' entries, the factors' entries;
        // an APPLY block: 0, its cost is the cell's).
        long stored = 0;
        // The multiply-adds of one application of the block (a value, a colour channel
        // times its input); counted, not timed.
        long multiply_adds = 0;
    };
    BlockCost cost_of(const Block& block);

    // The sum of cost_of over the part's blocks that go from IN or PRIVATE to OUT or
    // PRIVATE (a read's rows are not applied).
    BlockCost cost_of(const FieldPart& part);

    // For a LOW_RANK block: the rank of each pair of groups kept as a factor pair, and
    // the number of pairs kept dense; for the evidence on which pairs are low rank.
    struct RankHistogram {
        std::vector<int> ranks;
        long dense_pairs = 0;
    };
    RankHistogram ranks_of(const Block& block);

}  // namespace bolt
