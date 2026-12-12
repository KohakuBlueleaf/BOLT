// The field part of a unified cell (docs/implementation.md 5.1): the operator on the
// cell's entries as blocks, each from one set to one set in one storage format. The
// formats are modes side by side: SPARSE (triplets), DENSE (a dense matrix for each
// pair of groups that holds values), LOW_RANK (a factor pair for each such pair, a pair
// kept dense where its rank would not pay), APPLY (the cell's own callback). The groups
// are the pieces: the in-entries of one piece are a column group, the out-entries of
// one piece a row group. unified/storage.hpp converts between them.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "bolt/core/colour.hpp"

namespace bolt {

    // The sets a block goes between: the cell's in-entries, its out-entries, a private
    // set of unknowns the cell declares, or (a row only: what a line reads) a named
    // product of one of its callbacks.
    enum class SetKind { IN, OUT, PRIVATE, PRODUCT };

    struct SetId {
        SetKind kind = SetKind::IN;
        // For PRIVATE: the index into FieldPart::sets; for PRODUCT: the index into
        // Callbacks::product_names(); 0 otherwise.
        int index = 0;
        bool operator==(const SetId&) const = default;
    };

    // One unknown of a cell: an entry of IN or OUT, one of a private set, or an element
    // of a named product.
    struct Unknown {
        SetId set;
        int index = 0;
    };

    // A private set of unknowns, with an order.
    struct PrivateSet {
        std::string name;
        // The number of unknowns.
        int count = 0;
        // The number of consecutive unknowns that form one group (1: each its own).
        int group = 1;
    };

    // The storage formats of a block, in the order of Block::payload's alternatives.
    enum class BlockFormat { SPARSE, LOW_RANK, DENSE, APPLY };

    // A sparse table kept by group: y[rows[k]] += vals[k] x[cols[k]] a channel.
    struct SparseBlock {
        std::vector<int> rows, cols;
        std::vector<Colour> vals;
        // The triplets are ordered by the group of their column; group g of the
        // from-set owns triplets group_begin[g] to group_begin[g + 1] - 1 (one more
        // entry at the end); empty when the table is not kept by group.
        std::vector<int> group_begin;
    };

    // One pair of groups of a dense block: y[rows[i]] += sum over j of values[i *
    // cols.size() + j] x[cols[j]], a channel at a time (a contiguous matrix; rows are
    // the out-entries of one piece, cols the in-entries of one piece).
    struct DenseGroup {
        std::vector<int> rows, cols;
        std::vector<Colour> values;
    };
    struct DenseBlock {
        std::vector<DenseGroup> groups;
    };

    // One pair of groups of a low rank block: y[rows[i]] += sum over r of left[i * rank
    // + r] * (sum over j of right[j * rank + r] x[cols[j]]), a channel at a time with
    // the channel's own factors (a channel of less rank has zeros in the rest); rank 1
    // is a diffuse surface.
    struct LowRankGroup {
        std::vector<int> rows, cols;
        int rank = 0;
        std::vector<Colour> left, right;
    };
    struct LowRankBlock {
        // The pairs of groups kept as factor pairs.
        std::vector<LowRankGroup> groups;
        // The pairs of groups kept dense because their rank would not pay.
        std::vector<DenseGroup> dense;
    };

    // A block applied by the cell itself: adds B x to y (x the from-set's vector).
    struct ApplyBlock {
        std::function<void(const std::vector<Colour>& x, std::vector<Colour>& y)> apply;
    };

    // How the light of a block's columns arrives at an out-entry of the cell
    // (section 6.2): MIXED (the default): what the columns send to an out-entry arrives
    // as one light over the whole entry (a scatterer mixed it); KEPT: each column's
    // light keeps its own radiance on its own share of the out-entry's measure (free
    // passage, a mirror image, refracted light: a patchwork of different lights).
    enum class Arrival { MIXED, KEPT };

    // One block of the operator: from one set to one set, in one format.
    struct Block {
        SetId from, to;
        // How its light arrives at an out-entry.
        Arrival arrival = Arrival::MIXED;
        // The payload; its alternative is the format (the order of BlockFormat).
        std::variant<SparseBlock, LowRankBlock, DenseBlock, ApplyBlock> payload;
        BlockFormat format() const { return static_cast<BlockFormat>(payload.index()); }
    };

    // The measure a field part made by a QUADRATURE declares (docs/implementation.md 5.1): the
    // part's tables are exactly reciprocal in the measure nu_hat of the lines that made them,
    // not in the entries' own measure. `in`: nu_hat of every in-entry; `sets`: by private set
    // and unknown, the measure a colour channel each (rho nu_hat for a Lambert patch's flux).
    // A block T[to <- from] then satisfies T[to <- from] m(from) = T[rev(from) <- rev(to)]
    // m(rev(to)), rev the reversal of an entry (an in-entry to the out-entry of its piece in
    // the reversed square, and back) and the identity on a private unknown, m(in-entry i) =
    // in[i], m(private) = sets[set][unknown]. The part's difference from the entries' own
    // measure is the quadrature's error (8.2) and is printed by legal(), not decided.
    struct QuadratureMeasure {
        std::vector<Real> in;
        std::vector<std::vector<Colour>> sets;
        // The blocks that touch a private set carry the material's matrix B folded into them
        // (B S_x, B S_z): their reciprocity is the law's, not the lines', and legal() does not
        // hold them to the measure; the blocks between entries still are.
        bool private_blocks_by_law = false;
    };

    // What making a part cost, for a cell that expresses its part by its own way (the cost
    // table's builder row takes it): the lines it carried, the segments of their gaps, its other
    // operations and the values it stored, each by a name that says its unit.
    struct MadeCost {
        long lines = 0, segments = 0;
        std::vector<std::pair<std::string, long>> operations, stored;
    };

    // The operator on the cell's entries: its private sets and its blocks (the least is
    // one block from the in-entries to the out-entries).
    struct FieldPart {
        std::vector<PrivateSet> sets;
        std::vector<Block> blocks;
        // What making it cost (empty where the cell does not say).
        MadeCost made;
        // Declared by a part made by a quadrature (empty: a closed form, or lines whose
        // sampling error `LegalOptions` states).
        std::optional<QuadratureMeasure> quadrature;
        // If present, KEPT is zero-event passage only. This separate mass per IN
        // belongs to outgoing ray lines at the first event, before further travel.
        std::optional<std::vector<Colour>> first_rays;
    };

    // An explicit first-event split must satisfy the same per-channel IN budget
    // as its field columns. No declaration means no additional restriction.
    void check_first_rays(const FieldPart& part, int in_count);

    // A sparse block of the triplets, ordered by the group of their column
    // (group_of_column[col], 0 to group_count - 1, a stable order inside a group) with
    // group_begin set. Throws std::invalid_argument on sizes that disagree or a group
    // out of range.
    SparseBlock make_sparse_block(const std::vector<int>& rows,
                                  const std::vector<int>& cols,
                                  const std::vector<Colour>& vals,
                                  const std::vector<int>& group_of_column,
                                  int group_count);

    // The triplets of a block of any stored format (SPARSE as it is; DENSE and LOW_RANK
    // as their values, an entry with all three channels 0 left out), in the order the
    // format stores them. An APPLY block has no stored values: std::logic_error.
    SparseBlock triplets_of(const Block& block);

    // One column of a block: the rows it has values on and the values (an entry with
    // all three channels 0 left out), in the order the block stores them.
    struct BlockColumn {
        std::vector<int> rows;
        std::vector<Colour> values;
    };

    // Column `column` of a block of any stored format (APPLY: std::logic_error), and
    // all its columns 0 .. column_count - 1 at once (one pass over the block).
    BlockColumn column_of(const Block& block, int column);
    std::vector<BlockColumn> columns_of(const Block& block, int column_count);

    // The triplets of every non-APPLY block of the part from the in-entries to the
    // out-entries, one after the other, whatever their format (the table of the whole
    // operator when blocks split it, as the builder's two blocks do).
    SparseBlock summed_table(const FieldPart& part);

    // y += B x for one block, channels independent, in its own format (APPLY: the
    // cell's callback). An index out of x's or y's range throws std::out_of_range.
    void apply_block(const Block& block, const std::vector<Colour>& x,
                     std::vector<Colour>& y);

}  // namespace bolt
