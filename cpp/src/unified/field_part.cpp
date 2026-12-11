#include "bolt/unified/field_part.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace bolt {

    SparseBlock make_sparse_block(const std::vector<int>& rows,
                                  const std::vector<int>& cols,
                                  const std::vector<Colour>& vals,
                                  const std::vector<int>& group_of_column,
                                  int group_count) {
        if (rows.size() != cols.size() || rows.size() != vals.size()) {
            throw std::invalid_argument(
                "make_sparse_block: rows, cols and vals differ in size");
        }
        const auto group_of = [&](std::size_t k) {
            const int c = cols[k];
            if (c < 0 || static_cast<std::size_t>(c) >= group_of_column.size()) {
                throw std::invalid_argument("make_sparse_block: a column has no group");
            }
            const int g = group_of_column[static_cast<std::size_t>(c)];
            if (g < 0 || g >= group_count) {
                throw std::invalid_argument(
                    "make_sparse_block: a group is out of range");
            }
            return g;
        };
        std::vector<std::size_t> order(rows.size());
        std::iota(order.begin(), order.end(), std::size_t(0));
        std::vector<int> group(rows.size());
        for (std::size_t k = 0; k < rows.size(); ++k) {
            group[k] = group_of(k);
        }
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return group[a] < group[b];
        });
        SparseBlock out;
        out.group_begin.assign(static_cast<std::size_t>(group_count) + 1, 0);
        for (const std::size_t k : order) {
            out.rows.push_back(rows[k]);
            out.cols.push_back(cols[k]);
            out.vals.push_back(vals[k]);
            out.group_begin[static_cast<std::size_t>(group[k]) + 1] += 1;
        }
        for (int g = 0; g < group_count; ++g) {
            out.group_begin[static_cast<std::size_t>(g) + 1] +=
                out.group_begin[static_cast<std::size_t>(g)];
        }
        return out;
    }

    SparseBlock summed_table(const FieldPart& part) {
        SparseBlock t;
        for (const Block& b : part.blocks) {
            if (b.format() != BlockFormat::SPARSE || b.from.kind != SetKind::IN ||
                b.to.kind != SetKind::OUT) {
                continue;
            }
            const SparseBlock& s = std::get<SparseBlock>(b.payload);
            t.rows.insert(t.rows.end(), s.rows.begin(), s.rows.end());
            t.cols.insert(t.cols.end(), s.cols.begin(), s.cols.end());
            t.vals.insert(t.vals.end(), s.vals.begin(), s.vals.end());
        }
        return t;
    }

    namespace {

        void apply_sparse(const SparseBlock& b, const std::vector<Colour>& x,
                          std::vector<Colour>& y) {
            for (std::size_t k = 0; k < b.vals.size(); ++k) {
                const Colour& xc = x.at(static_cast<std::size_t>(b.cols[k]));
                Colour& yr = y.at(static_cast<std::size_t>(b.rows[k]));
                yr = yr + b.vals[k] * xc;
            }
        }

    }  // namespace

    void apply_block(const Block& block, const std::vector<Colour>& x,
                     std::vector<Colour>& y) {
        switch (block.format()) {
        case BlockFormat::SPARSE:
            apply_sparse(std::get<SparseBlock>(block.payload), x, y);
            return;
        case BlockFormat::APPLY: {
            const ApplyBlock& a = std::get<ApplyBlock>(block.payload);
            if (!a.apply) {
                throw std::logic_error("apply_block: an APPLY block has no callback");
            }
            a.apply(x, y);
            return;
        }
        case BlockFormat::LOW_RANK:
            throw std::logic_error("apply_block: LOW_RANK is not built yet");
        case BlockFormat::DENSE:
            throw std::logic_error("apply_block: DENSE is not built yet");
        }
    }

}  // namespace bolt
