#include "bolt/unified/field_part.hpp"

#include "bolt/core/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <numeric>
#include <stdexcept>

namespace bolt {

    void check_first_rays(const FieldPart& part, int in_count) {
        if (!part.first_rays) {
            return;
        }
        if (part.first_rays->size() != static_cast<std::size_t>(in_count)) {
            throw std::invalid_argument("first_rays: expected one RGB weight per IN");
        }
        auto total = *part.first_rays;
        for (std::size_t i = 0; i < total.size(); ++i) {
            for (int ch = 0; ch < 3; ++ch) {
                if (!std::isfinite(total[i][ch]) || total[i][ch] < 0) {
                    throw std::invalid_argument("first_rays: invalid weight at IN " + std::to_string(i));
                }
            }
        }
        for (const Block& b : part.blocks) {
            if (b.from.kind != SetKind::IN || b.to.kind == SetKind::PRODUCT) {
                continue;
            }
            if (b.format() == BlockFormat::APPLY) {
                throw std::invalid_argument("first_rays: IN blocks must have readable columns");
            }
            const SparseBlock t = triplets_of(b);
            for (std::size_t k = 0; k < t.vals.size(); ++k) {
                const auto col = static_cast<std::size_t>(t.cols[k]);
                if (col >= total.size()) {
                    throw std::invalid_argument("first_rays: invalid IN column");
                }
                total[col] = total[col] + t.vals[k];
            }
        }
        for (std::size_t i = 0; i < total.size(); ++i) {
            for (int ch = 0; ch < 3; ++ch) {
                const Real v = total[i][ch];
                if (!std::isfinite(v) || v - 1 > numerics().check_operator_columns) {
                    throw std::invalid_argument("first_rays: D + M + R exceeds budget at IN " + std::to_string(i) +
                                                " channel " + std::to_string(ch));
                }
            }
        }
    }

    SparseBlock make_sparse_block(const std::vector<int>& rows, const std::vector<int>& cols,
                                  const std::vector<Colour>& vals, const std::vector<int>& group_of_column,
                                  int group_count) {
        if (rows.size() != cols.size() || rows.size() != vals.size()) {
            throw std::invalid_argument("make_sparse_block: rows, cols and vals differ in size");
        }
        const auto group_of = [&](std::size_t k) {
            const int c = cols[k];
            if (c < 0 || static_cast<std::size_t>(c) >= group_of_column.size()) {
                throw std::invalid_argument("make_sparse_block: a column has no group");
            }
            const int g = group_of_column[static_cast<std::size_t>(c)];
            if (g < 0 || g >= group_count) {
                throw std::invalid_argument("make_sparse_block: a group is out of range");
            }
            return g;
        };
        std::vector<std::size_t> order(rows.size());
        std::iota(order.begin(), order.end(), std::size_t(0));
        std::vector<int> group(rows.size());
        for (std::size_t k = 0; k < rows.size(); ++k) {
            group[k] = group_of(k);
        }
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return group[a] < group[b]; });
        SparseBlock out;
        out.group_begin.assign(static_cast<std::size_t>(group_count) + 1, 0);
        for (const std::size_t k : order) {
            out.rows.push_back(rows[k]);
            out.cols.push_back(cols[k]);
            out.vals.push_back(vals[k]);
            out.group_begin[static_cast<std::size_t>(group[k]) + 1] += 1;
        }
        for (int g = 0; g < group_count; ++g) {
            out.group_begin[static_cast<std::size_t>(g) + 1] += out.group_begin[static_cast<std::size_t>(g)];
        }
        return out;
    }

    SparseBlock triplets_of(const Block& block) {
        SparseBlock t;
        const auto put = [&t](int row, int col, Colour v) {
            if (v.x != 0.0 || v.y != 0.0 || v.z != 0.0) {
                t.rows.push_back(row);
                t.cols.push_back(col);
                t.vals.push_back(v);
            }
        };
        const auto dense = [&put](const DenseGroup& g) {
            for (std::size_t i = 0; i < g.rows.size(); ++i) {
                for (std::size_t j = 0; j < g.cols.size(); ++j) {
                    put(g.rows[i], g.cols[j], g.values[i * g.cols.size() + j]);
                }
            }
        };
        switch (block.format()) {
            case BlockFormat::SPARSE:
                return std::get<SparseBlock>(block.payload);
            case BlockFormat::DENSE:
                for (const DenseGroup& g : std::get<DenseBlock>(block.payload).groups) {
                    dense(g);
                }
                return t;
            case BlockFormat::LOW_RANK: {
                const LowRankBlock& lr = std::get<LowRankBlock>(block.payload);
                for (const LowRankGroup& g : lr.groups) {
                    const std::size_t rank = static_cast<std::size_t>(g.rank);
                    for (std::size_t i = 0; i < g.rows.size(); ++i) {
                        for (std::size_t j = 0; j < g.cols.size(); ++j) {
                            Colour v{};
                            for (std::size_t r = 0; r < rank; ++r) {
                                v = v + g.left[i * rank + r] * g.right[j * rank + r];
                            }
                            put(g.rows[i], g.cols[j], v);
                        }
                    }
                }
                for (const DenseGroup& g : lr.dense) {
                    dense(g);
                }
                return t;
            }
            case BlockFormat::APPLY:
                break;
        }
        throw std::logic_error("triplets_of: an APPLY block has no stored values");
    }

    std::vector<BlockColumn> columns_of(const Block& block, int column_count) {
        std::vector<BlockColumn> out(static_cast<std::size_t>(column_count));
        const SparseBlock t = triplets_of(block);
        for (std::size_t k = 0; k < t.vals.size(); ++k) {
            if (t.cols[k] < 0 || t.cols[k] >= column_count) {
                throw std::out_of_range("columns_of: a column of the block is out of range");
            }
            BlockColumn& c = out[static_cast<std::size_t>(t.cols[k])];
            c.rows.push_back(t.rows[k]);
            c.values.push_back(t.vals[k]);
        }
        return out;
    }

    BlockColumn column_of(const Block& block, int column) {
        BlockColumn c;
        const auto dense = [&](const DenseGroup& g) {
            for (std::size_t j = 0; j < g.cols.size(); ++j) {
                if (g.cols[j] != column) {
                    continue;
                }
                for (std::size_t i = 0; i < g.rows.size(); ++i) {
                    const Colour v = g.values[i * g.cols.size() + j];
                    if (v.x != 0.0 || v.y != 0.0 || v.z != 0.0) {
                        c.rows.push_back(g.rows[i]);
                        c.values.push_back(v);
                    }
                }
            }
        };
        switch (block.format()) {
            case BlockFormat::SPARSE: {
                const SparseBlock& s = std::get<SparseBlock>(block.payload);
                for (std::size_t k = 0; k < s.vals.size(); ++k) {
                    if (s.cols[k] == column) {
                        c.rows.push_back(s.rows[k]);
                        c.values.push_back(s.vals[k]);
                    }
                }
                return c;
            }
            case BlockFormat::DENSE:
                for (const DenseGroup& g : std::get<DenseBlock>(block.payload).groups) {
                    dense(g);
                }
                return c;
            case BlockFormat::LOW_RANK: {
                const LowRankBlock& lr = std::get<LowRankBlock>(block.payload);
                for (const LowRankGroup& g : lr.groups) {
                    const std::size_t rank = static_cast<std::size_t>(g.rank);
                    for (std::size_t j = 0; j < g.cols.size(); ++j) {
                        if (g.cols[j] != column) {
                            continue;
                        }
                        for (std::size_t i = 0; i < g.rows.size(); ++i) {
                            Colour v{};
                            for (std::size_t r = 0; r < rank; ++r) {
                                v = v + g.left[i * rank + r] * g.right[j * rank + r];
                            }
                            if (v.x != 0.0 || v.y != 0.0 || v.z != 0.0) {
                                c.rows.push_back(g.rows[i]);
                                c.values.push_back(v);
                            }
                        }
                    }
                }
                for (const DenseGroup& g : lr.dense) {
                    dense(g);
                }
                return c;
            }
            case BlockFormat::APPLY:
                break;
        }
        throw std::logic_error("column_of: an APPLY block has no stored values");
    }

    SparseBlock summed_table(const FieldPart& part) {
        SparseBlock t;
        for (const Block& b : part.blocks) {
            if (b.format() == BlockFormat::APPLY || b.from.kind != SetKind::IN || b.to.kind != SetKind::OUT) {
                continue;
            }
            const SparseBlock s = triplets_of(b);
            t.rows.insert(t.rows.end(), s.rows.begin(), s.rows.end());
            t.cols.insert(t.cols.end(), s.cols.begin(), s.cols.end());
            t.vals.insert(t.vals.end(), s.vals.begin(), s.vals.end());
        }
        return t;
    }

    namespace {

        void apply_sparse(const SparseBlock& b, const std::vector<Colour>& x, std::vector<Colour>& y) {
            for (std::size_t k = 0; k < b.vals.size(); ++k) {
                const Colour& xc = x.at(static_cast<std::size_t>(b.cols[k]));
                Colour& yr = y.at(static_cast<std::size_t>(b.rows[k]));
                yr = yr + b.vals[k] * xc;
            }
        }

        void apply_dense(const DenseGroup& g, const std::vector<Colour>& x, std::vector<Colour>& y) {
            const std::size_t C = g.cols.size();
            for (std::size_t i = 0; i < g.rows.size(); ++i) {
                Colour sum{};
                for (std::size_t j = 0; j < C; ++j) {
                    sum = sum + g.values[i * C + j] * x.at(static_cast<std::size_t>(g.cols[j]));
                }
                Colour& yr = y.at(static_cast<std::size_t>(g.rows[i]));
                yr = yr + sum;
            }
        }

        // y[rows] += left (right^T x[cols]): the rank's inner products first.
        void apply_low_rank(const LowRankGroup& g, const std::vector<Colour>& x, std::vector<Colour>& y) {
            const std::size_t rank = static_cast<std::size_t>(g.rank);
            std::vector<Colour> t(rank);
            for (std::size_t j = 0; j < g.cols.size(); ++j) {
                const Colour xj = x.at(static_cast<std::size_t>(g.cols[j]));
                for (std::size_t r = 0; r < rank; ++r) {
                    t[r] = t[r] + g.right[j * rank + r] * xj;
                }
            }
            for (std::size_t i = 0; i < g.rows.size(); ++i) {
                Colour sum{};
                for (std::size_t r = 0; r < rank; ++r) {
                    sum = sum + g.left[i * rank + r] * t[r];
                }
                Colour& yr = y.at(static_cast<std::size_t>(g.rows[i]));
                yr = yr + sum;
            }
        }

    }  // namespace

    void apply_block(const Block& block, const std::vector<Colour>& x, std::vector<Colour>& y) {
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
            case BlockFormat::DENSE:
                for (const DenseGroup& g : std::get<DenseBlock>(block.payload).groups) {
                    apply_dense(g, x, y);
                }
                return;
            case BlockFormat::LOW_RANK: {
                const LowRankBlock& lr = std::get<LowRankBlock>(block.payload);
                for (const LowRankGroup& g : lr.groups) {
                    apply_low_rank(g, x, y);
                }
                for (const DenseGroup& g : lr.dense) {
                    apply_dense(g, x, y);
                }
                return;
            }
        }
    }

}  // namespace bolt
