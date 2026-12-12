#include "bolt/backend/solve/relation.hpp"

#include <stdexcept>
#include <string>

namespace bolt {

    EntryRelation make_relation(int entries, int unknowns, const std::vector<RelationValue>& values,
                                std::vector<Colour> kept, std::vector<Colour> lost,
                                std::vector<char> by_lines, const RelationMaking& made) {
        const std::size_t n = static_cast<std::size_t>(entries);
        if (entries < 0 || unknowns < entries || kept.size() != n || lost.size() != n) {
            throw std::invalid_argument("make_relation: kept and lost are by global entry, the "
                                        "unknowns are the entries and more");
        }
        const std::size_t m = static_cast<std::size_t>(unknowns);
        EntryRelation r;
        r.entries = entries;
        r.unknowns = unknowns;
        r.kept = std::move(kept);
        r.lost = std::move(lost);
        r.by_lines = std::move(by_lines);
        r.made = made;
        r.row_start.assign(n + 1, 0);
        r.col_start.assign(m + 1, 0);
        for (const RelationValue& v : values) {
            if (v.in < 0 || v.in >= entries || v.out < 0 || v.out >= unknowns) {
                throw std::invalid_argument("make_relation: an unknown is out of range");
            }
            r.row_start[static_cast<std::size_t>(v.in) + 1] += 1;
            r.col_start[static_cast<std::size_t>(v.out) + 1] += 1;
        }
        for (std::size_t i = 0; i < n; ++i) {
            r.row_start[i + 1] += r.row_start[i];
        }
        for (std::size_t i = 0; i < m; ++i) {
            r.col_start[i + 1] += r.col_start[i];
        }
        r.row_out.resize(values.size());
        r.row_weight.resize(values.size());
        r.col_in.resize(values.size());
        r.col_weight.resize(values.size());
        std::vector<int> row_fill(r.row_start.begin(), r.row_start.end() - 1);
        std::vector<int> col_fill(r.col_start.begin(), r.col_start.end() - 1);
        for (const RelationValue& v : values) {
            const std::size_t a = static_cast<std::size_t>(row_fill[static_cast<std::size_t>(v.in)]++);
            r.row_out[a] = v.out;
            r.row_weight[a] = v.weight;
            const std::size_t b = static_cast<std::size_t>(col_fill[static_cast<std::size_t>(v.out)]++);
            r.col_in[b] = v.in;
            r.col_weight[b] = v.weight;
        }
        return r;
    }

    void apply_relation(const EntryRelation& r, const std::vector<Colour>& x,
                        std::vector<Colour>& y) {
        if (x.size() < static_cast<std::size_t>(r.entries) ||
            y.size() < static_cast<std::size_t>(r.unknowns)) {
            throw std::invalid_argument("apply_relation: x has fewer places than entries or y "
                                        "fewer than unknowns");
        }
        // In parallel only where the product is large enough to pay for the threads.
#pragma omp parallel for schedule(static) if (r.col_in.size() > 200000)
        for (int o = 0; o < r.unknowns; ++o) {
            Colour sum{};
            for (int k = r.col_start[static_cast<std::size_t>(o)];
                 k < r.col_start[static_cast<std::size_t>(o) + 1]; ++k) {
                sum = sum + r.col_weight[static_cast<std::size_t>(k)] *
                                x[static_cast<std::size_t>(r.col_in[static_cast<std::size_t>(k)])];
            }
            y[static_cast<std::size_t>(o)] = y[static_cast<std::size_t>(o)] + sum;
        }
    }

    long apply_relation_private(const EntryRelation& r, const std::vector<Colour>& x,
                                std::vector<Colour>& y) {
        if (x.size() < static_cast<std::size_t>(r.entries) ||
            y.size() < static_cast<std::size_t>(r.unknowns)) {
            throw std::invalid_argument("apply_relation_private: x has fewer places than entries "
                                        "or y fewer than unknowns");
        }
        long values = 0;
        for (int o = r.entries; o < r.unknowns; ++o) {
            Colour sum{};
            for (int k = r.col_start[static_cast<std::size_t>(o)];
                 k < r.col_start[static_cast<std::size_t>(o) + 1]; ++k) {
                sum = sum + r.col_weight[static_cast<std::size_t>(k)] *
                                x[static_cast<std::size_t>(r.col_in[static_cast<std::size_t>(k)])];
                ++values;
            }
            y[static_cast<std::size_t>(o)] = y[static_cast<std::size_t>(o)] + sum;
        }
        return values;
    }

    void apply_crossings(const EntryRelation& r, const std::vector<Colour>& x,
                         std::vector<Colour>& y) {
        if (r.cross_start.empty()) {
            return;
        }
        for (int i = 0; i < r.entries; ++i) {
            const Colour xi = x[static_cast<std::size_t>(i)];
            for (int k = r.cross_start[static_cast<std::size_t>(i)];
                 k < r.cross_start[static_cast<std::size_t>(i) + 1]; ++k) {
                const std::size_t e = static_cast<std::size_t>(r.cross_entry[static_cast<std::size_t>(k)]);
                y[e] = y[e] + r.cross_weight[static_cast<std::size_t>(k)] * xi;
            }
        }
    }

    EntryRelation relation_from_kept_blocks(const Operators& ops, const AssembledScene& scene,
                                            const std::vector<char>& by_lines) {
        const EntryNumbering& num = scene.numbering;
        if (by_lines.size() != ops.parts.size()) {
            throw std::invalid_argument(
                "relation_from_kept_blocks: by_lines is a vector by cell");
        }
        const std::size_t n = static_cast<std::size_t>(num.entry_count);
        std::vector<RelationValue> values;
        std::vector<Colour> kept(n), lost(n);
        std::vector<char> chosen(by_lines.size(), 0);
        for (std::size_t c = 0; c < ops.parts.size(); ++c) {
            if (!by_lines[c] || !ops.parts[c]) {
                continue;
            }
            chosen[c] = 1;
            for (const Block& blk : ops.parts[c]->blocks) {
                if (blk.arrival != Arrival::KEPT || blk.from.kind != SetKind::IN ||
                    blk.to.kind != SetKind::OUT) {
                    continue;
                }
                if (blk.format() == BlockFormat::APPLY) {
                    throw std::invalid_argument(
                        "relation_from_kept_blocks: cell " + std::to_string(c) +
                        " has a KEPT block in the APPLY format: its columns cannot be read");
                }
                const SparseBlock t = triplets_of(blk);
                for (std::size_t k = 0; k < t.vals.size(); ++k) {
                    const int in = num.in_global[c][static_cast<std::size_t>(t.cols[k])];
                    const int out = num.out_global[c][static_cast<std::size_t>(t.rows[k])];
                    values.push_back({in, out, t.vals[k]});
                    kept[static_cast<std::size_t>(in)] =
                        kept[static_cast<std::size_t>(in)] + t.vals[k];
                }
            }
        }
        return make_relation(num.entry_count, num.unknown_count, values, std::move(kept),
                             std::move(lost), std::move(chosen), RelationMaking{});
    }

}  // namespace bolt
