#include "bolt/backend/solve/dark.hpp"

#include <vector>

#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    namespace {

        bool lit_colour(const Colour& c) {
            return c.x != 0.0 || c.y != 0.0 || c.z != 0.0;
        }

        // The global unknown of an element of a set of a cell.
        int unknown_of(const EntryNumbering& num, std::size_t cell, SetId set, int i) {
            switch (set.kind) {
            case SetKind::IN:
                return num.in_global[cell][static_cast<std::size_t>(i)];
            case SetKind::OUT:
                return num.out_global[cell][static_cast<std::size_t>(i)];
            default:
                return num.private_first[cell][static_cast<std::size_t>(set.index)] + i;
            }
        }

        bool feeds(const Block& blk) {
            return blk.from.kind != SetKind::PRODUCT && blk.to.kind != SetKind::PRODUCT &&
                   blk.from.kind != SetKind::OUT && blk.to.kind != SetKind::IN;
        }

        // Calls edge(from, to) for every edge of the structure: the cells' blocks (a chosen cell's
        // KEPT in-entry blocks are the relation's), the relation's values, the transport. An APPLY
        // block is one `virtual` node: apply_edge(from, virtual) for each unknown it reads and
        // apply_edge(virtual, to) for each it writes.
        template <class Edge>
        void for_each_edge(const Operators& ops, const AssembledScene& scene,
                           const EntryRelation* relation, Edge&& edge, int* virtuals) {
            const EntryNumbering& num = scene.numbering;
            const int base = num.unknown_count;
            int next_virtual = 0;
            for (std::size_t c = 0; c < ops.parts.size(); ++c) {
                if (!ops.parts[c]) {
                    continue;
                }
                for (const Block& blk : ops.parts[c]->blocks) {
                    if (!feeds(blk)) {
                        continue;
                    }
                    if (relation && relation->chosen(c) && blk.arrival == Arrival::KEPT &&
                        blk.from.kind == SetKind::IN) {
                        continue;  // G stands in its place
                    }
                    if (blk.format() == BlockFormat::APPLY) {
                        const int v = base + next_virtual++;
                        const auto count_of = [&](SetId s) {
                            return s.kind == SetKind::IN
                                       ? static_cast<int>(num.in_global[c].size())
                                       : s.kind == SetKind::OUT
                                             ? static_cast<int>(num.out_global[c].size())
                                             : ops.parts[c]->sets[static_cast<std::size_t>(s.index)].count;
                        };
                        for (int i = 0; i < count_of(blk.from); ++i) {
                            edge(unknown_of(num, c, blk.from, i), v);
                        }
                        for (int i = 0; i < count_of(blk.to); ++i) {
                            edge(v, unknown_of(num, c, blk.to, i));
                        }
                        continue;
                    }
                    const SparseBlock t = triplets_of(blk);
                    for (std::size_t k = 0; k < t.vals.size(); ++k) {
                        const int to = unknown_of(num, c, blk.to, t.rows[k]);
                        // A chosen cell's exit of its private light that goes wholly on as lines
                        // (r = 1) leaves no field edge to the out-entry (H's rows stand for it).
                        if (relation && relation->chosen(c) && blk.from.kind == SetKind::PRIVATE &&
                            blk.to.kind == SetKind::OUT && !(relation->scale_of(to) > 0.0)) {
                            continue;
                        }
                        if (lit_colour(t.vals[k])) {
                            edge(unknown_of(num, c, blk.from, t.cols[k]), to);
                        }
                    }
                }
            }
            if (relation) {
                for (int in = 0; in < relation->unknowns; ++in) {
                    for (int k = relation->row_start[static_cast<std::size_t>(in)];
                         k < relation->row_start[static_cast<std::size_t>(in) + 1]; ++k) {
                        if (lit_colour(relation->row_weight[static_cast<std::size_t>(k)])) {
                            edge(in, relation->row_out[static_cast<std::size_t>(k)]);
                        }
                    }
                }
            }
            for (const Triplets* t : {&scene.handover, &scene.table.G}) {
                for (std::size_t k = 0; k < t->vals.size(); ++k) {
                    if (t->vals[k] != 0.0) {
                        edge(t->cols[k], t->rows[k]);
                    }
                }
            }
            *virtuals = next_virtual;
        }

    }  // namespace

    DarkSet dark_unknowns(const Operators& ops, const AssembledScene& scene,
                          const std::vector<Colour>& rhs, const std::vector<Colour>& laid_in,
                          const EntryRelation* relation) {
        const std::size_t unknowns = static_cast<std::size_t>(scene.numbering.unknown_count);
        // Pass 1 counts the edges of every node, pass 2 fills them (CSR): no list of pairs.
        int virtuals = 0;
        std::vector<int> start(unknowns + 1, 0);
        long edges = 0;
        const auto count = [&](int from, int) {
            if (static_cast<std::size_t>(from) >= start.size() - 1) {
                start.resize(static_cast<std::size_t>(from) + 2, 0);
            }
            start[static_cast<std::size_t>(from) + 1] += 1;
            ++edges;
        };
        for_each_edge(ops, scene, relation, count, &virtuals);
        start.resize(unknowns + static_cast<std::size_t>(virtuals) + 1, 0);
        for (std::size_t i = 0; i + 1 < start.size(); ++i) {
            start[i + 1] += start[i];
        }
        std::vector<int> to(static_cast<std::size_t>(edges));
        std::vector<int> fill(start.begin(), start.end() - 1);
        const auto put = [&](int from, int dst) {
            to[static_cast<std::size_t>(fill[static_cast<std::size_t>(from)]++)] = dst;
        };
        for_each_edge(ops, scene, relation, put, &virtuals);
        // The reachability from the sources.
        std::vector<char> lit(unknowns + static_cast<std::size_t>(virtuals), 0);
        std::vector<int> stack;
        const auto light = [&](std::size_t n) {
            if (!lit[n]) {
                lit[n] = 1;
                stack.push_back(static_cast<int>(n));
            }
        };
        for (std::size_t k = 0; k < unknowns; ++k) {
            if (lit_colour(rhs[k]) || lit_colour(laid_in[k])) {
                light(k);
            }
        }
        while (!stack.empty()) {
            const int n = stack.back();
            stack.pop_back();
            for (int k = start[static_cast<std::size_t>(n)]; k < start[static_cast<std::size_t>(n) + 1]; ++k) {
                light(static_cast<std::size_t>(to[static_cast<std::size_t>(k)]));
            }
        }
        DarkSet out;
        out.edges = edges;
        out.dark.assign(unknowns, 0);
        const std::size_t entries = static_cast<std::size_t>(scene.numbering.entry_count);
        for (std::size_t k = 0; k < unknowns; ++k) {
            out.dark[k] = lit[k] ? 0 : 1;
            if (out.dark[k]) {
                (k < entries ? out.dark_entries : out.dark_private) += 1;
            }
        }
        return out;
    }

}  // namespace bolt
