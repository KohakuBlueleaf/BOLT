#include "bolt/backend/solve/transport.hpp"

#include <algorithm>

namespace bolt {

    namespace {

        SparseRows csr(int rows, const std::vector<int>& r, const std::vector<int>& c,
                       const std::vector<Real>& v) {
            SparseRows a;
            a.start.assign(static_cast<std::size_t>(rows) + 1, 0);
            for (const int row : r) {
                a.start[static_cast<std::size_t>(row) + 1] += 1;
            }
            for (int i = 0; i < rows; ++i) {
                a.start[static_cast<std::size_t>(i) + 1] +=
                    a.start[static_cast<std::size_t>(i)];
            }
            a.cols.resize(r.size());
            a.vals.resize(r.size());
            std::vector<int> fill(a.start.begin(), a.start.end() - 1);
            for (std::size_t k = 0; k < r.size(); ++k) {
                const std::size_t at = static_cast<std::size_t>(fill[static_cast<std::size_t>(r[k])]++);
                a.cols[at] = c[k];
                a.vals[at] = v[k];
            }
            return a;
        }

    }  // namespace

    Transport make_transport(const AssembledScene& scene, const StorageMode& mode) {
        const int n = scene.numbering.entry_count;
        const Triplets& h = scene.handover;
        const Triplets& g = scene.table.G;
        std::vector<int> rows = h.rows, cols = h.cols;
        std::vector<Real> vals = h.vals;
        rows.insert(rows.end(), g.rows.begin(), g.rows.end());
        cols.insert(cols.end(), g.cols.begin(), g.cols.end());
        vals.insert(vals.end(), g.vals.begin(), g.vals.end());
        Transport t;
        t.H = csr(n, rows, cols, vals);
        t.sink.assign(static_cast<std::size_t>(n), 0.0);
        t.lost.assign(static_cast<std::size_t>(n), 0.0);
        t.lines.assign(static_cast<std::size_t>(n), 0.0);
        std::vector<Real> column(static_cast<std::size_t>(n), 0.0);
        for (std::size_t k = 0; k < vals.size(); ++k) {
            column[static_cast<std::size_t>(cols[k])] += vals[k];
        }
        for (int e = 0; e < n; ++e) {
            if (scene.faces.entry_side(e) != SIDE_OUT) {
                continue;
            }
            const std::size_t i = static_cast<std::size_t>(e);
            t.sink[i] = scene.table.sink.empty() ? Real(0) : scene.table.sink[i];
            t.lines[i] = scene.table.lines.empty() ? Real(0) : scene.table.lines[i];
            t.lost[i] = 1.0 - column[i] - t.sink[i] - t.lines[i];
        }
        t.mode = mode;
        if (mode.format == BlockFormat::SPARSE) {
            return t;
        }
        // The groups of H: every piece of the scene, its out-entries a column group and
        // its in-entries a row group, numbered compactly a piece after another.
        const Interface& faces = scene.faces;
        const int pieces = static_cast<int>(faces.pieces.size());
        CellEntries groups;
        groups.pieces.resize(static_cast<std::size_t>(pieces));
        std::vector<int> column_of(static_cast<std::size_t>(n), -1),
            row_of(static_cast<std::size_t>(n), -1);
        for (int p = 0; p < pieces; ++p) {
            const int squares = faces.squares_of(faces.pieces[static_cast<std::size_t>(p)].cell);
            groups.in_group.push_back({groups.in_count(), squares});
            groups.out_group.push_back({groups.out_count(), squares});
            for (int q = 0; q < squares; ++q) {
                const int out = faces.entry(p, SIDE_OUT, q), in = faces.entry(p, SIDE_IN, q);
                column_of[static_cast<std::size_t>(out)] = groups.in_count();
                row_of[static_cast<std::size_t>(in)] = groups.out_count();
                groups.in_ref.push_back({p, q});
                groups.out_ref.push_back({p, q});
                t.column_entry.push_back(out);
                t.row_entry.push_back(in);
            }
        }
        Block block;
        block.from = {SetKind::IN, 0};
        block.to = {SetKind::OUT, 0};
        SparseBlock table;
        table.rows.reserve(vals.size());
        table.cols.reserve(vals.size());
        table.vals.reserve(vals.size());
        for (std::size_t k = 0; k < vals.size(); ++k) {
            table.rows.push_back(row_of[static_cast<std::size_t>(rows[k])]);
            table.cols.push_back(column_of[static_cast<std::size_t>(cols[k])]);
            table.vals.push_back(Colour{vals[k], vals[k], vals[k]});
        }
        block.payload = std::move(table);
        t.stored = convert_block(block, groups, mode);
        return t;
    }

    void apply_transport(const Transport& transport, const std::vector<Colour>& x,
                         std::vector<Colour>& y) {
        y.assign(x.size(), Colour{});
        if (transport.mode.format != BlockFormat::SPARSE) {
            // The converted block on the compact numbering: gather, apply, scatter.
            std::vector<Colour> xc(transport.column_entry.size()), yc(transport.row_entry.size());
            for (std::size_t j = 0; j < xc.size(); ++j) {
                xc[j] = x[static_cast<std::size_t>(transport.column_entry[j])];
            }
            apply_block(transport.stored, xc, yc);
            for (std::size_t i = 0; i < yc.size(); ++i) {
                y[static_cast<std::size_t>(transport.row_entry[i])] = yc[i];
            }
            return;
        }
        const SparseRows& h = transport.H;
        const int rows = h.rows();
        // In parallel only where the product is large enough to pay for the threads.
#pragma omp parallel for schedule(static) if (h.vals.size() > 500000)
        for (int i = 0; i < rows; ++i) {
            Colour s{};
            for (int k = h.start[static_cast<std::size_t>(i)];
                 k < h.start[static_cast<std::size_t>(i) + 1]; ++k) {
                s = s + h.vals[static_cast<std::size_t>(k)] *
                            x[static_cast<std::size_t>(h.cols[static_cast<std::size_t>(k)])];
            }
            y[static_cast<std::size_t>(i)] = s;
        }
    }

    BlockCost transport_cost(const Transport& transport) {
        if (transport.mode.format != BlockFormat::SPARSE) {
            return cost_of(transport.stored);
        }
        BlockCost c;
        c.stored = c.multiply_adds = static_cast<long>(transport.H.vals.size());
        return c;
    }

    SparseRows transposed(const SparseRows& a, int columns) {
        std::vector<int> r, c;
        std::vector<Real> v;
        for (int i = 0; i < a.rows(); ++i) {
            for (int k = a.start[static_cast<std::size_t>(i)];
                 k < a.start[static_cast<std::size_t>(i) + 1]; ++k) {
                r.push_back(a.cols[static_cast<std::size_t>(k)]);
                c.push_back(i);
                v.push_back(a.vals[static_cast<std::size_t>(k)]);
            }
        }
        return csr(columns, r, c, v);
    }

}  // namespace bolt
