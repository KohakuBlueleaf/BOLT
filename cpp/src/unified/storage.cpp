#include "bolt/unified/storage.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>

#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {

        // Sweeps of the one-sided Jacobi SVD before it is called not converged: the
        // method converges quadratically, a count that is never reached on a matrix of
        // this size is a fault, not a setting.
        constexpr int MAX_SWEEPS = 60;

        // The singular value decomposition A = U S V^T of an R x C matrix (row-major)
        // by one-sided Jacobi rotations of its columns: U (R x k), S, V (C x k) with
        // the singular values in decreasing order, k = C.
        struct Svd {
            std::vector<Real> U, S, V;
        };

        Svd svd(const std::vector<Real>& A, std::size_t R, std::size_t C) {
            std::vector<Real> W = A, Vm(C * C, 0.0);
            for (std::size_t j = 0; j < C; ++j) {
                Vm[j * C + j] = 1.0;
            }
            const Real eps = numerics().svd_orthogonal;
            // The squared Frobenius norm: a pair of columns whose lengths' product is
            // below eps x this has nothing left to rotate (a column of rounding noise).
            Real total2 = 0.0;
            for (const Real v : A) {
                total2 += v * v;
            }
            bool rotated = true;
            for (int sweep = 0; rotated; ++sweep) {
                if (sweep == MAX_SWEEPS) {
                    throw std::runtime_error("svd: the Jacobi sweeps did not converge");
                }
                rotated = false;
                for (std::size_t p = 0; p + 1 < C; ++p) {
                    for (std::size_t q = p + 1; q < C; ++q) {
                        Real alpha = 0.0, beta = 0.0, gamma = 0.0;
                        for (std::size_t i = 0; i < R; ++i) {
                            alpha += W[i * C + p] * W[i * C + p];
                            beta += W[i * C + q] * W[i * C + q];
                            gamma += W[i * C + p] * W[i * C + q];
                        }
                        if (!(std::abs(gamma) > eps * std::sqrt(alpha * beta)) ||
                            !(alpha * beta > eps * eps * total2 * total2)) {
                            continue;
                        }
                        rotated = true;
                        const Real zeta = (beta - alpha) / (2.0 * gamma);
                        const Real t = (zeta >= 0.0 ? 1.0 : -1.0) /
                                       (std::abs(zeta) + std::sqrt(1.0 + zeta * zeta));
                        const Real c = 1.0 / std::sqrt(1.0 + t * t), s = c * t;
                        for (std::size_t i = 0; i < R; ++i) {
                            const Real wp = W[i * C + p], wq = W[i * C + q];
                            W[i * C + p] = c * wp - s * wq;
                            W[i * C + q] = s * wp + c * wq;
                        }
                        for (std::size_t i = 0; i < C; ++i) {
                            const Real vp = Vm[i * C + p], vq = Vm[i * C + q];
                            Vm[i * C + p] = c * vp - s * vq;
                            Vm[i * C + q] = s * vp + c * vq;
                        }
                    }
                }
            }
            std::vector<Real> sigma(C);
            for (std::size_t j = 0; j < C; ++j) {
                Real n2 = 0.0;
                for (std::size_t i = 0; i < R; ++i) {
                    n2 += W[i * C + j] * W[i * C + j];
                }
                sigma[j] = std::sqrt(n2);
            }
            std::vector<std::size_t> order(C);
            for (std::size_t j = 0; j < C; ++j) {
                order[j] = j;
            }
            std::stable_sort(
                order.begin(), order.end(),
                [&](std::size_t a, std::size_t b) { return sigma[a] > sigma[b]; });
            Svd out;
            out.U.assign(R * C, 0.0);
            out.V.assign(C * C, 0.0);
            out.S.assign(C, 0.0);
            for (std::size_t k = 0; k < C; ++k) {
                const std::size_t j = order[k];
                out.S[k] = sigma[j];
                for (std::size_t i = 0; i < R; ++i) {
                    out.U[i * C + k] = sigma[j] > 0.0 ? W[i * C + j] / sigma[j] : 0.0;
                }
                for (std::size_t i = 0; i < C; ++i) {
                    out.V[i * C + k] = Vm[i * C + j];
                }
            }
            return out;
        }

        // The channel `ch` of a Colour.
        Real channel(Colour c, int ch) {
            return ch == 0 ? c.x : ch == 1 ? c.y : c.z;
        }

        // One pair of groups: its entries as a matrix, rows x cols (row i of the
        // group's out-entries, column j of its in-entries).
        struct Sub {
            std::vector<int> rows, cols;
            std::vector<Colour> values;
        };

        // The pairs of groups of a block's triplets, by (column group, row group) in
        // increasing order: each pair's key and its triplets (indices into the triplets,
        // in their order), without the sub-blocks' values (made a pair at a time).
        struct Pairs {
            SparseBlock triplets;
            std::vector<std::pair<int, int>> keys;
            // Pair p owns order[begin[p]] .. order[begin[p + 1] - 1].
            std::vector<std::size_t> order, begin;
        };

        Pairs pairs_of(const Block& block, const CellEntries& e) {
            Pairs out;
            out.triplets = triplets_of(block);
            const SparseBlock& t = out.triplets;
            std::vector<std::pair<int, int>> key(t.vals.size());
            for (std::size_t k = 0; k < t.vals.size(); ++k) {
                if (!(t.cols[k] >= 0 && t.cols[k] < e.in_count() && t.rows[k] >= 0 &&
                      t.rows[k] < e.out_count())) {
                    throw std::invalid_argument(
                        "convert_block: an index of the block is outside the entries");
                }
                key[k] = {e.in_ref[static_cast<std::size_t>(t.cols[k])].piece,
                          e.out_ref[static_cast<std::size_t>(t.rows[k])].piece};
            }
            out.order.resize(t.vals.size());
            for (std::size_t k = 0; k < out.order.size(); ++k) {
                out.order[k] = k;
            }
            // Stable: a pair's triplets keep their order (the sums of repeated entries).
            std::stable_sort(out.order.begin(), out.order.end(),
                             [&](std::size_t a, std::size_t b) { return key[a] < key[b]; });
            for (std::size_t k = 0; k < out.order.size(); ++k) {
                if (k == 0 || key[out.order[k]] != key[out.order[k - 1]]) {
                    out.keys.push_back(key[out.order[k]]);
                    out.begin.push_back(k);
                }
            }
            out.begin.push_back(out.order.size());
            return out;
        }

        // The sub-block of pair p: rows the out-entries of its row group, columns the
        // in-entries of its column group, the triplets summed into it.
        Sub sub_of(const Pairs& pairs, std::size_t p, const CellEntries& e) {
            const auto [cp, rp] = pairs.keys[p];
            const EntryGroup rg = e.out_group[static_cast<std::size_t>(rp)];
            const EntryGroup cg = e.in_group[static_cast<std::size_t>(cp)];
            Sub s;
            for (int i = 0; i < rg.count; ++i) {
                s.rows.push_back(rg.first + i);
            }
            for (int j = 0; j < cg.count; ++j) {
                s.cols.push_back(cg.first + j);
            }
            s.values.assign(s.rows.size() * s.cols.size(), Colour{});
            const SparseBlock& t = pairs.triplets;
            for (std::size_t a = pairs.begin[p]; a < pairs.begin[p + 1]; ++a) {
                const std::size_t k = pairs.order[a];
                const std::size_t i = static_cast<std::size_t>(t.rows[k] - rg.first);
                const std::size_t j = static_cast<std::size_t>(t.cols[k] - cg.first);
                Colour& v = s.values[i * s.cols.size() + j];
                v = v + t.vals[k];
            }
            return s;
        }

        // The values DENSE stores for the pairs: rows x columns summed over them.
        long dense_values(const Pairs& pairs, const CellEntries& e) {
            long total = 0;
            for (const auto& [cp, rp] : pairs.keys) {
                total += static_cast<long>(e.out_group[static_cast<std::size_t>(rp)].count) *
                         static_cast<long>(e.in_group[static_cast<std::size_t>(cp)].count);
            }
            return total;
        }

        // The block's size in the mode when it cannot be allocated: std::runtime_error
        // naming the pairs, the table's values and the values and bytes as dense pairs.
        [[noreturn]] void cannot_hold(const Pairs& pairs, const CellEntries& e, const char* mode) {
            const long values = dense_values(pairs, e);
            throw std::runtime_error(
                std::string("convert_block: the block cannot be held in ") + mode + ": " +
                std::to_string(pairs.keys.size()) + " pairs of groups holding " +
                std::to_string(pairs.triplets.vals.size()) + " values of the table, " +
                std::to_string(values) + " values as dense pairs (" +
                std::to_string(values * static_cast<long>(sizeof(Colour))) + " bytes)");
        }

        // Runs make(p) for every pair, in parallel over the pairs; the first exception
        // of any pair is thrown after the loop (an allocation that fails: cannot_hold).
        template <class Make>
        void for_pairs(const Pairs& pairs, const CellEntries& e, const char* mode, Make make) {
            std::exception_ptr failure;
            bool out_of_memory = false;
            const long n = static_cast<long>(pairs.keys.size());
#pragma omp parallel for schedule(dynamic, 16)
            for (long p = 0; p < n; ++p) {
                try {
                    make(static_cast<std::size_t>(p));
                } catch (const std::bad_alloc&) {
#pragma omp critical(bolt_storage_failure)
                    out_of_memory = true;
                } catch (...) {
#pragma omp critical(bolt_storage_failure)
                    {
                        if (!failure) {
                            failure = std::current_exception();
                        }
                    }
                }
            }
            if (out_of_memory) {
                cannot_hold(pairs, e, mode);
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
        }

        // The factor pair of a sub-block at the tolerance: the rank is the largest over
        // the channels of the least rank whose tail is within tolerance x the channel's
        // norm; the channel's factors are its own (zeros beyond its rank).
        // After the truncation every column of the pair is brought back to the original
        // column's sum, a channel at a time, by a factor on the right factor's row of
        // that column (the rank and the stored count are unchanged): a truncation may
        // move light between the rows of a column, never change its sum. A column whose
        // truncated sum is zero (or of the other sign) while the original's is not
        // cannot be scaled:
        // `*exact` is then false and the caller keeps the pair dense.
        LowRankGroup factor(const Sub& s, Real tolerance, bool* exact,
                            ConversionReport* report) {
            const std::size_t R = s.rows.size(), C = s.cols.size();
            std::vector<Svd> channels(3);
            std::vector<std::size_t> rank(3, 0);
            for (int ch = 0; ch < 3; ++ch) {
                std::vector<Real> A(R * C);
                for (std::size_t k = 0; k < A.size(); ++k) {
                    A[k] = channel(s.values[k], ch);
                }
                channels[static_cast<std::size_t>(ch)] = svd(A, R, C);
                const std::vector<Real>& S = channels[static_cast<std::size_t>(ch)].S;
                Real total = 0.0;
                for (const Real v : S) {
                    total += v * v;
                }
                // The least r with sum_{k >= r} S_k^2 <= tolerance^2 total.
                Real tail = 0.0;
                std::size_t r = S.size();
                while (r > 0 &&
                       tail + S[r - 1] * S[r - 1] <= tolerance * tolerance * total) {
                    tail += S[r - 1] * S[r - 1];
                    --r;
                }
                rank[static_cast<std::size_t>(ch)] = r;
            }
            const std::size_t k = std::max({rank[0], rank[1], rank[2]});
            LowRankGroup g;
            g.rows = s.rows;
            g.cols = s.cols;
            g.rank = static_cast<int>(k);
            g.left.assign(R * k, Colour{});
            g.right.assign(C * k, Colour{});
            for (int ch = 0; ch < 3; ++ch) {
                const Svd& d = channels[static_cast<std::size_t>(ch)];
                for (std::size_t r = 0; r < rank[static_cast<std::size_t>(ch)]; ++r) {
                    for (std::size_t i = 0; i < R; ++i) {
                        Colour& l = g.left[i * k + r];
                        (ch == 0 ? l.x : ch == 1 ? l.y : l.z) = d.U[i * C + r] * d.S[r];
                    }
                    for (std::size_t j = 0; j < C; ++j) {
                        Colour& rt = g.right[j * k + r];
                        (ch == 0 ? rt.x : ch == 1 ? rt.y : rt.z) = d.V[j * C + r];
                    }
                }
            }
            *exact = true;
            std::vector<Colour> left_sum(k);
            for (std::size_t r = 0; r < k; ++r) {
                for (std::size_t i = 0; i < R; ++i) {
                    left_sum[r] = left_sum[r] + g.left[i * k + r];
                }
            }
            std::vector<Colour> scale(C, Colour{1.0, 1.0, 1.0});
            Real largest_change = 0.0;
            for (std::size_t j = 0; j < C && *exact; ++j) {
                Colour original{}, truncated{};
                // The column's L1 error of the truncation, relative to its L1 norm, a
                // channel each: a column the truncation did not represent to the
                // tolerance (its error above the tolerance times the column) is not
                // corrected by a scale (the scale would be the error's size, with the
                // cancelling parts of the truncated column amplified with it): its pair
                // stays dense.
                Colour error_l1{}, norm_l1{};
                for (std::size_t i = 0; i < R; ++i) {
                    Colour t{};
                    for (std::size_t r = 0; r < k; ++r) {
                        t = t + g.left[i * k + r] * g.right[j * k + r];
                    }
                    const Colour b = s.values[i * C + j];
                    original = original + b;
                    truncated = truncated + t;
                    for (int ch = 0; ch < 3; ++ch) {
                        (ch == 0   ? error_l1.x
                         : ch == 1 ? error_l1.y
                                   : error_l1.z) +=
                            std::abs(channel(t, ch) - channel(b, ch));
                        (ch == 0   ? norm_l1.x
                         : ch == 1 ? norm_l1.y
                                   : norm_l1.z) += std::abs(channel(b, ch));
                    }
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const Real o = channel(original, ch), t = channel(truncated, ch);
                    Real factor_ch = 1.0;
                    if (o == 0.0 && channel(norm_l1, ch) == 0.0) {
                        // An empty column: nothing to carry, nothing kept.
                        factor_ch = 0.0;
                    } else if (channel(error_l1, ch) >
                                   tolerance * channel(norm_l1, ch) ||
                               !(o / t > 0.0) || !std::isfinite(o / t)) {
                        *exact = false;
                        break;
                    } else {
                        factor_ch = o / t;
                    }
                    if (factor_ch != 0.0) {
                        largest_change =
                            std::max(largest_change, Real(std::abs(factor_ch - 1.0)));
                    }
                    (ch == 0   ? scale[j].x
                     : ch == 1 ? scale[j].y
                               : scale[j].z) = factor_ch;
                }
            }
            if (!*exact) {
                if (report) {
                    report->kept_dense_for_sum += 1;
                }
                return g;
            }
            for (std::size_t j = 0; j < C; ++j) {
                for (std::size_t r = 0; r < k; ++r) {
                    g.right[j * k + r] = scale[j] * g.right[j * k + r];
                }
            }
            if (report) {
                report->factor_pairs += 1;
                report->largest_scale_change =
                    std::max(report->largest_scale_change, largest_change);
            }
            return g;
        }

        DenseGroup dense_of(const Sub& s) {
            DenseGroup d;
            d.rows = s.rows;
            d.cols = s.cols;
            d.values = s.values;
            return d;
        }

        bool goes_in_to_out(const Block& b) {
            return b.from.kind == SetKind::IN && b.to.kind == SetKind::OUT;
        }

    }  // namespace

    Block convert_block(const Block& block, const CellEntries& entries,
                        const StorageMode& mode, ConversionReport* report) {
        if (!goes_in_to_out(block)) {
            throw std::invalid_argument(
                "convert_block: a block is converted from the in-entries to the "
                "out-entries");
        }
        if (block.format() == BlockFormat::APPLY) {
            throw std::invalid_argument(
                "convert_block: an APPLY block has no stored values");
        }
        Block out;
        out.from = block.from;
        out.to = block.to;
        out.arrival = block.arrival;
        switch (mode.format) {
        case BlockFormat::SPARSE: {
            const SparseBlock t = triplets_of(block);
            std::vector<int> group_of_column;
            for (int c = 0; c < entries.in_count(); ++c) {
                group_of_column.push_back(
                    entries.in_ref[static_cast<std::size_t>(c)].piece);
            }
            out.payload = make_sparse_block(t.rows, t.cols, t.vals, group_of_column,
                                            static_cast<int>(entries.pieces.size()));
            return out;
        }
        case BlockFormat::DENSE: {
            const Pairs pairs = pairs_of(block, entries);
            DenseBlock d;
            try {
                d.groups.resize(pairs.keys.size());
            } catch (const std::bad_alloc&) {
                cannot_hold(pairs, entries, "DENSE");
            }
            for_pairs(pairs, entries, "DENSE", [&](std::size_t p) {
                d.groups[p] = dense_of(sub_of(pairs, p, entries));
            });
            out.payload = std::move(d);
            return out;
        }
        case BlockFormat::LOW_RANK: {
            const Pairs pairs = pairs_of(block, entries);
            // A pair's result: its factor pair, or (`dense`) the pair kept dense; and
            // what its conversion reports.
            struct Made {
                bool dense = false;
                LowRankGroup group;
                DenseGroup kept;
                ConversionReport report;
            };
            std::vector<Made> made(pairs.keys.size());
            for_pairs(pairs, entries, "LOW_RANK", [&](std::size_t p) {
                const Sub s = sub_of(pairs, p, entries);
                const std::size_t R = s.rows.size(), C = s.cols.size();
                Made& m = made[p];
                bool exact = true;
                LowRankGroup g = factor(s, mode.tolerance, &exact, &m.report);
                const std::size_t rank = static_cast<std::size_t>(g.rank);
                if (exact && rank * (R + C) < R * C) {
                    m.group = std::move(g);
                } else {
                    m.dense = true;
                    m.kept = dense_of(s);
                }
            });
            LowRankBlock lr;
            for (Made& m : made) {
                if (report) {
                    report->factor_pairs += m.report.factor_pairs;
                    report->kept_dense_for_sum += m.report.kept_dense_for_sum;
                    report->largest_scale_change =
                        std::max(report->largest_scale_change, m.report.largest_scale_change);
                }
                if (m.dense) {
                    lr.dense.push_back(std::move(m.kept));
                } else {
                    lr.groups.push_back(std::move(m.group));
                }
            }
            out.payload = std::move(lr);
            return out;
        }
        case BlockFormat::APPLY:
            break;
        }
        throw std::invalid_argument(
            "convert_block: the mode is SPARSE, DENSE or LOW_RANK");
    }

    FieldPart convert_field_part(const FieldPart& part, const CellEntries& entries,
                                 const StorageMode& mode, ConversionReport* report) {
        FieldPart out;
        out.sets = part.sets;
        out.first_rays = part.first_rays;
        for (const Block& b : part.blocks) {
            if (goes_in_to_out(b) && b.format() != BlockFormat::APPLY) {
                out.blocks.push_back(convert_block(b, entries, mode, report));
            } else {
                out.blocks.push_back(b);
            }
        }
        return out;
    }

    BlockCost cost_of(const Block& block) {
        BlockCost c;
        const auto dense = [&c](const DenseGroup& g) {
            c.stored += static_cast<long>(g.values.size());
            c.multiply_adds += static_cast<long>(g.rows.size() * g.cols.size());
        };
        switch (block.format()) {
        case BlockFormat::SPARSE:
            c.stored = c.multiply_adds =
                static_cast<long>(std::get<SparseBlock>(block.payload).vals.size());
            break;
        case BlockFormat::DENSE:
            for (const DenseGroup& g : std::get<DenseBlock>(block.payload).groups) {
                dense(g);
            }
            break;
        case BlockFormat::LOW_RANK: {
            const LowRankBlock& lr = std::get<LowRankBlock>(block.payload);
            for (const LowRankGroup& g : lr.groups) {
                const long stored = static_cast<long>(g.left.size() + g.right.size());
                c.stored += stored;
                c.multiply_adds += stored;
            }
            for (const DenseGroup& g : lr.dense) {
                dense(g);
            }
            break;
        }
        case BlockFormat::APPLY:
            break;
        }
        return c;
    }

    BlockCost cost_of(const FieldPart& part) {
        BlockCost total;
        for (const Block& b : part.blocks) {
            if (b.from.kind == SetKind::PRODUCT || b.to.kind == SetKind::PRODUCT) {
                continue;
            }
            const BlockCost c = cost_of(b);
            total.stored += c.stored;
            total.multiply_adds += c.multiply_adds;
        }
        return total;
    }

    RankHistogram ranks_of(const Block& block) {
        RankHistogram h;
        if (block.format() != BlockFormat::LOW_RANK) {
            return h;
        }
        const LowRankBlock& lr = std::get<LowRankBlock>(block.payload);
        for (const LowRankGroup& g : lr.groups) {
            h.ranks.push_back(g.rank);
        }
        h.dense_pairs = static_cast<long>(lr.dense.size());
        return h;
    }

}  // namespace bolt
