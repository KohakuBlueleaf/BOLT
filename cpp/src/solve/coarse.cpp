#include "bolt/solve/coarse.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <cmath>
#include <stdexcept>

namespace bolt {

    namespace {

        // LU with partial pivoting of the n x n row-major a, in place; the row of each step's
        // pivot in piv.
        void factor(std::vector<double>& a, std::vector<int>& piv, int n) {
            piv.resize(static_cast<std::size_t>(n));
            for (int k = 0; k < n; ++k) {
                int best = k;
                double big = std::abs(a[static_cast<std::size_t>(k) * n + k]);
                for (int i = k + 1; i < n; ++i) {
                    const double v = std::abs(a[static_cast<std::size_t>(i) * n + k]);
                    if (v > big) {
                        big = v;
                        best = i;
                    }
                }
                if (big == 0.0) {
                    throw std::runtime_error("Coarse: the coarse matrix is singular");
                }
                piv[static_cast<std::size_t>(k)] = best;
                if (best != k) {
                    std::swap_ranges(a.begin() + static_cast<long>(k) * n,
                                     a.begin() + static_cast<long>(k + 1) * n,
                                     a.begin() + static_cast<long>(best) * n);
                }
                const double* row = &a[static_cast<std::size_t>(k) * n];
                const double inv = 1.0 / row[k];
                // In parallel only where a step's update is large enough to pay for the
                // threads (about a million multiply-adds).
                const long work = static_cast<long>(n - k) * static_cast<long>(n - k);
#pragma omp parallel for schedule(static) if (work > 1000000)
                for (int i = k + 1; i < n; ++i) {
                    double* r = &a[static_cast<std::size_t>(i) * n];
                    const double l = r[k] * inv;
                    r[k] = l;
                    if (l != 0.0) {
                        for (int j = k + 1; j < n; ++j) {
                            r[j] -= l * row[j];
                        }
                    }
                }
            }
        }

        void lu_solve(const std::vector<double>& a, const std::vector<int>& piv, int n,
                      std::vector<double>& b) {
            for (int k = 0; k < n; ++k) {
                std::swap(b[static_cast<std::size_t>(k)],
                          b[static_cast<std::size_t>(piv[static_cast<std::size_t>(k)])]);
            }
            for (int i = 0; i < n; ++i) {
                double s = b[static_cast<std::size_t>(i)];
                const double* r = &a[static_cast<std::size_t>(i) * n];
                for (int j = 0; j < i; ++j) {
                    s -= r[j] * b[static_cast<std::size_t>(j)];
                }
                b[static_cast<std::size_t>(i)] = s;
            }
            for (int i = n - 1; i >= 0; --i) {
                double s = b[static_cast<std::size_t>(i)];
                const double* r = &a[static_cast<std::size_t>(i) * n];
                for (int j = i + 1; j < n; ++j) {
                    s -= r[j] * b[static_cast<std::size_t>(j)];
                }
                b[static_cast<std::size_t>(i)] = s / r[i];
            }
        }

    }  // namespace

    std::vector<int> coarse_blocks(const Interface& itf, int b, int* blocks) {
        std::vector<int> out(itf.pieces.size());
        std::map<std::array<int, 5>, int> id;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const PositionPiece& pc = itf.pieces[p];
            // b = 1: the piece itself; b > 1: the pieces of one part of a face in one b x b
            // block of its grid; a face: the pieces of one part of a face.
            const int ip = static_cast<int>(p);
            const std::array<int, 5> key =
                b == 1 ? std::array<int, 5>{-1, ip, 0, 0, 0}
                : b == FACE_BLOCK
                    ? std::array<int, 5>{pc.cell, pc.face, pc.part, 0, 0}
                    : std::array<int, 5>{pc.cell, pc.face, pc.part, pc.iu / b, pc.iv / b};
            const auto [it, fresh] = id.try_emplace(key, static_cast<int>(id.size()));
            out[p] = it->second;
        }
        *blocks = static_cast<int>(id.size());
        return out;
    }

    int coarse_block_size(const Interface& itf, double apply_count, int* unknowns) {
        int largest = 1;
        for (std::size_t f = 0; f < itf.face_nu.size(); ++f) {
            largest = std::max({largest, itf.face_nu[f], itf.face_nv[f]});
        }
        for (int b = 1; b < largest; b *= 2) {
            int nc = 0;
            coarse_blocks(itf, b, &nc);
            const double factor = static_cast<double>(nc) * nc * nc / 3.0;
            if (factor <= 8.0 * apply_count) {
                *unknowns = nc;
                return b;
            }
        }
        coarse_blocks(itf, FACE_BLOCK, unknowns);
        return FACE_BLOCK;
    }

    Coarse::Coarse(const Interface& itf, const Csr& F, const Csr& H, int b) : itf_(itf) {
        block_ = coarse_blocks(itf, b, &nc_);
        const int N = itf.entry_count();
        // Each block's out-entries and their shares of its measure.
        entries_.assign(static_cast<std::size_t>(nc_), {});
        shares_.assign(static_cast<std::size_t>(nc_), {});
        std::vector<double> measure(static_cast<std::size_t>(nc_), 0.0);
        for (int p = 0; p < static_cast<int>(itf.pieces.size()); ++p) {
            const std::size_t c = static_cast<std::size_t>(block_[static_cast<std::size_t>(p)]);
            const int KK = itf.squares_of(itf.pieces[static_cast<std::size_t>(p)].cell);
            for (int k = 0; k < KK; ++k) {
                const int e = itf.entry(p, SIDE_OUT, k);
                entries_[c].push_back(e);
                shares_[c].push_back(itf.measure(e));
                measure[c] += itf.measure(e);
            }
        }
        for (std::size_t c = 0; c < entries_.size(); ++c) {
            for (double& w : shares_[c]) {
                w /= measure[c];
            }
        }
        std::vector<int> block_of_entry(static_cast<std::size_t>(N), -1);
        std::vector<double> share_of_entry(static_cast<std::size_t>(N), 0.0);
        for (std::size_t c = 0; c < entries_.size(); ++c) {
            for (std::size_t k = 0; k < entries_[c].size(); ++k) {
                block_of_entry[static_cast<std::size_t>(entries_[c][k])] = static_cast<int>(c);
                share_of_entry[static_cast<std::size_t>(entries_[c][k])] = shares_[c][k];
            }
        }
        // R T = (R F) H: F's rows summed into their block first (a product a nonzero of
        // F), then the block's row of R F times H (a product a nonzero of R F times the row
        // of H it meets). Both rows are accumulated in dense rows of each thread's own
        // (sized by the entry count, not by threads).
        std::vector<std::vector<int>> cols(static_cast<std::size_t>(nc_));
        std::vector<std::vector<Colour>> vals(static_cast<std::size_t>(nc_));
        double products = 0.0;
        // In parallel only for a large F (each thread holds two rows of the entries' size).
#pragma omp parallel if (F.vals.size() > 2000000) reduction(+ : products)
        {
            std::vector<Colour> rf(static_cast<std::size_t>(N)), acc(static_cast<std::size_t>(N));
            std::vector<char> rf_used(static_cast<std::size_t>(N), 0), used(static_cast<std::size_t>(N), 0);
            std::vector<int> rf_touched, touched;
#pragma omp for schedule(dynamic, 4)
            for (int c = 0; c < nc_; ++c) {
                // (R F)'s row c.
                for (const int ei : entries_[static_cast<std::size_t>(c)]) {
                    const std::size_t e = static_cast<std::size_t>(ei);
                    for (int a = F.start[e]; a < F.start[e + 1]; ++a) {
                        const std::size_t j = static_cast<std::size_t>(F.cols[static_cast<std::size_t>(a)]);
                        if (!rf_used[j]) {
                            rf_used[j] = 1;
                            rf_touched.push_back(static_cast<int>(j));
                        }
                        rf[j] = rf[j] + F.vals[static_cast<std::size_t>(a)];
                        products += 1.0;
                    }
                }
                // Times H, in increasing column of R F (a fixed order of the sums).
                std::sort(rf_touched.begin(), rf_touched.end());
                for (const int ji : rf_touched) {
                    const std::size_t j = static_cast<std::size_t>(ji);
                    const Colour f = rf[j];
                    products += H.start[j + 1] - H.start[j];
                    for (int bb = H.start[j]; bb < H.start[j + 1]; ++bb) {
                        const std::size_t o =
                            static_cast<std::size_t>(H.cols[static_cast<std::size_t>(bb)]);
                        if (!used[o]) {
                            used[o] = 1;
                            touched.push_back(static_cast<int>(o));
                        }
                        acc[o] = acc[o] + f * H.vals[static_cast<std::size_t>(bb)];
                    }
                    rf[j] = {};
                    rf_used[j] = 0;
                }
                rf_touched.clear();
                std::sort(touched.begin(), touched.end());
                for (const int o : touched) {
                    cols[static_cast<std::size_t>(c)].push_back(o);
                    vals[static_cast<std::size_t>(c)].push_back(acc[static_cast<std::size_t>(o)]);
                    acc[static_cast<std::size_t>(o)] = {};
                    used[static_cast<std::size_t>(o)] = 0;
                }
                touched.clear();
            }
        }
        RT_.rows = nc_;
        RT_.start.assign(static_cast<std::size_t>(nc_) + 1, 0);
        for (int c = 0; c < nc_; ++c) {
            RT_.start[static_cast<std::size_t>(c) + 1] =
                RT_.start[static_cast<std::size_t>(c)] +
                static_cast<int>(cols[static_cast<std::size_t>(c)].size());
        }
        for (int c = 0; c < nc_; ++c) {
            RT_.cols.insert(RT_.cols.end(), cols[static_cast<std::size_t>(c)].begin(),
                            cols[static_cast<std::size_t>(c)].end());
            RT_.vals.insert(RT_.vals.end(), vals[static_cast<std::size_t>(c)].begin(),
                            vals[static_cast<std::size_t>(c)].end());
        }
        build_count_ = products + static_cast<double>(RT_.vals.size());
        correction_count_ = static_cast<double>(RT_.vals.size()) +
                            static_cast<double>(nc_) * nc_ + static_cast<double>(N);
        // A_c = I - (R T) P, a channel.
        const std::size_t n2 = static_cast<std::size_t>(nc_) * static_cast<std::size_t>(nc_);
        for (int ch = 0; ch < 3; ++ch) {
            lu_[ch].assign(n2, 0.0);
            for (int c = 0; c < nc_; ++c) {
                lu_[ch][static_cast<std::size_t>(c) * nc_ + c] = 1.0;
                for (int a = RT_.start[static_cast<std::size_t>(c)];
                     a < RT_.start[static_cast<std::size_t>(c) + 1]; ++a) {
                    const std::size_t o = static_cast<std::size_t>(RT_.cols[static_cast<std::size_t>(a)]);
                    const int q = block_of_entry[o];
                    lu_[ch][static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] -=
                        RT_.vals[static_cast<std::size_t>(a)][ch] * share_of_entry[o];
                }
            }
            factor(lu_[ch], pivot_[ch], nc_);
        }
    }

    void Coarse::correct(const std::vector<Colour>& d, std::vector<Colour>& u) const {
        std::vector<Colour> r(static_cast<std::size_t>(nc_));
        RT_.apply(d, r);
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<double> b(static_cast<std::size_t>(nc_));
            for (int c = 0; c < nc_; ++c) {
                b[static_cast<std::size_t>(c)] = r[static_cast<std::size_t>(c)][ch];
            }
            lu_solve(lu_[ch], pivot_[ch], nc_, b);
            for (int c = 0; c < nc_; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                for (std::size_t k = 0; k < entries_[ci].size(); ++k) {
                    Colour& v = u[static_cast<std::size_t>(entries_[ci][k])];
                    const double add = b[ci] * shares_[ci][k];
                    (ch == 0 ? v.x : ch == 1 ? v.y : v.z) += add;
                }
            }
        }
    }

}  // namespace bolt
