#include "bolt/solve/coarse.hpp"

#include <algorithm>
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

    Coarse::Coarse(const Interface& itf, const Csr& F, const Csr& H) : itf_(itf) {
        np_ = static_cast<int>(itf.pieces.size());
        const int N = itf.entry_count();
        // R T row p = sum over p's out-entries e of F's row e, times H: accumulated in a
        // dense row of each thread's own (sized by the entry count, not by threads).
        std::vector<std::vector<int>> cols(static_cast<std::size_t>(np_));
        std::vector<std::vector<Colour>> vals(static_cast<std::size_t>(np_));
        // In parallel only for a large F (each thread holds a row of the entries' size).
#pragma omp parallel if (F.vals.size() > 2000000)
        {
            std::vector<Colour> acc(static_cast<std::size_t>(N));
            std::vector<char> used(static_cast<std::size_t>(N), 0);
            std::vector<int> touched;
#pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < np_; ++p) {
                const int KK = itf.squares_of(itf.pieces[static_cast<std::size_t>(p)].cell);
                for (int k = 0; k < KK; ++k) {
                    const std::size_t e = static_cast<std::size_t>(itf.entry(p, SIDE_OUT, k));
                    for (int a = F.start[e]; a < F.start[e + 1]; ++a) {
                        const std::size_t j = static_cast<std::size_t>(F.cols[static_cast<std::size_t>(a)]);
                        const Colour f = F.vals[static_cast<std::size_t>(a)];
                        for (int b = H.start[j]; b < H.start[j + 1]; ++b) {
                            const std::size_t o =
                                static_cast<std::size_t>(H.cols[static_cast<std::size_t>(b)]);
                            if (!used[o]) {
                                used[o] = 1;
                                touched.push_back(static_cast<int>(o));
                            }
                            acc[o] = acc[o] + f * H.vals[static_cast<std::size_t>(b)];
                        }
                    }
                }
                std::sort(touched.begin(), touched.end());
                for (const int o : touched) {
                    cols[static_cast<std::size_t>(p)].push_back(o);
                    vals[static_cast<std::size_t>(p)].push_back(acc[static_cast<std::size_t>(o)]);
                    acc[static_cast<std::size_t>(o)] = {};
                    used[static_cast<std::size_t>(o)] = 0;
                }
                touched.clear();
            }
        }
        RT_.rows = np_;
        RT_.start.assign(static_cast<std::size_t>(np_) + 1, 0);
        for (int p = 0; p < np_; ++p) {
            RT_.start[static_cast<std::size_t>(p) + 1] =
                RT_.start[static_cast<std::size_t>(p)] +
                static_cast<int>(cols[static_cast<std::size_t>(p)].size());
        }
        for (int p = 0; p < np_; ++p) {
            RT_.cols.insert(RT_.cols.end(), cols[static_cast<std::size_t>(p)].begin(),
                            cols[static_cast<std::size_t>(p)].end());
            RT_.vals.insert(RT_.vals.end(), vals[static_cast<std::size_t>(p)].begin(),
                            vals[static_cast<std::size_t>(p)].end());
        }
        // A_c = I - (R T) P, a channel.
        const std::size_t n2 = static_cast<std::size_t>(np_) * static_cast<std::size_t>(np_);
        for (int ch = 0; ch < 3; ++ch) {
            lu_[ch].assign(n2, 0.0);
            for (int p = 0; p < np_; ++p) {
                lu_[ch][static_cast<std::size_t>(p) * np_ + p] = 1.0;
                for (int a = RT_.start[static_cast<std::size_t>(p)];
                     a < RT_.start[static_cast<std::size_t>(p) + 1]; ++a) {
                    const int o = RT_.cols[static_cast<std::size_t>(a)];
                    const int q = itf.entry_piece(o);
                    const double share =
                        1.0 / itf.squares_of(itf.pieces[static_cast<std::size_t>(q)].cell);
                    lu_[ch][static_cast<std::size_t>(p) * np_ + q] -=
                        RT_.vals[static_cast<std::size_t>(a)][ch] * share;
                }
            }
            factor(lu_[ch], pivot_[ch], np_);
        }
    }

    void Coarse::correct(const std::vector<Colour>& d, std::vector<Colour>& u) const {
        std::vector<Colour> r(static_cast<std::size_t>(np_));
        RT_.apply(d, r);
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<double> b(static_cast<std::size_t>(np_));
            for (int p = 0; p < np_; ++p) {
                b[static_cast<std::size_t>(p)] = r[static_cast<std::size_t>(p)][ch];
            }
            lu_solve(lu_[ch], pivot_[ch], np_, b);
            for (int p = 0; p < np_; ++p) {
                const int KK = itf_.squares_of(itf_.pieces[static_cast<std::size_t>(p)].cell);
                const double share = b[static_cast<std::size_t>(p)] / KK;
                for (int k = 0; k < KK; ++k) {
                    Colour& v = u[static_cast<std::size_t>(itf_.entry(p, SIDE_OUT, k))];
                    (ch == 0 ? v.x : ch == 1 ? v.y : v.z) += share;
                }
            }
        }
    }

}  // namespace bolt
