#include "bolt/solve/solve.hpp"

#include <algorithm>
#include <cmath>

#include <filesystem>

#include "bolt/empty/table.hpp"
#include "bolt/field/store.hpp"
#include "bolt/io/npy.hpp"

namespace bolt {

    namespace {

        template <class Value>
        Csr build(int rows, const std::vector<int>& r, const std::vector<int>& c,
                  const std::vector<Value>& v, Colour (*as_colour)(const Value&)) {
            Csr a;
            a.rows = rows;
            a.start.assign(static_cast<std::size_t>(rows) + 1, 0);
            for (int row : r) {
                a.start[static_cast<std::size_t>(row) + 1] += 1;
            }
            for (int i = 0; i < rows; ++i) {
                a.start[static_cast<std::size_t>(i) + 1] += a.start[static_cast<std::size_t>(i)];
            }
            a.cols.resize(r.size());
            a.vals.resize(r.size());
            std::vector<int> fill(a.start.begin(), a.start.end() - 1);
            for (std::size_t k = 0; k < r.size(); ++k) {
                const int at = fill[static_cast<std::size_t>(r[k])]++;
                a.cols[static_cast<std::size_t>(at)] = c[k];
                a.vals[static_cast<std::size_t>(at)] = as_colour(v[k]);
            }
            return a;
        }

        Colour same(const Colour& c) { return c; }
        Colour grey(const double& d) { return {d, d, d}; }

        // x <- step(x) until sum |change| <= tol sum |x| in every channel; the count.
        template <class Step>
        int iterate(std::vector<Colour>& x, double tol, Step step) {
            std::vector<Colour> next(x.size());
            for (int it = 1;; ++it) {
                step(x, next);
                double worst = 0.0;
                for (int ch = 0; ch < 3; ++ch) {
                    double change = 0.0, total = 0.0;
                    for (std::size_t e = 0; e < x.size(); ++e) {
                        change += std::abs(next[e][ch] - x[e][ch]);
                        total += std::abs(next[e][ch]);
                    }
                    worst = std::max(worst, total > 0.0 ? change / total : 0.0);
                }
                x.swap(next);
                if (worst <= tol) {
                    return it;
                }
            }
        }

    }  // namespace

    void Csr::apply(const std::vector<Colour>& x, std::vector<Colour>& y) const {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < rows; ++i) {
            Colour s{};
            for (int k = start[static_cast<std::size_t>(i)];
                 k < start[static_cast<std::size_t>(i) + 1]; ++k) {
                s = s + vals[static_cast<std::size_t>(k)] *
                            x[static_cast<std::size_t>(cols[static_cast<std::size_t>(k)])];
            }
            y[static_cast<std::size_t>(i)] = s;
        }
    }

    Csr csr_of(int rows, const ColourTriplets& t) {
        return build<Colour>(rows, t.rows, t.cols, t.vals, &same);
    }

    Csr csr_of(int rows, const Triplets& t) {
        return build<double>(rows, t.rows, t.cols, t.vals, &grey);
    }

    Transport transport(const Interface& itf, int m, int q) {
        Transport tr;
        tr.m = m;
        tr.q = q;
        const int n = itf.entry_count();
        Triplets h = hand_over(itf, m);
        const EmptyTable g = empty_table(itf, q);
        h.rows.insert(h.rows.end(), g.G.rows.begin(), g.G.rows.end());
        h.cols.insert(h.cols.end(), g.G.cols.begin(), g.G.cols.end());
        h.vals.insert(h.vals.end(), g.G.vals.begin(), g.G.vals.end());
        tr.H = csr_of(n, h);
        tr.sink.assign(static_cast<std::size_t>(n), 0.0);
        tr.lost.assign(static_cast<std::size_t>(n), 0.0);
        std::vector<double> column(static_cast<std::size_t>(n), 0.0);
        for (std::size_t k = 0; k < h.vals.size(); ++k) {
            column[static_cast<std::size_t>(h.cols[k])] += h.vals[k];
        }
        for (int e = 0; e < n; ++e) {
            if (itf.entry_side(e) != SIDE_OUT) {
                continue;
            }
            const std::size_t i = static_cast<std::size_t>(e);
            tr.sink[i] = g.sink.empty() ? 0.0 : g.sink[i];
            tr.lost[i] = 1.0 - column[i] - tr.sink[i];
        }
        return tr;
    }

    Solution solve(const Interface& itf, const FieldForm& ff, const Transport& tr,
                   double tol) {
        const int n = itf.entry_count();
        const std::size_t nn = static_cast<std::size_t>(n);
        const Csr F0 = csr_of(n, ff.F0), F1 = csr_of(n, ff.F1);
        ColourTriplets all = ff.F0;
        all.rows.insert(all.rows.end(), ff.F1.rows.begin(), ff.F1.rows.end());
        all.cols.insert(all.cols.end(), ff.F1.cols.begin(), ff.F1.cols.end());
        all.vals.insert(all.vals.end(), ff.F1.vals.begin(), ff.F1.vals.end());
        const Csr F = csr_of(n, all);
        Solution s;
        std::vector<Colour> x(nn);
        // y0 = F0 H y0 + s0.
        s.y0 = ff.s0;
        s.iterations_y0 = iterate(s.y0, tol, [&](const auto& y, auto& next) {
            tr.H.apply(y, x);
            F0.apply(x, next);
            for (std::size_t e = 0; e < nn; ++e) {
                next[e] = next[e] + ff.s0[e];
            }
        });
        s.x0.assign(nn, {});
        tr.H.apply(s.y0, s.x0);
        // u = F H u + F1 H y0 + s1.
        std::vector<Colour> b(nn);
        F1.apply(s.x0, b);
        for (std::size_t e = 0; e < nn; ++e) {
            b[e] = b[e] + ff.s1[e];
        }
        s.u = b;
        s.iterations_u = iterate(s.u, tol, [&](const auto& u, auto& next) {
            tr.H.apply(u, x);
            F.apply(x, next);
            for (std::size_t e = 0; e < nn; ++e) {
                next[e] = next[e] + b[e];
            }
        });
        s.xu.assign(nn, {});
        tr.H.apply(s.u, s.xu);
        return s;
    }

    Ledger ledger(const Interface& itf, const FieldForm& ff, const Transport& tr,
                  const Solution& s) {
        Ledger l;
        l.emitted = ff.emitted;
        l.absorbed = ff.source_absorbed;
        l.cut = ff.source_cut;
        l.lost = ff.source_lost;
        for (int e = 0; e < itf.entry_count(); ++e) {
            const std::size_t i = static_cast<std::size_t>(e);
            if (itf.entry_side(e) == SIDE_IN) {
                const Colour x = s.x0[i] + s.xu[i];
                l.absorbed = l.absorbed + ff.absorbed[i] * x;
                l.cut = l.cut + ff.cut[i] * x;
                l.lost = l.lost + ff.lost[i] * x;
            } else {
                const Colour y = s.y0[i] + s.u[i];
                l.sink = l.sink + tr.sink[i] * y;
                l.lost = l.lost + tr.lost[i] * y;
            }
        }
        l.residual = l.emitted - l.absorbed - l.sink - l.lost - l.cut;
        return l;
    }

    void save_solution(const std::string& dir, const Solution& s) {
        std::filesystem::create_directories(dir);
        write_colours(dir + "/y0.npy", s.y0);
        write_colours(dir + "/u.npy", s.u);
        write_colours(dir + "/x0.npy", s.x0);
        write_colours(dir + "/xu.npy", s.xu);
        write_npy(dir + "/iterations.npy", std::vector<double>{
                                               static_cast<double>(s.iterations_y0),
                                               static_cast<double>(s.iterations_u)});
    }

    Solution load_solution(const std::string& dir) {
        Solution s;
        s.y0 = read_colours(dir + "/y0.npy");
        s.u = read_colours(dir + "/u.npy");
        s.x0 = read_colours(dir + "/x0.npy");
        s.xu = read_colours(dir + "/xu.npy");
        const std::vector<double> it = read_npy_f8(dir + "/iterations.npy");
        s.iterations_y0 = static_cast<int>(it[0]);
        s.iterations_u = static_cast<int>(it[1]);
        return s;
    }

    std::string solve_dir(const std::string& field, int m, int q) {
        return field + "/solve_m" + std::to_string(m) + "_q" + std::to_string(q);
    }

}  // namespace bolt
