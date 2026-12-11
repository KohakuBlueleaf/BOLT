#include "bolt/earlier/solve/solve.hpp"

#include <algorithm>
#include <cmath>

#include <chrono>
#include <filesystem>

#include "bolt/backend/empty/table.hpp"
#include "bolt/earlier/field/store.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/earlier/solve/coarse.hpp"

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

    }  // namespace

    void Csr::apply(const std::vector<Colour>& x, std::vector<Colour>& y) const {
        // In parallel only where the product is large enough to pay for the threads.
#pragma omp parallel for schedule(static) if (vals.size() > 500000)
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
                   const std::vector<Colour>& S, double tol, int block) {
        const int n = itf.entry_count();
        const std::size_t nn = static_cast<std::size_t>(n);
        ColourTriplets all = ff.F0;
        all.rows.insert(all.rows.end(), ff.F1.rows.begin(), ff.F1.rows.end());
        all.cols.insert(all.cols.end(), ff.F1.cols.begin(), ff.F1.cols.end());
        all.vals.insert(all.vals.end(), ff.F1.vals.begin(), ff.F1.vals.end());
        const Csr F = csr_of(n, all);
        Solution s;
        const auto t0 = std::chrono::steady_clock::now();
        // One application of T: the products F (H u) and the add of S, a channel.
        s.apply_count = static_cast<double>(F.vals.size() + tr.H.vals.size()) + n;
        int unknowns = 0;
        s.coarse_block = block >= 0 ? block : coarse_block_size(itf, s.apply_count, &unknowns);
        const Coarse coarse(itf, F, tr.H, s.coarse_block);
        const auto t1 = std::chrono::steady_clock::now();
        s.coarse_unknowns = coarse.unknowns();
        s.factor_count = std::pow(static_cast<double>(s.coarse_unknowns), 3.0) / 3.0;
        s.build_count = coarse.build_count();
        s.correction_count = coarse.correction_count();
        std::vector<Colour> x(nn), next(nn), d(nn);
        s.u = S;
        for (int it = 1;; ++it) {
            // The plain round u' = T u + S.
            tr.H.apply(s.u, x);
            F.apply(x, next);
            for (std::size_t e = 0; e < nn; ++e) {
                next[e] = next[e] + S[e];
            }
            double worst = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                double change = 0.0, total = 0.0;
                for (std::size_t e = 0; e < nn; ++e) {
                    const double v = next[e][ch];
                    change += std::abs(v - s.u[e][ch]);
                    total += std::abs(v);
                }
                worst = std::max(worst, total > 0.0 ? change / total : 0.0);
            }
            for (std::size_t e = 0; e < nn; ++e) {
                d[e] = next[e] - s.u[e];
            }
            s.u.swap(next);
            s.iterations = it;
            // The stop reads the plain round's own change, before the correction.
            if (worst <= tol) {
                break;
            }
            coarse.correct(d, s.u);
        }
        s.xu.assign(nn, {});
        tr.H.apply(s.u, s.xu);
        const auto t2 = std::chrono::steady_clock::now();
        s.setup_seconds = std::chrono::duration<double>(t1 - t0).count();
        s.loop_seconds = std::chrono::duration<double>(t2 - t1).count();
        return s;
    }

    Ledger ledger(const Interface& itf, const FieldForm& ff, const Transport& tr,
                  const LampEnd& le, const Solution& s) {
        Ledger l;
        l.emitted = le.emitted;
        l.entered = le.entered;
        l.lamp_sink = le.sink + le.env_sink;
        l.lamp_absorbed = le.absorbed;
        l.lamp_cut = le.cut;
        l.lamp_lost = le.lost;
        for (int e = 0; e < itf.entry_count(); ++e) {
            const std::size_t i = static_cast<std::size_t>(e);
            if (itf.entry_side(e) == SIDE_IN) {
                const Colour x = s.xu[i];
                l.absorbed = l.absorbed + ff.absorbed[i] * x;
                l.cut = l.cut + ff.cut[i] * x;
                l.lost = l.lost + ff.lost[i] * x;
            } else {
                l.S = l.S + le.S[i];
                l.sink = l.sink + tr.sink[i] * s.u[i];
                l.lost = l.lost + tr.lost[i] * s.u[i];
            }
        }
        l.residual = l.emitted + l.entered - l.lamp_sink - l.lamp_absorbed - l.lamp_cut - l.lamp_lost -
                     l.absorbed - l.sink - l.lost - l.cut;
        return l;
    }

    void save_solution(const std::string& dir, const Solution& s, const LampEnd& le) {
        std::filesystem::create_directories(dir);
        write_colours(dir + "/u.npy", s.u);
        write_colours(dir + "/xu.npy", s.xu);
        write_colours(dir + "/S.npy", le.S);
        write_colours(dir + "/S_env.npy", le.S_env);
        write_colours(dir + "/lamp_totals.npy", {le.emitted, le.sink, le.absorbed, le.cut,
                                                 le.lost, le.entered, le.env_sink});
        write_npy(dir + "/counts.npy",
                  std::vector<double>{
                      static_cast<double>(s.iterations), static_cast<double>(le.lamp_p),
                      static_cast<double>(le.lamp_d), static_cast<double>(le.lines),
                      static_cast<double>(le.env_p), static_cast<double>(le.env_d),
                      static_cast<double>(le.env_lines)});
    }

    Solution load_solution(const std::string& dir) {
        Solution s;
        s.u = read_colours(dir + "/u.npy");
        s.xu = read_colours(dir + "/xu.npy");
        s.iterations = static_cast<int>(read_npy_f8(dir + "/counts.npy")[0]);
        return s;
    }

    LampEnd load_lamp_end(const std::string& dir) {
        LampEnd le;
        le.S = read_colours(dir + "/S.npy");
        le.S_env = read_colours(dir + "/S_env.npy");
        const std::vector<Colour> t = read_colours(dir + "/lamp_totals.npy");
        le.emitted = t[0];
        le.sink = t[1];
        le.absorbed = t[2];
        le.cut = t[3];
        le.lost = t[4];
        le.entered = t[5];
        le.env_sink = t[6];
        const std::vector<double> c = read_npy_f8(dir + "/counts.npy");
        le.lamp_p = static_cast<int>(c[1]);
        le.lamp_d = static_cast<int>(c[2]);
        le.lines = static_cast<long>(c[3]);
        le.env_p = static_cast<int>(c[4]);
        le.env_d = static_cast<int>(c[5]);
        le.env_lines = static_cast<long>(c[6]);
        return le;
    }

    std::string solve_dir(const std::string& field, int m, int q, int lamp_p, int lamp_d,
                          int env_p, int env_d) {
        return field + "/solve_m" + std::to_string(m) + "_q" + std::to_string(q) + "_lamp" +
               std::to_string(lamp_p) + "x" + std::to_string(lamp_d) + "_env" +
               std::to_string(env_p) + "x" + std::to_string(env_d);
    }

}  // namespace bolt
