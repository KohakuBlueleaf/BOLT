#include "bolt/solve/entry_errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>

#include "bolt/field/store.hpp"
#include "bolt/io/npy.hpp"

namespace bolt {

    namespace {

        // A light relative to a reference radiance, the larger over the channels; a light
        // over a zero reference is infinite unless it is zero itself.
        double relative(Colour d, Colour ref) {
            double worst = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                const double a = std::abs(d[ch]);
                if (a == 0.0) {
                    continue;
                }
                worst = std::max(worst, ref[ch] > 0.0 ? a / ref[ch]
                                                      : std::numeric_limits<double>::infinity());
            }
            return worst;
        }

        Colour absolute(Colour c) { return {std::abs(c.x), std::abs(c.y), std::abs(c.z)}; }

        // The stretches [lo, hi] of the polygons' edges lying on the line where coordinate
        // `axis` (0: s, 1: t) equals `at`.
        std::vector<std::pair<double, double>> on_line(const ConvexSet& set, int axis, double at,
                                                       double tol) {
            std::vector<std::pair<double, double>> out;
            for (const Polygon& p : set) {
                for (std::size_t i = 0; i < p.size(); ++i) {
                    const Vec2 a = p[i], b = p[(i + 1) % p.size()];
                    const double ca = axis == 0 ? a.x : a.y, cb = axis == 0 ? b.x : b.y;
                    if (std::abs(ca - at) <= tol && std::abs(cb - at) <= tol) {
                        const double oa = axis == 0 ? a.y : a.x, ob = axis == 0 ? b.y : b.x;
                        out.push_back({std::min(oa, ob), std::max(oa, ob)});
                    }
                }
            }
            return out;
        }

        bool overlap(const std::vector<std::pair<double, double>>& a,
                     const std::vector<std::pair<double, double>>& b, double tol) {
            for (const auto& [a0, a1] : a) {
                for (const auto& [b0, b1] : b) {
                    if (std::min(a1, b1) - std::max(a0, b0) > tol) {
                        return true;
                    }
                }
            }
            return false;
        }

    }  // namespace

    std::vector<std::vector<int>> edge_neighbours(const Interface& itf) {
        const int np = static_cast<int>(itf.pieces.size());
        std::vector<std::vector<int>> nb(static_cast<std::size_t>(np));
        for (int a = 0; a < np; ++a) {
            const PositionPiece& A = itf.pieces[static_cast<std::size_t>(a)];
            const int fi = itf.face_index(A.cell, A.face);
            const int nu = itf.face_nu[static_cast<std::size_t>(fi)];
            const int nv = itf.face_nv[static_cast<std::size_t>(fi)];
            // The neighbouring grid cells across A's four grid lines.
            const int du[4] = {1, -1, 0, 0}, dv[4] = {0, 0, 1, -1};
            for (int k = 0; k < 4; ++k) {
                const int iu = A.iu + du[k], iv = A.iv + dv[k];
                if (iu < 0 || iu >= nu || iv < 0 || iv >= nv) {
                    continue;
                }
                const int axis = du[k] != 0 ? 0 : 1;
                const int cells = axis == 0 ? nu : nv;
                const double at =
                    static_cast<double>(axis == 0 ? std::max(A.iu, iu) : std::max(A.iv, iv)) /
                    cells;
                const double tol = 1e-12;
                const double len_tol = 1e-9 / (axis == 0 ? nv : nu);
                const auto sa = on_line(A.polygons, axis, at, tol);
                if (sa.empty()) {
                    continue;
                }
                for (const int b : itf.grid[static_cast<std::size_t>(fi)]
                                           [static_cast<std::size_t>(iu + nu * iv)]) {
                    const PositionPiece& B = itf.pieces[static_cast<std::size_t>(b)];
                    if (B.part != A.part) {
                        continue;
                    }
                    if (overlap(sa, on_line(B.polygons, axis, at, tol), len_tol)) {
                        nb[static_cast<std::size_t>(a)].push_back(b);
                    }
                }
            }
        }
        return nb;
    }

    EntryErrors entry_errors(const Interface& itf, const FieldForm& ff, const Transport& tr,
                             const std::vector<Colour>& S, const Solution& sol) {
        const int N = itf.entry_count();
        const std::size_t n = static_cast<std::size_t>(N);
        const std::size_t cells = itf.regions.size();
        EntryErrors ee;
        ee.eps_dir.assign(n, 0.0);
        ee.eps_pos.assign(n, 0.0);
        // L_ref: the mean radiance entering each cell.
        std::vector<Colour> in_flux(cells);
        std::vector<double> in_measure(cells, 0.0);
        for (int e = 0; e < N; ++e) {
            if (itf.entry_side(e) != SIDE_IN) {
                continue;
            }
            const std::size_t c =
                static_cast<std::size_t>(itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))].cell);
            in_flux[c] = in_flux[c] + sol.xu[static_cast<std::size_t>(e)];
            in_measure[c] += itf.measure(e);
        }
        ee.L_ref.assign(cells, {});
        for (std::size_t c = 0; c < cells; ++c) {
            if (in_measure[c] > 0.0) {
                ee.L_ref[c] = (1.0 / in_measure[c]) * in_flux[c];
            }
        }
        auto cell_of = [&](int e) {
            return static_cast<std::size_t>(
                itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))].cell);
        };
        auto radiance = [&](const std::vector<Colour>& v, int e) {
            return (1.0 / itf.measure(e)) * v[static_cast<std::size_t>(e)];
        };

        // Out-entries, in direction: the passage's lights and the scattered part, which is
        // the rest of the solved u (F1 xu + S at the fixed point, so that an entry of one
        // light has eps_dir 0 exactly).
        const Csr F0 = csr_of(N, ff.F0);
        (void)S;
#pragma omp parallel for schedule(dynamic, 256)
        for (int e = 0; e < N; ++e) {
            if (itf.entry_side(e) != SIDE_OUT) {
                continue;
            }
            const std::size_t i = static_cast<std::size_t>(e);
            const double m = itf.measure(e);
            const Colour mean = radiance(sol.u, e);
            Colour sum{}, passing{};
            double passed = 0.0;
            for (int k = F0.start[i]; k < F0.start[i + 1]; ++k) {
                const int j = F0.cols[static_cast<std::size_t>(k)];
                const double share = F0.vals[static_cast<std::size_t>(k)].x * itf.measure(j);
                passed += share;
                passing = passing + F0.vals[static_cast<std::size_t>(k)].x *
                                        sol.xu[static_cast<std::size_t>(j)];
                sum = sum + share * absolute(radiance(sol.xu, j) - mean);
            }
            const double rest = m - passed;
            if (rest > 1e-12 * m) {
                const Colour scattered = sol.u[i] - passing;
                sum = sum + rest * absolute((1.0 / rest) * scattered - mean);
            }
            ee.eps_dir[i] = relative((1.0 / m) * sum, ee.L_ref[cell_of(e)]);
        }

        // Out-entries, in position: the first difference over edge-sharing pieces.
        const std::vector<std::vector<int>> nb = edge_neighbours(itf);
#pragma omp parallel for schedule(dynamic, 256)
        for (int e = 0; e < N; ++e) {
            if (itf.entry_side(e) != SIDE_OUT) {
                continue;
            }
            const int p = itf.entry_piece(e), k = itf.entry_square(e);
            const Colour mean = radiance(sol.u, e);
            double worst = 0.0;
            for (const int q : nb[static_cast<std::size_t>(p)]) {
                const int f = itf.entry(q, SIDE_OUT, k);
                worst = std::max(worst, relative(radiance(sol.u, f) - mean,
                                                 ee.L_ref[cell_of(e)]));
            }
            ee.eps_pos[static_cast<std::size_t>(e)] = worst;
        }

        // In-entries, through the hand-over (rows of H: in-entries).
#pragma omp parallel for schedule(dynamic, 256)
        for (int E = 0; E < N; ++E) {
            if (itf.entry_side(E) != SIDE_IN) {
                continue;
            }
            const std::size_t i = static_cast<std::size_t>(E);
            const double m = itf.measure(E);
            const Colour ref = ee.L_ref[cell_of(E)];
            const Colour mean = radiance(sol.xu, E);
            Colour lights{};
            double dir = 0.0, pos = 0.0, handed = 0.0;
            for (int k = tr.H.start[i]; k < tr.H.start[i + 1]; ++k) {
                const int o = tr.H.cols[static_cast<std::size_t>(k)];
                const double share = tr.H.vals[static_cast<std::size_t>(k)].x * itf.measure(o);
                const double w = share / m;
                handed += share;
                // Its own eps, carried from its cell's L_ref to E's.
                const Colour ref_o = ee.L_ref[cell_of(o)];
                const std::size_t io = static_cast<std::size_t>(o);
                dir += w * relative(ee.eps_dir[io] * ref_o, ref);
                pos += w * relative(ee.eps_pos[io] * ref_o, ref);
                lights = lights + share * absolute(radiance(sol.u, o) - mean);
            }
            const double rest = m - handed;
            if (rest > 1e-12 * m) {
                lights = lights + rest * absolute(mean);  // the sink's share: 0 in u
            }
            ee.eps_dir[i] = dir + relative((1.0 / m) * lights, ref);
            ee.eps_pos[i] = pos;
        }
        return ee;
    }

    void print_entry_errors(const Interface& itf, const EntryErrors& ee,
                            const std::vector<char>& lit, double threshold) {
        const std::size_t cells = itf.regions.size();
        std::vector<std::vector<double>> dir(cells), pos(cells);
        std::vector<long> all(cells, 0);
        for (int e = 0; e < itf.entry_count(); ++e) {
            const std::size_t c =
                static_cast<std::size_t>(itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))].cell);
            all[c] += 1;
            // The statistics are over the entries that hold light (the others are 0).
            if (!lit[static_cast<std::size_t>(e)]) {
                continue;
            }
            dir[c].push_back(ee.eps_dir[static_cast<std::size_t>(e)]);
            pos[c].push_back(ee.eps_pos[static_cast<std::size_t>(e)]);
        }
        for (std::size_t c = 0; c < cells; ++c) {
            if (dir[c].empty()) {
                continue;
            }
            const double above = static_cast<double>(std::count_if(
                dir[c].begin(), dir[c].end(), [&](double v) { return v > threshold; }));
            const std::size_t mid = dir[c].size() / 2;
            std::nth_element(dir[c].begin(), dir[c].begin() + static_cast<long>(mid), dir[c].end());
            const double dmed = dir[c][mid];
            const double dmax = *std::max_element(dir[c].begin(), dir[c].end());
            std::nth_element(pos[c].begin(), pos[c].begin() + static_cast<long>(mid), pos[c].end());
            const double pmed = pos[c][mid];
            const double pmax = *std::max_element(pos[c].begin(), pos[c].end());
            std::printf("    %-14s %6ld entries, %6zu holding light: eps_dir median %.3e largest "
                        "%.3e; eps_pos median %.3e largest %.3e; eps_dir above %.2f: %.1f %%\n",
                        itf.regions[c].name.c_str(), all[c], dir[c].size(), dmed, dmax, pmed, pmax,
                        threshold, 100.0 * above / static_cast<double>(dir[c].size()));
        }
    }

    void save_entry_errors(const std::string& dir, const EntryErrors& ee) {
        std::filesystem::create_directories(dir);
        write_npy(dir + "/eps_dir.npy", ee.eps_dir);
        write_npy(dir + "/eps_pos.npy", ee.eps_pos);
        write_colours(dir + "/L_ref.npy", ee.L_ref);
    }

    EntryErrors load_entry_errors(const std::string& dir) {
        EntryErrors ee;
        ee.eps_dir = read_npy_f8(dir + "/eps_dir.npy");
        ee.eps_pos = read_npy_f8(dir + "/eps_pos.npy");
        ee.L_ref = read_colours(dir + "/L_ref.npy");
        return ee;
    }

}  // namespace bolt
