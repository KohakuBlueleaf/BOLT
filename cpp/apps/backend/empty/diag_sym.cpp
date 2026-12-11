// diag_sym SCENE n K q: a diagnostic (not a stage): the empty space's table made exactly
// reciprocal and conserving from what it has. F[e, o] = G[e, o] nu_o (flux); its reversal
// F'[e, o] = F[rev(o), rev(e)] (rev: the same piece, the other side, the mirrored square);
// S = (F + F') / 2; then one diagonal x by symmetric Sinkhorn so that every out-entry's
// column x_o sum_e S[e, o] x_e plus its sink flux equals nu_o (the rows then hold by
// symmetry). Prints rows and columns before and after, and how far x is from 1.
#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (argc < 5) {
        std::fprintf(stderr, "usage: diag_sym SCENE n K q\n");
        return 2;
    }
    const std::string name = argv[1];
    const int n = std::stoi(argv[2]), K = std::stoi(argv[3]), q = std::stoi(argv[4]);
    const Interface itf = build_interface(scene_by_name(name, 16, 9), n, K);
    const EmptyTable t = empty_table(itf, q);
    const int ne = itf.entry_count();
    auto rev = [&](int e) {
        const int p = itf.entry_piece(e);
        return itf.entry(p, 1 - itf.entry_side(e),
                         reversed_square(itf.entry_square(e), itf.K_of(itf.pieces[p].cell)));
    };
    // Flux and its symmetric part, keyed (row, col).
    std::unordered_map<long, Real> F;
    for (std::size_t k = 0; k < t.G.vals.size(); ++k) {
        F[static_cast<long>(t.G.rows[k]) * ne + t.G.cols[k]] += t.G.vals[k] * itf.measure(t.G.cols[k]);
    }
    std::unordered_map<long, Real> S;
    for (const auto& [key, v] : F) {
        const int e = static_cast<int>(key / ne), o = static_cast<int>(key % ne);
        S[key] += 0.5 * v;
        S[static_cast<long>(rev(o)) * ne + rev(e)] += 0.5 * v;
    }
    // Rows (in-entries that receive) and columns (exposed out-entries).
    auto report = [&](const char* what, const std::unordered_map<long, Real>& M,
                      const std::vector<Real>& x) {
        std::vector<Real> row(ne, 0.0), col(ne, 0.0);
        for (const auto& [key, v] : M) {
            const int e = static_cast<int>(key / ne), o = static_cast<int>(key % ne);
            const Real s = x.empty() ? v : x[rev(e)] * v * x[o];
            row[e] += s;
            col[o] += s;
        }
        Real rmean = 0.0, rmax = 0.0, rw = 0.0, cmax = 0.0;
        for (int e = 0; e < ne; ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            if (itf.parts[p.part].shared) {
                continue;
            }
            const Real nu = itf.measure(e);
            if (itf.entry_side(e) == SIDE_IN && row[e] > 0.0) {
                const Real R = row[e] / nu;
                rmean += nu * std::fabs(R - 1.0);
                rw += nu;
                rmax = std::max<Real>(rmax, std::fabs(R - 1.0));
            }
            if (itf.entry_side(e) == SIDE_OUT) {
                const Real sink = t.sink[e] * nu * (x.empty() ? 1.0 : x[e]);
                cmax = std::max<Real>(cmax, std::fabs((col[e] + sink) / nu - 1.0));
            }
        }
        std::printf("  %-28s rows: mean |R - 1| %.3e largest %.3e; columns: largest |sum - 1| "
                    "%.3e; values %zu\n", what, rmean / rw, rmax, cmax, M.size());
    };
    std::printf("%s n %d K %d q %d:\n", name.c_str(), n, K, q);
    report("the table", F, {});
    report("its symmetric part", S, {});
    // Symmetric Sinkhorn on the out-entries: x_o <- sqrt(x_o (nu_o - sink_o) / (S x)_o), the
    // column of o taken through rev to the in-entries.
    std::vector<Real> x(ne, 1.0);
    for (int it = 0; it < 500; ++it) {
        std::vector<Real> sx(ne, 0.0);
        for (const auto& [key, v] : S) {
            const int e = static_cast<int>(key / ne), o = static_cast<int>(key % ne);
            sx[o] += v * x[rev(e)];
        }
        Real change = 0.0;
        for (int o = 0; o < ne; ++o) {
            if (itf.entry_side(o) != SIDE_OUT || sx[o] <= 0.0) {
                continue;
            }
            const Real want = itf.measure(o) * (1.0 - t.sink[o]);
            const Real nx = std::sqrt(x[o] * want / sx[o]);
            change = std::max<Real>(change, std::fabs(nx - x[o]));
            x[o] = nx;
        }
        if (change < numerics().check_same_values) {
            break;
        }
    }
    for (int e = 0; e < ne; ++e) {
        if (itf.entry_side(e) == SIDE_IN) {
            x[e] = x[rev(e)];
        }
    }
    report("symmetric, scaled", S, x);
    Real xmax = 0.0, xmean = 0.0, xw = 0.0;
    for (int o = 0; o < ne; ++o) {
        if (itf.entry_side(o) == SIDE_OUT && !itf.parts[itf.pieces[itf.entry_piece(o)].part].shared) {
            xmax = std::max<Real>(xmax, std::fabs(x[o] - 1.0));
            xmean += itf.measure(o) * std::fabs(x[o] - 1.0);
            xw += itf.measure(o);
        }
    }
    std::printf("  the scaling x: mean |x - 1| %.3e, largest %.3e\n", xmean / xw, xmax);
    return 0;
}
