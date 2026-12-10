// Check (docs/implementation.md 3, 6.2 and 6.3, the refined grid and the loop build, solve,
// split): on a uniform grid the first difference's neighbours (piece neighbours less those
// in one leaf) are the grid-line neighbours pair for pair (box, big_lamp, two_rooms,
// grid_4 at n 4; the pairs in one grid cell across a cut line and the pairs whose shared
// edge lies on a cut line are printed); on box at n 4: the loop is deterministic (two runs,
// the same splits file byte for byte); with tau above every r nothing is split and the
// products are the uniform grid's to the bit; on the refined interface the field form's
// columns sum to 1 and the ledger closes; every frozen leaf's ratio is at least 3/4; the
// picture at e = 0 (path tracing through the cells) with the splits equals the uniform one.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>

#include "bolt/cells/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/field/store.hpp"
#include "bolt/read/field_read.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/solve/refine.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    void expect(bool ok, const char* what) {
        if (!ok) {
            std::printf("    FAIL: %s\n", what);
            failures += 1;
        }
    }

    // The stretches [lo, hi] of the polygons' edges on the line where coordinate `axis`
    // (0: s, 1: t) equals `at`.
    std::vector<std::pair<Real, Real>> on_line(const ConvexSet& set, int axis, Real at,
                                                   Real tol) {
        std::vector<std::pair<Real, Real>> out;
        for (const Polygon& p : set) {
            for (std::size_t i = 0; i < p.size(); ++i) {
                const Vec2 a = p[i], b = p[(i + 1) % p.size()];
                const Real ca = axis == 0 ? a.x : a.y, cb = axis == 0 ? b.x : b.y;
                if (std::abs(ca - at) <= tol && std::abs(cb - at) <= tol) {
                    const Real oa = axis == 0 ? a.y : a.x, ob = axis == 0 ? b.y : b.x;
                    out.push_back({std::min(oa, ob), std::max(oa, ob)});
                }
            }
        }
        return out;
    }

    bool overlap(const std::vector<std::pair<Real, Real>>& a,
                 const std::vector<std::pair<Real, Real>>& b, Real tol) {
        for (const auto& [a0, a1] : a) {
            for (const auto& [b0, b1] : b) {
                if (std::min(a1, b1) - std::max(a0, b0) > tol) {
                    return true;
                }
            }
        }
        return false;
    }

    // The reference on a uniform grid: the pieces of the same part in the grid cells across
    // each of a piece's four grid lines that share a stretch of that line with it.
    std::vector<std::set<int>> grid_line_neighbours(const Interface& itf) {
        std::vector<std::set<int>> nb(itf.pieces.size());
        for (std::size_t a = 0; a < itf.pieces.size(); ++a) {
            const PositionPiece& A = itf.pieces[a];
            const int fi = itf.face_index(A.cell, A.face);
            const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
            const int du[4] = {1, -1, 0, 0}, dv[4] = {0, 0, 1, -1};
            for (int k = 0; k < 4; ++k) {
                const int iu = A.iu + du[k], iv = A.iv + dv[k];
                if (iu < 0 || iu >= nu || iv < 0 || iv >= nv) {
                    continue;
                }
                const int axis = du[k] != 0 ? 0 : 1;
                const Real at =
                    static_cast<Real>(axis == 0 ? std::max(A.iu, iu) : std::max(A.iv, iv)) /
                    (axis == 0 ? nu : nv);
                const Real tol = numerics().neighbour_edge;
                const auto sa = on_line(A.polygons, axis, at, tol);
                if (sa.empty()) {
                    continue;
                }
                for (const int b : itf.grid[fi][iu + nu * iv]) {
                    const PositionPiece& B = itf.pieces[b];
                    if (B.part == A.part &&
                        overlap(sa, on_line(B.polygons, axis, at, tol), tol)) {
                        nb[a].insert(b);
                    }
                }
            }
        }
        return nb;
    }

    // Whether the two sets have edges on the line of the cut that overlap along it (to tol
    // of the face's coordinates).
    bool on_cut(const ConvexSet& a, const ConvexSet& b, const FaceCut& cut, Real tol) {
        const Vec2 n = (1.0 / std::sqrt(dot(cut.line.n, cut.line.n))) * cut.line.n;
        const Vec2 d{-n.y, n.x};
        auto stretches = [&](const ConvexSet& set) {
            std::vector<std::pair<Real, Real>> out;
            for (const Polygon& p : set) {
                for (std::size_t i = 0; i < p.size(); ++i) {
                    const Vec2 x = p[i], y = p[(i + 1) % p.size()];
                    if (std::abs(dot(n, x - cut.line.q)) <= tol &&
                        std::abs(dot(n, y - cut.line.q)) <= tol) {
                        const Real s0 = dot(d, x - cut.line.q), s1 = dot(d, y - cut.line.q);
                        out.push_back({std::min(s0, s1), std::max(s0, s1)});
                    }
                }
            }
            return out;
        };
        return overlap(stretches(a), stretches(b), tol);
    }

    void neighbours(const char* name) {
        const Scene s = scene_by_name(name, 16, 9);
        const Interface itf = build_interface(s, 4, 4);
        const std::vector<std::vector<int>> nb = edge_neighbours(itf);
        const std::vector<std::set<int>> ref = grid_line_neighbours(itf);
        const std::vector<std::vector<Neighbour>> all = piece_neighbours(itf);
        long pairs = 0, differ = 0, in_leaf = 0, on_cut_line = 0;
        for (std::size_t a = 0; a < itf.pieces.size(); ++a) {
            const std::set<int> mine(nb[a].begin(), nb[a].end());
            pairs += static_cast<long>(mine.size());
            differ += mine == ref[a] ? 0 : 1;
            in_leaf += static_cast<long>(all[a].size() - nb[a].size());
            const PositionPiece& A = itf.pieces[a];
            const int fi = itf.face_index(A.cell, A.face);
            for (const int b : nb[a]) {
                for (const FaceCut& cut : itf.face_cuts[fi]) {
                    if (on_cut(A.polygons, itf.pieces[b].polygons, cut,
                               numerics().neighbour_edge)) {
                        on_cut_line += 1;
                        break;
                    }
                }
            }
        }
        std::printf("  %-9s n 4: %zu pieces, %ld neighbour pairs (ordered), pieces whose set "
                    "differs from the grid lines' %ld; pairs in one leaf across a cut line "
                    "left out %ld; pairs kept whose shared edge lies on a cut line %ld\n",
                    name, itf.pieces.size(), pairs, differ, in_leaf, on_cut_line);
        expect(differ == 0, "the first difference's neighbours are the grid lines'");
    }

    std::string bytes(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    }

    bool same(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].z != b[i].z) {
                return false;
            }
        }
        return true;
    }

    bool same(const ColourTriplets& a, const ColourTriplets& b) {
        return a.rows == b.rows && a.cols == b.cols && same(a.vals, b.vals);
    }

    // The settings of the loop here: box, n 4, K 2, l_p 4, l_d 2, m 4, q 4, lamp 16 x 16.
    Refinement run(const Scene& s, Real T, int rounds) {
        return refine(s, 4, 2, 4, 2, 4, 4, 16, 16, 0, 0, 0.02, T, rounds,
                      [](const RefineRound& r) {
                          std::printf("    round %d: %zu pieces, %d entries, split %d, "
                                      "frozen %d\n",
                                      r.round, r.pieces, r.entries, r.split, r.frozen);
                      });
    }

    // The picture at e = 0 (48 x 27, g 4): the largest pixel difference against `ref` over
    // the mean pixel.
    std::vector<Real> picture(const Scene& s, const Refinement& r) {
        const Ownership own = own_scene(s);
        const FieldReader reader(s, r.itf, make_cells(s, own), make_cells(s, own), r.s.u,
                                 r.s.xu, r.ee.D_dir, r.ee.D_pos, 4, 0.0);
        const int w = s.camera.width, h = s.camera.height;
        std::vector<Real> rgb(static_cast<std::size_t>(3 * w * h));
#pragma omp parallel for schedule(dynamic, 8)
        for (int p = 0; p < w * h; ++p) {
            FieldReadStats st;
            Colour e;
            const Colour c = reader.pixel(p % w, p / w, &e, st);
            for (int ch = 0; ch < 3; ++ch) {
                rgb[static_cast<std::size_t>(3 * p + ch)] = c[ch];
            }
        }
        return rgb;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::printf("the first difference's neighbours on a uniform grid\n");
    for (const char* name : {"box", "big_lamp", "two_rooms", "grid_4"}) {
        neighbours(name);
    }

    const Scene s = scene_by_name("box", 48, 27);
    const std::string dir =
        (std::filesystem::temp_directory_path() / "bolt_check_refine_field").string();
    std::filesystem::create_directories(dir);

    std::printf("the loop on box n 4 (K 2, l_p 4, l_d 2, e 0.02, T 2, 3 rounds), twice\n");
    const Refinement a = run(s, 2.0, 3);
    const Refinement b = run(s, 2.0, 3);
    write_splits(dir + "/a.npy", a.splits);
    write_splits(dir + "/b.npy", b.splits);
    const bool det = bytes(dir + "/a.npy") == bytes(dir + "/b.npy");
    std::printf("  %zu splits in %d rounds, %zu leaves frozen; the two splits files %s\n",
                a.splits.size(), a.rounds, a.frozen.size(), det ? "identical" : "DIFFER");
    expect(det, "the loop is deterministic");
    expect(!a.splits.empty(), "the loop splits on box at T 2");
    expect(read_splits(dir + "/a.npy").size() == a.splits.size(), "the splits read back");

    Real least = INFINITY;
    for (const FrozenLeaf& f : a.frozen) {
        least = std::min(least, f.ratio);
    }
    std::printf("  frozen leaves' least ratio r(child) / r(parent) %.4f\n",
                a.frozen.empty() ? 0.0 : least);
    expect(a.frozen.empty() || least >= 0.75, "every frozen leaf's ratio is at least 3/4");

    const ColumnSums cs = column_sums(a.itf, a.ff);
    const Ledger l = ledger(a.itf, a.ff, a.tr, a.le, a.s);
    Real worst = 0.0;
    for (int ch = 0; ch < 3; ++ch) {
        worst = std::max(worst, std::abs(l.residual[ch]) / l.emitted[ch]);
    }
    std::printf("  refined interface (%zu pieces, %d entries): worst |column sum - 1| %.2e, "
                "smallest value %.2e; ledger residual %.2e\n",
                a.itf.pieces.size(), a.itf.entry_count(), cs.worst, cs.smallest, worst);
    expect(cs.worst <= numerics().check_handover_columns, "columns sum to 1 on the refined interface");
    expect(cs.smallest >= 0.0, "no value negative on the refined interface");
    expect(worst <= numerics().check_ledger, "the ledger closes on the refined interface");

    std::printf("the loop with tau above every r (T 1e6), and the uniform grid\n");
    const Refinement u = run(s, 0.0, 0);
    const Refinement none = run(s, 1e6, 3);
    const bool bits = none.splits.empty() && same(none.ff.F0, u.ff.F0) &&
                      same(none.ff.F1, u.ff.F1) && same(none.ff.absorbed, u.ff.absorbed) &&
                      same(none.le.S, u.le.S) && same(none.s.u, u.s.u) &&
                      same(none.s.xu, u.s.xu) && same(none.ee.D_dir, u.ee.D_dir) &&
                      same(none.ee.D_pos, u.ee.D_pos);
    std::printf("  %zu splits; F0, F1, absorbed, S, u, xu, D_dir, D_pos %s\n",
                none.splits.size(), bits ? "equal to the bit" : "DIFFER");
    expect(bits, "no split: the uniform grid's products to the bit");

    const std::vector<Real> pu = picture(s, u), pa = picture(s, a);
    Real big = 0.0, mean = 0.0;
    for (std::size_t k = 0; k < pu.size(); ++k) {
        big = std::max(big, std::abs(pu[k] - pa[k]));
        mean += pu[k];
    }
    mean /= static_cast<Real>(pu.size());
    std::printf("  e = 0, 48 x 27, g 4: largest pixel difference refined against uniform %.2e "
                "of the mean pixel %.6f\n",
                big / mean, mean);
    expect(big <= numerics().check_traced_control * mean, "at e = 0 the refined picture is the uniform one");
    std::filesystem::remove_all(dir);
    return failures == 0 ? 0 : 1;
}
