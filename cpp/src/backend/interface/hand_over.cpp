#include <algorithm>
#include <iterator>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // Accumulate a single sending square at a time. Visit its nonzero receivers
        // in index order so interleaving the two transfers preserves triplet order.
        template <class Emit>
        void visit_transfer(const Interface& itf, const Part& part, bool a_to_b, int m, long* on_boundary, Emit emit) {
            const int cs = a_to_b ? part.cell_a : part.cell_b;
            const int cr = a_to_b ? part.cell_b : part.cell_a;
            const int Ks = itf.K_of(cs), KKs = Ks * Ks, Kr = itf.K_of(cr), KKr = Kr * Kr;
            const Frame from = itf.regions[cs].frame(a_to_b ? part.face_a : part.face_b);
            const Frame to = itf.regions[cr].frame(a_to_b ? part.face_b : part.face_a);
            const Real mm = static_cast<Real>(m) * m;
            std::vector<Real> column(KKr);
            std::vector<int> used;
            for (int k = 0; k < KKs; ++k) {
                for (int b = 0; b < m; ++b) {
                    for (int a = 0; a < m; ++a) {
                        const Vec2 s{Real((k % Ks + (a + 0.5) / m) / Ks), Real((k / Ks + (b + 0.5) / m) / Ks)};
                        const Vec3 w = face_square_direction(from, s, true);
                        const std::vector<std::pair<int, Real>> held = squares_holding(to, w, Kr);
                        if (on_boundary && held.size() > 1) {
                            *on_boundary += 1;
                        }
                        for (const auto& [k2, share] : held) {
                            if (column[k2] == 0 && share > 0) {
                                used.push_back(k2);
                            }
                            column[k2] += share;
                        }
                    }
                }
                std::sort(used.begin(), used.end());
                for (int k2 : used) {
                    emit(k, k2, column[k2] / mm);
                    column[k2] = 0;
                }
                used.clear();
            }
        }

    }  // namespace

    std::vector<Real> direction_hand_over(const Interface& itf, const Part& part, bool a_to_b, int m,
                                          long* on_boundary) {
        const int ns = itf.squares_of(a_to_b ? part.cell_a : part.cell_b);
        const int nr = itf.squares_of(a_to_b ? part.cell_b : part.cell_a);
        std::vector<Real> q(size_t(ns) * nr);
        visit_transfer(itf, part, a_to_b, m, on_boundary, [&](int k, int k2, Real w) { q[size_t(nr) * k + k2] = w; });
        return q;
    }

    Triplets hand_over(const Interface& itf, int m, long* on_boundary) {
        Triplets h;
        std::vector<std::vector<int>> by_part(itf.parts.size());
        for (int i = 0; i < static_cast<int>(itf.pieces.size()); ++i) {
            by_part[itf.pieces[i].part].push_back(i);
        }
        for (size_t pid = 0; pid < itf.parts.size(); ++pid) {
            const Part& p = itf.parts[pid];
            if (!p.shared) {
                continue;
            }
            struct Edge {
                int k, k2;
                Real weight;
                bool reverse;
            };
            std::vector<Edge> ab, ba;
            visit_transfer(itf, p, true, m, on_boundary, [&](int k, int j, Real w) { ab.push_back({k, j, w, false}); });
            visit_transfer(itf, p, false, m, on_boundary, [&](int k, int j, Real w) { ba.push_back({k, j, w, true}); });
            std::vector<Edge> pattern;
            pattern.reserve(ab.size() + ba.size());
            std::merge(ab.begin(), ab.end(), ba.begin(), ba.end(), std::back_inserter(pattern),
                       [](const Edge& x, const Edge& y) { return x.k != y.k ? x.k < y.k : x.k2 < y.k2; });
            // One partition: the position hand-over is the identity (section 3, common
            // pieces), a piece and its twin; the direction part alone remains.
            for (const int i : by_part[pid]) {
                if (itf.pieces[i].cell != p.cell_a) {
                    continue;
                }
                const int j = itf.twin[i];
                for (const auto& e : pattern) {
                    h.rows.push_back(itf.entry(e.reverse ? i : j, SIDE_IN, e.k2));
                    h.cols.push_back(itf.entry(e.reverse ? j : i, SIDE_OUT, e.k));
                    h.vals.push_back(e.weight);
                }
            }
        }
        return h;
    }

}  // namespace bolt
