#include <algorithm>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    std::vector<Real> direction_hand_over(const Interface& itf, const Part& part, bool a_to_b,
                                            int m, long* on_boundary) {
        const int cs = a_to_b ? part.cell_a : part.cell_b;
        const int cr = a_to_b ? part.cell_b : part.cell_a;
        const int Ks = itf.K_of(cs), KKs = Ks * Ks, Kr = itf.K_of(cr), KKr = Kr * Kr;
        const Frame from = itf.regions[cs].frame(a_to_b ? part.face_a : part.face_b);
        const Frame to = itf.regions[cr].frame(a_to_b ? part.face_b : part.face_a);
        std::vector<Real> q(static_cast<size_t>(KKs) * KKr, 0.0);
        for (int k = 0; k < KKs; ++k) {
            for (int b = 0; b < m; ++b) {
                for (int a = 0; a < m; ++a) {
                    const Vec2 s{Real((k % Ks + (a + 0.5) / m) / Ks),
                                 Real((k / Ks + (b + 0.5) / m) / Ks)};
                    const Vec3 w = face_square_direction(from, s, true);
                    const std::vector<std::pair<int, Real>> held = squares_holding(to, w, Kr);
                    if (on_boundary && held.size() > 1) {
                        *on_boundary += 1;
                    }
                    for (const auto& [k2, share] : held) {
                        q[k2 + KKr * k] += share;
                    }
                }
            }
        }
        const Real mm = static_cast<Real>(m) * m;
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] /= mm;
        }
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
            const int KKa = itf.squares_of(p.cell_a), KKb = itf.squares_of(p.cell_b);
            const int KKmax = std::max(KKa, KKb);
            const std::vector<Real> qab = direction_hand_over(itf, p, true, m, on_boundary);
            const std::vector<Real> qba = direction_hand_over(itf, p, false, m, on_boundary);
            // One partition: the position hand-over is the identity (section 3, common
            // pieces), a piece and its twin; the direction part alone remains.
            for (const int i : by_part[pid]) {
                if (itf.pieces[i].cell != p.cell_a) {
                    continue;
                }
                const int j = itf.twin[i];
                for (int k = 0; k < KKmax; ++k) {
                    for (int k2 = 0; k2 < KKmax; ++k2) {
                        if (k < KKa && k2 < KKb && qab[k2 + KKb * k] > 0.0) {
                            h.rows.push_back(itf.entry(j, SIDE_IN, k2));
                            h.cols.push_back(itf.entry(i, SIDE_OUT, k));
                            h.vals.push_back(qab[k2 + KKb * k]);
                        }
                        if (k < KKb && k2 < KKa && qba[k2 + KKa * k] > 0.0) {
                            h.rows.push_back(itf.entry(i, SIDE_IN, k2));
                            h.cols.push_back(itf.entry(j, SIDE_OUT, k));
                            h.vals.push_back(qba[k2 + KKa * k]);
                        }
                    }
                }
            }
        }
        return h;
    }

}  // namespace bolt
