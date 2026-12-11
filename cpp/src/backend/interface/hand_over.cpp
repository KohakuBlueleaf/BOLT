#include <algorithm>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "plane_sets.hpp"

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
            const PlaneCoords pa = itf.plane(p.cell_a, p.face_a);
            const PlaneCoords pb = itf.plane(p.cell_b, p.face_b);
            const int KKa = itf.squares_of(p.cell_a), KKb = itf.squares_of(p.cell_b);
            const int KKmax = std::max(KKa, KKb);
            const std::vector<Real> qab = direction_hand_over(itf, p, true, m, on_boundary);
            const std::vector<Real> qba = direction_hand_over(itf, p, false, m, on_boundary);
            std::vector<int> side_a, side_b;
            for (const int i : by_part[pid]) {
                (itf.pieces[i].cell == p.cell_a ? side_a : side_b).push_back(i);
            }
            if (itf.common_pieces) {
                // One partition: the position hand-over is the identity (section 3, common
                // pieces), a piece and its twin; the direction part alone remains.
                for (const int i : side_a) {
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
                continue;
            }
            std::vector<ConvexSet> b_in_a;
            std::vector<Vec2> blo, bhi;
            for (const int j : side_b) {
                b_in_a.push_back(carry(itf.pieces[j].polygons, pb, pa));
                Vec2 lo, hi;
                set_bounds(b_in_a.back(), lo, hi);
                blo.push_back(lo);
                bhi.push_back(hi);
            }
            for (const int i : side_a) {
                Vec2 alo, ahi;
                set_bounds(itf.pieces[i].polygons, alo, ahi);
                for (size_t jj = 0; jj < side_b.size(); ++jj) {
                    if (!boxes_overlap(alo, ahi, blo[jj], bhi[jj])) {
                        continue;
                    }
                    const int j = side_b[jj];
                    const Real common =
                        area(intersect(itf.pieces[i].polygons, b_in_a[jj])) * face_scale(pa);
                    // An overlap under 1e-12 of the smaller piece's area is two pieces that
                    // touch along an edge, left a rounding sliver: no overlap (as a piece).
                    if (common <= numerics().handover_touch_overlap *
                                      std::min(itf.pieces[i].area, itf.pieces[j].area)) {
                        continue;
                    }
                    // Square k of the sender to k2 of the receiver, both ways, interleaved
                    // (with one K the order of the one-K form).
                    for (int k = 0; k < KKmax; ++k) {
                        for (int k2 = 0; k2 < KKmax; ++k2) {
                            if (k < KKa && k2 < KKb && qab[k2 + KKb * k] > 0.0) {
                                h.rows.push_back(itf.entry(j, SIDE_IN, k2));
                                h.cols.push_back(itf.entry(i, SIDE_OUT, k));
                                h.vals.push_back(common / itf.pieces[i].area * qab[k2 + KKb * k]);
                            }
                            if (k < KKb && k2 < KKa && qba[k2 + KKa * k] > 0.0) {
                                h.rows.push_back(itf.entry(i, SIDE_IN, k2));
                                h.cols.push_back(itf.entry(j, SIDE_OUT, k));
                                h.vals.push_back(common / itf.pieces[j].area * qba[k2 + KKa * k]);
                            }
                        }
                    }
                }
            }
        }
        return h;
    }

}  // namespace bolt
