#include <cmath>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    int find_entry(const Interface& itf, int cell, int face, Vec2 st, Vec3 w, bool* settled) {
        if (settled) {
            *settled = false;
        }
        if (!(st.x >= 0.0 && st.x <= 1.0 && st.y >= 0.0 && st.y <= 1.0)) {
            return -1;
        }
        const RegionFace rf = itf.regions[cell].face(face);
        const Real wn = dot(w, rf.normal);
        if (wn == 0.0) {
            return -1;
        }
        const int side = wn > 0.0 ? SIDE_OUT : SIDE_IN;
        const int fi = itf.face_index(cell, face);
        const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
        const int iu = interval_of(st.x, nu), iv = interval_of(st.y, nv);
        const std::vector<int>& all = itf.grid[fi][iu + nu * iv];
        // The leaf of the base cell that holds the point, by the same half-open intervals at
        // its level; the pieces of that leaf only (all of the base cell's when unsplit).
        const std::vector<Leaf>& leaves = itf.leaves[fi][iu + nu * iv];
        std::vector<int> in_leaf;
        const std::vector<int>* here = &all;
        if (leaves.size() > 1) {
            Leaf holder;
            for (const Leaf& l : leaves) {
                const int k = 1 << l.level;
                if (interval_of(st.x, nu * k) - iu * k == l.x &&
                    interval_of(st.y, nv * k) - iv * k == l.y) {
                    holder = l;
                    break;
                }
            }
            for (const int pid : all) {
                if (itf.pieces[pid].leaf == holder) {
                    in_leaf.push_back(pid);
                }
            }
            here = &in_leaf;
        }
        // The tiles that hold the point closed; of several, the one the half-open rule names;
        // of none (a rounding gap), the nearest within 1e-12 of the grid cell's shorter side.
        int found = -1, closed = 0, open = 0, open_piece = -1;
        Real best = -INFINITY;
        int best_piece = -1;
        for (const int pid : *here) {
            Real margin = -INFINITY;
            bool half = false;
            for (const Polygon& poly : itf.pieces[pid].polygons) {
                margin = std::max(margin, inside_margin(poly, st));
                half = half || holds_half_open(poly, st);
            }
            if (margin >= 0.0) {
                closed += 1;
                found = pid;
            }
            if (half) {
                open += 1;
                open_piece = pid;
            }
            if (margin > best) {
                best = margin;
                best_piece = pid;
            }
        }
        int piece = -1;
        if (closed == 1) {
            piece = found;
        } else if (closed > 1 && open == 1) {
            piece = open_piece;
        } else if (best_piece >= 0 && best >= -numerics().entry_settle / std::max(nu, nv)) {
            piece = best_piece;
            if (settled) {
                *settled = true;
            }
        }
        if (piece < 0) {
            return -1;
        }
        return itf.entry(piece, side, face_square_of(itf.regions[cell].frame(face), w, itf.K_of(cell)));
    }

    int find_entry_at(const Interface& itf, int cell, int face, Vec3 x, Vec3 w, bool* settled) {
        return find_entry(itf, cell, face, itf.plane(cell, face).coords(x), w, settled);
    }

    std::vector<std::pair<int, Real>> squares_holding(const Frame& f, Vec3 w, int K) {
        const Vec2 t = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
        auto cells = [K](Real x) {
            const Real y = x * K, r = std::round(y);
            if (r > 0.0 && r < K && std::fabs(y - r) <= numerics().square_boundary * K) {
                return std::vector<int>{static_cast<int>(r) - 1, static_cast<int>(r)};
            }
            return std::vector<int>{interval_of(x, K)};
        };
        const std::vector<int> us = cells(t.x), vs = cells(t.y);
        if (us.size() == 1 && vs.size() == 1) {
            return {{face_square_of(f, w, K), 1.0}};
        }
        const Real share = 1.0 / static_cast<Real>(us.size() * vs.size());
        std::vector<std::pair<int, Real>> out;
        for (const int v : vs) {
            for (const int u : us) {
                out.push_back({u + K * v, share});
            }
        }
        return out;
    }

}  // namespace bolt
