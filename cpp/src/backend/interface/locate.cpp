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
        const std::vector<int>& here = itf.grid[fi][iu + nu * iv];
        // The tiles that hold the point closed; of several, the one the half-open rule names;
        // of none (a rounding gap), the nearest within 1e-12 of the grid cell's shorter side.
        int found = -1, closed = 0, open = 0, open_piece = -1;
        Real best = -INFINITY;
        int best_piece = -1;
        for (const int pid : here) {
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
        // The squares an axis coordinate falls in: two when it lies within square_boundary
        // of an inner boundary, else one.
        auto cells = [K](Real x, int* out) {
            const Real y = x * K, r = std::round(y);
            if (r > 0.0 && r < K && std::fabs(y - r) <= numerics().square_boundary * K) {
                out[0] = static_cast<int>(r) - 1;
                out[1] = static_cast<int>(r);
                return 2;
            }
            out[0] = interval_of(x, K);
            return 1;
        };
        int us[2], vs[2];
        const int nu = cells(t.x, us), nv = cells(t.y, vs);
        const Real share = 1.0 / static_cast<Real>(nu * nv);
        std::vector<std::pair<int, Real>> out;
        out.reserve(static_cast<std::size_t>(nu * nv));
        for (int j = 0; j < nv; ++j) {
            for (int i = 0; i < nu; ++i) {
                out.push_back({us[i] + K * vs[j], share});
            }
        }
        return out;
    }

}  // namespace bolt
