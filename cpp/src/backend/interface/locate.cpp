#include <algorithm>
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

    namespace {

        // atan(t) for t in [0, 1] to 2e-7: the series about 0 on the lower part, and
        // pi/4 - atan((1 - t) / (1 + t)) above tan(pi/8).
        Real atan_near(Real t) {
            const bool upper = t > 0.4142135623730951;
            const Real u = upper ? (1.0 - t) / (1.0 + t) : t;
            const Real u2 = u * u;
            const Real series =
                u *
                (1.0 + u2 * (-1.0 / 3 +
                             u2 * (1.0 / 5 + u2 * (-1.0 / 7 + u2 * (1.0 / 9 + u2 * (-1.0 / 11 + u2 * (1.0 / 13)))))));
            return upper ? PI / 4.0 - series : series;
        }

        // The series' switch: a point is named by atan_near only when its square coordinate lies
        // farther than this, in units of a square's side, from every boundary between squares;
        // nearer, the exact route decides. The series errs by under 2e-7 of the radius, so its
        // square coordinate errs by under 1.3e-7 K squares (K the cell's count), below this for
        // every K up to 78. To become a Numerics member when the checks are opened again:
        // src/backend/interface/locate.cpp, 1e-5.
        constexpr Real ATAN_CLEAR_OF_BOUNDARY = 1e-5;

        // The square of the disc point (x, y) when it lies farther than ATAN_CLEAR_OF_BOUNDARY
        // from every boundary between squares, with no trigonometry beyond atan_near
        // (squares_holding's common case: the exact route decides the rest); -1 otherwise.
        int square_far_from_boundaries(Real x, Real y, int K) {
            const Real ax = std::fabs(x), ay = std::fabs(y);
            const Real r = std::sqrt(x * x + y * y);
            if (!(r > 0.0)) {
                return -1;
            }
            const Real big = std::max(ax, ay), small = std::min(ax, ay);
            const Real minor = r * atan_near(small / big) / (PI / 4.0);
            Real a, b;
            if (ax >= ay) {
                a = x >= 0.0 ? r : -r;
                b = y >= 0.0 ? minor : -minor;
            } else {
                b = y >= 0.0 ? r : -r;
                a = x >= 0.0 ? minor : -minor;
            }
            const Real ua = 0.5 * (a + 1.0) * K, vb = 0.5 * (b + 1.0) * K;
            if (std::fabs(ua - std::round(ua)) <= ATAN_CLEAR_OF_BOUNDARY ||
                std::fabs(vb - std::round(vb)) <= ATAN_CLEAR_OF_BOUNDARY) {
                return -1;
            }
            return interval_of(0.5 * (a + 1.0), K) + K * interval_of(0.5 * (b + 1.0), K);
        }

    }  // namespace

    int squares_holding_into(const Frame& f, Vec3 w, int K, std::pair<int, Real>* out) {
        const Real dx = dot(w, f.t1), dy = dot(w, f.t2);
        const int far = square_far_from_boundaries(dx, dy, K);
        if (far >= 0) {
            out[0] = {far, 1.0};
            return 1;
        }
        const Vec2 t = disc_to_square({dx, dy});
        // The squares an axis coordinate falls in: two when it lies within square_boundary
        // of an inner boundary, else one.
        auto cells = [K](Real x, int* held) {
            const Real y = x * K, r = std::round(y);
            if (r > 0.0 && r < K && std::fabs(y - r) <= numerics().square_boundary * K) {
                held[0] = static_cast<int>(r) - 1;
                held[1] = static_cast<int>(r);
                return 2;
            }
            held[0] = interval_of(x, K);
            return 1;
        };
        int us[2], vs[2];
        const int nu = cells(t.x, us), nv = cells(t.y, vs);
        const Real share = 1.0 / static_cast<Real>(nu * nv);
        int n = 0;
        for (int j = 0; j < nv; ++j) {
            for (int i = 0; i < nu; ++i) {
                out[n++] = {us[i] + K * vs[j], share};
            }
        }
        return n;
    }

    std::vector<std::pair<int, Real>> squares_holding(const Frame& f, Vec3 w, int K) {
        std::pair<int, Real> held[4];
        const int n = squares_holding_into(f, w, K, held);
        return std::vector<std::pair<int, Real>>(held, held + n);
    }

}  // namespace bolt
