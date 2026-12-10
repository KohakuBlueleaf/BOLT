#include "bolt/unified/locate.hpp"

#include <algorithm>
#include <limits>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    EntryLocator::EntryLocator(const CellGeometry& geometry, const CellEntries& entries)
        : geometry_(&geometry), entries_(&entries) {
        faces_.resize(geometry.faces.size());
        for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
            const FaceGeometry& g = geometry.faces[f];
            Face& face = faces_[f];
            bounds(g.polygon, face.lo, face.hi);
            face.frame = g.frame();
            face.pieces.resize(static_cast<std::size_t>(g.grid.nu) * g.grid.nv);
        }
        for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
            const EntryPiece& pc = entries.pieces[p];
            const FaceGeometry& g = geometry.faces[static_cast<std::size_t>(pc.face)];
            faces_[static_cast<std::size_t>(pc.face)]
                .pieces[static_cast<std::size_t>(pc.iu + g.grid.nu * pc.iv)]
                .push_back(static_cast<int>(p));
        }
    }

    int EntryLocator::find(int face, Vec2 st, Vec3 w, bool* out) const {
        const Face& fc = faces_[static_cast<std::size_t>(face)];
        const FaceGeometry& g = geometry_->faces[static_cast<std::size_t>(face)];
        const Real wn = dot(w, fc.frame.m);
        if (wn == 0.0 || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y &&
                           st.y <= fc.hi.y)) {
            return -1;
        }
        const bool leaving = wn > 0.0;
        if (out) {
            *out = leaving;
        }
        const int nu = g.grid.nu, nv = g.grid.nv;
        const int iu = interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
        const int iv = interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
        const std::vector<int>& here =
            fc.pieces[static_cast<std::size_t>(iu + nu * iv)];
        // The pieces that hold the point closed; of several, the one the half-open rule
        // names; of none (a rounding gap), the nearest within the settle margin.
        int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
        Real best = -std::numeric_limits<Real>::infinity();
        for (const int pid : here) {
            Real margin = -std::numeric_limits<Real>::infinity();
            bool half = false;
            for (const Polygon& poly :
                 entries_->pieces[static_cast<std::size_t>(pid)].polygons) {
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
        } else if (best_piece >= 0 &&
                   best >= -numerics().entry_settle / std::max(nu, nv)) {
            piece = best_piece;
        }
        if (piece < 0) {
            return -1;
        }
        const int square = face_square_of(fc.frame, w, geometry_->K);
        const EntryGroup& group =
            leaving ? entries_->out_group[static_cast<std::size_t>(piece)]
                    : entries_->in_group[static_cast<std::size_t>(piece)];
        return group.first + square;
    }

}  // namespace bolt
