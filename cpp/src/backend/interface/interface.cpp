#include "bolt/backend/interface/interface.hpp"

#include "bolt/core/squares.hpp"

namespace bolt {

    Real Interface::measure(int e) const {
        const PositionPiece& p = pieces[entry_piece(e)];
        return p.area * PI / static_cast<Real>(squares_of(p.cell));
    }

    void Interface::number_entries() {
        piece_entry_start.assign(1, 0);
        entry_piece_of.clear();
        for (size_t p = 0; p < pieces.size(); ++p) {
            const int count = 2 * squares_of(pieces[p].cell);
            piece_entry_start.push_back(piece_entry_start.back() + count);
            entry_piece_of.insert(entry_piece_of.end(), count, static_cast<int>(p));
        }
    }

    Real Interface::leaf_area(int piece) const {
        const PositionPiece& p = pieces[piece];
        const int fi = face_index(p.cell, p.face);
        const PlaneCoords pc = plane(p.cell, p.face);
        const Real k = static_cast<Real>(1 << p.leaf.level);
        return length(pc.eu) * length(pc.ev) /
               (static_cast<Real>(face_nu[fi]) * face_nv[fi] * k * k);
    }

    PlaneCoords Interface::plane(int cell, int face) const {
        const RegionFace f = regions[cell].face(face);
        return {f.origin, f.eu, f.ev};
    }

}  // namespace bolt
