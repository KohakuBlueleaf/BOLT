#include "bolt/backend/pencil/power.hpp"

namespace bolt {

    Real PencilPower::landed() const {
        Real sum = 0.0;
        for (const auto& [piece, power] : on_piece) {
            sum += power;
        }
        for (const auto& [cell, power] : absorbed) {
            sum += power;
        }
        return sum;
    }

    PencilPower power_by_first_piece(const PencilMap& map,
                                     const std::function<Real(std::size_t view, int i, int j)>& weight) {
        PencilPower out;
        for (std::size_t w = 0; w < map.pencil.views.size(); ++w) {
            const PencilView& v = map.pencil.views[w];
            for (int j = 0; j < v.height; ++j) {
                for (int i = 0; i < v.width; ++i) {
                    const Real p = weight(w, i, j);
                    const PencilHit& h = map.at(w, i, j);
                    out.total += p;
                    switch (h.kind) {
                        case PencilHit::Kind::NONE:
                            out.escaped += p;
                            break;
                        case PencilHit::Kind::SURFACE:
                            out.on_piece[{h.cell, h.key}] += p;
                            break;
                        case PencilHit::Kind::ABSORBED:
                            out.absorbed[h.cell] += p;
                            break;
                        case PencilHit::Kind::TURNED:
                        case PencilHit::Kind::EMITTER:
                        case PencilHit::Kind::UNRESOLVED:
                            out.other[h.cell] += p;
                            break;
                    }
                }
            }
        }
        return out;
    }

}  // namespace bolt
