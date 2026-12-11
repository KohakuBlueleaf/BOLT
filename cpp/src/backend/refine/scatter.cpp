#include "bolt/backend/refine/scatter.hpp"

#include <stdexcept>

namespace bolt {

    ScatterLamp lamp_with_scatter(const Carrier& carrier, const AssembledScene& scene,
                                  const LampCounts& counts) {
        if (counts.lines < 2) {
            throw std::invalid_argument("lamp_with_scatter: lines below 2");
        }
        LampCounts half = counts;
        half.lines = counts.lines / 2;
        const LampSide a = lamp_side(carrier, scene, half);
        half.stream = counts.stream + 1;
        const LampSide b = lamp_side(carrier, scene, half);
        ScatterLamp out;
        const std::size_t n = a.S.size();
        out.mean.S.resize(n);
        out.mean.laid_in.resize(n);
        out.dS.resize(n);
        out.d_laid_in.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            out.mean.S[i] = 0.5 * (a.S[i] + b.S[i]);
            out.dS[i] = 0.5 * (a.S[i] - b.S[i]);
            out.mean.laid_in[i] = 0.5 * (a.laid_in[i] + b.laid_in[i]);
            out.d_laid_in[i] = 0.5 * (a.laid_in[i] - b.laid_in[i]);
        }
        out.ledgers = {a.ledger, b.ledger};
        out.mean.ledger = a.ledger;
        out.mean.ledger.add(b.ledger);
        return out;
    }

}  // namespace bolt
