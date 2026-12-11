#include "bolt/backend/read/rule.hpp"

#include <cmath>

namespace bolt {

    Real b_pos(Real t) {
        const Real t2 = t * t;
        return 1.0 - std::pow(t2 / (t2 + 0.5), 1.5);
    }

    bool reads_entry(Real e, Colour w, Real t, Colour d_pos, Colour d_dir, Colour lref) {
        if (!(e > 0.0)) {
            return false;
        }
        if (std::isinf(e)) {
            return true;
        }
        const Real b = b_pos(t);
        for (int ch = 0; ch < 3; ++ch) {
            if (!(w[ch] * (b * d_pos[ch] + d_dir[ch]) <= e * lref[ch])) {
                return false;
            }
        }
        return true;
    }

    bool dir_alone_refuses(Real e, Colour w, Colour d_dir, Colour lref) {
        for (int ch = 0; ch < 3; ++ch) {
            if (w[ch] * d_dir[ch] > e * lref[ch]) {
                return true;
            }
        }
        return false;
    }

}  // namespace bolt
