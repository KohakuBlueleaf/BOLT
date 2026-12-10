// A compensated sum (Neumaier): the rounding of a long sum stays at that of its terms,
// whatever their number and order, so a ledger's identity holds at any thread count.
#pragma once

#include <cmath>

#include "bolt/scene/types.hpp"

namespace bolt {

    struct Sum {
        double s = 0.0, c = 0.0;
        void add(double x) {
            const double t = s + x;
            c += std::abs(s) >= std::abs(x) ? (s - t) + x : (x - t) + s;
            s = t;
        }
        double value() const { return s + c; }
    };

    struct ColourSum {
        Sum x, y, z;
        void add(Colour v) {
            x.add(v.x);
            y.add(v.y);
            z.add(v.z);
        }
        Colour value() const { return {x.value(), y.value(), z.value()}; }
    };

}  // namespace bolt
