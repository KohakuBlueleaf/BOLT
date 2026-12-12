// The lines of an event that go on (docs/implementation.md 7.1, 4): the one rule of every walk and read.
#pragma once

#include <algorithm>
#include <vector>

#include "bolt/core/real.hpp"

namespace bolt {

    // A line an event gives that goes on: its index (the cell's `line(handle, i, u)`), the factor its weight
    // is multiplied by, and whether it is a line of a lobe's lattice (Handle::lattice).
    struct GoesOn {
        int index = 0;
        Real factor = 1.0;
        bool of_lattice = false;
    };

    // The lines of an event of `lines` ray lines, `lattice` of them (the last ones) the lines of the lobes'
    // regular lattices, that go on: every branch; the lines of the lattices all of them the first time a chain
    // meets one, and afterwards (or for a walk by lines alone) ONE of them, drawn by the number `u` in [0, 1),
    // with the lattice's count as its factor (the same expectation). The field-law line (index `lines`) is
    // not among them.
    inline std::vector<GoesOn> lines_that_go_on(int lines, int lattice, bool one_of_lattice, Real u) {
        std::vector<GoesOn> out;
        const int in_lattice = std::clamp(lattice, 0, lines);
        const int branches = lines - in_lattice;
        for (int i = 0; i < branches; ++i) {
            out.push_back({i, 1.0, false});
        }
        if (in_lattice == 0) {
            return out;
        }
        if (!one_of_lattice) {
            for (int i = branches; i < lines; ++i) {
                out.push_back({i, 1.0, true});
            }
            return out;
        }
        const int pick = std::min(in_lattice - 1, static_cast<int>(u * static_cast<Real>(in_lattice)));
        out.push_back({branches + pick, static_cast<Real>(in_lattice), true});
        return out;
    }

}  // namespace bolt
