// The solve (docs/implementation.md 6, CARRY): with H the hand-over across shared parts
// plus the empty space's table (rows in-entries, columns out-entries) and F = F0 + F1,
//     y0 = F0 H y0 + s0,      u = F H u + F1 H y0 + s1,
// both by plain iteration; x0 = H y0, xu = H u; and the ledger of the power.
#pragma once

#include <string>
#include <vector>

#include "bolt/field/field_form.hpp"
#include "bolt/interface/interface.hpp"

namespace bolt {

    // A sparse matrix in compressed rows, one value or three channels a non-zero.
    struct Csr {
        int rows = 0;
        std::vector<int> start, cols;
        std::vector<Colour> vals;
        // y = A x, by channel.
        void apply(const std::vector<Colour>& x, std::vector<Colour>& y) const;
    };
    Csr csr_of(int rows, const ColourTriplets& t);
    Csr csr_of(int rows, const Triplets& t);

    // H, out-entries to in-entries: (HAND) with an m x m direction lattice, and the empty
    // space's table with a q x q rule; by out-entry the share to the sink and the share
    // that reaches no in-entry (the table's own lost, and what H's column lacks of 1 - sink).
    struct Transport {
        int m = 0, q = 0;
        Csr H;
        std::vector<double> sink, lost;
    };
    Transport transport(const Interface& itf, int m, int q);

    struct Solution {
        std::vector<Colour> y0, u, x0, xu;  // by entry: y on out-entries, x on in-entries
        int iterations_y0 = 0, iterations_u = 0;
    };

    // Plain iteration from the source until the change is below tol of the solution's sum,
    // every channel.
    Solution solve(const Interface& itf, const FieldForm& ff, const Transport& tr, double tol);

    // The power, by channel: emitted = absorbed (in the cells, booked by the columns'
    // absorbed applied to x0 + xu, plus the sources' own) + sink + lost (exits on no entry,
    // H's lost, in-light on unlit entries) + cut, and the residual of that sum.
    struct Ledger {
        Colour emitted, absorbed, sink, lost, cut, residual;
    };
    Ledger ledger(const Interface& itf, const FieldForm& ff, const Transport& tr,
                  const Solution& s);

    // A solution in the directory dir (made if missing): y0, u, x0, xu as (entries, 3),
    // and read back.
    void save_solution(const std::string& dir, const Solution& s);
    Solution load_solution(const std::string& dir);

    // The directory of a solution under its field form's directory.
    std::string solve_dir(const std::string& field, int m, int q);

}  // namespace bolt
