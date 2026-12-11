// The solve (docs/implementation.md 6, CARRY): with H the hand-over across shared parts
// plus the empty space's table (rows in-entries, columns out-entries), F = F0 + F1 and S
// the lamp end (solve/lamp_end.hpp: light that has met no surface, carried by lines),
//     u = F H u + S
// by plain iteration; xu = H u; and the ledger of the power.
#pragma once

#include <string>
#include <vector>

#include "bolt/earlier/field/field_form.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/earlier/solve/lamp_end.hpp"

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
        std::vector<Colour> u, xu;  // by entry: u on out-entries, xu on in-entries
        // Rounds of the two-level iteration (each one application of T = F H), the coarse
        // level's block size b (0: a face) and unknowns n_c, the factorisation's count
        // n_c^3 / 3 and one application's count (the nonzeros of F and H and the entries S
        // is added to, a channel), the seconds of the set-up (R T, A_c factored) and of the
        // loop.
        int iterations = 0, coarse_block = 0, coarse_unknowns = 0;
        double factor_count = 0.0, apply_count = 0.0, build_count = 0.0, correction_count = 0.0;
        double setup_seconds = 0.0, loop_seconds = 0.0;
    };

    // The two-level iteration (6.1) from S until the change of a plain round is below tol of
    // the solution's sum, every channel: u' = T u + S, d = u' - u, u = u' + P A_c^-1 (R T) d.
    // The coarse level's block size: by the counts (6.1) unless `block` is given (>= 1, or
    // 0 for one unknown a face; -1: by the counts).
    Solution solve(const Interface& itf, const FieldForm& ff, const Transport& tr,
                   const std::vector<Colour>& S, double tol, int block = -1);

    // The power, by channel: emitted + entered (the environment's lines that enter a
    // region) = the lamp end's own (to the sink, absorbed, cut, lost in its first cell) +
    // sum S, and sum S = the field's absorbed (the columns' absorbed applied to xu) + sink +
    // lost (exits on no entry, H's lost) + cut, the residual of the whole.
    struct Ledger {
        Colour emitted, entered, lamp_sink, lamp_absorbed, lamp_cut, lamp_lost, S;
        Colour absorbed, sink, lost, cut, residual;
    };
    Ledger ledger(const Interface& itf, const FieldForm& ff, const Transport& tr,
                  const LampEnd& le, const Solution& s);

    // A solution in the directory dir (made if missing): u, xu as (entries, 3) and the
    // lamp end (S and its totals), and read back.
    void save_solution(const std::string& dir, const Solution& s, const LampEnd& le);
    Solution load_solution(const std::string& dir);
    LampEnd load_lamp_end(const std::string& dir);

    // The directory of a solution under its field form's directory.
    std::string solve_dir(const std::string& field, int m, int q, int lamp_p, int lamp_d,
                          int env_p, int env_d);

}  // namespace bolt
