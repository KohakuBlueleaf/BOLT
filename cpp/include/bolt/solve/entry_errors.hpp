// What an entry cannot hold of the solved light (docs/implementation.md 6.2), made once
// after the loop from the solved u and the operators' own rows: eps_dir (the L1 distance of
// the lights an entry is made of to their mean) and eps_pos (the first difference of the
// solved light over edge-sharing pieces), relative to L_ref, the mean radiance entering
// the entry's cell; the larger over the channels.
#pragma once

#include <string>
#include <vector>

#include "bolt/field/field_form.hpp"
#include "bolt/interface/interface.hpp"
#include "bolt/solve/solve.hpp"

namespace bolt {

    struct EntryErrors {
        std::vector<double> eps_dir, eps_pos;  // by entry
        std::vector<Colour> L_ref;             // by cell
    };

    // Out-entry e of a cell: its lights are the passage's (F0[e, j] carries the light of
    // in-entry j, radiance xu_j / m_j, over the share F0[e, j] m_j of e's measure) and the
    // scattered part (the rest of the solved u: F1 xu + S at the fixed point) over the rest
    // of the measure. In-entry E: the out-entries it is handed (H:
    // the hand-over across a shared part or the empty space's table G), each over its share
    // H[E, o] m_o with its own eps (scaled to E's cell's L_ref) and its distance to E's
    // mean as one more light; the measure no out-entry reaches (the sink's share) is a light
    // of radiance 0 in u. eps_pos of an out-entry: the largest |Lbar_n - Lbar_E| / L_ref over
    // the entries n of the same side and square in the pieces of the same part that share
    // an edge with E's piece.
    EntryErrors entry_errors(const Interface& itf, const FieldForm& ff, const Transport& tr,
                             const std::vector<Colour>& S, const Solution& sol);

    // The pieces that share an edge with each piece (same cell, face and part; a common
    // stretch of a grid line between neighbouring grid cells), from the pieces' polygons.
    std::vector<std::vector<int>> edge_neighbours(const Interface& itf);

    // Per cell: the entries, and over those that hold light (`lit`, by entry) the median and
    // largest eps_dir and eps_pos and the share with eps_dir above `threshold`; one line a
    // cell.
    void print_entry_errors(const Interface& itf, const EntryErrors& ee,
                            const std::vector<char>& lit, double threshold);

    void save_entry_errors(const std::string& dir, const EntryErrors& ee);
    EntryErrors load_entry_errors(const std::string& dir);

}  // namespace bolt
