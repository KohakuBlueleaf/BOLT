// What an entry cannot hold of the solved light (docs/implementation.md 6.2), made once
// after the loop from the solved u and the operators' own rows, an entry and a channel, as
// radiances: D_dir (the L1 distance of the lights an entry is made of to their mean) and
// D_pos (the first difference of the solved light over edge-sharing pieces).
#pragma once

#include <string>
#include <vector>

#include "bolt/earlier/field/field_form.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/earlier/solve/solve.hpp"

namespace bolt {

    struct EntryErrors {
        std::vector<Colour> D_dir, D_pos;  // by entry
    };

    // Out-entry e of a cell: its lights are the passage's (F0[e, j] carries the light of
    // in-entry j, radiance xu_j / m_j, over the share F0[e, j] m_j of e's measure) and the
    // scattered part (the rest of the solved u: F1 xu + S at the fixed point) over the rest
    // of the measure. In-entry E: the out-entries it is handed (H:
    // the hand-over across a shared part or the empty space's table G), each over its share
    // H[E, o] m_o with its own D and its distance to E's mean as one more light; the measure
    // no out-entry reaches (the sink's share) is a light of radiance 0 in u. D_pos of an
    // out-entry: the largest |Lbar_n - Lbar_E| over
    // the entries n of the same side and square in the pieces edge_neighbours gives, each
    // times 2 w_E / (w_E + w_n) (the leaves' widths: over E's own width).
    EntryErrors entry_errors(const Interface& itf, const FieldForm& ff, const Transport& tr,
                             const std::vector<Colour>& S, const Solution& sol);

    // The pieces whose light the first difference of each piece compares (6.2): the
    // interface's piece_neighbours (same cell, face and part, an edge of positive length
    // shared, whatever their leaves) less those in the same leaf (a cut line is not an edge).
    std::vector<std::vector<int>> edge_neighbours(const Interface& itf);

    // Per cell, for reading only: the entries, and over those that hold light (`lit`, by
    // entry) the median and largest D_dir and D_pos relative to the mean radiance of those
    // entries (the larger channel), and the share with that relative D_dir above
    // `threshold`; one line a cell.
    void print_entry_errors(const Interface& itf, const EntryErrors& ee,
                            const std::vector<Colour>& mean_radiance,
                            const std::vector<char>& lit, double threshold);

    void save_entry_errors(const std::string& dir, const EntryErrors& ee);
    EntryErrors load_entry_errors(const std::string& dir);

}  // namespace bolt
