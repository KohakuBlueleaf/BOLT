#include "bolt/backend/solve/differences.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/backend/solve/transport.hpp"

namespace bolt {

    namespace {

        Colour absolute(Colour c) {
            return {std::fabs(c.x), std::fabs(c.y), std::fabs(c.z)};
        }

        Colour larger(Colour a, Colour b) {
            return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
        }

        // The width of a leaf, relative to its grid cell.
        Real leaf_width(const GridLeaf& leaf) {
            return std::ldexp(Real(1), -leaf.level);
        }

    }  // namespace

    void make_differences(const AssembledScene& scene, FieldSolution& f, long* laid_unplaced) {
        const EntryNumbering& num = scene.numbering;
        const std::size_t nE = static_cast<std::size_t>(num.entry_count);
        if (f.u.size() < nE || f.xu.size() < nE || f.in_field.size() < nE) {
            throw std::invalid_argument("make_differences: the solution is not a solution");
        }
        f.d_pos.assign(nE, Colour{});
        f.d_dir.assign(nE, Colour{});
        // The mean radiance of an out-entry.
        std::vector<Colour> radiance(nE);
        for (std::size_t e = 0; e < nE; ++e) {
            if (scene.faces.entry_side(static_cast<int>(e)) == SIDE_OUT) {
                radiance[e] = (Real(1) / scene.measure(static_cast<int>(e))) * f.u[e];
            }
        }
        // D_pos of the out-entries.
        for (std::size_t c = 0; c < scene.cell_entries.size(); ++c) {
            const CellEntries& e = scene.cell_entries[c];
            const int K2 = e.pieces.empty() ? 0 : e.out_group[0].count;
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const EntryPiece& pe = e.pieces[p];
                for (const EntryNeighbour& nb : e.neighbours[p]) {
                    const EntryPiece& pn = e.pieces[static_cast<std::size_t>(nb.piece)];
                    if (pn.face == pe.face && pn.iu == pe.iu && pn.iv == pe.iv &&
                        pn.leaf == pe.leaf) {
                        continue;
                    }
                    const Real we = leaf_width(pe.leaf), wn = leaf_width(pn.leaf);
                    const Real factor = Real(2) * we / (we + wn);
                    for (int k = 0; k < K2; ++k) {
                        const std::size_t ge = static_cast<std::size_t>(
                            num.out_global[c][static_cast<std::size_t>(e.out_group[p].first + k)]);
                        const std::size_t gn = static_cast<std::size_t>(num.out_global[c][
                            static_cast<std::size_t>(e.out_group[static_cast<std::size_t>(nb.piece)].first + k)]);
                        f.d_pos[ge] = larger(f.d_pos[ge],
                                             factor * absolute(radiance[gn] - radiance[ge]));
                    }
                }
            }
        }
        // The in-entries by the hand-over and the table.
        const Transport t = make_transport(scene);
        long unplaced = 0;
        for (std::size_t i = 0; i < nE; ++i) {
            if (scene.faces.entry_side(static_cast<int>(i)) != SIDE_IN) {
                continue;
            }
            const Real m = scene.measure(static_cast<int>(i));
            const Colour mean = (Real(1) / m) * f.in_field[i];
            Real placed = 0.0;
            for (int k = t.H.start[i]; k < t.H.start[i + 1]; ++k) {
                const std::size_t o = static_cast<std::size_t>(t.H.cols[static_cast<std::size_t>(k)]);
                placed += t.H.vals[static_cast<std::size_t>(k)] *
                          scene.measure(static_cast<int>(o)) / m;
            }
            const Real rest = std::max(Real(0), Real(1) - placed);
            const Colour laid = f.in_field[i] - f.xu[i];
            Colour rest_light{};
            if (rest > 0.0) {
                rest_light = (Real(1) / (rest * m)) * laid;
            } else if (laid.x != 0.0 || laid.y != 0.0 || laid.z != 0.0) {
                ++unplaced;
            }
            Colour pos{}, dir = rest * absolute(rest_light - mean);
            for (int k = t.H.start[i]; k < t.H.start[i + 1]; ++k) {
                const std::size_t o = static_cast<std::size_t>(t.H.cols[static_cast<std::size_t>(k)]);
                const Real phi = t.H.vals[static_cast<std::size_t>(k)] *
                                 scene.measure(static_cast<int>(o)) / m;
                pos = pos + phi * f.d_pos[o];
                dir = dir + phi * (f.d_dir[o] + absolute(radiance[o] - mean));
            }
            f.d_pos[i] = pos;
            f.d_dir[i] = dir;
        }
        if (laid_unplaced) {
            *laid_unplaced = unplaced;
        }
    }

}  // namespace bolt
