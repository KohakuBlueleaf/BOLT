#include "bolt/backend/solve/differences.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/backend/solve/transport.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {

        Colour absolute(Colour c) {
            return {std::fabs(c.x), std::fabs(c.y), std::fabs(c.z)};
        }

        Colour larger(Colour a, Colour b) {
            return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
        }

        Colour quotient(Colour c, Real m) {
            return {c.x / m, c.y / m, c.z / m};
        }

        void put(Colour& c, int channel, Real v) {
            (channel == 0 ? c.x : channel == 1 ? c.y : c.z) = v;
        }

        // The width of a leaf, relative to its grid cell.
        Real leaf_width(const GridLeaf& leaf) {
            return std::ldexp(Real(1), -leaf.level);
        }

    }  // namespace

    void make_differences(const AssembledScene& scene, const Operators& ops, FieldSolution& f,
                          DifferenceReport* report) {
        const EntryNumbering& num = scene.numbering;
        const std::size_t nE = static_cast<std::size_t>(num.entry_count);
        if (f.u.size() < nE || f.xu.size() < nE || f.in_field.size() < nE ||
            ops.parts.size() != scene.cell_entries.size()) {
            throw std::invalid_argument("make_differences: the solution is not a solution");
        }
        DifferenceReport local;
        DifferenceReport& rep = report ? *report : local;
        rep = DifferenceReport{};
        f.d_pos.assign(nE, Colour{});
        f.d_dir.assign(nE, Colour{});
        // The mean radiance of an out-entry (by a division, as the rest light's).
        std::vector<Colour> radiance(nE);
        for (std::size_t e = 0; e < nE; ++e) {
            if (scene.faces.entry_side(static_cast<int>(e)) == SIDE_OUT) {
                radiance[e] = quotient(f.u[e], scene.measure(static_cast<int>(e)));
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
        // D_dir of the out-entries: the lights of the KEPT columns and the rest.
        std::vector<Colour> kept_share(nE), kept_square(nE), kept_flux(nE), kept_dir(nE);
        for (std::size_t c = 0; c < ops.parts.size(); ++c) {
            if (!ops.parts[c]) {
                continue;
            }
            const std::vector<int>& in_global = num.in_global[c];
            const std::vector<int>& out_global = num.out_global[c];
            bool kept_apply = false;
            for (const Block& blk : ops.parts[c]->blocks) {
                if (blk.arrival != Arrival::KEPT || blk.from.kind != SetKind::IN ||
                    blk.to.kind != SetKind::OUT) {
                    continue;
                }
                if (blk.format() == BlockFormat::APPLY) {
                    kept_apply = true;
                } else if (blk.format() != BlockFormat::SPARSE) {
                    throw std::logic_error(
                        "make_differences: a KEPT block in the LOW_RANK or DENSE format: "
                        "format not built yet");
                }
            }
            if (kept_apply) {
                const std::vector<Colour>* given = nullptr;
                if (f.products.size() > c) {
                    const auto it = f.products[c].find(DIFFERENCES_PRODUCT);
                    if (it != f.products[c].end() && it->second.size() == out_global.size()) {
                        given = &it->second;
                    }
                }
                const bool has = given != nullptr;
                for (std::size_t o = 0; o < out_global.size(); ++o) {
                    const std::size_t g = static_cast<std::size_t>(out_global[o]);
                    f.d_dir[g] = has ? (*given)[o] : radiance[g];
                }
                rep.unreadable += has ? 0 : static_cast<long>(out_global.size());
                continue;
            }
            for (const Block& blk : ops.parts[c]->blocks) {
                if (blk.arrival != Arrival::KEPT || blk.from.kind != SetKind::IN ||
                    blk.to.kind != SetKind::OUT) {
                    continue;
                }
                const SparseBlock& s = std::get<SparseBlock>(blk.payload);
                for (std::size_t k = 0; k < s.vals.size(); ++k) {
                    const std::size_t j = static_cast<std::size_t>(s.cols[k]);
                    const std::size_t gj = static_cast<std::size_t>(in_global[j]);
                    const std::size_t ge = static_cast<std::size_t>(
                        out_global[static_cast<std::size_t>(s.rows[k])]);
                    const Real mj = scene.measure(static_cast<int>(gj));
                    const Colour L = quotient(f.in_field[gj], mj);
                    for (int ch = 0; ch < 3; ++ch) {
                        const Real sigma = s.vals[k][ch] * mj;
                        put(kept_share[ge], ch, kept_share[ge][ch] + sigma);
                        put(kept_square[ge], ch, kept_square[ge][ch] + sigma * sigma);
                        put(kept_flux[ge], ch, kept_flux[ge][ch] + s.vals[k][ch] * f.in_field[gj][ch]);
                        put(kept_dir[ge], ch,
                            kept_dir[ge][ch] + sigma * std::fabs(L[ch] - radiance[ge][ch]));
                    }
                }
            }
            for (const int g : out_global) {
                const std::size_t e = static_cast<std::size_t>(g);
                const Real m = scene.measure(g);
                Colour d{};
                bool over = false, beyond = false;
                for (int ch = 0; ch < 3; ++ch) {
                    const Real excess = kept_share[e][ch] - m;
                    over = over || excess > numerics().kept_overfill * m;
                    beyond = beyond || excess > OVERFILL_STANDARD_ERRORS * std::sqrt(kept_square[e][ch]);
                    rep.worst_overfill = std::max(rep.worst_overfill, excess / m);
                    const Real rest = std::max(Real(0), m - kept_share[e][ch]);
                    const Real flux = f.u[e][ch] - kept_flux[e][ch];
                    const Real light = rest > 0.0 ? flux / rest : Real(0);
                    put(d, ch, (kept_dir[e][ch] + rest * std::fabs(light - radiance[e][ch])) / m);
                }
                rep.overfilled += over ? 1 : 0;
                rep.beyond_noise += over && beyond ? 1 : 0;
                f.d_dir[e] = d;
            }
        }
        // The in-entries by the hand-over and the table.
        const Transport t = make_transport(scene);
        for (std::size_t i = 0; i < nE; ++i) {
            if (scene.faces.entry_side(static_cast<int>(i)) != SIDE_IN) {
                continue;
            }
            const Real m = scene.measure(static_cast<int>(i));
            const Colour mean = quotient(f.in_field[i], m);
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
                ++rep.laid_unplaced;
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
    }

}  // namespace bolt
