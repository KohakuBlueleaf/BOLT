// The solve against lamp particles on a scene, with no read-out (docs/implementation.md 6,
// 8, 9): nothing is judged through a picture. The frame runs without a read (assembly,
// binding, the lamp end, the loop, the corrections, the differences); the particle tally
// follows the same cells by rays alone; ONE TABLE of rows, each independent of the others.
// The model of a row is what the solve's own parts give from the TALLY'S numbers (the tally's
// numbers are the items' truth, its error the row's noise); x_in is the tally's FIELD in-flux
// on the in-entries, `first` its FIELD first exit by out-entry, `after` its FIELD out-flux. The
// unknowns are the entries then the cells' private unknowns (the formula kind's patch sides);
// S, G and H lie on any unknown, the tally counts on entries only, so every model below is
// carried to the out-entries by the cell's own blocks:
//   (a) THE LAMP END: S against the tally's first exit. The first exit is the exit from the
//       cell of a particle's first field-law line, counted as the FIELD part of that exit
//       ((1 - r) of the particle, the part S stands for: 6.6, 8); the part r that goes on as
//       lines is not in it, so H (a private unknown's lines) is NOT applied. Model by out-entry:
//       S on the out-entry + the cell alone solved with S as its source: private p = S_priv +
//       F_pp p (the cell's blocks, no other cell, no G, no H), then out = S_out + F_op p with the
//       private -> out blocks of a chosen cell scaled by exit_scale (1 - r_o), as the loop
//       applies them. The items are selected by this model, not by S on the entries; the second
//       stream's model is the same made from the second lamp end's S;
//   (b) EACH CELL'S OPERATOR ALONE: the cell's operator is out = (blocks, private -> out scaled
//       by exit_scale) x + G x_in + H z, applied by `apply` with the frame's relation (the chosen
//       cells' KEPT blocks left out, G added) at x = (the tally's in-flux on the in-entries, the
//       private unknowns at their fixed point with the relation); the model by out-entry is that
//       out value + the tally's own first exit of the entry (no solve, no other cell's unknown:
//       the relation's lines that cross cells land where the relation says, as they do in the
//       loop). The second stream's model is made with a second relation (the lines of the
//       relation drawn with another stream from the same builder exits), not a copy;
//   (c) THE TRANSPORT ALONE: the tally's FIELD out-flux put through the hand-over and the empty
//       space's table, + the lamp's light laid on the in-entries of the cells with no ray part,
//       + the relation's landed rows on the in-entries (G applied to the tally's in-flux: the
//       light a chosen cell sent on as lines that landed on an in-entry, which the tally's
//       in-field holds), against the tally's FIELD in-flux;
//   (d) THE WHOLE SOLVE: u at the out-entries and in_field (xu + laid in) at the in-entries
//       against the tally's FIELD flux; the second stream is a second lamp end (the frame's
//       channels, its own pencils {}, another stream), a second relation and a second solve made
//       as the frame's (the corrections included: `order`);
//   (t) THE TOTAL: u (or in_field) + the lamp's crossings + the relation's crossings of the
//       solved sources, against every crossing of the tally (no label);
//   (e) the ledgers: the lamp end's, the solve's, the tally's.
// A row that holds no item prints "holds no item" for that level and no ratio. The first lamp
// end's maps (the frame's product LIGHT_MAPS) are released before the second lamp end is made:
// no row reads them, and two lamp ends' maps are never held at once.
// Every row by face, by piece and by entry: the flux-weighted systematic deviation (the
// relative deviation of the model from the tally less the tally's own error, in rms, each
// item weighted by its flux), the tally's mean error beside it, the rms of z, and the
// faces that carry most of the squared deviation. The items held are those the model says
// the particles reach often enough (the model's own value times the particles per unit
// power at least `minhits`: the choice carries none of the tally's noise). Under a row, m: the
// sum over its faces of the face's share of the flux times its relative deviation (the share of
// the light in a wrong face), and m_err, the tally's error summed the same way; under the rows
// of out-flux also m_stay: the same sum with each face counted by the part of its flux that the
// transport lands on a face (the sink's flux is out of the shares: the measure of a scene that
// sends most of its light to the sink).
// The decomposition (decomp, on by default) holds u - (b) = F'(in_field - x_in) + (model (a) -
// first exit) on the out-entries: F' is the cells' blocks without the chosen cells' KEPT blocks
// plus G, applied once to the in-entries' difference by the cell's `apply_from_cell` (the
// private unknowns' response to that difference and H's landing are not in `landing`: they are
// the closure's remainder); a target or a source piece whose tally flux is 0 is skipped.
//
// Usage: solve_truth [--numerics=FILE] SCENE [key=value ...]
//   SCENE: a name in extra_scenes() of solve_truth_scenes.hpp (a kind's own scenes: one entry
//   a scene), else a name of scene/scenes.hpp or of the kit (the triangle kind), or with
//   arrangement=1 a hand-written arrangement (frontend/handmade/arrangements).
// Defaults (a run with no key takes seconds): n 8, K 4, hm 8, s 8, lp 3, ld 6, lamp by the rule (lines a lit entry =
// builder lines a column) lines of direction side 16, batches 4 of 65536 particles (262144 particles: a face that
// carries a hundredth of the light has an error near 0.4 %), minhits 30. list=1 prints the names of the kinds' scenes
// and the kit's. Keys (every count is an argument; the first line prints them): n, K (the cells' bins), hm, s (the
// assembly's lattices), lp, ld (the builder's), events, steps (the walks' cuts; 0 the scene's), lamp, lampd (the lamp
// end's lines and direction side), batches, particles (the tally: batches and particles a batch), rounds (the solve's
// most), stream, minhits, top (faces listed), cells=1 (the table by cell for rows b and c), names=1 (the regions' names
// by cell number), sources=split|rays (the carrier of the sources, ONE key: split, the default, the area lamps and the
// sky are the field form and a point, a spot and a directional light one pencil each; rays, the comparison setting: the
// lamp end, the cells (sources_as_rays) and the emitter points' pilot are set to it together; the tally still draws the
// particles from the ray form; a value that names faces, C:F;C:F, is the face list of row (c) below, not this key),
// targets=C:F;C:F (the out-faces the decomposition is printed for; default the five farthest from the tally), decomp=0
// (no decomposition), sources=C:F;C:F (row (c) on those in-faces by the out-pieces their light comes from),
// operator=C:F;C:F (row (b) on those out-faces by the in-faces the operator takes their light from, with the pieces of
// the first and of the face itself), storage=sparse|dense|low_rank (the storage mode of the loop's two matrices, the
// cells' blocks and the transport; default sparse) and tol (low_rank's tolerance; default 0), handon=none|bound|point
// (the builder's and the solve's hand_on, the factor the exits' hand-on weight is multiplied by; default none),
// deposit=footprint|hit|weights (FormulaCounts::deposit, the formula kind's deposit of a line's light; default
// footprint), fourblocks=0 (leave out the table of the four blocks of the tally's two weights; default 1: it costs
// nothing the tally does not already walk). Each stage after the frame begins with one flushed line "stage begins: NAME
// (elapsed s, process cpu s)". The solve is the frame's: a shared part has one set of pieces and the light every cell
// with a ray part sends on unmixed goes by lines (the entry relation G). The tally's classes FIELD and RAY follow the
// cells the frame chose (product::KEPT_CELLS); rows (b) and (d) hold G in place of those cells' KEPT blocks.
#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <omp.h>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bolt/backend/frame/correction.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "solve_truth_scenes.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    Real seconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real>(Clock::now() - t0).count();
    }

    // The quotient num / den where den is positive; 0 where it is not (zero, or nothing was counted). A printed ratio
    // of a count to a measured size is undefined where the size is zero: it says 0, in every real type (a floor
    // such as max(1e-300, den) is 0 as a float, and a quotient by it then 0/0 or a huge number).
    Real quotient(Real num, Real den) {
        return den > 0.0 ? num / den : Real(0);
    }

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }


    // The blocks of entries the tally sums per batch: what a row's levels are made of.
    struct EntryBlock {
        // 0 a face's out-entries, 1 a face's in-entries, 2 a piece's out-entries, 3 a
        // piece's in-entries, 4 a cell's out-entries, 5 a cell's in-entries.
        int kind = 0;
        int cell = 0, face = -1;
        // For a piece's blocks: its grid cell on the face.
        int iu = -1, iv = -1;
        std::vector<int> entries;
    };

    std::vector<EntryBlock> make_blocks(const AssembledScene& scene, const std::vector<UnifiedCell>& cells) {
        std::vector<EntryBlock> blocks;
        const EntryNumbering& num = scene.numbering;
        for (std::size_t c = 0; c < cells.size(); ++c) {
            if (!cells[c].geometry.has_region()) {
                continue;
            }
            const CellEntries& e = scene.cell_entries[c];
            EntryBlock cell_out{4, static_cast<int>(c), -1, -1, -1, {}},
                cell_in{5, static_cast<int>(c), -1, -1, -1, {}};
            for (std::size_t f = 0; f < cells[c].geometry.faces.size(); ++f) {
                EntryBlock fo{0, static_cast<int>(c), static_cast<int>(f), -1, -1, {}},
                    fi{1, static_cast<int>(c), static_cast<int>(f), -1, -1, {}};
                for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                    if (e.pieces[p].face != static_cast<int>(f)) {
                        continue;
                    }
                    EntryBlock po{2, static_cast<int>(c), static_cast<int>(f), e.pieces[p].iu, e.pieces[p].iv, {}},
                        pi{3, static_cast<int>(c), static_cast<int>(f), e.pieces[p].iu, e.pieces[p].iv, {}};
                    for (int k = 0; k < e.out_group[p].count; ++k) {
                        po.entries.push_back(num.out_global[c][static_cast<std::size_t>(e.out_group[p].first + k)]);
                    }
                    for (int k = 0; k < e.in_group[p].count; ++k) {
                        pi.entries.push_back(num.in_global[c][static_cast<std::size_t>(e.in_group[p].first + k)]);
                    }
                    fo.entries.insert(fo.entries.end(), po.entries.begin(), po.entries.end());
                    fi.entries.insert(fi.entries.end(), pi.entries.begin(), pi.entries.end());
                    blocks.push_back(std::move(po));
                    blocks.push_back(std::move(pi));
                }
                cell_out.entries.insert(cell_out.entries.end(), fo.entries.begin(), fo.entries.end());
                cell_in.entries.insert(cell_in.entries.end(), fi.entries.begin(), fi.entries.end());
                blocks.push_back(std::move(fo));
                blocks.push_back(std::move(fi));
            }
            blocks.push_back(std::move(cell_out));
            blocks.push_back(std::move(cell_in));
        }
        return blocks;
    }

    // The statistics of one level of one row.
    struct Stat {
        int n = 0, sparse = 0, beyond3 = 0;
        Real sq = 0.0, errsq = 0.0, wsq = 0.0, werrsq = 0.0, flux = 0.0, zsq = 0.0, err = 0.0, model = 0.0;
        // `mvar`: the variance of the model itself (the lamp end's lattice has a scatter:
        // measured by a second run with another stream), taken off with the tally's.
        void add(Real m, Real t, Real e, Real mvar) {
            if (!(e > 0.0 && t > 0.0)) {
                sparse += 1;
                return;
            }
            const Real total_e = std::sqrt(e * e + mvar);
            const Real d = (m - t) / t, r = total_e / t, z = (m - t) / total_e;
            n += 1;
            sq += d * d;
            errsq += r * r;
            wsq += t * d * d;
            werrsq += t * r * r;
            flux += t;
            zsq += z * z;
            beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
            err += r;
            model += m;
        }
        Real wsys() const { return flux > 0.0 ? std::sqrt(std::max<Real>(0.0, (wsq - werrsq) / flux)) : 0.0; }
        Real mean_err() const { return n ? err / n : 0.0; }
        Real rmsz() const { return n ? std::sqrt(zsq / n) : 0.0; }
        Real ratio() const { return flux > 0.0 ? model / flux : 0.0; }
        // The flux-weighted rms of the relative deviation as it is, the tally's error not
        // taken off (for a row whose model is made of the tally's own numbers, the error
        // taken off is the larger of the two noises).
        Real raw() const { return flux > 0.0 ? std::sqrt(wsq / flux) : 0.0; }
    };

    struct Row {
        std::string name;
        // The levels: faces, pieces, entries, cells.
        Stat level[4];
        // By (cell, face) at the piece level: the share of the squared deviation, and its
        // flux.
        std::map<std::pair<int, int>, Real> face_wd2;
        std::map<std::pair<int, int>, Real> face_flux;
        std::map<std::pair<int, int>, int> face_pieces;
        // By (cell, face) at the face level: the tally's flux, the model's, and the error.
        struct FaceItem {
            // The tally's flux, the model's, the tally's error and the model's own variance
            // (another stream of the lamp end).
            Real t = 0.0, m = 0.0, e = 0.0, v = 0.0;
        };
        std::map<std::pair<int, int>, FaceItem> faces;
        // By (cell, face) at the face level, where the side gives it: the share of the face's
        // tally flux that the transport lands on an in-entry (the rest goes to the sink).
        std::map<std::pair<int, int>, Real> face_stays;
        // The pieces: where on a face the model is far from the tally.
        struct PieceItem {
            int cell, face, iu, iv;
            Real t, m, e;
        };
        std::vector<PieceItem> pieces;
        // By cell: the tally's flux and the model's, over the block of the cell.
        std::map<int, std::pair<Real, Real>> cell_flux;
    };

    // One side of a row: the model by entry, the tally's mean and error by entry, the
    // selecting value by entry, and the blocks' tally values.
    struct Side {
        const std::vector<Real>* model = nullptr;
        const std::vector<Real>* t_mean = nullptr;
        const std::vector<Real>* t_err = nullptr;
        const std::vector<Real>* select = nullptr;
        // The same model made with another stream of the lamp end (null: the model has no
        // scatter of its own): half the square of the difference is its variance.
        const std::vector<Real>* model2 = nullptr;
        // The tally's block mean and error (by block index of the list).
        const std::vector<Real>* b_mean = nullptr;
        const std::vector<Real>* b_err = nullptr;
        bool out = true;
        // By out-entry, the share the transport lands on in-entries (the hand-over's and the
        // table's column sum); null: not asked.
        const std::vector<Real>* stays = nullptr;
    };

    void accumulate(Row* row, const Side& s, const AssembledScene& scene, const std::vector<EntryBlock>& blocks,
                    Real min_hits, Real hit_scale) {
        const EntryNumbering& num = scene.numbering;
        // entries
        for (int e = 0; e < num.entry_count; ++e) {
            const bool is_out = num.side_of[static_cast<std::size_t>(e)] == SIDE_OUT;
            if (is_out != s.out) {
                continue;
            }
            const std::size_t u = static_cast<std::size_t>(e);
            if (!((*s.select)[u] * hit_scale >= min_hits)) {
                continue;
            }
            Real mvar = 0.0;
            if (s.model2) {
                const Real dm = (*s.model)[u] - (*s.model2)[u];
                mvar = 0.5 * dm * dm;
            }
            row->level[2].add((*s.model)[u], (*s.t_mean)[u], (*s.t_err)[u], mvar);
        }
        // blocks
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            const EntryBlock& b = blocks[j];
            const bool is_out = b.kind % 2 == 0;
            if (is_out != s.out) {
                continue;
            }
            Real model = 0.0, sel = 0.0, model2 = 0.0;
            for (const int e : b.entries) {
                model += (*s.model)[static_cast<std::size_t>(e)];
                sel += (*s.select)[static_cast<std::size_t>(e)];
                if (s.model2) {
                    model2 += (*s.model2)[static_cast<std::size_t>(e)];
                }
            }
            const Real mvar = s.model2 ? 0.5 * (model - model2) * (model - model2) : 0.0;
            const Real t = (*s.b_mean)[j], err = (*s.b_err)[j];
            const int level = b.kind < 2 ? 0 : b.kind < 4 ? 1 : 3;
            if (!(sel * hit_scale >= min_hits)) {
                continue;
            }
            row->level[level].add(model, t, err, mvar);
            if (level == 3) {
                row->cell_flux[b.cell] = {t, model};
            }
            if (level == 0 && err > 0.0 && t > 0.0) {
                row->faces[{b.cell, b.face}] = {t, model, err, mvar};
                if (s.stays) {
                    Real all = 0.0, staying = 0.0;
                    for (const int e : b.entries) {
                        all += (*s.t_mean)[static_cast<std::size_t>(e)];
                        staying += (*s.t_mean)[static_cast<std::size_t>(e)] * (*s.stays)[static_cast<std::size_t>(e)];
                    }
                    row->face_stays[{b.cell, b.face}] = all > 0.0 ? staying / all : 0.0;
                }
            }
            if (level == 1 && err > 0.0 && t > 0.0) {
                row->pieces.push_back({b.cell, b.face, b.iu, b.iv, t, model, err});
                const Real d = (model - t) / t, r = err / t;
                row->face_wd2[{b.cell, b.face}] += t * (d * d - r * r - mvar / (t * t));
                row->face_flux[{b.cell, b.face}] += t;
                row->face_pieces[{b.cell, b.face}] += 1;
            }
        }
    }

    void print_row(const Row& r, int top) {
        const char* names[3] = {"faces", "pieces", "entries"};
        const int order[3] = {0, 1, 2};
        std::printf("  %-34s", r.name.c_str());
        for (int k = 0; k < 3; ++k) {
            const Stat& s = r.level[order[k]];
            if (s.n == 0) {
                std::printf(" | %s: holds no item", names[k]);
                continue;
            }
            std::printf(" | %s %5d: w%.4f (raw %.4f) err %.4f z %5.2f >3 %4d ratio %.4f", names[k], s.n, s.wsys(),
                        s.raw(), s.mean_err(), s.rmsz(), s.beyond3, s.ratio());
        }
        std::printf("\n");
        if (r.faces.empty()) {
            std::printf("    m: the row holds no face\n");
        } else {
            // The fraction of the scene's light the solve puts in the wrong face: the sum over
            // the faces of the face's share of the flux times its relative deviation, and the
            // tally's standard error counted the same way.
            Real flux = 0.0, wrong = 0.0, noise = 0.0;
            for (const auto& kv : r.faces) {
                flux += kv.second.t;
                wrong += std::fabs(kv.second.m - kv.second.t);
                noise += kv.second.e;
            }
            std::printf(
                "    m %.4f (the share of the light in a wrong face: sum of share x |deviation| over %zu faces), "
                "m_err %.4f (the tally's error the same way)\n",
                flux > 0.0 ? wrong / flux : 0.0, r.faces.size(), flux > 0.0 ? noise / flux : 0.0);
            if (!r.face_stays.empty()) {
                // The same sum with the sink's flux out of the shares: a face counts by the part
                // of its flux that the transport lands on a face.
                Real stay_flux = 0.0, stay_wrong = 0.0, stay_noise = 0.0;
                for (const auto& kv : r.faces) {
                    const Real share = r.face_stays.at(kv.first);
                    stay_flux += share * kv.second.t;
                    stay_wrong += share * std::fabs(kv.second.m - kv.second.t);
                    stay_noise += share * kv.second.e;
                }
                std::printf(
                    "    m_stay %.4f (the same sum over the light that stays: each face by the part of its flux that "
                    "lands on a face, the sink's out of the shares; %.4f of these faces' flux stays), m_stay_err "
                    "%.4f\n",
                    stay_flux > 0.0 ? stay_wrong / stay_flux : 0.0, flux > 0.0 ? stay_flux / flux : 0.0,
                    stay_flux > 0.0 ? stay_noise / stay_flux : 0.0);
            }
        }
        Real total = 0.0;
        for (const auto& kv : r.face_wd2) {
            total += std::max<Real>(0.0, kv.second);
        }
        std::vector<std::pair<Real, std::pair<int, int>>> order2;
        for (const auto& kv : r.face_wd2) {
            order2.push_back({kv.second, kv.first});
        }
        std::sort(order2.rbegin(), order2.rend());
        // The faces themselves, the largest deviations in units of the tally's error.
        {
            std::vector<std::pair<Real, std::pair<int, int>>> by_z;
            Real all_flux = 0.0;
            for (const auto& kv : r.faces) {
                // The tally's error and the model's own scatter together.
                const Real total_e = std::sqrt(kv.second.e * kv.second.e + kv.second.v);
                by_z.push_back({std::fabs(kv.second.m - kv.second.t) / total_e, kv.first});
                all_flux += kv.second.t;
            }
            std::sort(by_z.rbegin(), by_z.rend());
            if (!by_z.empty() && by_z[0].first > 3.0) {
                std::printf("    faces beyond 3 errors of the tally and the model's own scatter (cell, face: deviation "
                            "of the model, in errors; share of "
                            "the flux):");
                for (int i = 0;
                     i < top + 4 && i < static_cast<int>(by_z.size()) && by_z[static_cast<std::size_t>(i)].first > 3.0;
                     ++i) {
                    const auto key = by_z[static_cast<std::size_t>(i)].second;
                    const Row::FaceItem& f = r.faces.at(key);
                    std::printf(" (%d,%d: %+.4f, %+.1f, %.3f)", key.first, key.second, (f.m - f.t) / f.t,
                                (f.m - f.t) / std::sqrt(f.e * f.e + f.v), f.t / all_flux);
                }
                std::printf("\n");
            }
        }
        if (r.name.rfind("(d)", 0) == 0 && !r.pieces.empty()) {
            std::vector<std::pair<Real, std::size_t>> by_z;
            Real all_flux = 0.0;
            for (std::size_t i = 0; i < r.pieces.size(); ++i) {
                by_z.push_back({std::fabs(r.pieces[i].m - r.pieces[i].t) / r.pieces[i].e, i});
                all_flux += r.pieces[i].t;
            }
            std::sort(by_z.rbegin(), by_z.rend());
            std::printf("    the pieces farthest from the tally (cell, face, grid cell iu iv: deviation, in errors, "
                        "share of the flux):");
            for (int i = 0; i < 6 && i < static_cast<int>(by_z.size()); ++i) {
                const Row::PieceItem& q = r.pieces[by_z[static_cast<std::size_t>(i)].second];
                std::printf(" (%d,%d: %d %d: %+.3f, %+.1f, %.4f)", q.cell, q.face, q.iu, q.iv, (q.m - q.t) / q.t,
                            (q.m - q.t) / q.e, q.t / all_flux);
            }
            std::printf("\n");
        }
        if (total > 0.0) {
            std::printf("    carried by (cell, face; share of the squared deviation, share of the flux, "
                        "pieces):");
            Real all_flux = 0.0;
            for (const auto& kv : r.face_flux) {
                all_flux += kv.second;
            }
            for (int i = 0; i < top && i < static_cast<int>(order2.size()); ++i) {
                const auto key = order2[static_cast<std::size_t>(i)].second;
                std::printf(" (%d,%d: %.2f, %.3f, %d)", key.first, key.second,
                            std::max<Real>(0.0, order2[static_cast<std::size_t>(i)].first) / total,
                            r.face_flux.at(key) / all_flux, r.face_pieces.at(key));
            }
            std::printf("\n");
        }
    }

}  // namespace

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(
            argc, argv,
            {"SCENE [key=value ...]",
             1,
             {"K",       "arrangement", "batches", "cells",   "decomp",    "deposit", "dump",       "ejoin",
              "emax",    "ep",          "events",  "faces",   "faces_all", "fine",    "fourblocks", "handon",
              "hm",      "kind",        "lamp",    "lampcol", "lampd",     "ld",      "list",       "lp",
              "lu",      "minhits",     "n",       "names",   "operator",  "order",   "outs",       "particles",
              "pencil",  "receivers",   "rounds",  "s",       "share",     "skyd",    "sources",    "steps",
              "storage", "stream",      "targets", "tol",     "top"}},
            &taken)) {
        return 2;
    }
    std::vector<std::string> positional = taken.positional;
    std::map<std::string, std::string> keys = taken.keys;
    if (keys.count("list")) {
        // The names the program takes besides scene/scenes.hpp's and the hand-written
        // arrangements' (arrangement=1): a kind's own scenes and the kit's.
        for (const auto& entry : solve_truth::extra_scenes()) {
            std::printf("extra %s\n", entry.first.c_str());
        }
        for (const std::string& known : known_scene_names()) {
            std::printf("scene %s\n", known.c_str());
        }
        return 0;
    }
    if (positional.size() != 1) {
        std::fprintf(stderr, "usage: %s SCENE [key=value ...]\n", argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    // sources=split (the default: the area lamps and the sky are the field form, a point, a spot and a
    // directional light one raster each) or sources=rays (the comparison setting).
    // A value of `sources` that names faces (C:F) is row (c)'s face list, not the carrier.
    const bool sources_are_faces = keys.count("sources") && keys.at("sources").find(':') != std::string::npos;
    const std::string sources_mode = keys.count("sources") && !sources_are_faces ? keys.at("sources") : "split";
    if (sources_mode != "split" && sources_mode != "rays") {
        std::fprintf(stderr, "sources is split or rays\n");
        return 2;
    }
    const bool sources_rays = sources_mode == "rays";
    const std::string name = positional[0];
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)), s = static_cast<int>(key("s", 8));
    const int lp = static_cast<int>(key("lp", FieldBuildCounts().l_p)),
              ld = static_cast<int>(key("ld", FieldBuildCounts().l_d));
    // lamp: an explicit count of lamp lines; 0 (the default) the rule's (lines a lit entry
    // `lampcol`: 0, the default, the builder's own lines a column).
    const long lamp_lines = key("lamp", 0);
    const int lamp_col = static_cast<int>(key("lampcol", 0));
    // pencil=raster|lines|off: how the first segments of a pencil source's lines are taken
    // (default raster; the others are the comparison).
    PencilFirst pencil_first = PencilFirst::RASTER;
    if (keys.count("pencil")) {
        const std::string& v = keys.at("pencil");
        if (v == "lines") {
            pencil_first = PencilFirst::LINES;
        } else if (v == "off") {
            pencil_first = PencilFirst::OFF;
        } else if (v != "raster") {
            std::fprintf(stderr, "pencil is raster, lines or off\n");
            return 2;
        }
    }
    const int lamp_d = static_cast<int>(key("lampd", 16));
    const int batches = static_cast<int>(key("batches", 4));
    const long particles = key("particles", 1 << 16);
    const int rounds = static_cast<int>(key("rounds", 2000));
    const std::uint64_t stream = static_cast<std::uint64_t>(key("stream", 11));
    const Real min_hits = static_cast<Real>(key("minhits", 30));
    const int top = static_cast<int>(key("top", 4));
    const bool arrangement = key("arrangement", 0) != 0;
    // share=field|rays|needed: how a line leaving a cell after a field-law event is shared
    // between the field and the rays (ray_share; default needed).
    // handon=none|bound|point: the hand-on factor of the exits (the builder's counts, which the solve's
    // operators read: default none); deposit=footprint|hit|weights: the formula kind's deposit.
    HandOn hand_on = HandOn::NONE;
    if (keys.count("handon")) {
        const std::string& v = keys.at("handon");
        if (v == "bound") {
            hand_on = HandOn::BOUND;
        } else if (v == "point") {
            hand_on = HandOn::POINT_READER;
        } else if (v != "none") {
            std::fprintf(stderr, "handon is none, bound or point\n");
            return 2;
        }
    }
    int deposit_index = 0;
    if (keys.count("deposit")) {
        const std::string& v = keys.at("deposit");
        if (v == "hit") {
            deposit_index = 1;
        } else if (v == "weights") {
            deposit_index = 2;
        } else if (v != "footprint") {
            std::fprintf(stderr, "deposit is footprint, hit or weights\n");
            return 2;
        }
    }
    ShareSetting share = ShareSetting::NEEDED;
    if (keys.count("share")) {
        const std::string& v = keys.at("share");
        if (v == "field") {
            share = ShareSetting::ALL_FIELD;
        } else if (v == "rays") {
            share = ShareSetting::ALL_RAYS;
        } else if (v != "needed") {
            std::fprintf(stderr, "share is field, rays or needed\n");
            return 2;
        }
    }

    auto t0 = Clock::now();
    const auto t_program = Clock::now();
    // One flushed line at the beginning of every stage of this program: what the next step is, the
    // elapsed seconds and the process's cpu seconds (a run that dies of memory says where).
    const auto stage_line = [&t_program](const char* what) {
        std::printf("stage begins: %s (%.1f s into the program, process cpu %.1f s)\n", what, seconds_since(t_program),
                    static_cast<Real>(std::clock()) / CLOCKS_PER_SEC);
        std::fflush(stdout);
    };
    std::vector<UnifiedCell> cells;
    int events = static_cast<int>(key("events", 0));
    int steps = static_cast<int>(key("steps", 0));
    std::size_t regions = 0;
    solve_truth::SceneCounts sc;
    sc.n = n;
    sc.K = K;
    sc.lp = lp;
    sc.ld = ld;
    sc.hm = hm;
    sc.s = s;
    sc.events = events;
    sc.steps = steps;
    sc.stream = stream;
    bool made = false;
    std::vector<std::string> kinds;
    for (const auto& [extra_name, maker] : solve_truth::extra_scenes()) {
        if (extra_name == name) {
            solve_truth::MadeScene m = maker(sc);
            cells = std::move(m.cells);
            regions = m.regions > 0 ? m.regions : cells.size();
            events = events > 0 ? events : (m.events > 0 ? m.events : 64);
            steps = steps > 0 ? steps : 4 * events;
            std::printf("scene %s (a kind's own): %zu cells%s%s\n", name.c_str(), cells.size(),
                        m.note.empty() ? "" : ", ", m.note.c_str());
            made = true;
            break;
        }
    }
    if (!made && arrangement) {
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {lp, ld, 4, stream};
        counts.handover_m = hm;
        counts.table_s = s;
        Arrangement a = make_arrangement(name, 8, 8, counts);
        for (HandmadeCell& h : a.cells) {
            cells.push_back(std::move(h.cell));
        }
        regions = cells.size();
        events = events > 0 ? events : 64;
        steps = steps > 0 ? steps : 4 * events;
    } else if (!made) {
        const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(load_scene(name, 16, 16));
        events = events > 0 ? events : walk_cut(largest_albedo(*scene));
        steps = steps > 0 ? steps : 4 * events;
        // kind=lines gives every region the line-built kind (the default gives the formula kind
        // to the regions whose content it accepts); its regular lines are the builder's lp, ld.
        KindChoice choice;
        choice.formula = !(keys.count("kind") && keys.at("kind") == "lines");
        choice.sky_d = static_cast<int>(key("skyd", choice.sky_d));
        // sources=rays is the COMPARISON setting (sources=split, the default: the area lamps and the sky in the field
        // form): every source moved to its pencils and lines (the emitter points refined by their pilot, the hemisphere
        // pencils, the sky's lattice drawn by the lamp end, a lattice doubled by its boundary share). Never the
        // default: by default the area lamps and the sky are the field form (the solve's right-hand side b) and a
        // point, a spot, a directional light one raster each.
        choice.sources_as_rays = sources_rays;
        choice.lattice = {lp, ld, static_cast<int>(key("lu", FormulaCounts().l_u))};
        choice.lattice.emitter_points = static_cast<int>(key("ep", choice.lattice.emitter_points));
        choice.lattice.order = static_cast<int>(key("order", 2));
        choice.lattice.direction_tent = key("tent", 1) != 0;
        // The key's words in the order they were checked: footprint (0), hit (1), weights (2).
        choice.lattice.deposit = deposit_index == 1   ? FormulaCounts::Deposit::HIT
                                 : deposit_index == 2 ? FormulaCounts::Deposit::WEIGHTS
                                                      : FormulaCounts::Deposit::FOOTPRINT;
        UnifiedScene unified = unified_scene(scene, n, K, {}, choice);
        for (std::size_t r = 0; r < unified.kinds.size(); ++r) {
            std::printf("region %zu: %s\n", r, unified.kinds[r].c_str());
        }
        kinds = std::move(unified.kinds);
        cells = std::move(unified.cells);
        regions = scene->regions.size();
        std::printf("scene %s: %zu regions, %zu triangles, %zu materials\n", name.c_str(), scene->regions.size(),
                    scene->triangles.size(), scene->materials.size());
        if (key("names", 0) != 0) {
            std::printf(
                "regions (a cell's number is its region's; a box's face 2a is along -axis a, 2a + 1 along +axis a):");
            for (std::size_t r = 0; r < scene->regions.size(); ++r) {
                std::printf(" %zu %s", r, scene->regions[r].name.c_str());
            }
            std::printf("\n");
        }
    }
    std::printf("counts: n %d, K %d, assembly m %d s %d, builder lp %d ld %d, cuts %d events %d "
                "steps, lamp %ld lines d %d, tally %d batches x %ld particles, solve %d rounds, "
                "stream %llu, minhits %.0f\n",
                n, K, hm, s, lp, ld, events, steps, lamp_lines, lamp_d, batches, particles, rounds,
                static_cast<unsigned long long>(stream), min_hits);
    std::printf("front end: %zu cells (%zu regions), %.1f s\n", cells.size(), regions, seconds_since(t0));

    // The frame without a read.
    LampCounts lamp;
    lamp.lines = lamp_lines;
    lamp.lines_a_entry = lamp_col;
    lamp.pencil_first = pencil_first;
    lamp.direction_side = lamp_d;
    lamp.max_events = events;
    lamp.max_steps = steps;
    lamp.sequence_length = 4;
    lamp.field_sources = sources_rays ? SOURCES_RAYS : SOURCES_AS_DECLARED;
    lamp.stream = stream;
    lamp.share = share;
    FrameCounts fc;
    fc.handover_m = hm;
    fc.table_s = s;
    fc.builder.l_p = lp;
    fc.order = static_cast<int>(key("order", 2));
    fc.emitter.pilot = sources_rays;
    fc.emitter.join = static_cast<Real>(key("ejoin", 8)) / 100.0;
    fc.emitter.max_points = static_cast<int>(key("emax", fc.emitter.max_points));
    fc.builder.l_d = ld;
    fc.builder.max_events = events;
    fc.builder.stream = stream;
    fc.builder.share = share;
    fc.builder.hand_on = hand_on;
    fc.solve.max_rounds = rounds;
    const std::string storage = keys.count("storage") ? keys["storage"] : "sparse";
    if (storage == "sparse") {
        fc.storage.format = BlockFormat::SPARSE;
    } else if (storage == "dense") {
        fc.storage.format = BlockFormat::DENSE;
    } else if (storage == "low_rank") {
        fc.storage.format = BlockFormat::LOW_RANK;
    } else {
        std::fprintf(stderr, "storage is sparse, dense or low_rank\n");
        return 2;
    }
    fc.storage.tolerance = keys.count("tol") ? static_cast<Real>(std::atof(keys["tol"].c_str())) : Real(0);
    fc.on_begin = [t_frame = Clock::now()](const std::string& stage) {
        std::printf("stage begins: %s (%.1f s into the frame, process cpu %.1f s)\n", stage.c_str(),
                    seconds_since(t_frame), static_cast<Real>(std::clock()) / CLOCKS_PER_SEC);
        std::fflush(stdout);
    };
    stage_line("the frame");
    FrameResult frame = run_frame(std::move(cells), fc, standard_stages(lamp));
    std::printf("frame ends: process cpu %.1f s\n", static_cast<Real>(std::clock()) / CLOCKS_PER_SEC);
    print_cost_table(stdout, frame);
    {
        // The formula kind's own ledger (the cost table's builder row has its lines, segments and
        // the counts the part says; the ledger adds the tables' sizes and the measure's gap).
        const FormulaLedger fl = formula_ledger();
        std::printf("formula after-solve arrivals: %ld callbacks, %.6f s summed, %.6f s longest (included in stages)\n",
                    fl.arrival_callbacks, fl.arrival_seconds, fl.arrival_worst_seconds);
        std::printf("formula cells: %ld cells, %ld private unknowns (patch sides, %ld fragments); regular lines %ld "
                    "(crossings of the content %ld; segments %ld; ends no state holds %ld; draws 0); tables' non-zeros "
                    "S_x %ld S_z %ld E_x %ld E_z %ld; stored values %ld; the quadrature's measure differs from the "
                    "entries' own by at most %.4f (mean over cells %.4f); arrivals the law was asked at %ld, its lines "
                    "no square holds %ld, B's non-zeros %ld; %.2f s\n",
                    fl.cells, fl.patches, fl.fragments, fl.lines, fl.crossings, fl.segments, fl.unplaced, fl.sx_values,
                    fl.sz_values, fl.ex_values, fl.ez_values, fl.stored_values, fl.measure_gap_max,
                    fl.cells > 0 ? fl.measure_gap_sum / static_cast<Real>(fl.cells) : 0.0, fl.arrivals, fl.law_lost,
                    fl.matrix_values, fl.seconds);
        std::printf(
            "formula moments: %ld first-moment values kept; largest energy residual of an element's moments %.3e\n",
            fl.moment_values, fl.moment_residual);
        std::printf(
            "formula balance: the most sweeps a cell took %d (the stop is the residual's decrease), the largest row "
            "residual of the kept candidates against the exact measure %.3e before and %.3e after (weighted by the "
            "measure %.3e), the edge factors %.4f to %.4f, elements with no line: %ld entries, %ld patch states; %ld "
            "states no in-entry line reached made lines of their own; cells by the end of the sweeps: %ld within "
            "rounding, %ld settled, %ld flat, %ld at the sweeps' limit, %ld not decreasing; %ld sliver fragments of a "
            "surface in a face dropped (no state); support components %ld (%ld kept the raw table, %ld proven to have "
            "no exact scaling); QUADRATURE LOSS %.3e of the measure %.3e (%.3e), the largest share of one element's "
            "measure %.3e; MATERIAL (per unit of arrival weight %.3e): lattice excess %.3e, shortfall %.3e (a "
            "diagnostic, not light), quadrature loss %.3e, worst column of B_x %.6f and B_z %.6f, largest branches + "
            "budgets %.6f, largest MIXED share of an in-entry %.6f\n",
            fl.balance_sweeps, fl.balance_before, fl.balance_after, fl.balance_weighted, fl.balance_min, fl.balance_max,
            fl.balance_unscaled_entries, fl.balance_unscaled_states, fl.unreached_states, fl.balance_rounded,
            fl.balance_settled, fl.balance_flat, fl.balance_limit, fl.balance_no_solution, fl.dropped_slivers,
            fl.balance_components, fl.balance_components_raw, fl.balance_components_unequal, fl.quad_loss,
            fl.quad_measure, fl.quad_measure > 0.0 ? fl.quad_loss / fl.quad_measure : 0.0, fl.quad_loss_worst,
            fl.material_weight, fl.material_weight > 0.0 ? fl.material_excess / fl.material_weight : 0.0,
            fl.material_weight > 0.0 ? fl.material_shortfall / fl.material_weight : 0.0,
            fl.material_weight > 0.0 ? fl.material_loss / fl.material_weight : 0.0, fl.b_x_worst, fl.b_z_worst,
            fl.response_top, fl.in_mixed_worst);
        std::printf("formula response: mass by part (arrival-weighted): branches %.6g, wide density %.6g, narrow "
                    "density %.6g, sum %.6g\n",
                    fl.mass_branches, fl.mass_wide, fl.mass_narrow, fl.mass_branches + fl.mass_wide + fl.mass_narrow);
    }

    const std::vector<UnifiedCell>& bound = frame.cells();
    const AssembledScene& scene = frame.scene();
    const Operators& ops = frame.operators();
    const Carrier& carrier = frame.carrier();
    const FieldSolution& sol = frame.solution();
    {
        // The solved vectors to the last digit: u and xu summed a channel each.
        Colour su{}, sx{};
        for (std::size_t k = 0; k < sol.u.size(); ++k) {
            su = su + sol.u[k];
            sx = sx + sol.xu[k];
        }
        std::printf("solved: sum u %.17g %.17g %.17g, sum xu %.17g %.17g %.17g, rounds %d\n", su.x, su.y, su.z, sx.x,
                    sx.y, sx.z, sol.rounds);
    }
    {
        // The loop's two matrices in the mode it ran in, a round each.
        Real loop_seconds = 0;
        for (const StageCost& c : frame.costs) {
            if (c.name == "loop") {
                loop_seconds = c.seconds;
            }
        }
        std::printf("mode: storage %s tol %g; cells' blocks stored %" PRId64 ", multiply-adds a round %" PRId64
                    "; transport stored %" PRId64 ", multiply-adds a round %" PRId64 "; rounds %d, loop %.2f s\n",
                    storage.c_str(), fc.storage.tolerance, sol.blocks_stored, sol.blocks_multiply_adds,
                    sol.transport_stored, sol.transport_multiply_adds, sol.rounds, loop_seconds);
    }
    const std::vector<Colour>& S = frame.products.get<std::vector<Colour>>(product::S);
    const LampLedger& lamp_ledger = frame.products.get<LampLedger>(product::LAMP_LEDGER);
    {
        // The lamp end's crossings (the lamp's rays through the faces): their sum, and with
        // dump=FILE the value of every entry (a channel mean) to the file, to compare two runs.
        const std::vector<Colour>& crossings = frame.products.get<std::vector<Colour>>(product::LAMP_CROSSINGS);
        Real sum = 0.0;
        for (const Colour& c : crossings) {
            sum += mean3(c);
        }
        std::printf("lamp crossings: sum %.17g over %zu entries\n", sum, crossings.size());
        if (keys.count("dump")) {
            std::FILE* f = std::fopen(keys.at("dump").c_str(), "w");
            if (f) {
                for (std::size_t e = 0; e < crossings.size(); ++e) {
                    std::fprintf(f, "%zu %.17g\n", e, mean3(crossings[e]));
                }
                std::fclose(f);
            }
        }
    }
    const EntryNumbering& num = scene.numbering;
    const std::size_t entries = static_cast<std::size_t>(num.entry_count);
    std::printf("assembled: %d entries, %d unknowns, %zu pieces\n", num.entry_count, num.unknown_count,
                scene.faces.pieces.size());

    // The first non-finite number of a stage's product: one line (stage, vector, cell, entry or private
    // unknown), and the program stops with a non-zero return instead of printing "nan" to the end.
    bool non_finite_found = false;
    const auto finite_of = [&](const char* stage, const char* vector_name, const std::vector<Colour>& v) {
        if (non_finite_found) {
            return;
        }
        for (std::size_t k = 0; k < v.size(); ++k) {
            if (std::isfinite(v[k].x) && std::isfinite(v[k].y) && std::isfinite(v[k].z)) {
                continue;
            }
            non_finite_found = true;
            int cell = -1;
            const char* kind = "entry";
            if (k < entries) {
                cell = num.cell_of[k];
            } else {
                kind = "private unknown";
                for (std::size_t c = 0; c < bound.size() && cell < 0; ++c) {
                    if (!ops.parts[c]) {
                        continue;
                    }
                    for (std::size_t j = 0; j < ops.parts[c]->sets.size(); ++j) {
                        const std::size_t first = static_cast<std::size_t>(num.private_first[c][j]);
                        if (k >= first && k < first + static_cast<std::size_t>(ops.parts[c]->sets[j].count)) {
                            cell = static_cast<int>(c);
                        }
                    }
                }
            }
            std::printf("NON-FINITE number at stage '%s': %s, %s %zu of cell %d (%g %g %g); the program stops here\n",
                        stage, vector_name, kind, k, cell, v[k].x, v[k].y, v[k].z);
            std::fflush(stdout);
            return;
        }
    };
    finite_of("the lamp end", "S", S);
    finite_of("the lamp end", "laid_in", frame.products.get<std::vector<Colour>>(product::LAID_IN));
    finite_of("the lamp end", "crossings", frame.products.get<std::vector<Colour>>(product::LAMP_CROSSINGS));
    finite_of("the loop", "u", sol.u);
    finite_of("the loop", "xu", sol.xu);
    finite_of("the loop", "in_field", sol.in_field);
    {
        const FieldLedger& l0 = sol.ledger;
        const Colour sums[] = {l0.S, l0.laid_in, l0.absorbed, l0.cut, l0.lost_in_cell, l0.taken, l0.sink, l0.residual};
        std::vector<Colour> ledger(std::begin(sums), std::end(sums));
        finite_of("the loop",
                  "the solve's ledger (S, laid_in, absorbed, cut, lost, taken, sink, residual; index = place)", ledger);
    }
    if (non_finite_found) {
        return 4;
    }
    // The lamp end and the solve again with another stream: the scatter of the model itself.
    LampCounts lamp2 = lamp;
    if (lamp2.lines == 0 && lamp2.lines_a_entry < 1) {
        lamp2.lines_a_entry = declared_lines_a_entry(carrier, scene, ops.built);
    }
    lamp2.stream = stream + 77;
    // The first lamp end's maps (the frame's product LIGHT_MAPS: the pencils' crossing lists) are
    // read by no row: they are released before the second lamp end is made, so that two lamp
    // ends' maps are never held at once (the crossings, S and laid_in the rows need stay).
    if (frame.products.has(product::LIGHT_MAPS)) {
        std::vector<LampSide::LightMap>().swap(
            frame.products.get<std::vector<LampSide::LightMap>>(product::LIGHT_MAPS));
    }
    // The first lamp end's sequences (which cells its ray lines took, and the landings by sequence) are
    // read by no row either, nor is the stage's own cost record.
    if (frame.products.has(product::LAMP_SEQUENCES)) {
        frame.products.get<LampSequences>(product::LAMP_SEQUENCES) = LampSequences{};
    }
    stage_line("the second lamp end");
    // The second lamp end as the frame makes the first: the lamp stage's own pencils (none: the
    // standard stages hold {}) and the frame's channels (no second Channels object).
    LampSide side2 =
        lamp_side(carrier, scene, lamp2, {}, &frame.products.get<Channels>(product::CHANNELS), &ops.spread, &ops.fine);
    std::vector<LampSide::LightMap>().swap(side2.light_maps);

    // The cells whose unmixed light goes by lines, as the frame took them (the tally's classes
    // and row (b) use the same).
    const std::vector<char>& chosen = frame.products.get<std::vector<char>>(product::KEPT_CELLS);
    std::printf("cells whose unmixed light goes by lines:");
    for (std::size_t c = 0; c < chosen.size(); ++c) {
        if (chosen[c]) {
            std::printf(" %zu", c);
        }
    }
    std::printf("\n");
    const EntryRelation* frame_relation = &frame.products.get<EntryRelation>(product::KEPT_RELATION);
    // Compare the actual IN -> PRIVATE columns with the replacement for
    // IN -> OUT, not the local exits. Lost departures already count in kept.
    for (std::size_t c = 0; c < kinds.size(); ++c) {
        if (kinds[c] != "formula" || !frame_relation->chosen(c) || !ops.parts[c]) {
            continue;
        }
        const auto& ids = num.in_global[c];
        std::vector<Colour> mixed(ids.size());
        bool readable = true;
        for (const Block& b : ops.parts[c]->blocks) {
            if (b.from.kind != SetKind::IN || b.to.kind != SetKind::PRIVATE || b.arrival != Arrival::MIXED) {
                continue;
            }
            if (b.format() == BlockFormat::APPLY) {
                readable = false;
                break;
            }
            const SparseBlock t = triplets_of(b);
            for (std::size_t j = 0; j < t.vals.size(); ++j) {
                Colour& m = mixed.at(static_cast<std::size_t>(t.cols[j]));
                m = m + t.vals[j];
            }
        }
        if (!readable || ids.empty()) {
            std::printf("departure budget cell %zu: unavailable\n", c);
            continue;
        }
        Real peak = -1, mp = 0, kp = 0, excess = 0, incident = 0;
        std::size_t worst = 0, over = 0;
        int channel = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const std::size_t g = static_cast<std::size_t>(ids[i]);
            const Colour m = mixed[i], k = frame_relation->kept.at(g), x = sol.in_field.at(g);
            const Real a[] = {m.x, m.y, m.z}, b[] = {k.x, k.y, k.z}, w[] = {x.x, x.y, x.z};
            incident += mean3(x);
            for (int j = 0; j < 3; ++j) {
                const Real sum = a[j] + b[j];
                if (sum > peak) {
                    peak = sum;
                    worst = i;
                    channel = j;
                    mp = a[j];
                    kp = b[j];
                }
                if (sum > 1) {
                    excess += (sum - 1) * w[j] / 3;
                    over += sum - 1 > numerics().check_operator_columns;
                }
            }
        }
        std::printf("departure budget cell %zu: max %.10g (MIXED %.10g + KEPT %.10g) local %zu global %d %c; "
                    "over %zu/%zu channel-columns; positive excess flux %.10g incident %.10g\n",
                    c, peak, mp, kp, worst, ids[worst], "RGB"[channel], over, 3 * ids.size(), excess, incident);
    }
    // The relation again with another stream (the frame's counts of its stage, the lines of the
    // relation drawn by other numbers from the same builder exits): the second stream of rows (b)
    // and (d) takes off the scatter of the lamp end's lines and of the relation's lines.
    KeptCounts lines2;
    lines2.l_p = fc.builder.l_p;
    lines2.l_d = fc.builder.l_d;
    lines2.max_events = fc.builder.max_events;
    lines2.max_steps = 64 * fc.builder.max_events;
    lines2.stream = fc.builder.stream + 2000 + 77;
    lines2.share = fc.builder.share;
    stage_line("the second relation");
    const EntryRelation relation2 =
        exit_relation(carrier, scene, ops, chosen, lines2, nullptr, &frame.products.get<Channels>(product::CHANNELS));
    // The second solve as the frame's: the solve, then its corrections when the frame's is corrected.
    stage_line("the second solve");
    // Given what the frame's solve is given (frame.cpp, the loop: the counts' solve options and, when
    // the lamp end made one, the incident light of ITS rows, which the formula kind's callbacks take;
    // the corrected solve is given the same).
    SolveOptions solve_options2 = fc.solve;
    if (frame.products.has(product::LAMP_INCIDENT)) {
        solve_options2.incident = &side2.incident;
    }
    FieldSolution sol2 = solve(bound, ops, scene, side2.S, side2.laid_in, solve_options2, &relation2);
    if (fc.order > 0) {
        StageCost correction2;
        sol2 = corrected_solution(bound, ops, scene, side2.S, side2.laid_in, solve_options2, &relation2,
                                  std::move(sol2), fc.order, &correction2);
    }

    finite_of("the second lamp end", "S", side2.S);
    finite_of("the second solve", "u", sol2.u);
    finite_of("the second solve", "in_field", sol2.in_field);
    if (non_finite_found) {
        return 4;
    }
    // The tally, with the blocks.
    stage_line("the tally");
    t0 = Clock::now();
    const std::vector<EntryBlock> blocks = make_blocks(scene, bound);
    std::vector<std::vector<int>> lists;
    for (const EntryBlock& b : blocks) {
        lists.push_back(b.entries);
    }
    TallyCounts tc;
    tc.batches = batches;
    tc.particles = particles;
    tc.max_events = events;
    tc.max_steps = steps;
    tc.stream = stream + 1000;
    tc.by_lines = chosen;
    tc.share = share;
    tc.cell_share = ops.shares;
    tc.fine = &ops.fine;
    tc.lamp_share = frame.products.get<LampShares>(product::LAMP_SHARES);
    const ParticleTally tally = particle_tally(carrier, scene, tc, lists);
    const Real tally_seconds = seconds_since(t0);
    finite_of("the tally", "total", tally.total.mean);
    finite_of("the tally", "field", tally.field.mean);
    finite_of("the tally", "first exit", tally.first_exit.mean);
    finite_of("the tally", "four blocks FF", tally.ff.mean);
    finite_of("the tally", "four blocks FR", tally.fr.mean);
    finite_of("the tally", "four blocks RF", tally.rf.mean);
    finite_of("the tally", "four blocks RR", tally.rr.mean);
    finite_of("the tally", "four blocks unsplit", tally.unsplit.mean);
    finite_of("the tally", "total error", tally.total.error);
    if (non_finite_found) {
        return 4;
    }
    std::printf("tally: %d batches x %ld particles, %.1f s; %ld segments (answers of the cells), %.3f M segments a "
                "second a thread (%d threads at most work: a batch is followed by one thread)\n",
                batches, particles, tally_seconds, tally.ledger.steps,
                quotient(tally.ledger.steps, tally_seconds) / std::min(batches, omp_get_max_threads()) / 1e6,
                std::min(batches, omp_get_max_threads()));
    // The source RHS matches these bins only for isolated direct field
    // sources. List both measures, never assume a shared carrier label.
    {
        const auto& rhs_in = frame.products.get<std::vector<Colour>>(product::LAID_IN);
        Real model[2]{}, walk[2]{};
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            const EntryBlock& b = blocks[j];
            if (b.kind > 1) {
                continue;
            }
            Real v = 0;
            for (const int e : b.entries) {
                v += mean3((b.kind ? rhs_in : S).at(static_cast<std::size_t>(e)));
            }
            const Real t = mean3(tally.block_physical.mean[j]);
            if (v > 0 || t > 0) {
                std::printf("physical face %d.%d %s: RHS %.9g first %.9g mean RGB stderr %.6g\n", b.cell, b.face,
                            b.kind ? "IN" : "OUT", v, t, mean3(tally.block_physical.error[j]));
            }
            model[b.kind] += v;
            walk[b.kind] += t;
        }
        std::printf("physical launches: exterior %.10g never entered %.10g ledger entered %.10g unmapped %.10g; "
                    "world IN %.10g RHS %.10g; home OUT %.10g RHS %.10g\n",
                    mean3(tally.world) / batches, mean3(tally.miss) / batches, mean3(tally.ledger.entered) / batches,
                    mean3(tally.unmapped) / batches, walk[1], model[1], walk[0], model[0]);
    }
    const Real power = mean3(lamp_ledger.emitted);
    const Real hit_scale = quotient(static_cast<Real>(batches) * static_cast<Real>(particles), power);

    // Entry vectors (the channels' mean: the three channels are the same particles).
    std::vector<Real> after(entries), after_err(entries), first(entries), first_err(entries), u(entries), xu(entries),
        s_vec(entries), u2(entries), xu2(entries);
    for (std::size_t e = 0; e < entries; ++e) {
        after[e] = mean3(tally.field.mean[e]);
        after_err[e] = mean3(tally.field.error[e]);
        first[e] = mean3(tally.first_exit.mean[e]);
        first_err[e] = mean3(tally.first_exit.error[e]);
        u[e] = mean3(sol.u[e]);
        xu[e] = mean3(sol.in_field[e]);
        s_vec[e] = mean3(S[e]);
        u2[e] = mean3(sol2.u[e]);
        xu2[e] = mean3(sol2.in_field[e]);
    }
    std::vector<Real> b_after(blocks.size()), b_after_err(blocks.size()), b_first(blocks.size()),
        b_first_err(blocks.size());
    for (std::size_t j = 0; j < blocks.size(); ++j) {
        b_after[j] = mean3(tally.block_field.mean[j]);
        b_after_err[j] = mean3(tally.block_field.error[j]);
        b_first[j] = mean3(tally.block_first_exit.mean[j]);
        b_first_err[j] = mean3(tally.block_first_exit.error[j]);
    }

    stage_line("the rows' models");
    // (a) THE LAMP END: the model by out-entry of S on any unknown. S lies on the unknowns a cell's
    // row names (the formula kind's rows name its private unknowns), the tally counts the first exit
    // on the out-entries: the model is S on the out-entry + the cell alone solved with S as its
    // source (p = S_priv + F_pp p by the cells' blocks, no G, no H; then out = S_out + F_op p, a
    // chosen cell's private -> out blocks scaled by exit_scale: the field part (1 - r) of the exit
    // that the tally's first exit holds). `source` is S by unknown.
    const auto first_exit_model = [&](const std::vector<Colour>& source, bool physical = false) {
        std::vector<Real> model(entries, 0.0);
        std::vector<Colour> x(static_cast<std::size_t>(num.unknown_count), Colour{}), y;
        for (int g = num.entry_count; g < num.unknown_count; ++g) {
            x[static_cast<std::size_t>(g)] = source[static_cast<std::size_t>(g)];
        }
        Real change = 1.0;
        for (int it = 0; it < 2000 && change > numerics().solve_stop; ++it) {
            y = apply_blocks(ops, scene, x, FORMAT_ALL, frame_relation);
            Real diff = 0.0, total_priv = 0.0;
            for (int g = num.entry_count; g < num.unknown_count; ++g) {
                const std::size_t k = static_cast<std::size_t>(g);
                const Colour next = source[k] + y[k];
                const Colour d = next - x[k];
                diff += std::fabs(d.x) + std::fabs(d.y) + std::fabs(d.z);
                total_priv += std::fabs(next.x) + std::fabs(next.y) + std::fabs(next.z);
                x[k] = next;
            }
            change = total_priv > 0.0 ? diff / total_priv : 0.0;
        }
        y = apply_blocks(ops, scene, x, FORMAT_ALL, physical ? nullptr : frame_relation);
        for (std::size_t e = 0; e < entries; ++e) {
            if (num.side_of[e] == SIDE_OUT) {
                model[e] = mean3(source[e]) + mean3(y[e]);
            }
        }
        return model;
    };
    const std::vector<Real> model_a = first_exit_model(S);
    const std::vector<Real> model_a2 = first_exit_model(side2.S);
    const auto physical_out = first_exit_model(S, true);
    for (std::size_t j = 0; j < blocks.size(); ++j) {
        const auto& b = blocks[j];
        if (b.kind != 0 && b.kind != 4) {
            continue;
        }
        Real m = 0;
        for (const int e : b.entries) {
            m += physical_out.at(static_cast<std::size_t>(e));
        }
        const Real t = mean3(tally.block_physical.mean[j]);
        if (m > 0 || t > 0) {
            std::printf("physical home %d.%d: isolated %.10g walk %.10g mean RGB stderr %.6g\n", b.cell, b.face, m, t,
                        mean3(tally.block_physical.error[j]));
        }
    }
    {
        Real on_out = 0.0, on_in = 0.0, on_private = 0.0, modelled = 0.0, first_out = 0.0;
        for (std::size_t g = 0; g < S.size(); ++g) {
            const Real v = mean3(S[g]);
            if (g >= entries) {
                on_private += v;
            } else if (num.side_of[g] == SIDE_OUT) {
                on_out += v;
            } else {
                on_in += v;
            }
        }
        for (std::size_t e = 0; e < entries; ++e) {
            if (num.side_of[e] == SIDE_OUT) {
                modelled += model_a[e];
                first_out += first[e];
            }
        }
        std::printf("(a) S lies on out-entries %.6g, in-entries %.6g, private unknowns %.6g; the cell alone solved "
                    "with S as its "
                    "source puts %.6g on the out-entries, the tally's first exit is %.6g\n",
                    on_out, on_in, on_private, modelled, first_out);
    }

    // (b) each cell's operator alone: out = (blocks, private -> out scaled by exit_scale) x + G x_in + H z
    // on the tally's in-flux (the sources are the tally's FIELD in-flux on the in-entries; the
    // private unknowns at their fixed point with the relation), plus the tally's own first exit.
    std::vector<Colour> x_in(static_cast<std::size_t>(num.unknown_count), Colour{});
    for (std::size_t e = 0; e < entries; ++e) {
        if (num.side_of[e] == SIDE_IN) {
            x_in[e] = tally.field.mean[e];
        }
    }
    // `apply` with the relation is F' (the chosen cells' KEPT blocks left out, G and H added, the
    // private -> out blocks scaled): the private unknowns are iterated to their fixed point with it
    // (the places of x on the out-entries are not read), the out-entries read at the end.
    const auto operator_alone = [&](const EntryRelation& rel, int* iterations, Real* last_change) {
        std::vector<Colour> x = x_in, y;
        int it = 0;
        Real change = 1.0;
        for (; it < 2000 && change > numerics().solve_stop; ++it) {
            y = apply(ops, scene, x, FORMAT_ALL, &rel);
            Real diff = 0.0, total_priv = 0.0;
            for (int g = num.entry_count; g < num.unknown_count; ++g) {
                const std::size_t k = static_cast<std::size_t>(g);
                const Colour d = y[k] - x[k];
                diff += std::fabs(d.x) + std::fabs(d.y) + std::fabs(d.z);
                total_priv += std::fabs(y[k].x) + std::fabs(y[k].y) + std::fabs(y[k].z);
                x[k] = y[k];
            }
            change = total_priv > 0.0 ? diff / total_priv : 0.0;
        }
        y = apply(ops, scene, x, FORMAT_ALL, &rel);
        *iterations = it;
        *last_change = change;
        return y;
    };
    int private_iterations = 0;
    Real private_change = 0.0;
    const std::vector<Colour> f_of_in = operator_alone(*frame_relation, &private_iterations, &private_change);
    int private_iterations2 = 0;
    Real private_change2 = 0.0;
    const std::vector<Colour> f_of_in2 = operator_alone(relation2, &private_iterations2, &private_change2);
    if (num.unknown_count > num.entry_count) {
        std::printf(
            "(b) the cells' private unknowns solved with each cell's operator on the tally's in-flux, the relation "
            "applied: %d iterations, last relative change %.3g%s; with the second relation %d iterations\n",
            private_iterations, private_change,
            private_change > numerics().solve_stop ? " (NOT converged: row (b) gives no number for such a cell)" : "",
            private_iterations2);
    }
    const EntryRelation& G = *frame_relation;
    std::printf("relation G: %ld lines, %ld answers, %zu values; the second stream's: %ld lines, %zu values\n",
                G.made.lines, G.made.answers, G.row_out.size(), relation2.made.lines, relation2.row_out.size());
    std::vector<Real> cell_pred(entries, 0.0), cell_pred2(entries, 0.0);
    for (std::size_t e = 0; e < entries; ++e) {
        if (num.side_of[e] == SIDE_OUT) {
            cell_pred[e] = mean3(f_of_in[e]) + first[e];
            cell_pred2[e] = mean3(f_of_in2[e]) + first[e];
        }
    }
    // (c) the transport alone: the hand-over and the table on the tally's out-flux.
    // (the lamp's light laid on the in-entries of the cells with no ray part is added: the tally's
    // in-flux holds it)
    const std::vector<Colour>& laid_in = frame.products.get<std::vector<Colour>>(product::LAID_IN);
    std::vector<Real> transport(entries, 0.0), transport_h(entries, 0.0);
    {
        const Triplets& H = scene.handover;
        const Triplets& G = scene.table.G;
        for (std::size_t i = 0; i < H.vals.size(); ++i) {
            transport[static_cast<std::size_t>(H.rows[i])] += H.vals[i] * after[static_cast<std::size_t>(H.cols[i])];
            transport_h[static_cast<std::size_t>(H.rows[i])] += H.vals[i] * after[static_cast<std::size_t>(H.cols[i])];
        }
        for (std::size_t i = 0; i < G.vals.size(); ++i) {
            transport[static_cast<std::size_t>(G.rows[i])] += G.vals[i] * after[static_cast<std::size_t>(G.cols[i])];
        }
    }

    for (std::size_t e = 0; e < entries; ++e) {
        if (num.side_of[e] == SIDE_IN) {
            transport[e] += mean3(laid_in[e]);
        }
    }
    {
        // The light a chosen cell sent on as lines that LANDED on an in-entry (the relation's rows whose
        // landing place is an in-entry): the tally's in-field holds it, so the model gets it, from G applied
        // to the tally's in-flux.
        std::vector<Colour> landed(static_cast<std::size_t>(num.unknown_count), Colour{});
        apply_relation(*frame_relation, x_in, landed);
        Real landed_sum = 0.0;
        for (std::size_t e = 0; e < entries; ++e) {
            if (num.side_of[e] == SIDE_IN) {
                transport[e] += mean3(landed[e]);
                landed_sum += mean3(landed[e]);
            }
        }
        std::printf("(c) the relation's rows landed on in-entries, added to the transport's model: %.6g\n", landed_sum);
    }
    // By out-entry, the share of its light that lands on an in-entry (the rest is the sink's).
    std::vector<Real> stays(entries, 0.0);
    for (const Triplets* t : {&scene.handover, &scene.table.G}) {
        for (std::size_t i = 0; i < t->vals.size(); ++i) {
            stays[static_cast<std::size_t>(t->cols[i])] += t->vals[i];
        }
    }

    // THE TOTAL: every crossing of a face, field and rays together, against the tally's (no label).
    // The solve's: the field (u on an out-entry, the in-field on an in-entry) plus the lamp's
    // rays that cross (the lamp end's crossings) plus the relation's rays that cross (its
    // crossings applied to the in-field).
    std::vector<Real> total(entries, 0.0), total2(entries, 0.0), t_total(entries), t_total_err(entries);
    std::vector<Real> b_total(blocks.size()), b_total_err(blocks.size());
    std::vector<Real> lamp_cross_m(entries, 0.0), rel_cross_m(entries, 0.0);
    {
        const std::vector<Colour>& lamp_cross = frame.products.get<std::vector<Colour>>(product::LAMP_CROSSINGS);
        std::vector<Colour> rel_cross(static_cast<std::size_t>(num.unknown_count), Colour{}),
            rel_cross2(static_cast<std::size_t>(num.unknown_count), Colour{});
        // The relation's sources at a solution: the in-field on the in-entries (G's rows) and the
        // private solution on the private unknowns (H's rows).
        const auto sources_of = [&](const FieldSolution& s) {
            std::vector<Colour> x(static_cast<std::size_t>(num.unknown_count), Colour{});
            for (std::size_t k = 0; k < x.size(); ++k) {
                if (k < static_cast<std::size_t>(num.entry_count)) {
                    x[k] = k < s.in_field.size() ? s.in_field[k] : Colour{};
                } else {
                    x[k] = k < s.u.size() ? s.u[k] : Colour{};
                }
            }
            return x;
        };
        apply_crossings(*frame_relation, sources_of(sol), rel_cross);
        apply_crossings(relation2, sources_of(sol2), rel_cross2);
        for (std::size_t e = 0; e < entries; ++e) {
            const bool out = num.side_of[e] == SIDE_OUT;
            lamp_cross_m[e] = mean3(lamp_cross[e]);
            rel_cross_m[e] = mean3(rel_cross[e]);
            total[e] = (out ? u[e] : xu[e]) + mean3(lamp_cross[e]) + mean3(rel_cross[e]);
            total2[e] = (out ? u2[e] : xu2[e]) + mean3(side2.crossings[e]) + mean3(rel_cross2[e]);
            t_total[e] = mean3(tally.total.mean[e]);
            t_total_err[e] = mean3(tally.total.error[e]);
        }
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            b_total[j] = mean3(tally.block_total.mean[j]);
            b_total_err[j] = mean3(tally.block_total.error[j]);
        }
        // The ray shares (ray_share): where r > 0 landed. By out-entry of the builder's cells,
        // the weight of the exits after a field-law event (their weight times the solved in-field
        // of their in-entry; where the field holds no light, ALL_RAYS's, the exit's own weight).
        struct Landed {
            int entries = 0, field_law = 0, positive = 0;
            Real weight = 0.0, r_weight = 0.0, receiver = 0.0, beam = 0.0;
        };
        std::map<std::pair<int, int>, Landed> by_face;
        Real rw = 0.0, ww = 0.0, rw0 = 0.0, ww0 = 0.0;
        int field_law_entries = 0, positive_entries = 0;
        for (std::size_t c = 0; c < ops.built.size(); ++c) {
            const BuiltFieldPart* built = ops.built[c].get();
            if (!built) {
                continue;
            }
            std::vector<Real> weight(built->beam.size(), 0.0), own(built->beam.size(), 0.0);
            const CellEntries& ce = scene.cell_entries[c];
            const std::size_t slots = static_cast<std::size_t>(built->slots);
            for (std::size_t j = 0; j + 1 < built->exit_start.size(); ++j) {
                const Real x = mean3(sol.in_field[static_cast<std::size_t>(num.in_global[c][j])]);
                const std::size_t face =
                    static_cast<std::size_t>(ce.pieces[static_cast<std::size_t>(ce.in_ref[j].piece)].face);
                for (int k = built->exit_start[j]; k < built->exit_start[j + 1]; ++k) {
                    const BuiltExit& ex = built->exits[static_cast<std::size_t>(k)];
                    if (ex.field_law) {
                        weight[static_cast<std::size_t>(ex.out) * slots + face] += mean3(ex.weight) * x;
                        own[static_cast<std::size_t>(ex.out) * slots + face] += mean3(ex.weight);
                    }
                }
            }
            for (std::size_t i = 0; i < built->beam.size(); ++i) {
                if (!(own[i] > 0.0)) {
                    continue;
                }
                const std::size_t o = i / slots, f = i % slots;
                const std::size_t g = static_cast<std::size_t>(num.out_global[c][o]);
                const Real r = ops.shares.at(static_cast<int>(c), static_cast<int>(o), static_cast<int>(f));
                rw += r * weight[i];
                ww += weight[i];
                rw0 += r * own[i];
                ww0 += own[i];
                field_law_entries += 1;
                positive_entries += r > 0.0 ? 1 : 0;
                const int face = ce.pieces[static_cast<std::size_t>(ce.out_ref[o].piece)].face;
                Landed& l = by_face[{static_cast<int>(c), face}];
                l.entries += 1;
                l.field_law += 1;
                l.positive += r > 0.0 ? 1 : 0;
                const Real w = weight[i] > 0.0 ? weight[i] : own[i];
                l.weight += w;
                l.r_weight += r * w;
                l.receiver += ops.spread[g] * w;
                l.beam += built->beam[i].spread * w;
            }
        }
        {
            // What the handed-on exits cost: each built part once (the cache shares them).
            std::vector<const BuiltFieldPart*> parts;
            for (const auto& b : ops.built) {
                if (b && std::find(parts.begin(), parts.end(), b.get()) == parts.end()) {
                    parts.push_back(b.get());
                }
            }
            long exits = 0, lines = 0;
            for (const BuiltFieldPart* b : parts) {
                exits += static_cast<long>(b->exits.size());
                lines += b->total_rays;
            }
            std::printf("handed-on exits: %ld of the builder's %ld lines, %zu bytes each, %.1f MB\n", exits, lines,
                        sizeof(BuiltExit), static_cast<Real>(exits) * static_cast<Real>(sizeof(BuiltExit)) / 1e6);
        }
        std::printf("share %s: the flux-weighted mean ray share of the cells' exits after a field-law event %.4f; "
                    "out-entries with such exits %d, of them with r > 0 %d (%.1f %%)\n",
                    share == ShareSetting::ALL_FIELD  ? "field"
                    : share == ShareSetting::ALL_RAYS ? "rays"
                                                      : "needed",
                    ww > 0.0    ? rw / ww
                    : ww0 > 0.0 ? rw0 / ww0
                                : 0.0,
                    field_law_entries, positive_entries,
                    field_law_entries > 0 ? 100.0 * positive_entries / field_law_entries : 0.0);
        {
            // What the builder's cells say of their receivers (in-entries) and the empty space of
            // its (exposed out-entries): the effect size s2 and the noise of the pooled estimate.
            Real sum = 0.0, noise = 0.0;
            long entries_built = 0, above_noise = 0;
            for (std::size_t c = 0; c < ops.built.size(); ++c) {
                if (!ops.built[c]) {
                    continue;
                }
                for (std::size_t e = 0; e < ops.built[c]->in_spread.size(); ++e) {
                    sum += ops.built[c]->in_spread[e];
                    noise += ops.built[c]->in_spread_noise[e];
                    above_noise += ops.built[c]->in_spread[e] > 2.0 * ops.built[c]->in_spread_noise[e] ? 1 : 0;
                    entries_built += 1;
                }
            }
            Real table_sum = 0.0;
            long table_entries = 0, table_positive = 0;
            std::vector<char> exposed(scene.table.spread.size(), 0);
            for (const int c : scene.table.G.cols) {
                exposed[static_cast<std::size_t>(c)] = 1;
            }
            for (std::size_t g = 0; g < scene.table.spread.size(); ++g) {
                if (exposed[g] || scene.table.sink[g] > 0.0) {
                    table_sum += scene.table.spread[g];
                    table_entries += 1;
                    table_positive += scene.table.spread[g] > 0.0 ? 1 : 0;
                }
            }
            {
                Real eff = 0.0, direct = 0.0;
                long counted = 0;
                for (std::size_t c = 0; c < ops.built.size(); ++c) {
                    if (!ops.built[c]) {
                        continue;
                    }
                    for (const int g : num.in_global[c]) {
                        eff += ops.spread[static_cast<std::size_t>(g)];
                        direct += ops.spread_direct[static_cast<std::size_t>(g)];
                        counted += 1;
                    }
                }
                std::printf("receivers' spread with what they hand on: mean s2_eff %.4f against direct %.4f over %ld "
                            "in-entries, %d sweeps\n",
                            counted > 0 ? eff / counted : 0.0, counted > 0 ? direct / counted : 0.0, counted,
                            ops.spread_sweeps);
            }
            std::printf(
                "receivers: the builder's in-entries %ld, s2 mean %.4f, noise of the pooled estimate (sd) mean %.4f, "
                "above twice its noise %ld (%.1f %%); the empty space's out-entries %ld, s2 mean %.4f, above 0 %ld\n",
                entries_built, entries_built > 0 ? sum / entries_built : 0.0,
                entries_built > 0 ? noise / entries_built : 0.0, above_noise,
                entries_built > 0 ? 100.0 * above_noise / entries_built : 0.0, table_entries,
                table_entries > 0 ? table_sum / table_entries : 0.0, table_positive);
        }
        {
            std::vector<std::pair<Real, std::pair<int, int>>> order;
            Real all = 0.0;
            for (const auto& [key, l] : by_face) {
                order.push_back({l.r_weight, key});
                all += l.r_weight;
            }
            std::sort(order.rbegin(), order.rend());
            std::printf("where r > 0 landed (face: share of all the r-weighted exit weight; flux-weighted mean r; "
                        "out-entries r > 0 of "
                        "those with such exits; mean receiver s2; mean beam u2):");
            for (std::size_t i = 0; i < order.size() && i < 14; ++i) {
                const Landed& l = by_face.at(order[i].second);
                std::printf(" (%d,%d: %.3f; %.3f; %d of %d; %.4f; %.4f)", order[i].second.first, order[i].second.second,
                            all > 0.0 ? l.r_weight / all : 0.0, l.weight > 0.0 ? l.r_weight / l.weight : 0.0,
                            l.positive, l.field_law, l.weight > 0.0 ? l.receiver / l.weight : 0.0,
                            l.weight > 0.0 ? l.beam / l.weight : 0.0);
            }
            std::printf("\n");
        }
        if (keys.count("faces")) {
            // The ray share on the out-entries of the faces asked for (faces=C:F,C:F).
            const std::string& list = keys.at("faces");
            std::size_t pos = 0;
            while (pos < list.size()) {
                const std::size_t comma = list.find(',', pos);
                int fc = -1, ff = -1;
                if (std::sscanf(list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos).c_str(),
                                "%d:%d", &fc, &ff) == 2) {
                    const auto it = by_face.find({fc, ff});
                    if (it == by_face.end()) {
                        std::printf(
                            "RAY SHARE on the out-entries of (%d,%d): none has an exit after a field-law event\n", fc,
                            ff);
                    } else {
                        const Landed& l = it->second;
                        std::printf("RAY SHARE on the out-entries of (%d,%d): flux-weighted mean r %.4f, r > 0 on %d "
                                    "of %d, mean receiver s2 %.4f, "
                                    "mean beam u2 %.4f\n",
                                    fc, ff, l.weight > 0.0 ? l.r_weight / l.weight : 0.0, l.positive, l.field_law,
                                    l.weight > 0.0 ? l.receiver / l.weight : 0.0,
                                    l.weight > 0.0 ? l.beam / l.weight : 0.0);
                    }
                }
                pos = comma == std::string::npos ? list.size() : comma + 1;
            }
        }
    }

    Row ra, rb, rc, rd_out, rd_in, rt_out, rt_in;
    ra.name = "(a) lamp end: S, first exit";
    rb.name = "(b) cell operators alone";
    rc.name = "(c) transport alone";
    rd_out.name = "(d) solve: u, out-flux";
    rd_in.name = "(d) solve: in-field (xu + laid in), in-flux";
    rt_out.name = "(t) TOTAL, field + rays: out-flux";
    rt_in.name = "(t) TOTAL, field + rays: in-flux";
    accumulate(&ra, {&model_a, &first, &first_err, &model_a, &model_a2, &b_first, &b_first_err, true, &stays}, scene,
               blocks, min_hits, hit_scale);
    accumulate(&rb, {&cell_pred, &after, &after_err, &u, &cell_pred2, &b_after, &b_after_err, true, &stays}, scene,
               blocks, min_hits, hit_scale);
    accumulate(&rc, {&transport, &after, &after_err, &xu, nullptr, &b_after, &b_after_err, false}, scene, blocks,
               min_hits, hit_scale);
    accumulate(&rd_out, {&u, &after, &after_err, &u, &u2, &b_after, &b_after_err, true, &stays}, scene, blocks,
               min_hits, hit_scale);
    accumulate(&rd_in, {&xu, &after, &after_err, &xu, &xu2, &b_after, &b_after_err, false}, scene, blocks, min_hits,
               hit_scale);
    accumulate(&rt_out, {&total, &t_total, &t_total_err, &total, &total2, &b_total, &b_total_err, true, &stays}, scene,
               blocks, min_hits, hit_scale);
    accumulate(&rt_in, {&total, &t_total, &t_total_err, &total, &total2, &b_total, &b_total_err, false}, scene, blocks,
               min_hits, hit_scale);
    // (b) and (c) need the model of the blocks as the sums of the entries' models: the
    // accumulate above sums `model` over the block; the (b) model is by out-entry, the (c)
    // model by in-entry.
    std::printf("\nTHE TABLE (flux-weighted systematic deviation w of the model from the tally, the "
                "tally's mean error err, rms z, items beyond 3, model total over tally total; "
                "items held: the model's value reaches at least %.0f particles)\n",
                min_hits);
    for (const Row* r : {&ra, &rb, &rc, &rd_out, &rd_in, &rt_out, &rt_in}) {
        print_row(*r, top);
    }
    // faces=C:F,C:F: every row on those faces (the model's relative deviation from the tally, in
    // the tally's errors).
    if (keys.count("faces")) {
        const std::string& list = keys.at("faces");
        std::size_t pos = 0;
        while (pos < list.size()) {
            const std::size_t comma = list.find(',', pos);
            int c = -1, f = -1;
            std::sscanf(list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos).c_str(), "%d:%d",
                        &c, &f);
            std::printf("FACE (%d,%d):", c, f);
            for (const Row* r : {&ra, &rb, &rc, &rd_out, &rd_in, &rt_out, &rt_in}) {
                const auto it = r->faces.find({c, f});
                if (it != r->faces.end()) {
                    std::printf(" | %s: model %.4e tally %.4e (%+.2f %%, %+.1f errors)", r->name.substr(0, 3).c_str(),
                                it->second.m, it->second.t, 100.0 * (it->second.m - it->second.t) / it->second.t,
                                (it->second.m - it->second.t) / std::sqrt(it->second.e * it->second.e + it->second.v));
                }
            }
            std::printf("\n");
            pos = comma == std::string::npos ? list.size() : comma + 1;
        }
    }
    // faces_all=1: the TOTAL row's relative deviation of every face (out-flux and in-flux), with the
    // tally's relative error, one line each: for comparing two settings face by face.
    if (key("faces_all", 0) != 0) {
        for (const Row* r : {&rt_out, &rt_in}) {
            std::printf("FACEALL %s:", r == &rt_out ? "out" : "in");
            for (const auto& [id, it] : r->faces) {
                if (it.t > 0.0) {
                    std::printf(" %d,%d,%.5f,%.5f,%.3e", id.first, id.second, (it.m - it.t) / it.t, it.e / it.t, it.t);
                }
            }
            std::printf("\n");
        }
    }
    // sources=C:F: row (c) on the in-face F of cell C by where its light comes from: every
    // out-piece the transport lands on that face, with the tally's FIELD out-flux of the piece
    // and the share of it that lands there.
    // A key's list of faces, C:F;C:F.
    const auto faces_of = [&](const char* k) {
        std::vector<std::pair<int, int>> out;
        const auto it = keys.find(k);
        if (it == keys.end()) {
            return out;
        }
        const std::string& t = it->second;
        std::size_t pos = 0;
        while (pos < t.size()) {
            const std::size_t semi = t.find(';', pos);
            int c = -1, f = -1;
            if (std::sscanf(t.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos).c_str(), "%d:%d",
                            &c, &f) == 2) {
                out.push_back({c, f});
            }
            pos = semi == std::string::npos ? t.size() : semi + 1;
        }
        return out;
    };
    // receivers=C:F;C:F: for the in-face, what the cell does with the light that lands in it (its
    // pooled spread s2, by piece) and the out-entries that hand light to it (the hand-over's rows),
    // with each sender's beam (n_eff, u2), the spread the rule was given for it, A and r.
    if (keys.count("receivers")) {
        for (const auto& [tc, tf] : faces_of("receivers")) {
            if (tc < 0 || static_cast<std::size_t>(tc) >= ops.built.size()) {
                continue;
            }
            const CellEntries& ce = scene.cell_entries[static_cast<std::size_t>(tc)];
            std::vector<char> in_face(entries, 0);
            std::map<int, std::pair<Real, Real>> by_piece;
            for (int e = 0; e < ce.in_count(); ++e) {
                const EntryRef ref = ce.in_ref[static_cast<std::size_t>(e)];
                if (ce.pieces[static_cast<std::size_t>(ref.piece)].face != tf) {
                    continue;
                }
                in_face[static_cast<std::size_t>(
                    num.in_global[static_cast<std::size_t>(tc)][static_cast<std::size_t>(e)])] = 1;
                if (ops.built[static_cast<std::size_t>(tc)]) {
                    by_piece[ref.piece] = {
                        ops.built[static_cast<std::size_t>(tc)]->in_spread[static_cast<std::size_t>(e)],
                        ops.built[static_cast<std::size_t>(tc)]->in_spread_noise[static_cast<std::size_t>(e)]};
                }
            }
            std::printf("RECEIVERS in-face (%d,%d): the cell's own s2 by piece (s2 / noise / s2_eff):", tc, tf);
            for (const auto& [piece, v] : by_piece) {
                Real eff = 0.0;
                int n = 0;
                for (int e = 0; e < ce.in_count(); ++e) {
                    if (ce.in_ref[static_cast<std::size_t>(e)].piece == piece) {
                        eff += ops.spread[static_cast<std::size_t>(
                            num.in_global[static_cast<std::size_t>(tc)][static_cast<std::size_t>(e)])];
                        ++n;
                    }
                }
                std::printf(" (%d: %.4f / %.4f / %.4f)", piece, v.first, v.second, n > 0 ? eff / n : 0.0);
            }
            std::printf("\n");
            struct Sender {
                std::size_t entry;
                Real weight, n_eff, u2, s2, a, r;
            };
            std::map<std::size_t, Sender> senders;
            const Triplets& H = scene.handover;
            for (std::size_t i = 0; i < H.vals.size(); ++i) {
                if (!in_face[static_cast<std::size_t>(H.rows[i])]) {
                    continue;
                }
                const std::size_t o = static_cast<std::size_t>(H.cols[i]);
                Sender& snd = senders[o];
                snd.entry = o;
                snd.weight += H.vals[i];
            }
            Real wsum = 0.0, rsum = 0.0, asum = 0.0;
            int positive = 0, a_over_one = 0, u_pos = 0, s_pos = 0;
            for (auto& [o, snd] : senders) {
                const std::size_t cell = static_cast<std::size_t>(num.cell_of[o]);
                const std::size_t local = static_cast<std::size_t>(num.local_of[o]);
                if (cell >= ops.built.size() || !ops.built[cell]) {
                    continue;
                }
                // The beam of the in-face with the largest A.
                const BuiltFieldPart& bf = *ops.built[cell];
                snd.s2 = ops.spread[o];
                snd.a = -1.0;
                for (int f = 0; f < bf.slots; ++f) {
                    const BeamStat& b =
                        bf.beam[local * static_cast<std::size_t>(bf.slots) + static_cast<std::size_t>(f)];
                    const Real a = b.spread > 0.0 && snd.s2 > 0.0 ? b.n_eff * b.spread * snd.s2 : 0.0;
                    if (a > snd.a) {
                        snd.a = a;
                        snd.n_eff = b.n_eff;
                        snd.u2 = b.spread;
                        snd.r = ops.shares.at(static_cast<int>(cell), static_cast<int>(local), f);
                    }
                }
                wsum += 1.0;
                rsum += snd.r;
                asum += snd.a;
                positive += snd.r > 0.0 ? 1 : 0;
                a_over_one += snd.a > 1.0 ? 1 : 0;
                u_pos += snd.u2 > 0.0 ? 1 : 0;
                s_pos += snd.s2 > 0.0 ? 1 : 0;
            }
            std::vector<Sender> list;
            for (const auto& [o, snd] : senders) {
                list.push_back(snd);
            }
            std::sort(list.begin(), list.end(), [](const Sender& a, const Sender& b) { return a.a > b.a; });
            std::printf("  %zu out-entries hand light to it (from cells with a builder: %.0f); u2 > 0 on %d, s2 > 0 on "
                        "%d, A > 1 on %d, r > 0 on %d; "
                        "mean r %.4f, mean A %.3f; the largest A (sender cell,face; n_eff, u2, s2, A, r):",
                        senders.size(), wsum, u_pos, s_pos, a_over_one, positive, wsum > 0.0 ? rsum / wsum : 0.0,
                        wsum > 0.0 ? asum / wsum : 0.0);
            for (std::size_t i = 0; i < list.size() && i < 6; ++i) {
                const std::size_t o = list[i].entry;
                const EntryRef ref = scene.cell_entries[static_cast<std::size_t>(num.cell_of[o])]
                                         .out_ref[static_cast<std::size_t>(num.local_of[o])];
                std::printf(" (%d,%d: %.0f, %.4f, %.4f, %.2f, %.3f)", num.cell_of[o],
                            scene.cell_entries[static_cast<std::size_t>(num.cell_of[o])]
                                .pieces[static_cast<std::size_t>(ref.piece)]
                                .face,
                            list[i].n_eff, list[i].u2, list[i].s2, list[i].a, list[i].r);
            }
            std::printf("\n");
        }
    }
    // outs=C:F;C:F: the beams of the out-entries of the face (what the rule is given at them): n_eff,
    // u2, the receiver's spread, A and r, and where the beam's field-law exits come from (the weight
    // that starts on in-entries of the same face, as a share of the face's).
    if (keys.count("outs")) {
        for (const auto& [tc, tf] : faces_of("outs")) {
            if (tc < 0 || static_cast<std::size_t>(tc) >= ops.built.size() ||
                !ops.built[static_cast<std::size_t>(tc)]) {
                continue;
            }
            const BuiltFieldPart& b = *ops.built[static_cast<std::size_t>(tc)];
            const CellEntries& ce = scene.cell_entries[static_cast<std::size_t>(tc)];
            const std::size_t slots = static_cast<std::size_t>(b.slots);
            // By in-face of the lines: the beams of the out-entries of the face.
            struct Item {
                Real n_eff, u2, s2, a, r;
                int piece, side;
            };
            std::vector<std::vector<Item>> by_in(slots);
            for (std::size_t i = 0; i < b.beam.size(); ++i) {
                const std::size_t o = i / slots, f = i % slots;
                if (ce.pieces[static_cast<std::size_t>(ce.out_ref[o].piece)].face != tf || !(b.beam[i].n_eff > 0.0)) {
                    continue;
                }
                const std::size_t g = static_cast<std::size_t>(num.out_global[static_cast<std::size_t>(tc)][o]);
                Item it;
                it.n_eff = b.beam[i].n_eff;
                it.u2 = b.beam[i].spread;
                it.s2 = ops.spread[g];
                it.a = it.u2 > 0.0 && it.s2 > 0.0 ? it.n_eff * it.u2 * it.s2 : 0.0;
                it.r = ops.shares.at(tc, static_cast<int>(o), static_cast<int>(f));
                it.piece = ce.out_ref[o].piece;
                it.side = b.beam_side[i];
                by_in[f].push_back(it);
            }
            for (std::size_t f = 0; f < slots; ++f) {
                std::vector<Item>& items = by_in[f];
                if (items.empty()) {
                    continue;
                }
                std::sort(items.begin(), items.end(), [](const Item& x, const Item& y) { return x.a > y.a; });
                Real sn = 0.0, su = 0.0, sa = 0.0, ss = 0.0, sr = 0.0, sq = 0.0;
                int u_pos = 0, a_one = 0, r_pos = 0;
                for (const Item& it : items) {
                    sn += it.n_eff;
                    su += it.u2;
                    sa += it.a;
                    ss += it.s2;
                    sr += it.r;
                    sq += it.side;
                    u_pos += it.u2 > 0.0 ? 1 : 0;
                    a_one += it.a > 1.0 ? 1 : 0;
                    r_pos += it.r > 0.0 ? 1 : 0;
                }
                const Real n = static_cast<Real>(items.size());
                std::printf("OUTS of (%d,%d) by lines that came in by face %zu%s: %zu beams; mean grid side q %.1f, "
                            "mean n_eff %.1f, "
                            "mean u2 %.4f (> 0 on %d), mean receiver s2_eff %.4f, mean A %.3f (> 1 on %d), mean r %.4f "
                            "(> 0 on %d); "
                            "the largest A (piece: q, n_eff, u2, s2_eff, A, r):",
                            tc, tf, f, f + 1 == slots ? " (started inside)" : "", items.size(), sq / n, sn / n, su / n,
                            u_pos, ss / n, sa / n, a_one, sr / n, r_pos);
                for (std::size_t i = 0; i < items.size() && i < 4; ++i) {
                    std::printf(" (%d: %d, %.0f, %.3f, %.3f, %.2f, %.3f)", items[i].piece, items[i].side,
                                items[i].n_eff, items[i].u2, items[i].s2, items[i].a, items[i].r);
                }
                std::printf("\n");
            }
        }
    }
    // FINE CONTENT and the landing rule (5.2): the scene's in-entries with fine content, the exits whose
    // lines land on some, and with fine=C:F;C:F per face the share of its lines that crossed a hole, its
    // in_fine, the solved field that arrives on its in-entries (xu and the in-field: 0 where in_fine is 1),
    // and the exits of its out-entries that go on whole.
    {
        long fine_in = 0, all_in = 0, exits = 0, exits_land = 0, exits_whole = 0, cells_with = 0;
        for (std::size_t c = 0; c < ops.built.size(); ++c) {
            for (const int g : num.in_global[c]) {
                all_in += 1;
                fine_in += ops.fine[static_cast<std::size_t>(g)] > 0.0 ? 1 : 0;
            }
            if (ops.built[c]) {
                exits += static_cast<long>(ops.built[c]->exits.size());
            }
            if (c < ops.exit_fine.size() && !ops.exit_fine[c].empty()) {
                cells_with += 1;
                for (const Real f : ops.exit_fine[c]) {
                    exits_land += f > 0.0 ? 1 : 0;
                    exits_whole += f >= 1.0 ? 1 : 0;
                }
            }
        }
        std::printf("FINE CONTENT: in-entries with in_fine > 0: %ld of %ld; builder exits %ld, of cells that can reach "
                    "some (%ld cells) "
                    "the exits that land on fine content: %ld, of them whole (in_fine 1): %ld\n",
                    fine_in, all_in, exits, cells_with, exits_land, exits_whole);
    }
    if (keys.count("fine")) {
        for (const auto& [tc, tf] : faces_of("fine")) {
            if (tc < 0 || static_cast<std::size_t>(tc) >= ops.built.size()) {
                continue;
            }
            const std::size_t c = static_cast<std::size_t>(tc);
            const CellEntries& ce = scene.cell_entries[c];
            Real holes = 0.0, own = 0.0, noise = 0.0, xu_sum = 0.0, xu_max = 0.0, in_sum = 0.0;
            Real lamp_sum = 0.0, rel_sum = 0.0, tally_total = 0.0, tally_ray = 0.0, tally_field = 0.0;
            int n_in = 0;
            for (int e = 0; e < ce.in_count(); ++e) {
                if (ce.pieces[static_cast<std::size_t>(ce.in_ref[static_cast<std::size_t>(e)].piece)].face != tf) {
                    continue;
                }
                ++n_in;
                if (ops.built[c]) {
                    holes += ops.built[c]->in_holes[static_cast<std::size_t>(e)];
                    own += ops.built[c]->in_fine[static_cast<std::size_t>(e)];
                    noise += ops.built[c]->in_fine_noise[static_cast<std::size_t>(e)];
                }
                const std::size_t g = static_cast<std::size_t>(num.in_global[c][static_cast<std::size_t>(e)]);
                xu_sum += mean3(sol.xu[g]);
                xu_max = std::max(xu_max, std::abs(mean3(sol.xu[g])));
                in_sum += mean3(sol.in_field[g]);
                lamp_sum += lamp_cross_m[g];
                rel_sum += rel_cross_m[g];
                tally_total += t_total[g];
                tally_ray += mean3(tally.ray.mean[g]);
                tally_field += mean3(tally.field.mean[g]);
            }
            // The in-entries of this face with an exit whose line lands on fine content (the pieces
            // that straddle the outline of the fine content's cell): the model's in-flux and the
            // tally's there.
            Real straddle_model = 0.0, straddle_xu = 0.0, straddle_tally = 0.0, straddle_field = 0.0;
            int straddle_n = 0;
            if (c < ops.exit_fine.size() && !ops.exit_fine[c].empty() && ops.built[c]) {
                const BuiltFieldPart& b = *ops.built[c];
                for (std::size_t j = 0; j + 1 < b.exit_start.size(); ++j) {
                    if (ce.pieces[static_cast<std::size_t>(ce.in_ref[j].piece)].face != tf) {
                        continue;
                    }
                    bool lands = false;
                    for (int k = b.exit_start[j]; k < b.exit_start[j + 1] && !lands; ++k) {
                        lands = ops.exit_fine[c][static_cast<std::size_t>(k)] > 0.0;
                    }
                    if (!lands) {
                        continue;
                    }
                    const std::size_t g = static_cast<std::size_t>(num.in_global[c][j]);
                    ++straddle_n;
                    straddle_xu += mean3(sol.xu[g]);
                    straddle_model += mean3(sol.xu[g]) + lamp_cross_m[g] + rel_cross_m[g];
                    straddle_tally += t_total[g];
                    straddle_field += mean3(tally.field.mean[g]);
                }
            }
            if (straddle_n > 0) {
                std::printf("FINE (%d,%d) in-entries whose lines land on fine content: %d; the model's in-flux %.4e "
                            "(field xu %.4e), "
                            "the tally's %.4e (field %.4e)\n",
                            tc, tf, straddle_n, straddle_model, straddle_xu, straddle_tally, straddle_field);
            }
            long exits = 0, land = 0, whole = 0;
            if (c < ops.exit_fine.size() && ops.built[c]) {
                const BuiltFieldPart& b = *ops.built[c];
                for (std::size_t j = 0; j + 1 < b.exit_start.size(); ++j) {
                    for (int k = b.exit_start[j]; k < b.exit_start[j + 1]; ++k) {
                        const BuiltExit& x = b.exits[static_cast<std::size_t>(k)];
                        if (!x.field_law ||
                            ce.pieces[static_cast<std::size_t>(ce.out_ref[static_cast<std::size_t>(x.out)].piece)]
                                    .face != tf) {
                            continue;
                        }
                        ++exits;
                        if (!ops.exit_fine[c].empty()) {
                            const Real f = ops.exit_fine[c][static_cast<std::size_t>(k)];
                            land += f > 0.0 ? 1 : 0;
                            whole += f >= 1.0 ? 1 : 0;
                        }
                    }
                }
            }
            std::printf("FINE (%d,%d): %d in-entries: pooled holes crossed %.4f, in_fine %.4f (se %.4f); solved field "
                        "on them: xu sum %.3e, "
                        "largest |xu| %.3e, in-field sum %.3e; the model's in-flux: lamp end's crossings %.4e + "
                        "relation's %.4e; the tally's: total %.4e = "
                        "rays %.4e + field %.4e; field-law exits of its out-entries %ld, landing on fine content %ld, "
                        "whole %ld\n",
                        tc, tf, n_in, n_in > 0 ? holes / n_in : 0.0, n_in > 0 ? own / n_in : 0.0,
                        n_in > 0 ? noise / n_in : 0.0, xu_sum, xu_max, in_sum, lamp_sum, rel_sum, tally_total,
                        tally_ray, tally_field, exits, land, whole);
        }
    }
    if (sources_are_faces) {
        for (const auto& [tc, tf] : faces_of("sources")) {
            std::vector<char> target(entries, 0);
            Real tally_in = 0.0, tally_in_err = 0.0, model_in = 0.0;
            for (std::size_t j = 0; j < blocks.size(); ++j) {
                if (blocks[j].kind == 1 && blocks[j].cell == tc && blocks[j].face == tf) {
                    for (const int e : blocks[j].entries) {
                        target[static_cast<std::size_t>(e)] = 1;
                        model_in += transport[static_cast<std::size_t>(e)];
                    }
                    tally_in = b_after[j];
                    tally_in_err = b_after_err[j];
                }
            }
            std::vector<int> piece_of(entries, -1);
            for (std::size_t j = 0; j < blocks.size(); ++j) {
                if (blocks[j].kind == 2) {
                    for (const int e : blocks[j].entries) {
                        piece_of[static_cast<std::size_t>(e)] = static_cast<int>(j);
                    }
                }
            }
            std::vector<Real> lands(blocks.size(), 0.0), leaves(blocks.size(), 0.0);
            for (const Triplets* t : {&scene.handover, &scene.table.G}) {
                for (std::size_t i = 0; i < t->vals.size(); ++i) {
                    const int j = piece_of[static_cast<std::size_t>(t->cols[i])];
                    if (j >= 0 && target[static_cast<std::size_t>(t->rows[i])]) {
                        lands[static_cast<std::size_t>(j)] += t->vals[i] * after[static_cast<std::size_t>(t->cols[i])];
                    }
                }
            }
            std::vector<std::pair<Real, std::size_t>> order;
            Real whole = 0.0;
            for (std::size_t j = 0; j < blocks.size(); ++j) {
                if (blocks[j].kind == 2) {
                    for (const int e : blocks[j].entries) {
                        leaves[j] += after[static_cast<std::size_t>(e)];
                    }
                    if (lands[j] > 0.0) {
                        order.push_back({lands[j], j});
                        if (lands[j] >= 0.999 * leaves[j]) {
                            whole += lands[j];
                        }
                    }
                }
            }
            std::sort(order.rbegin(), order.rend());
            std::printf("\nSOURCES of the in-face (%d,%d): the tally's in-flux %.6e (error %.1e), the transport of the "
                        "tally's out-flux %.6e; "
                        "of it %.6e from out-pieces whose whole flux lands on this face (the tally's own out-flux of "
                        "those pieces: it must arrive)\n"
                        "  (cell, face, grid cell iu iv: the piece's tally out-flux, the share of it that lands on the "
                        "face, the share of the face's model in-flux):",
                        tc, tf, tally_in, tally_in_err, model_in, whole);
            for (std::size_t i = 0; i < order.size() && i < 60; ++i) {
                const EntryBlock& bl = blocks[order[i].second];
                std::printf(" (%d,%d: %d %d: %.3e, %.3f, %.3f)", bl.cell, bl.face, bl.iu, bl.iv,
                            leaves[order[i].second],
                            leaves[order[i].second] > 0.0 ? order[i].first / leaves[order[i].second] : 0.0,
                            model_in > 0.0 ? order[i].first / model_in : 0.0);
            }
            std::printf("\n");
        }
    }
    // operator=C:F;C:F: row (b) on the out-face F of cell C by where the operator takes it from:
    // every in-face whose FIELD in-flux (the tally's) F' lands on that face (the cell's own
    // blocks and G's rows apart), the pieces of the first of them, and the face's own pieces.
    if (keys.count("operator")) {
        const std::size_t unknowns = static_cast<std::size_t>(num.unknown_count);
        std::vector<Colour> xb(unknowns, Colour{}), yb(unknowns, Colour{});
        std::vector<int> touched;
        for (const auto& [tc, tf] : faces_of("operator")) {
            std::vector<char> target(unknowns, 0);
            std::size_t tj = blocks.size();
            for (std::size_t j = 0; j < blocks.size(); ++j) {
                if (blocks[j].kind == 0 && blocks[j].cell == tc && blocks[j].face == tf) {
                    tj = j;
                    for (const int e : blocks[j].entries) {
                        target[static_cast<std::size_t>(e)] = 1;
                    }
                }
            }
            if (tj == blocks.size()) {
                std::printf("\nOPERATOR on the out-face (%d,%d): no such face\n", tc, tf);
                continue;
            }
            Real model = 0.0, first_part = 0.0;
            for (const int e : blocks[tj].entries) {
                model += cell_pred[static_cast<std::size_t>(e)];
                first_part += first[static_cast<std::size_t>(e)];
            }
            std::printf("\nOPERATOR on the out-face (%d,%d): the tally's FIELD out-flux %.6e (error %.1e; its RAY "
                        "out-flux %.6e); "
                        "row (b) %.6e = the tally's first exit %.6e + F' of the tally's FIELD in-flux %.6e\n",
                        tc, tf, b_after[tj], b_after_err[tj], mean3(tally.block_ray.mean[tj]), model, first_part,
                        model - first_part);
            // What F' lands on the target of the in-flux of the entries listed: all, and G's part.
            const auto lands = [&](const EntryBlock& in_block, Real* by_g) {
                for (const int e : in_block.entries) {
                    xb[static_cast<std::size_t>(e)] = x_in[static_cast<std::size_t>(e)];
                }
                apply_from_cell(ops, scene, static_cast<std::size_t>(in_block.cell), xb, yb, touched, FORMAT_ALL,
                                frame_relation);
                std::sort(touched.begin(), touched.end());
                touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
                Real all = 0.0;
                for (const int t : touched) {
                    if (target[static_cast<std::size_t>(t)]) {
                        all += mean3(yb[static_cast<std::size_t>(t)]);
                    }
                    yb[static_cast<std::size_t>(t)] = Colour{};
                }
                *by_g = 0.0;
                for (const int e : in_block.entries) {
                    const std::size_t g = static_cast<std::size_t>(e);
                    for (int k = frame_relation->row_start[g]; k < frame_relation->row_start[g + 1]; ++k) {
                        if (target[static_cast<std::size_t>(frame_relation->row_out[static_cast<std::size_t>(k)])]) {
                            *by_g += mean3(frame_relation->row_weight[static_cast<std::size_t>(k)] * x_in[g]);
                        }
                    }
                    xb[g] = Colour{};
                }
                return all;
            };
            struct Item {
                Real all = 0.0, by_g = 0.0;
                std::size_t j = 0;
            };
            const auto list = [&](int kind, int of_cell, int of_face) {
                std::vector<Item> items;
                for (std::size_t j = 0; j < blocks.size(); ++j) {
                    if (blocks[j].kind != kind ||
                        (of_cell >= 0 && (blocks[j].cell != of_cell || blocks[j].face != of_face))) {
                        continue;
                    }
                    Item it;
                    it.j = j;
                    it.all = lands(blocks[j], &it.by_g);
                    if (it.all != 0.0 || of_cell >= 0) {
                        items.push_back(it);
                    }
                }
                std::sort(items.begin(), items.end(),
                          [](const Item& a, const Item& b) { return std::fabs(a.all) > std::fabs(b.all); });
                return items;
            };
            const std::vector<Item> by_face = list(1, -1, -1);
            std::printf("  by in-face (cell,face: the tally's FIELD in-flux of the face [its RAY in-flux]; what F' "
                        "lands of it on the target, "
                        "as a share of that in-flux; of the landing, G's part):");
            for (std::size_t r = 0; r < by_face.size() && r < 10; ++r) {
                const EntryBlock& sb = blocks[by_face[r].j];
                std::printf(" (%d,%d: %.4e [%.4e]; %.4e, %.4f; G %.4e)", sb.cell, sb.face, b_after[by_face[r].j],
                            mean3(tally.block_ray.mean[by_face[r].j]), by_face[r].all,
                            b_after[by_face[r].j] > 0.0 ? by_face[r].all / b_after[by_face[r].j] : 0.0,
                            by_face[r].by_g);
            }
            std::printf("\n  (%zu in-faces land on it)\n", by_face.size());
            if (!by_face.empty()) {
                const EntryBlock& sb = blocks[by_face[0].j];
                const std::vector<Item> by_piece = list(3, sb.cell, sb.face);
                std::printf("  the pieces of the in-face (%d,%d) (iu iv: the tally's FIELD in-flux (error); the "
                            "landing on the target, "
                            "as a share of that in-flux):",
                            sb.cell, sb.face);
                for (std::size_t r = 0; r < by_piece.size() && r < 24; ++r) {
                    const EntryBlock& pb = blocks[by_piece[r].j];
                    std::printf(" (%d %d: %.3e (%.1e); %.3e, %.3f)", pb.iu, pb.iv, b_after[by_piece[r].j],
                                b_after_err[by_piece[r].j], by_piece[r].all,
                                b_after[by_piece[r].j] > 0.0 ? by_piece[r].all / b_after[by_piece[r].j] : 0.0);
                }
                std::printf("\n");
            }
            std::printf(
                "  the target's own pieces (iu iv: the tally's FIELD out-flux (error) [its RAY out-flux]; row (b)):");
            int listed = 0;
            for (std::size_t j = 0; j < blocks.size() && listed < 40; ++j) {
                if (blocks[j].kind != 2 || blocks[j].cell != tc || blocks[j].face != tf) {
                    continue;
                }
                Real m = 0.0;
                for (const int e : blocks[j].entries) {
                    m += cell_pred[static_cast<std::size_t>(e)];
                }
                std::printf(" (%d %d: %.3e (%.1e) [%.3e]; %.3e)", blocks[j].iu, blocks[j].iv, b_after[j],
                            b_after_err[j], mean3(tally.block_ray.mean[j]), m);
                ++listed;
            }
            std::printf("\n");
        }
    }
    // WHERE ROW (d) COMES FROM, by one decomposition that presumes nothing. With F' = F without
    // the chosen cells' KEPT blocks plus G, the solve holds u_out = F'(in_field) + S and row (b)
    // holds F'(x_in) + first_exit, so on the out-entries
    //     u - (b) = F'(in_field - x_in) + (model (a) - first_exit),
    // x_in being the tally's FIELD in-flux. D = in_field - x_in is cut by the in-entries of one
    // face (then of one piece) at a time, and what F' D_f lands on a target face is printed.
    if (key("decomp", 1) != 0) {
        stage_line("the decomposition");
        const std::size_t unknowns = static_cast<std::size_t>(num.unknown_count);
        const EntryRelation* rel = frame_relation;
        // (2) the loop's half: u_out = F'(in_field) + S, computed here from the solved in-field.
        std::vector<Colour> xs(unknowns, Colour{});
        for (std::size_t e = 0; e < unknowns; ++e) {
            xs[e] = e < entries ? (num.side_of[e] == SIDE_IN ? sol.in_field[e] : Colour{}) : sol.u[e];
        }
        const std::vector<Colour> fx = apply(ops, scene, xs, FORMAT_ALL, rel);
        Real rnum = 0.0, rden = 0.0, rmax = 0.0;
        for (std::size_t e = 0; e < entries; ++e) {
            if (num.side_of[e] != SIDE_OUT) {
                continue;
            }
            const Real r = mean3(fx[e]) + s_vec[e] - u[e];
            rnum += std::fabs(r);
            rden += std::fabs(u[e]);
            rmax = std::max(rmax, std::fabs(r));
        }
        std::printf("\nTHE LOOP'S HALF (u_out against F'(solved in-field) + S, computed here with the same G): "
                    "sum |residual| / sum |u| = %.3e, largest |residual| %.3e (largest u %.3e)\n",
                    quotient(rnum, rden), rmax, *std::max_element(u.begin(), u.end()));

        // The difference of the in-fluxes, by entry.
        std::vector<Colour> D(unknowns, Colour{});
        for (std::size_t e = 0; e < entries; ++e) {
            if (num.side_of[e] == SIDE_IN) {
                D[e] = sol.in_field[e] - x_in[e];
            }
        }
        // The out-face blocks (kind 0) and their tally out-flux; what a vector lands on each.
        std::vector<std::size_t> out_blocks;
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            if (blocks[j].kind == 0) {
                out_blocks.push_back(j);
            }
        }
        // What F' lands on each out-face from in-entries of one cell (the application of the
        // cell alone and of G's rows of those in-entries: `apply`'s, whose x is zero elsewhere).
        std::vector<int> out_block_of(unknowns, -1);
        for (std::size_t k = 0; k < out_blocks.size(); ++k) {
            for (const int e : blocks[out_blocks[k]].entries) {
                out_block_of[static_cast<std::size_t>(e)] = static_cast<int>(k);
            }
        }
        std::vector<Colour> x_buf(unknowns, Colour{}), y_buf(unknowns, Colour{});
        std::vector<int> touched;
        const auto landing = [&](const std::vector<int>& in_entries, int cell) {
            for (const int e : in_entries) {
                x_buf[static_cast<std::size_t>(e)] = D[static_cast<std::size_t>(e)];
            }
            apply_from_cell(ops, scene, static_cast<std::size_t>(cell), x_buf, y_buf, touched, FORMAT_ALL, rel);
            std::sort(touched.begin(), touched.end());
            touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
            std::vector<Real> out(out_blocks.size(), 0.0);
            for (const int t : touched) {
                const int k = out_block_of[static_cast<std::size_t>(t)];
                if (k >= 0) {
                    out[static_cast<std::size_t>(k)] += mean3(y_buf[static_cast<std::size_t>(t)]);
                }
                y_buf[static_cast<std::size_t>(t)] = Colour{};
            }
            for (const int e : in_entries) {
                x_buf[static_cast<std::size_t>(e)] = Colour{};
            }
            return out;
        };
        // The targets: the faces whose solved out-flux is farthest from the tally's, or as asked.
        std::vector<std::size_t> targets;  // indices into out_blocks
        {
            const auto it = keys.find("targets");
            if (it != keys.end()) {
                std::size_t pos = 0;
                const std::string& t = it->second;
                while (pos < t.size()) {
                    const std::size_t semi = t.find(';', pos);
                    int c = -1, f = -1;
                    std::sscanf(t.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos).c_str(),
                                "%d:%d", &c, &f);
                    for (std::size_t k = 0; k < out_blocks.size(); ++k) {
                        if (blocks[out_blocks[k]].cell == c && blocks[out_blocks[k]].face == f) {
                            targets.push_back(k);
                        }
                    }
                    pos = semi == std::string::npos ? t.size() : semi + 1;
                }
            } else {
                std::vector<std::pair<Real, std::size_t>> dev;
                for (std::size_t k = 0; k < out_blocks.size(); ++k) {
                    Real mu = 0.0;
                    for (const int e : blocks[out_blocks[k]].entries) {
                        mu += u[static_cast<std::size_t>(e)];
                    }
                    const Real t = b_after[out_blocks[k]];
                    if (t * hit_scale >= min_hits) {
                        dev.push_back({(mu - t) * (mu - t), k});
                    }
                }
                std::sort(dev.rbegin(), dev.rend());
                for (std::size_t i = 0; i < dev.size() && i < 5; ++i) {
                    targets.push_back(dev[i].second);
                }
            }
        }
        // The in-face blocks (kind 1): the landing of each on every out-face.
        std::vector<std::size_t> in_faces;
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            if (blocks[j].kind == 1) {
                in_faces.push_back(j);
            }
        }
        std::vector<std::vector<Real>> face_landing(in_faces.size());
        t0 = Clock::now();
        for (std::size_t i = 0; i < in_faces.size(); ++i) {
            face_landing[i] = landing(blocks[in_faces[i]].entries, blocks[in_faces[i]].cell);
        }
        std::printf("  (%zu in-faces applied, %.1f s)\n", in_faces.size(), seconds_since(t0));
        for (const std::size_t k : targets) {
            const EntryBlock& tb = blocks[out_blocks[k]];
            if (!(b_after[out_blocks[k]] > 0.0)) {
                std::printf("\n  TARGET out-face (%d,%d): skipped, the tally holds no flux there\n", tb.cell, tb.face);
                continue;
            }
            Real mu = 0.0, cp = 0.0, sm = 0.0, fi = 0.0;
            for (const int e : tb.entries) {
                mu += u[static_cast<std::size_t>(e)];
                cp += cell_pred[static_cast<std::size_t>(e)];
                sm += model_a[static_cast<std::size_t>(e)] - first[static_cast<std::size_t>(e)];
            }
            const Real tally_out = b_after[out_blocks[k]], err = b_after_err[out_blocks[k]];
            Real sum_parts = 0.0;
            std::vector<std::pair<Real, std::size_t>> by_face;
            for (std::size_t i = 0; i < in_faces.size(); ++i) {
                by_face.push_back({std::fabs(face_landing[i][k]), i});
                sum_parts += face_landing[i][k];
            }
            std::sort(by_face.rbegin(), by_face.rend());
            std::printf(
                "\n  TARGET out-face (%d,%d): tally out-flux %.5e (err %.1e); solve u - tally = %+.3e (%+.2f %%, %+.1f "
                "errors); "
                "u - (b) = %+.3e = in-fluxes' difference through F' %+.3e + (S - first exit) %+.3e (closure %+.2e)\n",
                tb.cell, tb.face, tally_out, err, mu - tally_out, 100.0 * (mu - tally_out) / tally_out,
                err > 0.0 ? (mu - tally_out) / err : 0.0, mu - cp, sum_parts, sm, (mu - cp) - sum_parts - sm);
            (void)fi;
            std::printf("    landing of F' D_f by source in-face (cell,face: in-flux difference D_f / tally in-flux, "
                        "in errors; "
                        "landing on this target as a share of its tally out-flux):");
            for (std::size_t r = 0; r < by_face.size() && r < 6; ++r) {
                const std::size_t i = by_face[r].second;
                const EntryBlock& sb = blocks[in_faces[i]];
                Real d = 0.0;
                for (const int e : sb.entries) {
                    d += mean3(D[static_cast<std::size_t>(e)]);
                }
                std::printf(" (%d,%d: %+.3e / %.3e, %+.1f err: %+.3f %%)", sb.cell, sb.face, d, b_after[in_faces[i]],
                            quotient(d, b_after_err[in_faces[i]]), 100.0 * face_landing[i][k] / tally_out);
            }
            std::printf("\n");
            // The top source face's pieces.
            if (!by_face.empty()) {
                const EntryBlock& sb = blocks[in_faces[by_face[0].second]];
                std::vector<std::pair<Real, std::size_t>> pc;
                std::vector<std::vector<Real>> pl;
                std::vector<std::size_t> pj;
                for (std::size_t j = 0; j < blocks.size(); ++j) {
                    if (blocks[j].kind == 3 && blocks[j].cell == sb.cell && blocks[j].face == sb.face &&
                        b_after[j] > 0.0) {
                        pj.push_back(j);
                        pl.push_back(landing(blocks[j].entries, blocks[j].cell));
                        pc.push_back({std::fabs(pl.back()[k]), pj.size() - 1});
                    }
                }
                std::sort(pc.rbegin(), pc.rend());
                std::printf("    in face (%d,%d), its pieces by landing on this target (iu iv: D_piece / tally in-flux "
                            "of the piece "
                            "(err); landing as a share of the target's tally out-flux):",
                            sb.cell, sb.face);
                Real all = 0.0;
                for (const auto& q : pc) {
                    all += pl[q.second][k];
                }
                for (std::size_t r = 0; r < pc.size() && r < 6; ++r) {
                    const std::size_t q = pc[r].second;
                    Real d = 0.0, tr = 0.0, th = 0.0;
                    for (const int e : blocks[pj[q]].entries) {
                        d += mean3(D[static_cast<std::size_t>(e)]);
                        tr += transport[static_cast<std::size_t>(e)];
                        th += transport_h[static_cast<std::size_t>(e)];
                    }
                    std::printf(" (%d %d: %+.3e / %.3e (%.1e), transport alone on the tally's out-flux %+.1f %% of "
                                "which hand-over %+.1f %%: landing %+.3f %%)",
                                blocks[pj[q]].iu, blocks[pj[q]].iv, d, b_after[pj[q]], b_after_err[pj[q]],
                                100.0 * (tr - b_after[pj[q]]) / b_after[pj[q]],
                                100.0 * (th - b_after[pj[q]]) / b_after[pj[q]], 100.0 * pl[q][k] / tally_out);
                }

                // Who hands the top piece its light: the out-pieces (kind 2) the hand-over takes it from.
                if (!pc.empty()) {
                    const std::size_t q = pc[0].second;
                    std::vector<int> piece_of(entries, -1);
                    for (std::size_t j = 0; j < blocks.size(); ++j) {
                        if (blocks[j].kind == 2) {
                            for (const int e : blocks[j].entries) {
                                piece_of[static_cast<std::size_t>(e)] = static_cast<int>(j);
                            }
                        }
                    }
                    std::map<int, Real> from;
                    const Triplets& H = scene.handover;
                    std::vector<char> mine(entries, 0);
                    for (const int e : blocks[pj[q]].entries) {
                        mine[static_cast<std::size_t>(e)] = 1;
                    }
                    for (std::size_t i = 0; i < H.vals.size(); ++i) {
                        if (mine[static_cast<std::size_t>(H.rows[i])] &&
                            piece_of[static_cast<std::size_t>(H.cols[i])] >= 0) {
                            from[piece_of[static_cast<std::size_t>(H.cols[i])]] +=
                                H.vals[i] * after[static_cast<std::size_t>(H.cols[i])];
                        }
                    }
                    std::vector<std::pair<Real, int>> fr;
                    for (const auto& kv : from) {
                        fr.push_back({kv.second, kv.first});
                    }
                    std::sort(fr.rbegin(), fr.rend());
                    std::printf("\n    the hand-over lays on piece (%d %d) of face (%d,%d) (tally in-flux %.3e) from "
                                "the out-pieces:",
                                blocks[pj[q]].iu, blocks[pj[q]].iv, sb.cell, sb.face, b_after[pj[q]]);
                    for (std::size_t r = 0; r < fr.size() && r < 5; ++r) {
                        const EntryBlock& ob = blocks[static_cast<std::size_t>(fr[r].second)];
                        std::printf(" (%d,%d piece %d %d: gives %.3e of its tally out-flux %.3e)", ob.cell, ob.face,
                                    ob.iu, ob.iv, fr[r].first, b_after[static_cast<std::size_t>(fr[r].second)]);
                    }
                    std::printf("\n    (that is %zu out-pieces in all)", fr.size());
                }
                std::printf("\n    (the %zu pieces sum to %+.3f %%)\n", pc.size(), 100.0 * all / tally_out);
            }
        }
    }

    // THE FOUR BLOCKS OF THE DEFINITION AT EVERY VISIT OF A CELL (fourblocks=0 leaves it out). The tally's
    // particle carries two weights and draws no label (follow.cpp, ParticleTally::ff): by cell and by out-face
    // the four numbers FF (field in -> field out), FR (field in -> rays out), RF (rays in -> field out), RR
    // (rays in -> rays out) of the visits left by that cell, each with the standard error of the independent
    // batches, and their sum with the light whose split the model does not give (`unsplit`) against the
    // unlabelled truth (before + after at the out-entries). The model's numbers of the same cell are beside
    // them where the solve gives them: the solved field out (u on the cell's out-entries) against FF + RF, the
    // lines the cell sent on (the relation's kept share of the in-field and of the private solution) against
    // FR, the lamp end's crossings of the cell's out-entries against RR; the split of the field out between
    // FF and RF, and the later life of the lines the relation sent on (`unsplit`), are TOTAL ONLY: the model
    // keeps no split for them (the tally books them, the table does not compare them). This is the natural
    // path against the discrete solution (the review's experiment (b)); the block itself (experiment (a): the
    // field in drawn uniform in the basis' measure, the rays in replayed from real lines) is not made here.
    if (key("fourblocks", 1) != 0) {
        stage_line("the four blocks");
        const std::size_t unknowns = static_cast<std::size_t>(num.unknown_count);
        std::vector<Colour> xs(unknowns, Colour{});
        for (std::size_t k = 0; k < unknowns; ++k) {
            if (k < entries) {
                xs[k] = num.side_of[k] == SIDE_IN ? sol.in_field[k] : Colour{};
            } else {
                xs[k] = sol.u[k];
            }
        }
        // The cell of every unknown: an entry's own, a private unknown's by the cell's sets.
        std::vector<int> cell_of_unknown(unknowns, -1);
        for (std::size_t e = 0; e < entries; ++e) {
            cell_of_unknown[e] = num.cell_of[e];
        }
        for (std::size_t c = 0; c < bound.size(); ++c) {
            if (!ops.parts[c]) {
                continue;
            }
            for (std::size_t k = 0; k < ops.parts[c]->sets.size(); ++k) {
                const std::size_t first = static_cast<std::size_t>(num.private_first[c][k]);
                const std::size_t count = static_cast<std::size_t>(ops.parts[c]->sets[k].count);
                for (std::size_t i = 0; i < count && first + i < unknowns; ++i) {
                    cell_of_unknown[first + i] = static_cast<int>(c);
                }
            }
        }
        const std::vector<Colour>& lamp_cross_c = frame.products.get<std::vector<Colour>>(product::LAMP_CROSSINGS);
        std::vector<Real> m_field_out(bound.size(), 0.0), m_lines(bound.size(), 0.0), m_rays(bound.size(), 0.0);
        for (std::size_t e = 0; e < entries; ++e) {
            if (num.side_of[e] == SIDE_OUT && num.cell_of[e] >= 0) {
                m_field_out[static_cast<std::size_t>(num.cell_of[e])] += u[e];
                m_rays[static_cast<std::size_t>(num.cell_of[e])] += mean3(lamp_cross_c[e]);
            }
        }
        for (std::size_t g = 0; g < unknowns && g < frame_relation->kept.size(); ++g) {
            if (cell_of_unknown[g] >= 0 && (g >= entries || num.side_of[g] == SIDE_IN)) {
                m_lines[static_cast<std::size_t>(cell_of_unknown[g])] += mean3(frame_relation->kept[g]) * mean3(xs[g]);
            }
        }
        const auto four = [&](std::size_t j) {
            return std::array<Real, 5>{mean3(tally.block_ff.mean[j]), mean3(tally.block_fr.mean[j]),
                                       mean3(tally.block_rf.mean[j]), mean3(tally.block_rr.mean[j]),
                                       mean3(tally.block_unsplit.mean[j])};
        };
        const auto four_err = [&](std::size_t j) {
            return std::array<Real, 5>{mean3(tally.block_ff.error[j]), mean3(tally.block_fr.error[j]),
                                       mean3(tally.block_rf.error[j]), mean3(tally.block_rr.error[j]),
                                       mean3(tally.block_unsplit.error[j])};
        };
        std::printf("\nTHE FOUR BLOCKS BY CELL (the tally's two weights, no label; err = the independent batches' "
                    "standard error; "
                    "model: the solved field out, the relation's lines, the lamp end's crossings; the split of FF and "
                    "RF and the "
                    "relation's lines' later life are total only)\n");
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            if (blocks[j].kind != 4) {
                continue;
            }
            const std::array<Real, 5> t = four(j), e = four_err(j);
            const Real sum = t[0] + t[1] + t[2] + t[3] + t[4];
            const Real truth = b_total[j];
            if (!(truth > 0.0)) {
                continue;
            }
            const std::size_t c = static_cast<std::size_t>(blocks[j].cell);
            std::printf("  cell %3zu: FF %.4e (%.1e) FR %.4e (%.1e) RF %.4e (%.1e) RR %.4e (%.1e) unsplit %.4e (%.1e); "
                        "sum %.5e against the unlabelled truth %.5e (%+.3f %%, err %.1e) | model: field out %.4e "
                        "against FF+RF %.4e "
                        "(%+.2f %%), lines sent on %.4e against FR %.4e (%+.2f %%), crossings %.4e against RR %.4e "
                        "(%+.2f %%)\n",
                        c, t[0], e[0], t[1], e[1], t[2], e[2], t[3], e[3], t[4], e[4], sum, truth,
                        100.0 * (sum - truth) / truth, b_total_err[j], m_field_out[c], t[0] + t[2],
                        t[0] + t[2] > 0.0 ? 100.0 * (m_field_out[c] - (t[0] + t[2])) / (t[0] + t[2]) : 0.0, m_lines[c],
                        t[1], t[1] > 0.0 ? 100.0 * (m_lines[c] - t[1]) / t[1] : 0.0, m_rays[c], t[3],
                        t[3] > 0.0 ? 100.0 * (m_rays[c] - t[3]) / t[3] : 0.0);
        }
        // By out-face: the tally's four, the model's by cell only (total only by face).
        std::vector<std::pair<Real, std::size_t>> by_flux;
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            if (blocks[j].kind == 0 && b_total[j] > 0.0) {
                by_flux.push_back({b_total[j], j});
            }
        }
        std::sort(by_flux.rbegin(), by_flux.rend());
        std::printf("THE FOUR BLOCKS BY OUT-FACE, the %d largest (the model's split by face: total only)\n", top + 8);
        for (std::size_t r = 0; r < by_flux.size() && static_cast<int>(r) < top + 8; ++r) {
            const std::size_t j = by_flux[r].second;
            const std::array<Real, 5> t = four(j);
            const Real sum = t[0] + t[1] + t[2] + t[3] + t[4];
            std::printf("  face (%d,%d): FF %.4e FR %.4e RF %.4e RR %.4e unsplit %.4e; sum against the unlabelled "
                        "truth %.5e (%+.3f %%)\n",
                        blocks[j].cell, blocks[j].face, t[0], t[1], t[2], t[3], t[4], b_total[j],
                        100.0 * (sum - b_total[j]) / b_total[j]);
        }
    }

    stage_line("the cells' table and the ledgers");
    // The cells: row (b) and (d) by cell (the tally's out-flux, the model's, the share).
    if (key("cells", 1) != 0) {
        std::printf("\nBY CELL (tally's out-flux, share of the total; (b) the operator alone's, (d) the "
                    "solve's: relative deviation)\n");
        Real total = 0.0;
        for (const auto& kv : rb.cell_flux) {
            total += kv.second.first;
        }
        for (const auto& kv : rb.cell_flux) {
            const int c = kv.first;
            const auto d = rd_out.cell_flux.find(c);
            // A relative deviation of no flux is "none": nothing is divided by 0.
            char share[32] = "none", b_dev[32] = "none", d_dev[32] = "none";
            if (total > 0.0) {
                std::snprintf(share, sizeof share, "%.3f", kv.second.first / total);
            }
            if (kv.second.first > 0.0) {
                std::snprintf(b_dev, sizeof b_dev, "%+.4f", kv.second.second / kv.second.first - 1.0);
            }
            if (d != rd_out.cell_flux.end() && d->second.first > 0.0) {
                std::snprintf(d_dev, sizeof d_dev, "%+.4f", d->second.second / d->second.first - 1.0);
            }
            std::printf("  cell %3d: out %.5g (%s)  (b) %s  (d) %s\n", c, kv.second.first, share, b_dev, d_dev);
        }
    }

    // (e) the ledgers.
    const auto p = [](const char* what, Colour c) { std::printf(" %s %.5g", what, mean3(c)); };
    std::printf(
        "\n(e) LEDGERS (the channels' mean)\n  lamp end: lines %ld, events %ld (one line drawn at %ld), passes %ld; "
        "emitted %.6g =",
        lamp_ledger.lines, lamp_ledger.events, lamp_ledger.drawn, lamp_ledger.passes, mean3(lamp_ledger.emitted));
    p("sink", lamp_ledger.sink);
    p("+ absorbed", lamp_ledger.absorbed);
    p("+ cut", lamp_ledger.cut);
    p("+ unresolved", lamp_ledger.unresolved);
    std::printf(" (%ld lines ended by a cell's work budget)", lamp_ledger.unresolved_lines);
    p("+ lost", lamp_ledger.lost);
    p("+ S rows", lamp_ledger.s_rows);
    p("+ S exits", lamp_ledger.s_exits);
    p("+ S field", lamp_ledger.s_field);
    p("+ laid_in", lamp_ledger.laid_in);
    const FieldLedger& fl = sol.ledger;
    std::printf(
        "\n  solve: %d rounds, %ld applications of T; put in %.6g (S + laid in + the correction's %.3g) =", sol.rounds,
        sol.t_applications, mean3(fl.S) + mean3(fl.laid_in) + mean3(fl.correction), mean3(fl.correction));
    p("absorbed", fl.absorbed);
    p("+ cut", fl.cut);
    p("+ lost in cells", fl.lost_in_cell);
    p("+ unresolved", fl.unresolved);
    p("+ taken", fl.taken);
    p("+ sink", fl.sink);
    p("+ lost in transport", fl.lost_in_transport);
    p("+ to lines", fl.to_lines);
    p("+ residual", fl.residual);
    p("+ lost by lines", fl.lost_by_lines);
    const LampLedger& tl = tally.ledger;
    std::printf("\n  tally: particles %ld, events %ld (one line drawn at %ld); emitted %.6g =", tl.lines, tl.events,
                tl.drawn, mean3(tl.emitted));
    p("sink", tl.sink);
    p("+ absorbed", tl.absorbed);
    p("+ cut", tl.cut);
    p("+ unresolved", tl.unresolved);
    p("+ lost", tl.lost);
    p("+ held at in-entries of cells with no ray part", tl.laid_in);
    {
        Real kept = 0.0, lost = 0.0, n_in = 0.0;
        for (std::size_t e = 0; e < entries; ++e) {
            if (num.side_of[e] == SIDE_IN && chosen[static_cast<std::size_t>(num.cell_of[e])]) {
                n_in += 1.0;
                kept += mean3(G.kept[e]);
                lost += mean3(G.lost[e]);
            }
        }
        Real kx = 0.0, lx = 0.0, ix = 0.0;
        for (std::size_t e = 0; e < entries; ++e) {
            if (num.side_of[e] == SIDE_IN && chosen[static_cast<std::size_t>(num.cell_of[e])]) {
                kx += mean3(G.kept[e]) * mean3(sol.in_field[e]);
                lx += mean3(G.lost[e]) * mean3(sol.in_field[e]);
                ix += mean3(sol.in_field[e]);
            }
        }
        std::printf("\n  relation G on the solved in-field of the chosen cells: in-field %.5e, kept %.5e, lost %.5e "
                    "(the solve's ledger line "
                    "lost by lines: %.5e)",
                    ix, kx, lx, mean3(sol.ledger.lost_by_lines));
        std::printf(
            "\n  relation G: per unit flux of an in-entry of a chosen cell (mean over %.0f): kept %.5f = landed "
            "%.5f + lost %.5f",
            n_in, n_in > 0.0 ? kept / n_in : 0.0, n_in > 0.0 ? (kept - lost) / n_in : 0.0,
            n_in > 0.0 ? lost / n_in : 0.0);
    }
    std::printf("\n  the sources' power %.6g (lamp end emitted), the tally's per batch %.6g\n", power,
                mean3(tl.emitted) / batches);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
