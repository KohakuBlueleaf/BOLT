#include "bolt/earlier/solve/refine.hpp"

#include <algorithm>
#include <map>
#include <set>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {

        using LeafKey = std::array<int, 7>;  // cell, face, iu, iv, level, x, y

        LeafKey key_of(const PositionPiece& p) {
            return {p.cell, p.face, p.iu, p.iv, p.leaf.level, p.leaf.x, p.leaf.y};
        }

        LeafKey parent_of(const LeafKey& k) {
            return {k[0], k[1], k[2], k[3], k[4] - 1, k[5] / 2, k[6] / 2};
        }

        LeafSplit split_of(const LeafKey& k) { return {k[0], k[1], k[2], k[3], {k[4], k[5], k[6]}}; }

        // A piece of a leaf that was split: its part, polygons and r.
        struct ParentPiece {
            int part = 0;
            ConvexSet polygons;
            Real r = -1.0;
        };

        // The value at fraction f of the sorted v (nearest rank).
        Real centile(const std::vector<Real>& v, Real f) {
            const std::size_t i = std::min(
                v.size() - 1, static_cast<std::size_t>(f * static_cast<Real>(v.size())));
            return v[i];
        }

    }  // namespace

    std::vector<Real> piece_ratios(const Interface& itf, const Solution& s,
                                   const EntryErrors& ee) {
        std::vector<Real> r(itf.pieces.size(), -1.0);
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const int KK = itf.squares_of(itf.pieces[p].cell);
            Real d = 0.0, light = 0.0;
            for (int k = 0; k < KK; ++k) {
                const int E = itf.entry(static_cast<int>(p), SIDE_OUT, k);
                const std::size_t i = static_cast<std::size_t>(E);
                const Colour L = (1.0 / itf.measure(E)) * s.u[i];
                d += ee.D_pos[i].x + ee.D_pos[i].y + ee.D_pos[i].z;
                light += L.x + L.y + L.z;
            }
            if (light > 0.0) {
                r[p] = d / light;
            }
        }
        return r;
    }

    Refinement refine(const Scene& scene, int n, int K, int l_p, int l_d, int m, int q,
                      int lamp_p, int lamp_d, int env_p, int env_d, Real e, Real T,
                      int rounds, const std::function<void(const RefineRound&)>& report) {
        const Real tau = (4.0 / 3.0) * e * T * T;
        const Ownership own = own_scene(scene);
        Refinement out;
        std::set<LeafKey> frozen;
        // The leaves split by the last round, with their pieces.
        std::map<LeafKey, std::vector<ParentPiece>> parents;
        for (int round = 0;; ++round) {
            out.itf = build_interface(scene, n, K, {}, out.splits);
            const Interface& itf = out.itf;
            const auto cells = make_cells(scene, own);
            out.ff = field_form(itf, cells, l_p, l_d);
            out.tr = transport(itf, m, q);
            out.le = lamp_end(scene, itf, make_cells(scene, own), cells, lamp_p, lamp_d, env_p,
                              env_d);
            out.s = solve(itf, out.ff, out.tr, out.le.S, numerics().solve_stop);
            out.ee = entry_errors(itf, out.ff, out.tr, out.le.S, out.s);
            const std::vector<Real> r = piece_ratios(itf, out.s, out.ee);

            RefineRound rep;
            rep.round = round;
            rep.pieces = itf.pieces.size();
            rep.entries = itf.entry_count();
            rep.F_values = out.ff.F0.vals.size() + out.ff.F1.vals.size();
            rep.H_values = out.tr.H.vals.size();
            rep.solve_rounds = out.s.iterations;

            // A child at an edge: its r not below 3/4 of its parent piece's (the piece of the
            // split leaf, of the same part, that it overlaps most).
            std::map<LeafKey, Real> froze;
            // By cell: the ratios judged, the child leaves and those with a piece above tau.
            std::vector<std::vector<Real>> ratios(itf.regions.size());
            std::vector<std::vector<Real>> coarser_ratios(itf.regions.size()),
                level_ratios(itf.regions.size());
            const std::vector<std::vector<int>> nb = edge_neighbours(itf);
            std::vector<std::set<LeafKey>> children(itf.regions.size()),
                unsettled(itf.regions.size());
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                const PositionPiece& pc = itf.pieces[p];
                if (pc.leaf.level == 0 || r[p] < 0.0) {
                    continue;
                }
                const LeafKey k = key_of(pc);
                const auto it = parents.find(parent_of(k));
                if (it == parents.end()) {
                    continue;
                }
                const std::size_t cc = static_cast<std::size_t>(pc.cell);
                children[cc].insert(k);
                if (r[p] > tau) {
                    unsettled[cc].insert(k);
                }
                const ParentPiece* best = nullptr;
                Real most = 0.0;
                for (const ParentPiece& pp : it->second) {
                    if (pp.part != pc.part) {
                        continue;
                    }
                    const Real a = area(intersect(pp.polygons, pc.polygons));
                    if (a > most) {
                        most = a;
                        best = &pp;
                    }
                }
                if (best == nullptr || best->r <= 0.0) {
                    continue;
                }
                const Real ratio = r[p] / best->r;
                ratios[cc].push_back(ratio);
                bool coarser = false;
                for (const int qn : nb[p]) {
                    coarser = coarser ||
                              itf.pieces[static_cast<std::size_t>(qn)].leaf.level < pc.leaf.level;
                }
                (coarser ? coarser_ratios : level_ratios)[cc].push_back(ratio);
                if (ratio >= 0.75) {
                    auto [f, fresh] = froze.try_emplace(k, ratio);
                    if (!fresh) {
                        f->second = std::max(f->second, ratio);
                    }
                }
            }
            for (const auto& [k, ratio] : froze) {
                frozen.insert(k);
                out.frozen.push_back({split_of(k), ratio});
            }
            rep.frozen = static_cast<int>(froze.size());

            // The leaves to split: a piece with r > tau in a leaf not frozen, in piece order.
            std::vector<LeafKey> chosen;
            std::set<LeafKey> seen;
            if (out.rounds < rounds) {
                for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                    const LeafKey k = key_of(itf.pieces[p]);
                    if (r[p] > tau && !frozen.count(k) && seen.insert(k).second) {
                        chosen.push_back(k);
                    }
                }
            }
            rep.split = static_cast<int>(chosen.size());

            // By cell, the distribution of r over its lit pieces.
            std::vector<std::vector<Real>> by_cell(itf.regions.size());
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                if (r[p] >= 0.0) {
                    by_cell[static_cast<std::size_t>(itf.pieces[p].cell)].push_back(r[p]);
                }
            }
            for (std::size_t cc = 0; cc < by_cell.size(); ++cc) {
                std::vector<Real>& v = by_cell[cc];
                RefineRound::CellRatios c;
                std::vector<Real>& q = ratios[cc];
                if (!q.empty()) {
                    std::sort(q.begin(), q.end());
                    c.judged = static_cast<int>(q.size());
                    c.ratio_median = centile(q, 0.5);
                    c.ratio_p90 = centile(q, 0.9);
                }
                c.judged_coarser = static_cast<int>(coarser_ratios[cc].size());
                for (auto* v : {&coarser_ratios[cc], &level_ratios[cc]}) {
                    if (!v->empty()) {
                        std::sort(v->begin(), v->end());
                        (v == &coarser_ratios[cc] ? c.ratio_coarser : c.ratio_level) =
                            centile(*v, 0.5);
                    }
                }
                c.children = static_cast<int>(children[cc].size());
                for (const LeafKey& k : children[cc]) {
                    c.children_frozen += froze.count(k) ? 1 : 0;
                    c.children_settled += unsettled[cc].count(k) || froze.count(k) ? 0 : 1;
                }
                if (!v.empty()) {
                    std::sort(v.begin(), v.end());
                    c.lit = static_cast<int>(v.size());
                    c.above = static_cast<int>(
                        v.end() - std::upper_bound(v.begin(), v.end(), tau));
                    c.median = centile(v, 0.5);
                    c.p90 = centile(v, 0.9);
                    c.largest = v.back();
                }
                rep.cells.push_back(c);
            }
            report(rep);
            if (chosen.empty()) {
                return out;
            }
            parents.clear();
            for (const LeafKey& k : chosen) {
                parents[k];
            }
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                const PositionPiece& pc = itf.pieces[p];
                const auto it = parents.find(key_of(pc));
                if (it != parents.end()) {
                    it->second.push_back({pc.part, pc.polygons, r[p]});
                }
            }
            for (const LeafKey& k : chosen) {
                out.splits.push_back(split_of(k));
            }
            out.rounds += 1;
        }
    }

}  // namespace bolt
