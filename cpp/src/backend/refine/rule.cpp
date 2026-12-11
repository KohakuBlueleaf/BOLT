#include "bolt/backend/refine/rule.hpp"

#include <algorithm>
#include <stdexcept>

#include "bolt/geometry/polygon.hpp"

namespace bolt {

    namespace {

        LeafKey key_of(const PositionPiece& p) {
            return {p.cell, p.face, p.iu, p.iv, p.leaf.level, p.leaf.x, p.leaf.y};
        }

        LeafKey parent_of(const LeafKey& k) {
            return {k[0], k[1], k[2], k[3], k[4] - 1, k[5] / 2, k[6] / 2};
        }

        LeafSplit split_of(const LeafKey& k) {
            return {k[0], k[1], k[2], k[3], {k[4], k[5], k[6]}};
        }

        Real sum3(const Colour& c) { return c.x + c.y + c.z; }

    }  // namespace

    PieceLight piece_light(const Interface& itf, const RuleLight& light) {
        if (light.u == nullptr || light.d_pos == nullptr || light.d_dir == nullptr) {
            throw std::invalid_argument("piece_light: the solve's u, d_pos and d_dir are needed");
        }
        const bool scatter = light.d_scatter != nullptr && !light.d_scatter->empty();
        PieceLight out;
        out.r.assign(itf.pieces.size(), -1.0);
        out.d.assign(itf.pieces.size(), -1.0);
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const int p_int = static_cast<int>(p);
            const int squares = itf.squares_of(itf.pieces[p].cell);
            Real pos = 0.0, dir = 0.0, lit = 0.0;
            for (int k = 0; k < squares; ++k) {
                const int e = itf.entry(p_int, SIDE_OUT, k);
                const std::size_t i = static_cast<std::size_t>(e);
                lit += sum3((*light.u)[i]) / itf.measure(e);
                const Real noise = scatter ? sum3((*light.d_scatter)[i]) : 0.0;
                pos += std::max(sum3((*light.d_pos)[i]) - noise, Real(0.0));
                dir += sum3((*light.d_dir)[i]);
            }
            if (lit > 0.0) {
                out.r[p] = pos / lit;
                out.d[p] = dir / lit;
            }
        }
        return out;
    }

    RuleRound judge(const Interface& itf, const RuleLight& light, Real e, Real T,
                    RuleMemory& memory) {
        RuleRound out;
        PieceLight net = piece_light(itf, light);
        RuleLight raw_light = light;
        raw_light.d_scatter = nullptr;
        out.raw = piece_light(itf, raw_light).r;
        out.r = std::move(net.r);
        out.d = std::move(net.d);
        const std::vector<Real>& r = out.r;
        // The r a piece may keep: the zone T of its own widths inside which a line cannot
        // read, with e less the direction term to spend on the position term; a piece
        // whose direction term takes all of e is held by direction (tau < 0).
        std::vector<Real> tau(itf.pieces.size(), -1.0);
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            if (r[p] >= 0.0 && e - out.d[p] > 0.0) {
                tau[p] = TAU_FACTOR * T * T * (e - out.d[p]);
            } else if (r[p] >= 0.0) {
                out.pieces_held_by_direction += 1;
            }
        }

        // A child at an edge: its r not below EDGE_RATIO of its parent piece's (the piece
        // of the split leaf, of the same part, that it overlaps most).
        std::map<LeafKey, Real> found;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const PositionPiece& pc = itf.pieces[p];
            if (pc.leaf.level == 0 || r[p] < 0.0) {
                continue;
            }
            const LeafKey k = key_of(pc);
            const auto it = memory.parents.find(parent_of(k));
            if (it == memory.parents.end()) {
                continue;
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
            if (ratio >= EDGE_RATIO) {
                auto [f, fresh] = found.try_emplace(k, ratio);
                if (!fresh) {
                    f->second = std::max(f->second, ratio);
                }
            }
        }
        for (const auto& [k, ratio] : found) {
            memory.at_edge.insert(k);
            out.edges.push_back(split_of(k));
            out.edge_ratios.push_back(ratio);
        }

        // By face (cell, face): the deepest level of a settled leaf (one whose lit pieces
        // all have r at most tau).
        std::map<LeafKey, bool> settled;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            if (tau[p] < 0.0) {
                continue;
            }
            auto [it, fresh] = settled.try_emplace(key_of(itf.pieces[p]), true);
            it->second = it->second && r[p] <= tau[p];
        }
        std::map<std::pair<int, int>, int> deepest;
        for (const auto& [k, ok] : settled) {
            out.leaves_settled += ok ? 1 : 0;
            out.leaves_above += ok ? 0 : 1;
            if (ok) {
                auto [it, fresh] = deepest.try_emplace({k[0], k[1]}, k[4]);
                it->second = std::max(it->second, k[4]);
            }
        }

        // The leaves to split: a piece with r > tau, in piece order; a leaf at an edge only
        // while its level is below its face's deepest settled level.
        std::set<LeafKey> chosen, seen;
        std::vector<LeafKey> order;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const LeafKey k = key_of(itf.pieces[p]);
            if (!(tau[p] >= 0.0 && r[p] > tau[p]) || !seen.insert(k).second) {
                continue;
            }
            if (memory.at_edge.count(k)) {
                const auto d = deepest.find({k[0], k[1]});
                if (d == deepest.end()) {
                    out.edge_waiting += 1;
                    continue;
                }
                if (k[4] >= d->second) {
                    out.edge_held += 1;
                    continue;
                }
                out.edge_split += 1;
                for (int c = 0; c < 4; ++c) {
                    memory.at_edge.insert({k[0], k[1], k[2], k[3], k[4] + 1,
                                           2 * k[5] + c % 2, 2 * k[6] + c / 2});
                }
            }
            chosen.insert(k);
            order.push_back(k);
        }
        for (const LeafKey& k : order) {
            out.splits.push_back(split_of(k));
        }

        // What the next round judges its children against.
        memory.parents.clear();
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const PositionPiece& pc = itf.pieces[p];
            const LeafKey k = key_of(pc);
            if (chosen.count(k) && r[p] >= 0.0) {
                memory.parents[k].push_back({pc.part, pc.polygons, r[p]});
            }
        }
        return out;
    }

}  // namespace bolt
