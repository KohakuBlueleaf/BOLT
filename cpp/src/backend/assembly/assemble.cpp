#include "bolt/backend/assembly/assemble.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace bolt {

    namespace {

        // The cell's entries (CellEntries) from the interface's pieces of interface cell
        // `c`: its pieces by face, then grid cell (iu + n_u iv), then leaf (the order of
        // the grid cell's leaves), then the interface's order (the piece's rank); in- and
        // out-entries numbered apart from 0 in the order of the groups. `ids` is filled
        // with the interface's piece of each of the cell's pieces; `local_of_piece` (by
        // interface piece) with the piece's number in its cell.
        CellEntries entries_of(const Interface& itf, int c,
                               const std::vector<std::vector<Neighbour>>& neighbours,
                               std::vector<int>& local_of_piece, std::vector<int>& ids) {
            ids.clear();
            for (int p = 0; p < static_cast<int>(itf.pieces.size()); ++p) {
                if (itf.pieces[p].cell == c) {
                    ids.push_back(p);
                }
            }
            auto key = [&](int p) {
                const PositionPiece& q = itf.pieces[p];
                const int fi = itf.face_index(c, q.face);
                const std::vector<Leaf>& leaves = itf.leaves[fi][q.iu + itf.face_nu[fi] * q.iv];
                const int at = static_cast<int>(
                    std::find(leaves.begin(), leaves.end(), q.leaf) - leaves.begin());
                return std::array<int, 5>{q.face, q.iu + itf.face_nu[fi] * q.iv, at, p, 0};
            };
            std::sort(ids.begin(), ids.end(), [&](int a, int b) { return key(a) < key(b); });
            CellEntries e;
            const int KK = itf.squares_of(c);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                local_of_piece[ids[i]] = static_cast<int>(i);
            }
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const PositionPiece& q = itf.pieces[ids[i]];
                EntryPiece p;
                p.face = q.face;
                p.iu = q.iu;
                p.iv = q.iv;
                p.polygons = q.polygons;
                p.area = q.area;
                p.leaf = {q.leaf.level, q.leaf.x, q.leaf.y};
                e.pieces.push_back(std::move(p));
                e.in_group.push_back({e.in_count(), KK});
                e.out_group.push_back({e.out_count(), KK});
                for (int k = 0; k < KK; ++k) {
                    e.in_ref.push_back({static_cast<int>(i), k});
                    e.out_ref.push_back({static_cast<int>(i), k});
                    e.in_measure.push_back(itf.measure(itf.entry(ids[i], SIDE_IN, k)));
                    e.out_measure.push_back(itf.measure(itf.entry(ids[i], SIDE_OUT, k)));
                }
                std::vector<EntryNeighbour> nb;
                for (const Neighbour& n : neighbours[ids[i]]) {
                    nb.push_back({local_of_piece[n.piece], n.length});
                }
                std::sort(nb.begin(), nb.end(),
                          [](const EntryNeighbour& x, const EntryNeighbour& y) {
                              return x.piece < y.piece;
                          });
                e.neighbours.push_back(std::move(nb));
            }
            return e;
        }

        // The scene from the interface of its cells with a region; `face_cell_of` is by
        // cell given (-1: no region).
        AssembledScene assembled(Interface itf, const std::vector<int>& face_cell_of,
                                 int handover_m, int table_q, int table_s) {
            AssembledScene out;
            out.faces = std::move(itf);
            const Interface& f = out.faces;
            out.face_cell_of = face_cell_of;
            out.cell_of_face_cell.assign(f.regions.size(), -1);
            for (std::size_t u = 0; u < face_cell_of.size(); ++u) {
                if (face_cell_of[u] >= 0) {
                    out.cell_of_face_cell[face_cell_of[u]] = static_cast<int>(u);
                }
            }
            out.handover = hand_over(f, handover_m);
            out.handover_m = handover_m;
            out.table = empty_table(f, table_q, table_s);
            // The cells' entries and the numbering.
            EntryNumbering& num = out.numbering;
            num.entry_count = f.entry_count();
            num.in_global.assign(face_cell_of.size(), {});
            num.out_global.assign(face_cell_of.size(), {});
            num.cell_of.assign(num.entry_count, -1);
            num.local_of.assign(num.entry_count, -1);
            num.side_of.assign(num.entry_count, 0);
            num.unknown_count = num.entry_count;
            out.cell_entries.assign(face_cell_of.size(), {});
            const std::vector<std::vector<Neighbour>> neighbours = piece_neighbours(f);
            std::vector<int> local_of_piece(f.pieces.size(), -1);
            for (std::size_t u = 0; u < face_cell_of.size(); ++u) {
                const int c = face_cell_of[u];
                if (c < 0) {
                    continue;
                }
                std::vector<int> ids;
                const CellEntries& e = out.cell_entries[u] =
                    entries_of(f, c, neighbours, local_of_piece, ids);
                for (int i = 0; i < e.in_count(); ++i) {
                    const int g = f.entry(ids[e.in_ref[i].piece], SIDE_IN, e.in_ref[i].square);
                    num.in_global[u].push_back(g);
                    num.cell_of[g] = static_cast<int>(u);
                    num.local_of[g] = i;
                    num.side_of[g] = SIDE_IN;
                }
                for (int i = 0; i < e.out_count(); ++i) {
                    const int g =
                        f.entry(ids[e.out_ref[i].piece], SIDE_OUT, e.out_ref[i].square);
                    num.out_global[u].push_back(g);
                    num.cell_of[g] = static_cast<int>(u);
                    num.local_of[g] = i;
                    num.side_of[g] = SIDE_OUT;
                }
            }
            return out;
        }

    }  // namespace

    AssemblyCell assembly_cell(const UnifiedCell& u) {
        AssemblyCell c;
        const CellGeometry& g = u.geometry;
        for (const FaceGeometry& f : g.faces) {
            const Vec3 normal = f.normal();
            const Frame frame = f.frame();
            c.region.planes.push_back({normal, f.origin, frame.t1, true, frame.t2});
            c.region.rectangles.push_back({f.origin, f.eu, f.ev, normal});
            std::vector<Vec3> corners;
            for (const Vec2 st : f.polygon) {
                corners.push_back(f.point(st));
            }
            c.region.polygons.push_back(std::move(corners));
            c.face_polygons.push_back(f.polygon);
            c.blocked.push_back(f.blocked);
            c.grid_counts.push_back({f.grid.nu, f.grid.nv});
            std::vector<std::vector<Leaf>> leaves;
            for (const std::vector<GridLeaf>& cell : f.grid.leaves) {
                std::vector<Leaf> list;
                for (const GridLeaf& l : cell) {
                    list.push_back({l.level, l.x, l.y});
                }
                leaves.push_back(std::move(list));
            }
            c.leaves.push_back(std::move(leaves));
        }
        c.K = g.K;
        c.pose.axes = u.placement.axis;
        c.pose.shift = u.placement.origin;
        return c;
    }

    AssembledScene assemble(const std::vector<UnifiedCell>& cells, int handover_m,
                            int table_q, int table_s, const std::vector<LeafSplit>& splits,
                            bool common_pieces) {
        std::vector<AssemblyCell> in;
        std::vector<int> face_cell_of(cells.size(), -1);
        for (std::size_t u = 0; u < cells.size(); ++u) {
            if (cells[u].geometry.has_region()) {
                face_cell_of[u] = static_cast<int>(in.size());
                in.push_back(assembly_cell(cells[u]));
            }
        }
        return assembled(build_interface(in, splits, common_pieces), face_cell_of, handover_m, table_q,
                         table_s);
    }

    AssembledScene assemble(const std::vector<AssemblyCell>& cells, int handover_m,
                            int table_q, int table_s, const std::vector<LeafSplit>& splits,
                            bool common_pieces) {
        std::vector<int> face_cell_of(cells.size());
        for (std::size_t u = 0; u < cells.size(); ++u) {
            face_cell_of[u] = static_cast<int>(u);
        }
        return assembled(build_interface(cells, splits, common_pieces), face_cell_of, handover_m, table_q,
                         table_s);
    }

    void number_private_unknowns(AssembledScene& scene, const std::vector<UnifiedCell>& cells) {
        if (cells.size() != scene.face_cell_of.size()) {
            throw std::invalid_argument("number_private_unknowns: the cells of the assembly");
        }
        EntryNumbering& num = scene.numbering;
        num.private_first.assign(cells.size(), {});
        int next = num.entry_count;
        for (std::size_t u = 0; u < cells.size(); ++u) {
            for (const PrivateSet& set : cells[u].field.sets) {
                num.private_first[u].push_back(next);
                next += set.count;
            }
        }
        num.unknown_count = next;
    }

}  // namespace bolt
