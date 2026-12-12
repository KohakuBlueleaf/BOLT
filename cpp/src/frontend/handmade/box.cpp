#include "bolt/frontend/handmade/box.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/core/squares.hpp"

namespace bolt {

    CellGeometry box_geometry(Vec3 half, int n, int K) {
        if (n < 1 || K < 1) {
            throw std::invalid_argument("box: n and K are counts of 1 or more");
        }
        if (!(half.x > 0.0 && half.y > 0.0 && half.z > 0.0)) {
            throw std::invalid_argument("box: every half-extent is positive");
        }
        CellGeometry g;
        g.K = K;
        const Vec3 e[3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
        const Real h[3] = {half.x, half.y, half.z};
        const Real side = 2.0 * std::max({h[0], h[1], h[2]}) / n;
        for (int a = 0; a < 3; ++a) {
            for (int s = 0; s < 2; ++s) {
                const int b = (a + 1) % 3, c = (a + 2) % 3;
                const Real sign = s == 1 ? 1.0 : -1.0;
                FaceGeometry f;
                f.origin = (sign * h[a]) * e[a] - h[b] * e[b] - h[c] * e[c];
                f.eu = (2.0 * h[b]) * e[b];
                f.ev = (2.0 * h[c]) * e[c];
                f.hand = s == 1 ? 1 : -1;
                f.polygon = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
                f.grid.nu =
                    std::max(1, static_cast<int>(std::lround(2.0 * h[b] / side)));
                f.grid.nv =
                    std::max(1, static_cast<int>(std::lround(2.0 * h[c] / side)));
                g.faces.push_back(f);
            }
        }
        return g;
    }

    CellEntries box_entries(const CellGeometry& geometry) {
        CellEntries e;
        const int KK = geometry.K * geometry.K;
        int first_piece_of_face = 0;
        for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
            const FaceGeometry& g = geometry.faces[f];
            const int nu = g.grid.nu, nv = g.grid.nv;
            for (int iv = 0; iv < nv; ++iv) {
                for (int iu = 0; iu < nu; ++iu) {
                    EntryPiece p;
                    p.face = static_cast<int>(f);
                    p.iu = iu;
                    p.iv = iv;
                    const Real u0 = static_cast<Real>(iu) / nu,
                               u1 = static_cast<Real>(iu + 1) / nu;
                    const Real v0 = static_cast<Real>(iv) / nv,
                               v1 = static_cast<Real>(iv + 1) / nv;
                    p.polygons = {{{u0, v0}, {u1, v0}, {u1, v1}, {u0, v1}}};
                    p.area = area(p.polygons) * g.scale();
                    const int piece = static_cast<int>(e.pieces.size());
                    e.pieces.push_back(p);
                    e.in_group.push_back({e.in_count(), KK});
                    e.out_group.push_back({e.out_count(), KK});
                    for (int k = 0; k < KK; ++k) {
                        e.in_ref.push_back({piece, k});
                        e.out_ref.push_back({piece, k});
                        e.in_measure.push_back(p.area * PI / KK);
                        e.out_measure.push_back(p.area * PI / KK);
                    }
                    std::vector<EntryNeighbour> nb;
                    const int base = first_piece_of_face;
                    const Real along_u = length(g.ev) / nv, along_v = length(g.eu) / nu;
                    if (iu > 0) {
                        nb.push_back({base + (iu - 1) + nu * iv, along_u});
                    }
                    if (iu + 1 < nu) {
                        nb.push_back({base + (iu + 1) + nu * iv, along_u});
                    }
                    if (iv > 0) {
                        nb.push_back({base + iu + nu * (iv - 1), along_v});
                    }
                    if (iv + 1 < nv) {
                        nb.push_back({base + iu + nu * (iv + 1), along_v});
                    }
                    std::sort(nb.begin(), nb.end(),
                              [](const EntryNeighbour& a, const EntryNeighbour& b) {
                                  return a.piece < b.piece;
                              });
                    e.neighbours.push_back(std::move(nb));
                }
            }
            first_piece_of_face += nu * nv;
        }
        return e;
    }

    CellEntries split_pieces(const CellGeometry& geometry, const CellEntries& entries,
                             int face) {
        CellEntries out;
        const int KK = geometry.K * geometry.K;
        // Where each old piece's new pieces start.
        std::vector<int> first(entries.pieces.size() + 1, 0);
        const auto add = [&](const EntryPiece& p) {
            const int piece = static_cast<int>(out.pieces.size());
            out.pieces.push_back(p);
            out.in_group.push_back({out.in_count(), KK});
            out.out_group.push_back({out.out_count(), KK});
            for (int k = 0; k < KK; ++k) {
                out.in_ref.push_back({piece, k});
                out.out_ref.push_back({piece, k});
                out.in_measure.push_back(p.area * PI / KK);
                out.out_measure.push_back(p.area * PI / KK);
            }
        };
        for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
            first[p] = static_cast<int>(out.pieces.size());
            const EntryPiece& pc = entries.pieces[p];
            if (pc.face != face) {
                add(pc);
                continue;
            }
            // The box's pieces are one rectangle each: cut it at the middle of its
            // first axis.
            const Polygon& r = pc.polygons[0];
            const Real mid = 0.5 * (r[0].x + r[1].x);
            EntryPiece left = pc, right = pc;
            left.polygons = {{r[0], {mid, r[0].y}, {mid, r[2].y}, r[3]}};
            right.polygons = {{{mid, r[0].y}, r[1], r[2], {mid, r[2].y}}};
            left.area = right.area = 0.5 * pc.area;
            add(left);
            add(right);
        }
        first[entries.pieces.size()] = static_cast<int>(out.pieces.size());
        // Neighbours: the two halves of a grid cell share the cut (its length is the
        // face's second axis over the grid's count along it); a stand-in gives no
        // others.
        out.neighbours.assign(out.pieces.size(), {});
        for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
            if (entries.pieces[p].face != face) {
                continue;
            }
            const FaceGeometry& g = geometry.faces[static_cast<std::size_t>(face)];
            const Real cut = length(g.ev) / g.grid.nv;
            out.neighbours[static_cast<std::size_t>(first[p])].push_back(
                {first[p] + 1, cut});
            out.neighbours[static_cast<std::size_t>(first[p]) + 1].push_back(
                {first[p], cut});
        }
        return out;
    }

}  // namespace bolt
