#include <algorithm>
#include <cmath>

#include "build_stages.hpp"
#include "plane_sets.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt::interface_build {

    namespace {

        // Does segment ab run through the rectangle [x0, x1] x [y0, y1] over a positive
        // length (more than 1e-12 of the rectangle's longer side; Liang-Barsky)?
        bool segment_meets(Vec2 a, Vec2 b, Real x0, Real x1, Real y0, Real y1) {
            Real t0 = 0.0, t1 = 1.0;
            const Vec2 d = b - a;
            const Real p[4] = {-d.x, d.x, -d.y, d.y};
            const Real q[4] = {a.x - x0, x1 - a.x, a.y - y0, y1 - a.y};
            for (int i = 0; i < 4; ++i) {
                if (p[i] == 0.0) {
                    if (q[i] < 0.0) {
                        return false;
                    }
                    continue;
                }
                const Real r = q[i] / p[i];
                if (p[i] < 0.0) {
                    t0 = std::max(t0, r);
                } else {
                    t1 = std::min(t1, r);
                }
            }
            const Real len = std::sqrt(dot(d, d));
            return (t1 - t0) * len > numerics().cut_meets_leaf * std::max(x1 - x0, y1 - y0);
        }

    }  // namespace

    void pieces(Interface& itf, const std::vector<std::vector<FaceCut>>& cuts) {
        const int R = static_cast<int>(itf.regions.size());
        // Pieces: each grid cell of each face intersected with each part's open support.
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const int fi = itf.face_index(c, f);
                const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
                const PlaneCoords pc = itf.plane(c, f);
                for (const int pid : itf.face_parts[fi]) {
                    const Part& p = itf.parts[pid];
                    const ConvexSet open =
                        (p.cell_a == c && p.face_a == f)
                            ? p.open
                            : carry(p.open, itf.plane(p.cell_a, p.face_a), pc);
                    Vec2 lo, hi;
                    set_bounds(open, lo, hi);
                    const int u0 = interval_of(lo.x, nu), u1 = interval_of(hi.x, nu);
                    const int v0 = interval_of(lo.y, nv), v1 = interval_of(hi.y, nv);
                    for (int iv = v0; iv <= v1; ++iv) {
                        for (int iu = u0; iu <= u1; ++iu) {
                          // Each leaf of the base cell (the base cell itself when unsplit).
                          for (const Leaf& leaf : itf.leaves[fi][iu + nu * iv]) {
                            const int k = 1 << leaf.level;
                            const Real x0 = static_cast<Real>(iu * k + leaf.x) / (nu * k);
                            const Real x1 = static_cast<Real>(iu * k + leaf.x + 1) / (nu * k);
                            const Real y0 = static_cast<Real>(iv * k + leaf.y) / (nv * k);
                            const Real y1 = static_cast<Real>(iv * k + leaf.y + 1) / (nv * k);
                            const Real cell_st = 1.0 / static_cast<Real>(nu * k * nv * k);
                            const Polygon cell = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
                            itf.counts.grid_cells += 1;
                            const ConvexSet in = intersect(open, ConvexSet{cell});
                            // The share divided by the whole of every cut line whose stretch
                            // meets this grid cell: groups by side; components in each group.
                            std::vector<ConvexSet> groups{in};
                            for (const FaceCut& l : cuts[fi]) {
                                if (!segment_meets(l.a, l.b, x0, x1, y0, y1)) {
                                    continue;
                                }
                                std::vector<ConvexSet> next;
                                for (const ConvexSet& gset : groups) {
                                    ConvexSet plus, minus_side;
                                    for (const Polygon& poly : gset) {
                                        Polygon a1 = clip(poly, l.line);
                                        Polygon a2 = clip(poly, l.line.flipped());
                                        if (signed_area(a1) > 0.0) {
                                            plus.push_back(std::move(a1));
                                        }
                                        if (signed_area(a2) > 0.0) {
                                            minus_side.push_back(std::move(a2));
                                        }
                                    }
                                    if (!plus.empty()) {
                                        next.push_back(std::move(plus));
                                    }
                                    if (!minus_side.empty()) {
                                        next.push_back(std::move(minus_side));
                                    }
                                }
                                groups = std::move(next);
                            }
                            std::vector<ConvexSet> comps;
                            for (const ConvexSet& gset : groups) {
                                for (ConvexSet& cs : components(gset)) {
                                    comps.push_back(std::move(cs));
                                }
                            }
                            // A piece is one connected component of the share; the
                            // components of one grid cell ordered by their canonical key.
                            std::vector<PositionPiece> found;
                            for (const ConvexSet& part : comps) {
                                const Real a = area(part);
                                if (a <= 0.0) {
                                    continue;
                                }
                                if (a < numerics().piece_sliver * cell_st) {
                                    itf.dropped.push_back({c, f, pid, iu, iv, a * face_scale(pc)});
                                    continue;
                                }
                                // Its polygons in the canonical form; a polygon under 1e-12
                                // of the piece left out keeps its area in the piece's area.
                                ConvexSet poly = canonical(part, numerics().piece_polygon_sliver * a);
                                if (poly.empty()) {
                                    itf.dropped.push_back({c, f, pid, iu, iv, a * face_scale(pc)});
                                    continue;
                                }
                                found.push_back({c, f, pid, iu, iv, std::move(poly),
                                                 a * face_scale(pc), leaf});
                            }
                            std::sort(found.begin(), found.end(),
                                      [](const PositionPiece& x, const PositionPiece& y) {
                                          return canonical_key(x.polygons[0][0]) <
                                                 canonical_key(y.polygons[0][0]);
                                      });
                            for (PositionPiece& piece : found) {
                                itf.grid[fi][iu + nu * iv].push_back(
                                    static_cast<int>(itf.pieces.size()));
                                itf.pieces.push_back(std::move(piece));
                            }
                          }
                        }
                    }
                }
            }
        }
    }

}  // namespace bolt::interface_build
