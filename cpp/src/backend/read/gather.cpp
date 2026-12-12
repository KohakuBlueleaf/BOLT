#include "bolt/backend/read/gather.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {

        constexpr Real INF = std::numeric_limits<Real>::infinity();

        // The tie rule of the edge functions: the lattice point on an edge belongs to the triangle
        // whose edge function grows along the first axis (the second where it does not).
        bool owns(Real ex, Real ey) {
            return ex > 0.0 || (ex == 0.0 && ey > 0.0);
        }

        struct Entry {
            long cell = 0;
            GatherFragment fragment;
        };

    }  // namespace

    std::vector<DirectionNode> direction_lattice(int k) {
        std::vector<DirectionNode> out;
        const Pencil cube = cube_pencil(Vec3{0.0, 0.0, 0.0}, k);
        for (const PencilView& v : cube.views) {
            for (int j = 0; j < v.height; ++j) {
                for (int i = 0; i < v.width; ++i) {
                    out.push_back({v.direction(i, j), v.measure(i, j)});
                }
            }
        }
        return out;
    }

    GatherField::GatherField(const Carrier& carrier, std::vector<DirectionNode> nodes, int cells,
                             long max_fragments)
        : nodes_(std::move(nodes)), cells_(std::max(cells, 1)), max_fragments_(max_fragments) {
        // The lent triangles in the world, the scene's bounds; refuse what the raster cannot hold.
        Vec3 lo{INF, INF, INF}, hi{-INF, -INF, -INF};
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (!cell.geometry.has_region()) {
                continue;
            }
            for (const FaceGeometry& f : cell.geometry.faces) {
                for (const Vec2& st : f.polygon) {
                    const Vec3 p = cell.placement.to_world(f.point(st));
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            if (cell.abilities.has(Ability::EMPTY)) {
                continue;
            }
            // A cell that is not the empty space must lend its triangles and pass unchanged what
            // it does not meet (no medium): the raster holds all of its content.
            // (A cell that holds a medium does not pass unchanged what it does not meet, but its triangles are
            // lent and its boxes are the gather's nodes: the read takes the medium's transmittance on the node
            // lines.)
            const bool medium = cell.rays.medium_boxes && !cell.rays.medium_boxes().centre.empty();
            if (!lends_triangles(cell) || !(cell.abilities.has(Ability::PASSES_UNCHANGED) || medium)) {
                usable_ = false;
                continue;
            }
            for (const LentTriangle& t : cell.abilities.triangles) {
                Triangle w;
                for (int k = 0; k < 3; ++k) {
                    w.p[k] = cell.placement.to_world(t.p[static_cast<std::size_t>(k)]);
                }
                w.cell = c;
                w.key = t.key;
                w.two_sided = t.two_sided;
                triangles_.push_back(w);
            }
        }
        if (triangles_.empty() || !(hi.x >= lo.x)) {
            usable_ = false;
        }
        if (!usable_) {
            return;
        }
        centre_ = 0.5 * (lo + hi);
        radius_ = 0.5 * length(hi - lo);
        cell_size_ = 2.0 * radius_ / static_cast<Real>(cells_);
        raster_cells_ = static_cast<long>(nodes_.size()) * cells_ * cells_;
        layers_.resize(nodes_.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < static_cast<int>(nodes_.size()); ++k) {
            rasterise(k);
        }
        for (const Layer& l : layers_) {
            fragment_count_ += static_cast<long>(l.fragments.size());
        }
        if (fragment_count_ > max_fragments_) {
            usable_ = false;
            layers_.clear();
            fragment_count_ = 0;
        }
    }

    // The layered raster of one node: every triangle, every raster cell whose centre line it
    // meets, one fragment each (the distance exact along the line), kept sorted by depth in the
    // cell. The raster is the PARALLEL pencil along the node's direction over the square of half
    // side `radius` about the scene's centre.
    void GatherField::rasterise(int node) {
        Layer& layer = layers_[static_cast<std::size_t>(node)];
        const Vec3 d = nodes_[static_cast<std::size_t>(node)].direction;
        // Two unit vectors across d.
        const Vec3 helper = std::fabs(d.x) < 0.6 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        const Vec3 ux = normalize(cross(d, helper));
        const Vec3 uy = cross(d, ux);
        PencilView& v = layer.view;
        v.kind = PencilKind::PARALLEL;
        v.forward = d;
        v.origin = centre_ - radius_ * d;
        v.ax = radius_ * ux;
        v.ay = radius_ * uy;
        v.width = cells_;
        v.height = cells_;
        const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
        std::vector<Entry> entries;
        for (const Triangle& t : triangles_) {
            const Vec3 n = cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
            const Real nl = length(n);
            const Real sd = dot(n, d);
            if (!(nl > 0.0) || sd == 0.0) {
                continue;
            }
            const bool back = sd > 0.0;
            // The lattice coordinates of the corners and the cells they reach.
            Real a[3], b[3];
            Real alo = INF, ahi = -INF, blo = INF, bhi = -INF;
            for (int k = 0; k < 3; ++k) {
                const Vec3 rel = t.p[k] - v.origin;
                a[k] = dot(rel, v.ax) / xx;
                b[k] = dot(rel, v.ay) / yy;
                alo = std::min(alo, a[k]);
                ahi = std::max(ahi, a[k]);
                blo = std::min(blo, b[k]);
                bhi = std::max(bhi, b[k]);
            }
            const int i0 = std::max(0, static_cast<int>(std::floor(v.index_i(alo))));
            const int i1 = std::min(cells_ - 1, static_cast<int>(std::ceil(v.index_i(ahi))));
            const int j0 = std::max(0, static_cast<int>(std::floor(v.index_j(blo))));
            const int j1 = std::min(cells_ - 1, static_cast<int>(std::ceil(v.index_j(bhi))));
            if (i0 > i1 || j0 > j1) {
                continue;
            }
            // The orientation of the projection and the edge functions E_k(a, b) of the edges
            // k -> k + 1: inside when all have the orientation's sign.
            const Real area2 = (a[1] - a[0]) * (b[2] - b[0]) - (b[1] - b[0]) * (a[2] - a[0]);
            if (area2 == 0.0) {
                continue;
            }
            const Real sign = area2 > 0.0 ? 1.0 : -1.0;
            bool owned[3];
            Real ex[3], ey[3];
            for (int k = 0; k < 3; ++k) {
                const int m = (k + 1) % 3;
                ex[k] = -(b[m] - b[k]);
                ey[k] = a[m] - a[k];
                owned[k] = owns(sign * ex[k], sign * ey[k]);
            }
            const Vec3 unit = (1.0 / nl) * n;
            for (int j = j0; j <= j1; ++j) {
                const Real bb = v.coord_b(j);
                for (int i = i0; i <= i1; ++i) {
                    const Real aa = v.coord_a(i);
                    bool inside = true;
                    for (int k = 0; k < 3 && inside; ++k) {
                        const int m = (k + 1) % 3;
                        const Real e = (a[m] - a[k]) * (bb - b[k]) - (b[m] - b[k]) * (aa - a[k]);
                        inside = e == 0.0 ? owned[k] : sign * e > 0.0;
                    }
                    if (!inside) {
                        continue;
                    }
                    const Vec3 start = v.origin + aa * v.ax + bb * v.ay;
                    const Real depth = dot(n, t.p[0] - start) / sd;
                    Entry e;
                    e.cell = static_cast<long>(j) * cells_ + i;
                    e.fragment.depth = depth;
                    e.fragment.cell = t.cell;
                    e.fragment.key = t.key;
                    e.fragment.normal = unit;
                    // The front of a surface faces the line (n . d < 0); the back of a one-sided
                    // surface absorbs.
                    e.fragment.absorbs = back && !t.two_sided;
                    entries.push_back(e);
                }
            }
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& x, const Entry& y) {
            if (x.cell != y.cell) {
                return x.cell < y.cell;
            }
            if (x.fragment.depth != y.fragment.depth) {
                return x.fragment.depth < y.fragment.depth;
            }
            if (x.fragment.cell != y.fragment.cell) {
                return x.fragment.cell < y.fragment.cell;
            }
            return x.fragment.key < y.fragment.key;
        });
        const long cells = static_cast<long>(cells_) * cells_;
        layer.first.assign(static_cast<std::size_t>(cells) + 1, 0);
        for (const Entry& e : entries) {
            layer.first[static_cast<std::size_t>(e.cell) + 1] += 1;
        }
        for (long c = 0; c < cells; ++c) {
            layer.first[static_cast<std::size_t>(c) + 1] += layer.first[static_cast<std::size_t>(c)];
        }
        layer.fragments.reserve(entries.size());
        for (const Entry& e : entries) {
            layer.fragments.push_back(e.fragment);
        }
    }

    void GatherField::scene_bounds(const Carrier& carrier, Vec3* centre, Real* radius) {
        Vec3 lo{INF, INF, INF}, hi{-INF, -INF, -INF};
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            for (const FaceGeometry& f : cell.geometry.faces) {
                for (const Vec2& st : f.polygon) {
                    const Vec3 p = cell.placement.to_world(f.point(st));
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
        }
        *centre = hi.x >= lo.x ? 0.5 * (lo + hi) : Vec3{};
        *radius = hi.x >= lo.x ? 0.5 * length(hi - lo) : Real(0.0);
    }

    Vec3 GatherField::point(int node, long index) const {
        const Layer& l = layers_[static_cast<std::size_t>(node)];
        // The raster cell of the fragment: the last whose first <= index.
        const auto it = std::upper_bound(l.first.begin(), l.first.end(), index);
        const long cell = static_cast<long>(it - l.first.begin()) - 1;
        const int i = static_cast<int>(cell % cells_), j = static_cast<int>(cell / cells_);
        const Vec3 d = nodes_[static_cast<std::size_t>(node)].direction;
        return l.view.start(l.view.coord_a(i), l.view.coord_b(j)) +
               l.fragments[static_cast<std::size_t>(index)].depth * d;
    }

    // The fragment of raster cell (i, j) of node k that the line from x along the node meets first. A fragment is a
    // plane (its normal and the point of the cell's centre line): the line meets it at t = n . (p - x) / (n . d), the
    // depth ALONG THE QUERY LINE (the centre line's own depth is not compared with the query's: a slanted surface
    // does not keep the order). Not a candidate: a fragment of the point's own surface by identity (GatherSelf), one
    // the line does not meet ahead (t at most gather_beyond_depth of a cell: a coplanar neighbour has t = 0), one
    // parallel to the line. The least t wins; no layer is skipped for another. -1: none, or outside the raster.
    long GatherField::first_in_cell(int node, int i, int j, Vec3 x, const GatherSelf& self, Real* t_out) const {
        if (i < 0 || j < 0 || i >= cells_ || j >= cells_) {
            return -1;
        }
        const Layer& l = layers_[static_cast<std::size_t>(node)];
        const PencilView& v = l.view;
        const Vec3 d = nodes_[static_cast<std::size_t>(node)].direction;
        const Real ahead = numerics().gather_beyond_depth * cell_size_;
        const long c = static_cast<long>(j) * cells_ + i;
        long best = -1;
        Real best_t = INF;
        const Vec3 centre_line = v.start(v.coord_a(i), v.coord_b(j));
        for (long f = l.first[static_cast<std::size_t>(c)]; f < l.first[static_cast<std::size_t>(c) + 1]; ++f) {
            const GatherFragment& g = l.fragments[static_cast<std::size_t>(f)];
            if (self.holds(g.cell, g.key)) {
                continue;
            }
            const Real slope = dot(g.normal, d);
            if (slope == 0.0) {
                continue;
            }
            const Vec3 p = centre_line + g.depth * d;
            const Real t = dot(g.normal, p - x) / slope;
            if (t > ahead && t < best_t) {
                best_t = t;
                best = f;
            }
        }
        if (best >= 0 && t_out != nullptr) {
            *t_out = best_t;
        }
        return best;
    }

    // The exposure of node k at the point x (see GatherExposure): in the node's raster, the first fragment beyond
    // x in the cell nearest x's line and in its eight neighbours; a neighbour whose first fragment is not one
    // surface with it (a depth apart by more than gather_blend_cells cells, or none) is a CHANGE, its edge taken at
    // the middle between the two cells' centres. A turn of the direction by delta inside the node moves an edge
    // by D delta relative to x (D the depth across it), so the node (angular width `width`) covers the edge when
    // its distance s from x is below D width / 2, and the share of the node on the centre's side is
    // f = clamp(1/2 + s / (D width), 0, 1). One edge in the node: SHARED; two changes of different directions
    // inside the node, or a change into nothing: UNDECIDED.
    bool GatherField::exposure(int node, Vec3 x, Real width, const GatherSelf& self, GatherExposure* out) const {
        *out = GatherExposure{};
        const Layer& l = layers_[static_cast<std::size_t>(node)];
        const PencilView& v = l.view;
        const Vec3 d = nodes_[static_cast<std::size_t>(node)].direction;
        const Vec3 rel = x - v.origin;
        const Real a = dot(rel, v.ax) / dot(v.ax, v.ax), b = dot(rel, v.ay) / dot(v.ay, v.ay);
        const Real fi = v.index_i(a), fj = v.index_j(b);
        const int ri = static_cast<int>(std::floor(fi + static_cast<Real>(0.5)));
        const int rj = static_cast<int>(std::floor(fj + static_cast<Real>(0.5)));
        Real ref_depth = 0.0;
        const long ref = first_in_cell(node, ri, rj, x, self, &ref_depth);
        if (ref < 0) {
            return false;
        }
        const Real blend = numerics().gather_blend_cells * cell_size_;
        // The raster's plane in lengths: the point and the cell centres.
        const Real la = length(v.ax), lb = length(v.ay);
        const Real xa = a * la, xb = b * lb;
        const Real ca = v.coord_a(ri) * la, cb = v.coord_b(rj) * lb;
        struct Change {
            Real s, depth, ua, ub;
            long far;
            bool nothing;
        };
        std::vector<Change> changes;
        for (int dj = -1; dj <= 1; ++dj) {
            for (int di = -1; di <= 1; ++di) {
                if (di == 0 && dj == 0) {
                    continue;
                }
                const int ni = ri + di, nj = rj + dj;
                if (ni < 0 || nj < 0 || ni >= cells_ || nj >= cells_) {
                    continue;
                }
                Real depth_n = 0.0;
                const long f = first_in_cell(node, ni, nj, x, self, &depth_n);
                const bool same = f >= 0 && std::fabs(depth_n - ref_depth) <= blend;
                if (same) {
                    continue;
                }
                const Real na = v.coord_a(ni) * la, nb = v.coord_b(nj) * lb;
                const Real ua = na - ca, ub = nb - cb;
                const Real len = std::sqrt(ua * ua + ub * ub);
                const Real nua = ua / len, nub = ub / len;
                const Real s = ((ca + na) * static_cast<Real>(0.5) - xa) * nua + ((cb + nb) * static_cast<Real>(0.5) - xb) * nub;
                const Real depth = f >= 0 ? std::fabs(depth_n - ref_depth) : INF;
                changes.push_back({s, depth, nua, nub, f, f < 0});
            }
        }
        // The changes whose edge lies inside the node.
        std::vector<Change> inside;
        for (const Change& c : changes) {
            if (c.nothing || c.s < static_cast<Real>(0.5) * c.depth * width) {
                inside.push_back(c);
            }
        }
        if (inside.empty()) {
            return true;
        }
        const Change* nearest = &inside[0];
        for (const Change& c : inside) {
            if (c.s < nearest->s) {
                nearest = &c;
            }
        }
        out->state = GatherExposure::State::SHARED;
        for (const Change& c : inside) {
            if (c.nothing || dot(Vec2{c.ua, c.ub}, Vec2{nearest->ua, nearest->ub}) < 0.95) {
                out->state = GatherExposure::State::UNDECIDED;
            }
        }
        if (nearest->nothing) {
            out->state = GatherExposure::State::UNDECIDED;
        }
        out->far = nearest->far;
        out->share = nearest->nothing ? Real(1.0)
                                      : std::clamp<Real>(static_cast<Real>(0.5) + nearest->s / (nearest->depth * width),
                                                         0.0, 1.0);
        return true;
    }

    int GatherField::beyond(int node, Vec3 x, const GatherSelf& self, GatherBeyond* out) const {
        out->count = 0;
        const Layer& l = layers_[static_cast<std::size_t>(node)];
        const PencilView& v = l.view;
        const Vec3 rel = x - v.origin;
        const Real a = dot(rel, v.ax) / dot(v.ax, v.ax), b = dot(rel, v.ay) / dot(v.ay, v.ay);
        const Real fi = v.index_i(a), fj = v.index_j(b);
        const int i0 = static_cast<int>(std::floor(fi)), j0 = static_cast<int>(std::floor(fj));
        const Real tx = fi - static_cast<Real>(i0), ty = fj - static_cast<Real>(j0);
        const Real blend = numerics().gather_blend_cells * cell_size_;
        // The first fragment the line meets in each of the four raster cells around the point's line, and its
        // depth along the query line.
        long found[4];
        Real depth[4];
        int present = 0;
        for (int dj = 0; dj < 2; ++dj) {
            for (int di = 0; di < 2; ++di) {
                const int slot = 2 * dj + di;
                depth[slot] = 0.0;
                found[slot] = first_in_cell(node, i0 + di, j0 + dj, x, self, &depth[slot]);
                present += found[slot] >= 0 ? 1 : 0;
            }
        }
        // Nothing beyond in all four: the line leaves the scene (proved by cover of all four cells).
        if (present == 0) {
            return 2;
        }
        // The reference: the nearest raster cell. The raster proves cover and order only where all four cells hold a
        // first fragment and they are one surface (their depths along the query line within the slope's bound); a
        // cell that holds nothing where another does, or another layer, is an edge or a silhouette: the cell cannot
        // answer, the event takes the line.
        const int ref = (ty < 0.5 ? 0 : 2) + (tx < 0.5 ? 0 : 1);
        if (found[ref] < 0) {
            return 1;
        }
        for (int slot = 0; slot < 4; ++slot) {
            if (found[slot] < 0 || std::fabs(depth[slot] - depth[ref]) > blend) {
                return 1;
            }
        }
        for (int dj = 0; dj < 2; ++dj) {
            for (int di = 0; di < 2; ++di) {
                const int slot = 2 * dj + di;
                out->index[out->count] = found[slot];
                out->weight[out->count] = (di == 0 ? 1.0 - tx : tx) * (dj == 0 ? 1.0 - ty : ty);
                out->count += 1;
            }
        }
        return 0;
    }

    void GatherField::commit_pass() {
        for (Layer& l : layers_) {
            for (GatherFragment& f : l.fragments) {
                f.light = f.next;
                f.emitted = f.emitted_next;
            }
        }
    }

}  // namespace bolt
