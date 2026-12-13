#include "bolt/backend/read/lights.hpp"

#include "bolt/core/numerics.hpp"
#include "bolt/core/keyed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace bolt {

    namespace {
        constexpr std::size_t RUN = 16;
        using SupportBox = std::array<Vec3, 2>;

        std::vector<SupportBox> support_boxes(const std::vector<std::array<Vec3, 3>>& triangles) {
            std::vector<SupportBox> boxes;
            if (triangles.size() < RUN) {
                return boxes;
            }
            boxes.reserve((triangles.size() + RUN - 1) / RUN);
            for (std::size_t start = 0; start < triangles.size(); start += RUN) {
                Vec3 lo = triangles[start][0], hi = lo;
                bool valid = true;
                for (std::size_t i = start; i < std::min(start + RUN, triangles.size()); ++i) {
                    for (Vec3 p : triangles[i]) {
                        valid = valid && std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
                        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                    }
                }
                if (!valid) {
                    const Real inf = std::numeric_limits<Real>::infinity();
                    lo = {-inf, -inf, -inf};
                    hi = {inf, inf, inf};
                }
                boxes.push_back({lo, hi});
            }
            return boxes;
        }
    }  // namespace

    void LightMaps::index_cost(ReadStats& stats) const {
        stats.index_vertices += support_boxes_.empty() ? 0 : 3 * opaque_support_.size();
        stats.index_boxes += support_boxes_.size();
        stats.index_bytes += support_boxes_.capacity() * sizeof(SupportBox) + sizeof(support_boxes_);
    }

    LightMaps::LightMaps(const Carrier& carrier, const std::vector<ReadLightMap>& maps, bool edge, int patch_split,
                         DirectOptions direct)
        : carrier_(carrier), maps_(static_cast<std::size_t>(carrier.count())),
          edges_(static_cast<std::size_t>(carrier.count())), mapped_(static_cast<std::size_t>(carrier.count()), 0),
          edge_ramp_(edge), patch_split_(std::max(0, patch_split)),
          pencil_base_(static_cast<std::size_t>(carrier.count()), 0), bins_(static_cast<std::size_t>(carrier.count())),
          direct_(direct) {
        direct_.lines = std::max(1, direct_.lines);
        // SHARE and MARCH read the edge of the pencil's map: its field is made for them too.
        const bool probes = direct_.form == DirectForm::SHARE || direct_.form == DirectForm::MARCH;
        std::size_t support_budget = 0;
        for (const ReadLightMap& m : maps) {
            if (m.cell >= 0 && m.cell < carrier.count() && m.map != nullptr) {
                maps_[static_cast<std::size_t>(m.cell)].push_back(m.map);
                if (edge_ramp_ && direct_.form == DirectForm::RAMP && !m.map->pencil.views.empty()) {
                    const auto& face = m.map->pencil.views.front();
                    support_budget = std::max(support_budget, static_cast<std::size_t>(face.width) * face.height);
                }
            }
        }
        for (int c = 0; c < carrier.count(); ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            const UnifiedCell& cell = carrier.cell(c);
            if (complete_support_ && cell.geometry.has_region() && !cell.abilities.has(Ability::EMPTY)) {
                const auto& mesh = cell.abilities.triangles;
                const auto room = support_budget - opaque_support_.size() - excluded_.size();
                if (!cell.abilities.has(Ability::LENDS_TRIANGLES) || !cell.abilities.has(Ability::PASSES_UNCHANGED) ||
                    (!mesh.empty() && room == 0)) {
                    complete_support_ = false;
                } else if (mesh.size() > room) {
                    Vec3 low = mesh.front().p[0], high = low;
                    for (const auto& t : mesh) {
                        if (t.cover_varies || t.cover != 1) {
                            complete_support_ = false;
                            break;
                        }
                        for (Vec3 p : t.p) {
                            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
                            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
                        }
                    }
                    if (complete_support_) {
                        const Vec3 centre = cell.placement.to_world(0.5 * (low + high));
                        Real radius = 0;
                        for (const auto& t : mesh) {
                            for (Vec3 p : t.p) {
                                const Vec3 d = cell.placement.to_world(p) - centre;
                                radius = std::max(radius, std::hypot(d.x, d.y, d.z));
                            }
                        }
                        excluded_.push_back({centre, radius});
                    }
                } else {
                    for (const auto& t : cell.abilities.triangles) {
                        if (t.cover_varies || t.cover != 1) {
                            complete_support_ = false;
                            break;
                        }
                        opaque_support_.push_back({cell.placement.to_world(t.p[0]), cell.placement.to_world(t.p[1]),
                                                   cell.placement.to_world(t.p[2])});
                    }
                }
            }
            // A source with a REST (the part of an emitter that is no pencil: `emit_rest`, `rest_power`) has light the
            // maps do not carry, and no connection could be made for the rest alone: every light of a source is
            // taken once, so such a cell is not mapped; its connection is the cell's own `toward` (the whole source).
            const bool has_rest =
                static_cast<bool>(cell.source.emit_rest) &&
                (cell.source.rest_power.x > 0.0 || cell.source.rest_power.y > 0.0 || cell.source.rest_power.z > 0.0);
            if (has_rest || cell.source.pencils.empty() || maps_[i].size() != cell.source.pencils.size()) {
                continue;
            }
            bool shapes = true;
            for (std::size_t k = 0; k < maps_[i].size(); ++k) {
                const PencilMap& map = *maps_[i][k];
                const bool parallel = cell.source.pencils[k].shape == SourcePencil::Shape::PARALLEL;
                shapes = shapes && !map.pencil.views.empty() &&
                         (map.pencil.views.front().kind == PencilKind::PARALLEL) == parallel;
            }
            if (shapes) {
                mapped_[i] = 1;
                cells_.push_back(c);
                // The edge field of each PARALLEL map whose pencil declares a width: for every lattice
                // cell the offset to the nearest cell that has a 4-neighbour with another first
                // meeting (the change of lit and shadow for a receiver in it), by two passes of the
                // 8-point sequential distance transform, made once a map.
                edges_[i].resize(maps_[i].size());
                for (std::size_t k = 0; (edge || patch_split_ > 0 || probes) && k < maps_[i].size(); ++k) {
                    const PencilMap& map = *maps_[i][k];
                    const SourcePencil& sp = cell.source.pencils[k];
                    const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
                    if (!(parallel ? sp.width > 0.0 : sp.spacing > 0.0)) {
                        continue;
                    }
                    edges_[i][k].resize(map.pencil.views.size());
                    for (std::size_t vw = 0; vw < map.pencil.views.size(); ++vw) {
                        EdgeField& f = edges_[i][k][vw];
                        const PencilView& v = map.pencil.views[vw];
                        f.width = v.width;
                        f.height = v.height;
                        const int w = f.width, h = f.height;
                        // The distance field holds offsets in 16 bits: a lattice wider than that cannot be held.
                        if (w >= 16000 || h >= 16000) {
                            throw std::invalid_argument("light map: a lattice side of 16000 or more");
                        }
                        const std::size_t n = static_cast<std::size_t>(w) * h;
                        const std::int16_t far = 16000;
                        f.dx.assign(n, far);
                        f.dy.assign(n, far);
                        f.partner.assign(n, -1);
                        const auto changes = [&](int x, int y, int ox, int oy) {
                            return surface_changes(v, map.at(vw, x, y), x, y, map.at(vw, ox, oy), ox, oy);
                        };
                        for (int y = 0; y < h; ++y) {
                            for (int x = 0; x < w; ++x) {
                                const int nx[4] = {x - 1, x + 1, x, x}, ny[4] = {y, y, y - 1, y + 1};
                                for (int q = 0; q < 4; ++q) {
                                    if (nx[q] < 0 || nx[q] >= w || ny[q] < 0 || ny[q] >= h) {
                                        continue;
                                    }
                                    if (changes(x, y, nx[q], ny[q])) {
                                        const std::size_t at = static_cast<std::size_t>(y) * w + x;
                                        f.dx[at] = 0;
                                        f.dy[at] = 0;
                                        f.partner[at] = ny[q] * w + nx[q];
                                        break;
                                    }
                                }
                            }
                        }
                        const auto relax = [&](int x, int y, int ox, int oy) {
                            const int sx = x + ox, sy = y + oy;
                            if (sx < 0 || sx >= w || sy < 0 || sy >= h) {
                                return;
                            }
                            const std::size_t from = static_cast<std::size_t>(sy) * w + sx;
                            if (f.dx[from] == far) {
                                return;
                            }
                            const int cx = f.dx[from] + ox, cy = f.dy[from] + oy;
                            const std::size_t at = static_cast<std::size_t>(y) * w + x;
                            const long mine = f.dx[at] == far ? std::numeric_limits<long>::max()
                                                              : static_cast<long>(f.dx[at]) * f.dx[at] +
                                                                    static_cast<long>(f.dy[at]) * f.dy[at];
                            if (static_cast<long>(cx) * cx + static_cast<long>(cy) * cy < mine) {
                                f.dx[at] = static_cast<std::int16_t>(cx);
                                f.dy[at] = static_cast<std::int16_t>(cy);
                                f.partner[at] = f.partner[from];
                            }
                        };
                        for (int y = 0; y < h; ++y) {
                            for (int x = 0; x < w; ++x) {
                                relax(x, y, -1, 0);
                                relax(x, y, 0, -1);
                                relax(x, y, -1, -1);
                                relax(x, y, 1, -1);
                            }
                            for (int x = w - 1; x >= 0; --x) {
                                relax(x, y, 1, 0);
                            }
                        }
                        for (int y = h - 1; y >= 0; --y) {
                            for (int x = w - 1; x >= 0; --x) {
                                relax(x, y, 1, 0);
                                relax(x, y, 0, 1);
                                relax(x, y, -1, 1);
                                relax(x, y, 1, 1);
                            }
                            for (int x = 0; x < w; ++x) {
                                relax(x, y, -1, 0);
                            }
                        }
                    }
                }
                make_bins(cell, bins_[i]);
            }
        }
        if (complete_support_ && edge_ramp_ && direct_.form == DirectForm::RAMP && opaque_support_.size() >= RUN) {
            const auto reachable = [&](int c) {
                const auto i = static_cast<std::size_t>(c);
                const auto& pencils = carrier.cell(c).source.pencils;
                for (std::size_t k = 0; k < bins_[i].size(); ++k) {
                    if (!bins_[i][k].shaped || pencils[k].shape != SourcePencil::Shape::HEMISPHERE) {
                        continue;
                    }
                    const auto& face = maps_[i][k]->pencil.views.front();
                    if (opaque_support_.size() + excluded_.size() <=
                        static_cast<std::size_t>(face.width) * face.height) {
                        return true;
                    }
                }
                return false;
            };
            if (std::any_of(cells_.begin(), cells_.end(), reachable)) {
                support_boxes_ = support_boxes(opaque_support_);
            }
        }
        if (patch_split_ > 0) {
            triangle_of_.resize(static_cast<std::size_t>(carrier.count()));
            for (int c = 0; c < carrier.count(); ++c) {
                if (!carrier.cell(c).abilities.has(Ability::LENDS_TRIANGLES)) {
                    continue;
                }
                const auto& triangles = carrier.cell(c).abilities.triangles;
                for (std::size_t q = 0; q < triangles.size(); ++q) {
                    triangle_of_[static_cast<std::size_t>(c)][triangles[q].key] = static_cast<int>(q);
                }
            }
            for (const int c : cells_) {
                pencil_base_[static_cast<std::size_t>(c)] = pencil_total_;
                pencil_total_ += carrier.cell(c).source.pencils.size();
            }
            shards_ = std::make_unique<PatchShard[]>(PATCH_SHARDS);
        }
    }

    // ------------------------------------------------------------------------------------------------
    // The direct term of an area lamp as a sum over the lamp's bins (header: DirectForm).
    // ------------------------------------------------------------------------------------------------

    namespace {

        // The share of a triangle's area where the linear function with the values f0, f1, f2 at its
        // corners is positive (exact).
        Real positive_fraction(Real f0, Real f1, Real f2) {
            Real v[3] = {f0, f1, f2};
            std::sort(v, v + 3, [](Real p, Real q) { return p > q; });
            const Real a = v[0], b = v[1], c = v[2];
            if (!(a > 0.0)) {
                return 0.0;
            }
            if (c >= 0.0) {
                return 1.0;
            }
            if (b <= 0.0) {
                return a * a / ((a - b) * (a - c));
            }
            return 1.0 - c * c / ((a - c) * (b - c));
        }

        // A transmittance that is 0 or 1 in all three channels (an opaque answer).
        bool is_hard(const Colour& t) {
            return t.x == t.y && t.y == t.z && (t.x == 0.0 || t.x == 1.0);
        }

        void add_lookup(ReadStats* stats, const PencilLookupCounts& counts) {
            stats->map_asked += counts.asked;
            stats->map_seen += counts.seen;
            stats->map_hidden += counts.hidden;
            stats->map_unsure += counts.unsure;
            stats->map_reasons.resize(UNSURE_KINDS, 0);
            for (int q = 0; q < UNSURE_KINDS; ++q) {
                stats->map_reasons[static_cast<std::size_t>(q)] += counts.by_reason[q];
            }
        }

    }  // namespace

    const char* direct_form_name(DirectForm form) {
        switch (form) {
            case DirectForm::POINT:
                return "point";
            case DirectForm::RAMP:
                return "ramp";
            case DirectForm::SHARE:
                return "share";
            case DirectForm::MARCH:
                return "march";
            case DirectForm::LINES:
                return "lines";
        }
        return "ramp";
    }

    bool direct_form_from_name(const std::string& name, DirectForm* form) {
        for (const DirectForm f :
             {DirectForm::POINT, DirectForm::RAMP, DirectForm::SHARE, DirectForm::MARCH, DirectForm::LINES}) {
            if (name == direct_form_name(f)) {
                *form = f;
                return true;
            }
        }
        return false;
    }

    // The bins of a cell's pencils. An emitter group's pencils are the centres of the p^2 congruent
    // triangles of its piece's edge subdivision, in the generator's order: for i, for j with i + j < p,
    // the triangle "up" (i, j) (corners (i, j), (i + 1, j), (i, j + 1) in the lattice of the piece's
    // edge vectors divided by p) and, when i + j + 1 < p, the triangle "down" (i, j) (corners
    // (i + 1, j), (i, j + 1), (i + 1, j + 1)). Two triangles share an edge when they are up (i, j) and
    // down (i, j), down (i, j - 1) or down (i - 1, j). The lattice's vectors are read from the centres
    // of up (0, 0), up (1, 0), up (0, 1) (the centre of up (i, j) is the corner (i, j) plus a third of
    // each vector). A group whose count is not p^2 has bins with no triangle and no neighbour.
    void LightMaps::make_bins(const UnifiedCell& cell, std::vector<Bin>& out) {
        const std::vector<SourcePencil>& pencils = cell.source.pencils;
        out.assign(pencils.size(), Bin{});
        for (std::size_t gi = 0; gi < cell.source.emitter_groups.size(); ++gi) {
            const EmitterGroup& g = cell.source.emitter_groups[gi];
            if (g.count == 0 || g.first + g.count > pencils.size()) {
                continue;
            }
            for (std::size_t q = 0; q < g.count; ++q) {
                out[g.first + q].group = static_cast<int>(gi);
            }
            const int n = static_cast<int>(g.count);
            const int p = static_cast<int>(std::lround(std::sqrt(static_cast<Real>(n))));
            if (p < 1 || p * p != n) {
                continue;
            }
            std::vector<int> up(static_cast<std::size_t>(p) * p, -1), down(static_cast<std::size_t>(p) * p, -1);
            int next = 0;
            for (int i = 0; i < p; ++i) {
                for (int j = 0; i + j < p; ++j) {
                    up[static_cast<std::size_t>(i) * p + j] = next++;
                    if (i + j + 1 < p) {
                        down[static_cast<std::size_t>(i) * p + j] = next++;
                    }
                }
            }
            if (p == 1 && g.points) {
                const auto split = g.points(2);
                if (split.size() == 4) {
                    const Vec3 u = cell.placement.to_world_direction(2 * (split[3].origin - split[0].origin));
                    const Vec3 w = cell.placement.to_world_direction(2 * (split[2].origin - split[0].origin));
                    const Vec3 base = cell.placement.to_world(pencils[g.first].origin) - (1.0 / 3.0) * (u + w);
                    out[g.first].vertex = {base, base + u, base + w};
                    out[g.first].shaped = length(cross(u, w)) > 0;
                }
            }
            if (next != n || p < 2) {
                continue;
            }
            const auto world = [&](int local) {
                return cell.placement.to_world(pencils[g.first + static_cast<std::size_t>(local)].origin);
            };
            const Vec3 o00 = world(up[0]);
            const Vec3 u = world(up[static_cast<std::size_t>(p)]) - o00;
            const Vec3 w = world(up[1]) - o00;
            const Vec3 p0 = o00 - (1.0 / 3.0) * (u + w);
            const auto corner = [&](int i, int j) { return p0 + static_cast<Real>(i) * u + static_cast<Real>(j) * w; };
            const auto link = [&](int a, int b) {
                Bin& A = out[g.first + static_cast<std::size_t>(a)];
                Bin& B = out[g.first + static_cast<std::size_t>(b)];
                for (int& slot : A.neighbour) {
                    if (slot < 0) {
                        slot = static_cast<int>(g.first) + b;
                        break;
                    }
                }
                for (int& slot : B.neighbour) {
                    if (slot < 0) {
                        slot = static_cast<int>(g.first) + a;
                        break;
                    }
                }
            };
            for (int i = 0; i < p; ++i) {
                for (int j = 0; i + j < p; ++j) {
                    const int a = up[static_cast<std::size_t>(i) * p + j];
                    Bin& A = out[g.first + static_cast<std::size_t>(a)];
                    A.shaped = true;
                    A.vertex = {corner(i, j), corner(i + 1, j), corner(i, j + 1)};
                    if (i + j + 1 < p) {
                        const int d = down[static_cast<std::size_t>(i) * p + j];
                        Bin& D = out[g.first + static_cast<std::size_t>(d)];
                        D.shaped = true;
                        D.vertex = {corner(i + 1, j), corner(i, j + 1), corner(i + 1, j + 1)};
                        link(a, d);
                    }
                    if (j >= 1) {
                        link(a, down[static_cast<std::size_t>(i) * p + (j - 1)]);
                    }
                    if (i >= 1) {
                        link(a, down[static_cast<std::size_t>(i - 1) * p + j]);
                    }
                }
            }
        }
    }

    namespace {

        // The ramp of a PARALLEL pencil, the edge ONE object found the same from both sides. A lattice
        // cell is lit for the point when what its line first meets is not nearer than the point (within
        // a rounding tolerance), shadow when nearer (a blocker). The edge is the boundary between a lit
        // cell and a shadowed cell, half way between their centres; the point's position in the lattice
        // (fi, fj, the cell centres at the integers) gives the signed distance t to the nearest such
        // boundary (positive on the lit side), and the blocker is the SHADOWED cell's meeting (it is
        // what casts the edge), used by both sides for the span (depth - blocker) x width. The share
        // is clamp(1/2 + t / span, 0, 1) on both sides, antisymmetric about the edge, so across an edge
        // the mean share equals the hard visibility's. `nearest` (the distance transform of the cells
        // whose first meeting differs, in cells) only bounds where to look.
        Real ramp_by_edge(const PencilMap& map, std::size_t vw, Real fi, Real fj, Real depth, Real cell_size,
                          Real width, Real nearest, bool point_lit, int w, int h, Vec3 xw, Vec3 normal) {
            const PencilView& pv = map.pencil.views[vw];
            // The distance along the line of cell (x, y) to the receiver's PLANE (through the point,
            // with its normal): a cell whose first meeting is nearer than that is a blocker; the
            // receiver's own surface, tilted against the lines, is nearer in some cells and farther
            // in others and is not. Without a usable normal the plane is the point's depth.
            const Real across_normal = dot(pv.forward, normal);
            const bool planar = std::abs(across_normal) > numerics().edge_normal_usable;
            const auto plane_depth = [&](int x, int y) -> Real {
                if (!planar) {
                    return depth;
                }
                const Vec3 start = pv.start(x, y);
                return dot(xw - start, normal) / across_normal;
            };
            const Real tol = numerics().edge_depth_tolerance * std::max<Real>(1.0, std::abs(depth));
            const Real reach = 0.5 * depth * width;
            if ((nearest - 1.5) * cell_size >= reach) {
                return -1.0;
            }
            const int i = static_cast<int>(std::floor(fi + 0.5)), j = static_cast<int>(std::floor(fj + 0.5));
            const int limit = static_cast<int>(std::ceil(reach / cell_size)) + 2;
            // The point's own cell must hold the state the point has (an unsure cell resolved by a
            // line against the map's meeting is not one continuous surface with its neighbours).
            if (i < 0 || i >= w || j < 0 || j >= h ||
                (map.at(vw, i, j).distance >= plane_depth(i, j) - tol) != point_lit) {
                return -1.0;
            }
            const auto lit_for = [&](int x, int y) { return map.at(vw, x, y).distance >= plane_depth(x, y) - tol; };
            Real best = std::numeric_limits<Real>::infinity(), best_blocker = 0.0;
            bool best_lit_side = true;
            for (int r = 0; r <= limit; ++r) {
                if (static_cast<Real>(r) - 1.5 > best) {
                    break;
                }
                for (int oy = -r; oy <= r; ++oy) {
                    const int y = j + oy;
                    if (y < 0 || y >= h) {
                        continue;
                    }
                    const bool edge_row = oy == -r || oy == r;
                    for (int ox = -r; ox <= r; ox += (edge_row || r == 0) ? 1 : 2 * r) {
                        const int x = i + ox;
                        if (x < 0 || x >= w) {
                            continue;
                        }
                        const bool here = lit_for(x, y);
                        // The boundary with the right neighbour (vertical, at x + 1/2) and with the
                        // lower one (horizontal, at y + 1/2).
                        for (int side = 0; side < 2; ++side) {
                            const int nx = x + (side == 0 ? 1 : 0), ny = y + (side == 1 ? 1 : 0);
                            if (nx >= w || ny >= h) {
                                continue;
                            }
                            const bool other = lit_for(nx, ny);
                            if (other == here) {
                                continue;
                            }
                            // The distance from the point to the boundary's segment.
                            const Real bx = side == 0 ? x + 0.5 : x, by = side == 0 ? y : y + 0.5;
                            Real d1, d2;
                            if (side == 0) {
                                d1 = std::abs(fi - bx);
                                d2 = std::max<Real>(0.0, std::abs(fj - by) - 0.5);
                            } else {
                                d1 = std::abs(fj - by);
                                d2 = std::max<Real>(0.0, std::abs(fi - bx) - 0.5);
                            }
                            const Real dist = std::sqrt(d1 * d1 + d2 * d2);
                            if (dist < best) {
                                best = dist;
                                const int sx = here ? nx : x, sy = here ? ny : y;
                                best_blocker = plane_depth(sx, sy) - map.at(vw, sx, sy).distance;
                                // Which side of this boundary the point is on: the side of its own cell.
                                best_lit_side = point_lit;
                            }
                        }
                    }
                }
            }
            if (!std::isfinite(best)) {
                return -1.0;
            }
            const Real span = best_blocker * width;
            const Real away = best * cell_size;
            if (!(span > 0.0) || away >= 0.5 * span) {
                return -1.0;
            }
            return std::clamp<Real>(0.5 + (best_lit_side ? away : -away) / span, 0.0, 1.0);
        }

    }  // namespace

    // The share of the pencil's directions that see the point (1 lit, 0 shadow): the pencil's node
    // stands for a width of directions, and turning the direction by delta moves a shadow's edge on
    // the receiver by d_b delta (d_b the blocker's distance from the point), so a point at the signed
    // distance t from the edge (across it, lit side positive, in the lattice plane where the map
    // cells are) sees the share clamp(1/2 + t / (d_b width), 0, 1) of the node. The edge and the
    // blocker's depth are the map's: the nearest cell whose first meeting changes (the field of the
    // constructor), and its depth. Where no change is within the ramp, or the nearest change is not a
    // blocker of this point, the map's own answer.
    Real LightMaps::ramp(const std::vector<EdgeField>& fields, const PencilMap& map, const SourcePencil& sp, Vec3 xw,
                         Real t, Vec3 normal) const {
        // The view that holds the point, its lattice cell, the point's distance along its line and
        // the length of one lattice cell in the units the width is given in: PARALLEL across the
        // lines (the width an angle, the blocker's depth multiplies it); a point's cube in angle at
        // the cell (the width a length on the emitter; the shift of the angular position of the
        // blocker's edge against the point's is spacing x (1 / d_b - 1 / d_x)).
        const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
        std::size_t vw = fields.size();
        int i = 0, j = 0;
        Real depth = 0.0, cell_size = 0.0;
        for (std::size_t k = 0; k < fields.size() && vw == fields.size(); ++k) {
            const PencilView& v = map.pencil.views[k];
            if (parallel) {
                const Vec3 foot = xw - dot(xw - v.origin, v.forward) * v.forward - v.origin;
                const Real a = dot(foot, v.ax) / dot(v.ax, v.ax), b = dot(foot, v.ay) / dot(v.ay, v.ay);
                i = static_cast<int>(std::floor(v.index_i(a) + 0.5));
                j = static_cast<int>(std::floor(v.index_j(b) + 0.5));
                depth = dot(xw - v.origin, v.forward);
                cell_size = v.step_a() * length(v.ax);
            } else {
                const Vec3 d = xw - v.origin;
                const Real f = dot(d, v.forward);
                if (!(f > 0.0)) {
                    continue;
                }
                const Real a = dot(d, v.ax) / (f * dot(v.ax, v.ax)), b = dot(d, v.ay) / (f * dot(v.ay, v.ay));
                if (!v.in_face(a, b)) {
                    continue;
                }
                i = static_cast<int>(std::floor(v.index_i(a) + 0.5));
                j = static_cast<int>(std::floor(v.index_j(b) + 0.5));
                depth = length(d);
                // The angle one lattice cell spans at the point: its tangent-plane length over
                // 1 + the squared tangent-plane distance of the point.
                const Real ua = a * length(v.ax), ub = b * length(v.ay);
                cell_size = v.step_a() * length(v.ax) / (1.0 + ua * ua + ub * ub);
            }
            if (i >= 0 && i < v.width && j >= 0 && j < v.height) {
                vw = k;
            }
        }
        if (vw == fields.size()) {
            return t;
        }
        const EdgeField& f = fields[vw];
        if (parallel) {
            const PencilView& pv = map.pencil.views[vw];
            const Vec3 foot = xw - dot(xw - pv.origin, pv.forward) * pv.forward - pv.origin;
            const Real fi = pv.index_i(dot(foot, pv.ax) / dot(pv.ax, pv.ax));
            const Real fj = pv.index_j(dot(foot, pv.ay) / dot(pv.ay, pv.ay));
            const std::size_t at0 = static_cast<std::size_t>(j) * f.width + i;
            if (f.partner[at0] < 0) {
                return t;
            }
            const Real nearest =
                std::sqrt(static_cast<Real>(f.dx[at0]) * f.dx[at0] + static_cast<Real>(f.dy[at0]) * f.dy[at0]);
            const Real share = ramp_by_edge(map, vw, fi, fj, depth, cell_size, sp.width, nearest, t > 0.5, f.width,
                                            f.height, xw, normal);
            return share < 0.0 ? t : share;
        }
        const std::size_t at = static_cast<std::size_t>(j) * f.width + i;
        if (f.partner[at] < 0) {
            return t;
        }
        const Real tol = numerics().edge_depth_tolerance * std::max<Real>(1.0, std::abs(depth));
        const PencilHit& own = map.at(vw, i, j);
        const PencilView& view = map.pencil.views[vw];
        // The cell across the nearest change: the nearest source cell itself when its first
        // meeting differs from this cell's, else its partner.
        const int sx = i + f.dx[at], sy = j + f.dy[at];
        const PencilHit& at_src = map.at(vw, sx, sy);
        const bool src_differs = surface_changes(view, own, i, j, at_src, sx, sy);
        const PencilHit& across = src_differs ? at_src : map.at(vw, f.partner[at] % f.width, f.partner[at] / f.width);
        const Real cells = std::sqrt(static_cast<Real>(f.dx[at]) * f.dx[at] + static_cast<Real>(f.dy[at]) * f.dy[at]) +
                           (src_differs ? Real(-0.5) : Real(0.5));
        const Real away = std::max<Real>(0.0, cells) * cell_size;
        // The blocker: for a lit point the nearer first meeting across the change, for a shadowed
        // point its own cell's first meeting (the change must then be to a cell that is lit for it).
        const bool across_lit = across.distance >= depth - tol;
        Real blocker;
        if (t > 0.5) {
            if (across_lit) {
                return t;
            }
            blocker = across.distance;
        } else {
            if (!across_lit || own.distance >= depth - tol) {
                return t;
            }
            blocker = own.distance;
        }
        // First order holds while the blocker is farther from the point's origin than the patch the
        // point stands for is wide (numerics().edge_first_order spacings): a blocker nearer than that moves
        // its edge by more than the linear law covers, and the map's hard edge is kept.
        if (!parallel && blocker < numerics().edge_first_order * sp.spacing) {
            return t;
        }
        const Real span = parallel ? (depth - blocker) * sp.width : sp.spacing * (1.0 / blocker - 1.0 / depth);
        if (!(span > 0.0) || away >= 0.5 * span) {
            return t;
        }
        const Real signed_t = t > 0.5 ? away : -away;
        return std::clamp<Real>(0.5 + signed_t / span, 0.0, 1.0);
    }

    Colour LightMaps::visibility(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                 PencilLookupCounts* counts, bool classify_only) const {
        const UnifiedCell& E = carrier_.cell(e);
        const SourcePencil& sp = carrier_.cell(s).source.pencils[k];
        const auto& pencil = *maps_[static_cast<std::size_t>(s)][k];
        Colour transmittance{};
        if (classify_only) {
            // An uncertain centre classifies the entire patch as MIXED even
            // if a line could resolve this one point. Do not fire that line.
            const PencilTriangleId own{e, a.visibility.key};
            const LookupResult hit = visible(pencil, carrier_, xw, &own);
            ++counts->asked;
            if (hit.sight == Sight::UNSURE) {
                ++counts->unsure;
                return {};
            }
            if (hit.sight == Sight::SEEN) {
                ++counts->seen;
                transmittance = {hit.factor, hit.factor, hit.factor};
            } else {
                ++counts->hidden;
            }
        } else {
            transmittance = visible_exact(pencil, carrier_, xw, e, key, counts, &a.visibility.key).transmittance;
        }
        const auto& field = edges_[static_cast<std::size_t>(s)];
        const auto& bins = bins_[static_cast<std::size_t>(s)];
        const bool ramped = direct_.form == DirectForm::RAMP || k >= bins.size() || bins[k].group < 0;
        if (edge_ramp_ && ramped && k < field.size() && !field[k].empty() && transmittance.x == transmittance.y &&
            transmittance.y == transmittance.z && (transmittance.x == 0.0 || transmittance.x == 1.0)) {
            const Real share = ramp(field[k], *maps_[static_cast<std::size_t>(s)][k], sp, xw, transmittance.x,
                                    E.placement.to_world_direction(a.visibility.geometric_normal));
            transmittance = {share, share, share};
        }
        return transmittance;
    }

    LightMaps::PatchState LightMaps::patch_state(int s, std::size_t k, int e, const Answer& a, Vec3 xw,
                                                 std::uint64_t key, ReadStats* stats) const {
        const auto& field = edges_[static_cast<std::size_t>(s)];
        if (k >= field.size() || field[k].empty()) {
            return PatchState::MIXED;
        }
        const UnifiedCell& E = carrier_.cell(e);
        if (!E.abilities.has(Ability::LENDS_TRIANGLES)) {
            return PatchState::MIXED;
        }
        const auto found = triangle_of_[static_cast<std::size_t>(e)].find(a.visibility.key);
        if (found == triangle_of_[static_cast<std::size_t>(e)].end()) {
            return PatchState::MIXED;
        }
        const LentTriangle& lt = E.abilities.triangles[static_cast<std::size_t>(found->second)];
        const Vec3 w0 = E.placement.to_world(lt.p[0]), w1 = E.placement.to_world(lt.p[1]),
                   w2 = E.placement.to_world(lt.p[2]);
        // The point's barycentric coordinates in the triangle, and the patch they fall in.
        const Vec3 e1 = w1 - w0, e2 = w2 - w0, d = xw - w0;
        const Real d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2), dd1 = dot(d, e1), dd2 = dot(d, e2);
        const Real det = d11 * d22 - d12 * d12;
        if (!(std::abs(det) > 0.0)) {
            return PatchState::MIXED;
        }
        const Real b1 = (d22 * dd1 - d12 * dd2) / det, b2 = (d11 * dd2 - d12 * dd1) / det;
        const int n = patch_split_;
        const Real u = b1 * n, v = b2 * n;
        const int i = std::clamp(static_cast<int>(std::floor(u)), 0, n - 1);
        const int j = std::clamp(static_cast<int>(std::floor(v)), 0, n - 1);
        const bool down = (u - i) + (v - j) > 1.0;
        const std::uint32_t tile = static_cast<std::uint32_t>((i * n + j) * 2 + (down ? 1 : 0));
        const PatchKey pk{e, a.visibility.key, tile};
        std::atomic<std::uint8_t>* states = nullptr;
        {
            PatchShard& shard = shards_[PatchKeyHash{}(pk) % PATCH_SHARDS];
            std::lock_guard<std::mutex> lock(shard.mutex);
            auto it = shard.tiles.find(pk);
            if (it == shard.tiles.end()) {
                std::unique_ptr<std::atomic<std::uint8_t>[]> made(new std::atomic<std::uint8_t>[pencil_total_]);
                for (std::size_t q = 0; q < pencil_total_; ++q) {
                    made[q].store(0, std::memory_order_relaxed);
                }
                it = shard.tiles.emplace(pk, std::move(made)).first;
            }
            states = it->second.get();
        }
        const std::size_t g = pencil_base_[static_cast<std::size_t>(s)] + k;
        const std::uint8_t known = states[g].load(std::memory_order_relaxed);
        if (known != 0) {
            return static_cast<PatchState>(known);
        }
        // The probes: the patch's corners, edge middles and centre, in the barycentric lattice.
        // Up: (i, j), (i + 1, j), (i, j + 1). Down: (i + 1, j + 1), (i, j + 1), (i + 1, j).
        Real pu[3], pv[3];
        if (!down) {
            pu[0] = i;
            pv[0] = j;
            pu[1] = i + 1.0;
            pv[1] = j;
            pu[2] = i;
            pv[2] = j + 1.0;
        } else {
            pu[0] = i + 1.0;
            pv[0] = j + 1.0;
            pu[1] = i;
            pv[1] = j + 1.0;
            pu[2] = i + 1.0;
            pv[2] = j;
        }
        std::array<Vec3, 7> probes;
        {
            std::array<Vec3, 3> corner;
            for (int q = 0; q < 3; ++q) {
                corner[q] = w0 + (pu[q] / n) * e1 + (pv[q] / n) * e2;
            }
            probes[0] = corner[0];
            probes[1] = corner[1];
            probes[2] = corner[2];
            probes[3] = 0.5 * (corner[0] + corner[1]);
            probes[4] = 0.5 * (corner[1] + corner[2]);
            probes[5] = 0.5 * (corner[2] + corner[0]);
            probes[6] = (1.0 / 3.0) * (corner[0] + corner[1] + corner[2]);
        }
        const PencilMap& map = *maps_[static_cast<std::size_t>(s)][k];
        const SourcePencil& sp = carrier_.cell(s).source.pencils[k];
        const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
        // ONE look-up, at the patch's centre (by the look-up and the ramp as a point is); the other
        // probes are read from the map's own cells (no look-up): the lattice cell of each probe holds
        // the same state against the plane of the receiver's triangle.
        PatchState state = PatchState::UNKNOWN;
        {
            PencilLookupCounts counts;
            const Colour t = visibility(s, k, e, a, probes[6], key, &counts, true);
            stats->map_asked += counts.asked;
            stats->map_seen += counts.seen;
            stats->map_hidden += counts.hidden;
            stats->patch_unsure += counts.unsure;
            ++stats->patch_probes;
            state = counts.unsure > 0                          ? PatchState::MIXED
                    : (t.x == 1.0 && t.y == 1.0 && t.z == 1.0) ? PatchState::LIT
                    : (t.x == 0.0 && t.y == 0.0 && t.z == 0.0) ? PatchState::SHADOW
                                                               : PatchState::MIXED;
        }
        std::size_t vw = map.pencil.views.size();
        Real fi[7], fj[7], depth_max = 0.0;
        if (state != PatchState::MIXED) {
            const Vec3 normal = normalize(cross(e1, e2));
            for (int q = 6; q >= 0 && state != PatchState::MIXED; --q) {
                bool placed = false;
                for (std::size_t w = 0; w < map.pencil.views.size() && !placed; ++w) {
                    if (q < 6 && w != vw) {
                        continue;
                    }
                    const PencilView& pv = map.pencil.views[w];
                    Real a_, b_, depth;
                    if (parallel) {
                        const Vec3 foot = probes[q] - dot(probes[q] - pv.origin, pv.forward) * pv.forward - pv.origin;
                        a_ = dot(foot, pv.ax) / dot(pv.ax, pv.ax);
                        b_ = dot(foot, pv.ay) / dot(pv.ay, pv.ay);
                        depth = dot(probes[q] - pv.origin, pv.forward);
                    } else {
                        const Vec3 dd = probes[q] - pv.origin;
                        const Real f = dot(dd, pv.forward);
                        if (!(f > 0.0)) {
                            continue;
                        }
                        a_ = dot(dd, pv.ax) / (f * dot(pv.ax, pv.ax));
                        b_ = dot(dd, pv.ay) / (f * dot(pv.ay, pv.ay));
                        depth = length(dd);
                    }
                    if (!pv.in_face(a_, b_)) {
                        continue;
                    }
                    vw = w;
                    fi[q] = pv.index_i(a_);
                    fj[q] = pv.index_j(b_);
                    depth_max = std::max(depth_max, depth);
                    placed = true;
                    if (q < 6) {
                        // The probe's cell against the plane of the receiver's triangle: the same
                        // state as the centre's.
                        const int ci = std::clamp(static_cast<int>(std::floor(fi[q] + 0.5)), 0, pv.width - 1);
                        const int cj = std::clamp(static_cast<int>(std::floor(fj[q] + 0.5)), 0, pv.height - 1);
                        const Vec3 start = parallel ? pv.start(ci, cj) : pv.origin;
                        const Vec3 along = parallel ? pv.forward : pv.direction(ci, cj);
                        const Real across_normal = dot(along, normal);
                        if (std::abs(across_normal) < numerics().edge_normal_usable) {
                            state = PatchState::MIXED;
                            break;
                        }
                        const Real plane_depth = dot(w0 - start, normal) / across_normal;
                        const Real tol = numerics().edge_depth_tolerance * std::max<Real>(1.0, std::abs(plane_depth));
                        const bool lit = map.at(w, ci, cj).distance >= plane_depth - tol;
                        if (lit != (state == PatchState::LIT)) {
                            state = PatchState::MIXED;
                        }
                    }
                }
                if (!placed) {
                    state = PatchState::MIXED;
                }
            }
        }
        if (state != PatchState::MIXED) {
            // No change of what the lines meet within the footprint, and beyond it the ramp's reach
            // and a cell and a half.
            const EdgeField& f = field[k][vw];
            const PencilView& pv = map.pencil.views[vw];
            Real ci = 0.0, cj = 0.0;
            for (int q = 0; q < 7; ++q) {
                ci += fi[q] / 7.0;
                cj += fj[q] / 7.0;
            }
            Real spread = 0.0;
            for (int q = 0; q < 7; ++q) {
                spread = std::max(spread, std::hypot(fi[q] - ci, fj[q] - cj));
            }
            const int ii = std::clamp(static_cast<int>(std::floor(ci + 0.5)), 0, f.width - 1);
            const int jj = std::clamp(static_cast<int>(std::floor(cj + 0.5)), 0, f.height - 1);
            const std::size_t at = static_cast<std::size_t>(jj) * f.width + ii;
            if (f.partner[at] >= 0) {
                const Real nearest =
                    std::sqrt(static_cast<Real>(f.dx[at]) * f.dx[at] + static_cast<Real>(f.dy[at]) * f.dy[at]);
                // The ramp's reach in cells: PARALLEL half of the blocker's gap x width (at most the
                // point's depth x width), a point's cube half of the spacing's angle at the nearest
                // blocker seen in the change.
                Real reach;
                const Real cell_size = pv.step_a() * length(pv.ax);
                if (parallel) {
                    reach = 0.5 * depth_max * sp.width / cell_size;
                } else {
                    const int sx = std::clamp(ii + f.dx[at], 0, f.width - 1),
                              sy = std::clamp(jj + f.dy[at], 0, f.height - 1);
                    const Real blocker =
                        std::min(map.at(vw, sx, sy).distance,
                                 map.at(vw, f.partner[at] % f.width, f.partner[at] / f.width).distance);
                    reach =
                        std::isfinite(blocker) && blocker > 0.0 ? 0.5 * sp.spacing / blocker * 3.0 / cell_size : 0.0;
                }
                if (!(nearest > spread + 1.5 + reach)) {
                    state = PatchState::MIXED;
                }
            }
        }
        if (state == PatchState::UNKNOWN) {
            state = PatchState::MIXED;
        }
        states[g].store(static_cast<std::uint8_t>(state), std::memory_order_relaxed);
        return state;
    }

    // The edge of the map of pencil k of cell s as the point xw sees it (see EdgeProbe). The cells of
    // the view that holds the point are lit for it when what their line first meets is not nearer than
    // the point's plane (the receiver's, through the point with its normal; the point's own distance
    // where the plane is not usable), shadow when nearer. The edge is the boundary between a lit and
    // a shadow cell, half way between their centres: the nearest piece of it is found by rings from the
    // point's cell, the boundary's pieces near it are fitted by a straight line (the staircase of the
    // cells averages out), and the signed distance from the point to that line, in cells, is turned to
    // an angle at the point (the cell's angular size along the line's normal). The shadow cell next to
    // the nearest piece gives the blocker's distance d_b, AT THE EDGE; nothing of the point's own depth
    // or the receiver's enters the edge or the blocker, so both sides of an edge find the same one.
    LightMaps::EdgeProbe LightMaps::probe_edge(int s, std::size_t k, Vec3 xw, Vec3 normal) const {
        EdgeProbe out;
        const UnifiedCell& S = carrier_.cell(s);
        const SourcePencil& sp = S.source.pencils[k];
        const auto& fields = edges_[static_cast<std::size_t>(s)];
        if (k >= fields.size() || fields[k].empty() || !(sp.spacing > 0.0)) {
            return out;
        }
        const PencilMap& map = *maps_[static_cast<std::size_t>(s)][k];
        const Bin& bin = bins_[static_cast<std::size_t>(s)][k];
        const Numerics& num = numerics();
        const Real first = num.edge_first_order;
        const Real nearest_blocker = first * sp.spacing;
        if (!(nearest_blocker > 0.0)) {
            return out;
        }
        // The view that holds the point and its lattice coordinates.
        const std::size_t nv = map.pencil.views.size();
        std::size_t vw = nv;
        Real a = 0.0, b = 0.0;
        for (std::size_t q = 0; q < nv && vw == nv; ++q) {
            const PencilView& v = map.pencil.views[q];
            if (v.kind != PencilKind::PERSPECTIVE) {
                continue;
            }
            const Vec3 d = xw - v.origin;
            const Real f = dot(d, v.forward);
            if (!(f > 0.0)) {
                continue;
            }
            const Real qa = dot(d, v.ax) / (f * dot(v.ax, v.ax)), qb = dot(d, v.ay) / (f * dot(v.ay, v.ay));
            if (!v.in_face(qa, qb)) {
                continue;
            }
            const int i = static_cast<int>(std::floor(v.index_i(qa) + 0.5));
            const int j = static_cast<int>(std::floor(v.index_j(qb) + 0.5));
            if (i >= 0 && i < v.width && j >= 0 && j < v.height) {
                vw = q;
                a = qa;
                b = qb;
            }
        }
        if (vw == nv) {
            return out;
        }
        const PencilView& pv = map.pencil.views[vw];
        const EdgeField& f = fields[k][vw];
        const int w = pv.width, h = pv.height;
        const Real fi = pv.index_i(a), fj = pv.index_j(b);
        const int ci = std::clamp(static_cast<int>(std::floor(fi + 0.5)), 0, w - 1);
        const int cj = std::clamp(static_cast<int>(std::floor(fj + 0.5)), 0, h - 1);
        if (f.partner.empty() || f.partner[static_cast<std::size_t>(cj) * w + ci] < 0) {
            return out;
        }
        // The angular size of a step of the lattice in the direction (di, dj) of the index plane at the
        // point, and the unit vector of that angular displacement.
        const Vec3 direction = pv.forward + a * pv.ax + b * pv.ay;
        const Real direction_length = length(direction);
        const Vec3 unit = (1.0 / direction_length) * direction;
        const auto angular = [&](Real di, Real dj, Vec3* axis) -> Real {
            const Vec3 moved = (pv.step_a() * di) * pv.ax + (pv.step_b() * dj) * pv.ay;
            const Vec3 turned = moved - dot(moved, unit) * unit;
            const Real len = length(turned);
            if (axis != nullptr && len > 0.0) {
                *axis = (1.0 / len) * turned;
            }
            return len / direction_length;
        };
        const Real lambda_min = std::min(angular(1.0, 0.0, nullptr), angular(0.0, 1.0, nullptr));
        if (!(lambda_min > 0.0)) {
            return out;
        }
        // The half extent of the bin across (the farthest corner from its centre).
        const Vec3 centre = S.placement.to_world(sp.origin);
        Real extent = 0.5 * sp.spacing;
        if (bin.shaped) {
            extent = 0.0;
            for (const Vec3& vtx : bin.vertex) {
                extent = std::max(extent, length(vtx - centre));
            }
        }
        // The widest band any blocker the first-order law admits can have, in cells: a window of the
        // search. A change of any kind farther than it is no edge of this bin's.
        const int limit =
            std::min(static_cast<int>(std::ceil(extent / nearest_blocker / lambda_min)) + 2, std::max(w, h));
        const Real nearest = std::sqrt(static_cast<Real>(f.dx[static_cast<std::size_t>(cj) * w + ci]) *
                                           f.dx[static_cast<std::size_t>(cj) * w + ci] +
                                       static_cast<Real>(f.dy[static_cast<std::size_t>(cj) * w + ci]) *
                                           f.dy[static_cast<std::size_t>(cj) * w + ci]);
        if (nearest - 1.5 >= static_cast<Real>(limit)) {
            return out;
        }
        // Lit or shadow for the point.
        const Vec3 rel = xw - pv.origin;
        const Real depth_x = length(rel);
        const Real tol = numerics().edge_depth_tolerance * std::max<Real>(1.0, std::abs(depth_x));
        const Real rel_normal = dot(rel, normal);
        const auto plane_depth = [&](int x, int y) -> Real {
            const Real across_normal = dot(pv.direction(x, y), normal);
            return std::abs(across_normal) > num.edge_normal_usable ? rel_normal / across_normal : depth_x;
        };
        const auto lit_for = [&](int x, int y) { return map.at(vw, x, y).distance >= plane_depth(x, y) - tol; };
        // The nearest boundary piece: the pair of its lit and its shadow cell, and its nearest point.
        Real best = std::numeric_limits<Real>::infinity(), px = 0.0, py = 0.0;
        int lit_x = 0, lit_y = 0, dark_x = 0, dark_y = 0;
        for (int r = 0; r <= limit; ++r) {
            if (static_cast<Real>(r) - 1.5 > best) {
                break;
            }
            for (int oy = -r; oy <= r; ++oy) {
                const int y = cj + oy;
                if (y < 0 || y >= h) {
                    continue;
                }
                const bool edge_row = oy == -r || oy == r;
                for (int ox = -r; ox <= r; ox += (edge_row || r == 0) ? 1 : 2 * r) {
                    const int x = ci + ox;
                    if (x < 0 || x >= w) {
                        continue;
                    }
                    const bool here = lit_for(x, y);
                    for (int side = 0; side < 2; ++side) {
                        const int nx = x + (side == 0 ? 1 : 0), ny = y + (side == 1 ? 1 : 0);
                        if (nx >= w || ny >= h || lit_for(nx, ny) == here) {
                            continue;
                        }
                        // The nearest point of the boundary's piece (a unit segment half way between
                        // the two cells' centres) to the point (fi, fj).
                        const Real qx = side == 0 ? x + 0.5 : std::clamp<Real>(fi, x - 0.5, x + 0.5);
                        const Real qy = side == 0 ? std::clamp<Real>(fj, y - 0.5, y + 0.5) : y + 0.5;
                        const Real dist = std::hypot(fi - qx, fj - qy);
                        if (dist < best) {
                            best = dist;
                            px = qx;
                            py = qy;
                            lit_x = here ? x : nx;
                            lit_y = here ? y : ny;
                            dark_x = here ? nx : x;
                            dark_y = here ? ny : y;
                        }
                    }
                }
            }
        }
        if (!std::isfinite(best)) {
            return out;
        }
        // The straight line through the boundary pieces near the nearest one (total least squares of
        // their middles), its normal turned toward the lit cell; else the nearest piece's own axis.
        const Real axis_i = static_cast<Real>(lit_x - dark_x), axis_j = static_cast<Real>(lit_y - dark_y);
        Real ni = axis_i, nj = axis_j;
        Real across = (fi - 0.5 * (lit_x + dark_x)) * axis_i + (fj - 0.5 * (lit_y + dark_y)) * axis_j;
        {
            const int x_lo = std::max(0, static_cast<int>(std::floor(px - num.edge_fit_radius)) - 1);
            const int x_hi = std::min(w - 1, static_cast<int>(std::ceil(px + num.edge_fit_radius)) + 1);
            const int y_lo = std::max(0, static_cast<int>(std::floor(py - num.edge_fit_radius)) - 1);
            const int y_hi = std::min(h - 1, static_cast<int>(std::ceil(py + num.edge_fit_radius)) + 1);
            const auto each_piece = [&](const auto& visit) {
                for (int y = y_lo; y <= y_hi; ++y) {
                    for (int x = x_lo; x <= x_hi; ++x) {
                        const bool here = lit_for(x, y);
                        if (x + 1 < w && lit_for(x + 1, y) != here &&
                            std::hypot(x + 0.5 - px, static_cast<Real>(y) - py) <= num.edge_fit_radius) {
                            visit(x + 0.5, static_cast<Real>(y));
                        }
                        if (y + 1 < h && lit_for(x, y + 1) != here &&
                            std::hypot(static_cast<Real>(x) - px, y + 0.5 - py) <= num.edge_fit_radius) {
                            visit(static_cast<Real>(x), y + 0.5);
                        }
                    }
                }
            };
            long count = 0;
            Real sum_i = 0.0, sum_j = 0.0;
            each_piece([&](Real mi, Real mj) {
                ++count;
                sum_i += mi;
                sum_j += mj;
            });
            if (count >= 3) {
                const Real mean_i = sum_i / static_cast<Real>(count), mean_j = sum_j / static_cast<Real>(count);
                Real sii = 0.0, sij = 0.0, sjj = 0.0;
                each_piece([&](Real mi, Real mj) {
                    sii += (mi - mean_i) * (mi - mean_i);
                    sij += (mi - mean_i) * (mj - mean_j);
                    sjj += (mj - mean_j) * (mj - mean_j);
                });
                sii /= static_cast<Real>(count);
                sij /= static_cast<Real>(count);
                sjj /= static_cast<Real>(count);
                const Real spread = 0.5 * (sii + sjj) + std::hypot(0.5 * (sii - sjj), sij);
                const Real turn = 0.5 * std::atan2(2.0 * sij, sii - sjj);
                Real fit_i = -std::sin(turn), fit_j = std::cos(turn);
                const Real axis_length = std::hypot(axis_i, axis_j);
                if (dot(Vec2{fit_i, fit_j}, Vec2{axis_i, axis_j}) < 0.0) {
                    fit_i = -fit_i;
                    fit_j = -fit_j;
                }
                if (spread >= num.edge_fit_spread &&
                    dot(Vec2{fit_i, fit_j}, Vec2{axis_i, axis_j}) >= num.edge_fit_agree * axis_length) {
                    ni = fit_i;
                    nj = fit_j;
                    across = (fi - mean_i) * fit_i + (fj - mean_j) * fit_j;
                }
            }
        }
        // (the axis of a pair of neighbouring cells and the fitted normal are unit vectors)
        // THE EDGE'S IMAGE. The lattice index (i, j) goes to the angular displacement at the point by the
        // linear map J = [ja jb] (ja, jb the angular vectors of one step along i and along j, in the plane
        // across the point's direction). A tangent t of the edge in the index plane goes to J t; the
        // edge's NORMAL does not go to J n (a map that is not a similarity bends angles) but to the
        // inverse transpose, n' = J (J^T J)^{-1} n, the vector of the angular plane with J^T n' = n. Then
        //     n' . (J t) = (J^T n') . t = n . t = 0,
        // so n' is perpendicular to the image of the edge. The edge in the angular plane is the line
        // n' . phi = const; the signed distance of the point (phi = 0) from it is across / |n'| (the
        // distance across the lattice's cells, `across`, is n . (point - edge) in the index plane), and
        // the unit normal in the angular plane, lit side positive, is lit_ward = n' / |n'|. With J a
        // similarity of scale lambda, |n'| = 1 / lambda and this is across x lambda along J n.
        const Vec3 step_i = pv.step_a() * pv.ax, step_j = pv.step_b() * pv.ay;
        const Vec3 ja = (1.0 / direction_length) * (step_i - dot(step_i, unit) * unit);
        const Vec3 jb = (1.0 / direction_length) * (step_j - dot(step_j, unit) * unit);
        const Real g_aa = dot(ja, ja), g_ab = dot(ja, jb), g_bb = dot(jb, jb);
        const Real gram = g_aa * g_bb - g_ab * g_ab;
        const Real blocker = map.at(vw, dark_x, dark_y).distance;
        out.kind = EdgeProbe::Kind::UNDECIDED;
        if (!(gram > 0.0)) {
            return out;
        }
        const Vec3 image = (g_bb * ni - g_ab * nj) / gram * ja + (g_aa * nj - g_ab * ni) / gram * jb;
        const Real image_length = length(image);
        if (!(image_length > 0.0)) {
            return out;
        }
        const Vec3 lit_ward = (1.0 / image_length) * image;
        const Real lambda = 1.0 / image_length;
        if (!(lambda > 0.0) || !std::isfinite(blocker) || blocker < nearest_blocker || !(depth_x - blocker > tol)) {
            return out;
        }
        out.theta = across * lambda;  // across / |n'|
        out.lit_ward = lit_ward;
        out.blocker = blocker;
        out.kappa = 1.0 / blocker - 1.0 / depth_x;
        // THE BAND: the lamp point moved across the bin moves the edge by up to kappa x extent in angle.
        // Where the point is inside it, the cells along the normal through the point must change state
        // once (one edge); a second change within the band is a second edge (a slit, a thin blocker),
        // and a band that leaves the view is one the view cannot say.
        const Real band = out.kappa * extent / lambda;
        if (std::abs(across) < band + 1.0) {
            const int reach = std::min(static_cast<int>(std::ceil(band)) + 1, 2 * limit + 2);
            int changes = 0;
            bool before = false;
            for (int q = -reach; q <= reach; ++q) {
                const int x = static_cast<int>(std::floor(fi + q * ni + 0.5));
                const int y = static_cast<int>(std::floor(fj + q * nj + 0.5));
                if (x < 0 || x >= w || y < 0 || y >= h) {
                    return out;
                }
                const bool state = lit_for(x, y);
                if (q > -reach && state != before) {
                    ++changes;
                }
                before = state;
            }
            if (changes > 1) {
                return out;
            }
        }
        out.kind = EdgeProbe::Kind::EDGE;
        return out;
    }

    Colour LightMaps::centre_transmittance(int s, std::size_t q, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                           ReadStats* stats, BinWork& work) const {
        if (work.have[q]) {
            return work.t[q];
        }
        Colour t{};
        const PatchState state = patch_split_ > 0 ? patch_state(s, q, e, a, xw, key, stats) : PatchState::UNKNOWN;
        if (state == PatchState::LIT) {
            t = {1.0, 1.0, 1.0};
        } else if (state != PatchState::SHADOW) {
            PencilLookupCounts counts;
            t = visibility(s, q, e, a, xw, key, &counts);
            add_lookup(stats, counts);
        }
        work.t[q] = t;
        work.have[q] = 1;
        return t;
    }

    // The m x m regular lines from the event's point to the bin's points (the centres of the m^2
    // congruent triangles of the bin's own edge subdivision, each the same area), each the general
    // path's transmittance of its segment as a connection takes it; the mean of them.
    Colour LightMaps::bin_lines(int s, std::size_t k, int e, Vec3 xw, std::uint64_t key, BinTally& tally) const {
        const Bin& bin = bins_[static_cast<std::size_t>(s)][k];
        if (!bin.shaped) {
            return {1.0, 1.0, 1.0};
        }
        const PencilMap& map = *maps_[static_cast<std::size_t>(s)][k];
        const int target_cell = map.origin_cell.empty() ? -1 : map.origin_cell.front();
        const int m = direct_.lines;
        const Vec3 e1 = bin.vertex[1] - bin.vertex[0], e2 = bin.vertex[2] - bin.vertex[0];
        Colour sum{};
        long count = 0;
        const auto send = [&](Real u, Real v) {
            const Vec3 target = bin.vertex[0] + (u / static_cast<Real>(m)) * e1 + (v / static_cast<Real>(m)) * e2;
            sum = sum + general_transmittance(carrier_, e, xw, target, target_cell, key);
            ++count;
        };
        for (int i = 0; i < m; ++i) {
            for (int j = 0; i + j < m; ++j) {
                send(i + 1.0 / 3.0, j + 1.0 / 3.0);
                if (i + j + 1 < m) {
                    send(i + 2.0 / 3.0, j + 2.0 / 3.0);
                }
            }
        }
        tally.lines += count;
        return (1.0 / static_cast<Real>(count)) * sum;
    }

    Colour LightMaps::bin_transmittance(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                        ReadStats* stats, BinWork& work, BinTally& tally) const {
        const Numerics& num = numerics();
        const UnifiedCell& S = carrier_.cell(s);
        const Bin& bin = bins_[static_cast<std::size_t>(s)][k];
        const Colour t0 = centre_transmittance(s, k, e, a, xw, key, stats, work);
        if (!is_hard(t0)) {
            return t0;
        }
        const bool seen0 = t0.x > 0.5;
        const Vec3 centre = S.placement.to_world(S.source.pencils[k].origin);
        const Vec3 normal = carrier_.cell(e).placement.to_world_direction(a.visibility.geometric_normal);
        // Whether a neighbouring bin's map disagrees with this one's about the point.
        const auto disagrees = [&]() {
            for (const int q : bin.neighbour) {
                if (q < 0) {
                    continue;
                }
                const Colour tq = centre_transmittance(s, static_cast<std::size_t>(q), e, a, xw, key, stats, work);
                if (is_hard(tq) && (tq.x > 0.5) != seen0) {
                    return true;
                }
            }
            return false;
        };
        // A bin resolved by lines, in every form alike (the form `lines` and the undecided bins of the
        // others): counted undecided, its lines counted, and cut when the share that arrives is
        // fractional. A bin with no triangle keeps its centre.
        const auto by_lines = [&]() -> Colour {
            if (!bin.shaped) {
                return t0;
            }
            ++tally.undecided;
            const Colour mean = bin_lines(s, k, e, xw, key, tally);
            if (mean.x > 0.0 && mean.x < 1.0) {
                ++tally.cut;
            }
            return mean;
        };
        const auto share = [&](Real v) -> Colour {
            v = std::clamp<Real>(v, 0.0, 1.0);
            if (v > 0.0 && v < 1.0) {
                ++tally.cut;
            }
            return {v, v, v};
        };
        switch (direct_.form) {
            case DirectForm::SHARE: {
                const EdgeProbe pr = probe_edge(s, k, xw, normal);
                if (pr.kind == EdgeProbe::Kind::NONE) {
                    return t0;
                }
                if (pr.kind == EdgeProbe::Kind::UNDECIDED) {
                    return by_lines();
                }
                // The shadow edge on the bin's plane is the line (y - y_k) . n = -theta / kappa, n the
                // unit normal of the edge's image in the angular plane across the point's direction
                // (probe_edge: the inverse transpose of the lattice's map, n' . (J t) = 0 for a tangent t
                // of the edge, theta = across / |n'|). The lamp point moved by delta changes the angle of
                // the point from the edge by kappa n . delta (the point's direction turns by delta / d_x,
                // the blocker's by delta / d_b). The bin sees the point where that angle is positive.
                if (bin.shaped) {
                    const Real offset = pr.theta / pr.kappa;
                    return share(positive_fraction(dot(bin.vertex[0] - centre, pr.lit_ward) + offset,
                                                   dot(bin.vertex[1] - centre, pr.lit_ward) + offset,
                                                   dot(bin.vertex[2] - centre, pr.lit_ward) + offset));
                }
                // A bin of which only the spacing is known: a band of that width across the edge.
                return share(0.5 + pr.theta / (pr.kappa * S.source.pencils[k].spacing));
            }
            case DirectForm::MARCH: {
                if (!bin.shaped || !disagrees()) {
                    return t0;
                }
                const EdgeProbe pk = probe_edge(s, k, xw, normal);
                if (pk.kind != EdgeProbe::Kind::EDGE) {
                    return by_lines();
                }
                // Each centre's signed distance: positive where its map sees the point.
                const auto signed_angle = [](const EdgeProbe& p, bool seen) {
                    return seen ? std::abs(p.theta) : -std::abs(p.theta);
                };
                const Real here = signed_angle(pk, seen0);
                // The frame of the lamp's plane at the bin.
                const Vec3 b1 = normalize(bin.vertex[1] - bin.vertex[0]);
                const Vec3 rest = bin.vertex[2] - bin.vertex[0];
                const Vec3 b2 = normalize(rest - dot(rest, b1) * b1);
                // The linear field of the centres: the slope through the bin's centre and its
                // neighbours' (least squares, least norm where the neighbours do not span the plane).
                // The model has two unknowns (the gradient): it is fitted only from at least two
                // neighbours whose differences span the plane; with fewer it is not determined (a
                // minimum-norm slope knows one projection of the gradient and cannot keep an arbitrary
                // straight edge): the bin is undecided and goes to lines.
                Real mxx = 0.0, mxy = 0.0, myy = 0.0, rx = 0.0, ry = 0.0;
                int used = 0;
                for (const int q : bin.neighbour) {
                    if (q < 0) {
                        continue;
                    }
                    const std::size_t qi = static_cast<std::size_t>(q);
                    const Colour tq = centre_transmittance(s, qi, e, a, xw, key, stats, work);
                    if (!is_hard(tq)) {
                        continue;
                    }
                    const bool seen_q = tq.x > 0.5;
                    const EdgeProbe pq = probe_edge(s, qi, xw, normal);
                    if (pq.kind != EdgeProbe::Kind::EDGE) {
                        if (seen_q != seen0) {
                            return by_lines();
                        }
                        continue;
                    }
                    const Vec3 r = S.placement.to_world(S.source.pencils[qi].origin) - centre;
                    const Real dx = dot(r, b1), dy = dot(r, b2), dv = signed_angle(pq, seen_q) - here;
                    mxx += dx * dx;
                    mxy += dx * dy;
                    myy += dy * dy;
                    rx += dx * dv;
                    ry += dy * dv;
                    ++used;
                }
                const Real trace = mxx + myy;
                const Real det = mxx * myy - mxy * mxy;
                if (used < 2 || !(trace > 0.0) || !(det > num.march_singular * trace * trace)) {
                    return by_lines();
                }
                const Real gx = (myy * rx - mxy * ry) / det;
                const Real gy = (mxx * ry - mxy * rx) / det;
                const auto field = [&](const Vec3& corner) {
                    const Vec3 d = corner - centre;
                    return here + gx * dot(d, b1) + gy * dot(d, b2);
                };
                return share(positive_fraction(field(bin.vertex[0]), field(bin.vertex[1]), field(bin.vertex[2])));
            }
            case DirectForm::LINES: {
                if (!bin.shaped || !disagrees()) {
                    return t0;
                }
                return by_lines();
            }
            case DirectForm::POINT:
            case DirectForm::RAMP:
                break;
        }
        return t0;
    }

    namespace {
        // A triangle gains at most one vertex per half-plane cut (furnace.md).
        int clip_bin(const Vec3* vertices, int count, Vec3 origin, Vec3 normal, Real offset, Vec3* out) {
            int n = 0;
            for (int i = 0; i < count; ++i) {
                const Vec3 p = vertices[i], q = vertices[(i + 1) % count];
                const Real a = dot(p - origin, normal) + offset, b = dot(q - origin, normal) + offset;
                if (a >= 0) {
                    out[n++] = p;
                }
                if ((a < 0 && b > 0) || (a > 0 && b < 0)) {
                    out[n++] = p + (a / (a - b)) * (q - p);
                }
            }
            return n;
        }

        using LitPolygon = std::vector<Vec3>;

        // Subtract the union of opaque shadows from the emitter bin (furnace.md).
        bool lit_pieces(const std::array<Vec3, 3>& bin, Vec3 x, const std::vector<std::array<Vec3, 3>>& support,
                        std::size_t budget, std::vector<LitPolygon>& pieces, ReadStats* stats,
                        const std::vector<SupportBox>& boxes) {
            // Publish only a complete subtraction. A rejected attempt must not
            // leave fragments for a later moment or uncertain-area split.
            pieces.clear();
            if (support.size() > budget) {
                return false;
            }
            // One triangular input per face sample across *all* piece visits.
            // Each input visits at most four planes, each adding at most one vertex.
            std::size_t vertices = 3 * budget;
            Vec3 lo = x, hi = x;
            for (Vec3 p : bin) {
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
            }
            std::vector<LitPolygon> live;
            live.emplace_back(bin.begin(), bin.end());
            const Real round = numerics().gather_in_face;
            for (std::size_t next = 0; next < support.size() && !live.empty();) {
                // A strict gap implies the existing scalar gap for every member.
                // No sorting, no consumption of the clipping budget on box rejects.
                if (!boxes.empty() && next % RUN == 0) {
                    const auto& box = boxes[next / RUN];
                    if (stats) {
                        ++stats->box_tests;
                    }
                    if (box[1].x < lo.x || box[0].x > hi.x || box[1].y < lo.y || box[0].y > hi.y || box[1].z < lo.z ||
                        box[0].z > hi.z) {
                        const auto skip = std::min(RUN, support.size() - next);
                        if (stats) {
                            stats->box_skipped += skip;
                        }
                        next += skip;
                        continue;
                    }
                }
                const auto& t = support[next++];
                if (stats != nullptr) {
                    ++stats->support_triangles;
                }
                // Every possible connection lies in conv(x, bin). A strict
                // coordinate gap needs no plane arithmetic, even at grazing angles.
                const auto gap = [&](int j) {
                    return (t[0][j] < lo[j] && t[1][j] < lo[j] && t[2][j] < lo[j]) ||
                           (t[0][j] > hi[j] && t[1][j] > hi[j] && t[2][j] > hi[j]);
                };
                if (gap(0) || gap(1) || gap(2)) {
                    continue;
                }
                const Vec3 n = cross(t[1] - t[0], t[2] - t[0]);
                const Real h = dot(n, t[0] - x);
                const Real slack = round * length(n) * (length(t[0] - x) + length(t[1] - t[0]) + length(t[2] - t[0]));
                if (std::abs(h) <= slack) {
                    continue;
                }
                const Real sign = h > 0 ? 1 : -1;
                const Vec3 planes[] = {sign * n, sign * cross(t[0] - x, t[1] - x), sign * cross(t[1] - x, t[2] - x),
                                       sign * cross(t[2] - x, t[0] - x)};
                bool outside = false;
                for (int i = 0; i < 4; ++i) {
                    const Vec3 origin = i == 0 ? t[0] : x;
                    if (std::none_of(bin.begin(), bin.end(),
                                     [&](Vec3 y) { return dot(y - origin, planes[i]) > (i == 0 ? slack : Real(0)); })) {
                        outside = true;
                        break;
                    }
                }
                if (outside) {
                    continue;
                }
                std::vector<LitPolygon> remaining;
                for (auto& piece : live) {
                    if (piece.size() > vertices) {
                        return false;
                    }
                    vertices -= piece.size();
                    // A later cone plane can exclude this entire convex piece.
                    // Check before splitting it at an earlier, irrelevant plane.
                    bool apart = false;
                    for (int i = 1; i < 4 && !apart; ++i) {
                        apart =
                            std::all_of(piece.begin(), piece.end(), [&](Vec3 p) { return dot(p - x, planes[i]) < 0; });
                    }
                    if (apart) {
                        remaining.push_back(std::move(piece));
                        if (remaining.size() > budget) {
                            return false;
                        }
                        continue;
                    }
                    for (int i = 0; i < 4 && piece.size() >= 3; ++i) {
                        const Vec3 origin = i == 0 ? t[0] : x;
                        const int count = static_cast<int>(piece.size());
                        bool negative = false, positive = false;
                        for (Vec3 p : piece) {
                            const Real d = dot(p - origin, planes[i]);
                            negative = negative || d < 0;
                            positive = positive || d > 0;
                        }
                        if (!positive) {
                            remaining.push_back(std::move(piece));
                            if (remaining.size() > budget) {
                                return false;
                            }
                            break;
                        }
                        if (!negative) {
                            continue;
                        }
                        if (stats != nullptr) {
                            stats->shadow_clip_edges += 2LL * count;
                        }
                        LitPolygon lit(2 * count), inside(2 * count);
                        lit.resize(clip_bin(piece.data(), count, origin, -1 * planes[i], 0, lit.data()));
                        inside.resize(clip_bin(piece.data(), count, origin, planes[i], 0, inside.data()));
                        if (lit.size() >= 3) {
                            remaining.push_back(std::move(lit));
                            if (remaining.size() > budget) {
                                return false;
                            }
                        }
                        piece.swap(inside);
                    }
                }
                live.swap(remaining);
            }
            pieces.swap(live);
            return true;
        }

        // First solid-angle moment of the visible bin on one side of the tangent plane.
        Vec3 bin_moment(const Vec3* visible, int count, Vec3 x, Vec3 normal) {
            // Clip in the receiver frame so world-space rounding cannot
            // erase a horizon intersection's offset before integration.
            Vec3 relative[4], poly[5];
            for (int i = 0; i < count; ++i) {
                relative[i] = visible[i] - x;
            }
            const int n = clip_bin(relative, count, {}, normal, 0, poly);
            if (n < 3) {
                return {};
            }
            Vec3 m{};
            for (int i = 0; i < n; ++i) {
                const Vec3 p = poly[i], q = poly[(i + 1) % n];
                const Vec3 axis = cross(p, q);
                const Real size = length(axis);
                if (size > 0) {
                    m = m + (0.5 * std::atan2(size, dot(p, q)) / size) * axis;
                }
            }
            return dot(m, poly[0]) < 0 ? -1 * m : m;
        }

        using Triangle3 = std::array<Vec3, 3>;
        struct AreaPartition {
            struct Fan {
                Triangle3 vertices;
                Real end;
            };
            std::vector<Fan> fan;
            Real area = 0;  // twice physical area until normalized by the bin
            const Triangle3& choose(Real u) const {
                for (const auto& t : fan) {
                    if (u * area < t.end) {
                        return t.vertices;
                    }
                }
                return fan.back().vertices;
            }
        };

        // The ball contains all vertices of the one omitted cell. It need not
        // be solid. A tangent plane through x certifies only the outside;
        // everything on the ball side remains a general visibility query.
        bool split_support(const Triangle3& bin, Vec3 x, Vec3 centre, Real radius,
                           const std::vector<LitPolygon>& pieces, std::size_t budget, AreaPartition& clear,
                           AreaPartition& rest, ReadStats* stats) {
            const Vec3 c = centre - x;
            const Real d = length(c);
            const Real scale = std::max({d, length(bin[0] - x), length(bin[1] - x), length(bin[2] - x)});
            // Include world endpoint rounding in the gap; otherwise a clear
            // interior sample can cross the tangent after x + delta rounds.
            const Real slack = numerics().gather_in_face * (scale + length(x));
            const Real enlarged = radius + 2 * slack;
            if (!(d > enlarged && slack > 0)) {
                return false;
            }
            const Vec3 axis = (1 / d) * c;
            const Vec3 middle = (Real(1) / 3) * ((bin[0] - x) + (bin[1] - x) + (bin[2] - x));
            const Vec3 ortho = middle - dot(middle, axis) * axis;
            const Real ratio = enlarged / d;
            if (!(length(ortho) > slack && ratio < 1)) {
                return false;
            }
            const Vec3 normal = std::sqrt(1 - ratio * ratio) * normalize(ortho) - ratio * axis;
            if (!(dot(c, normal) + (radius + slack) * length(normal) < 0)) {
                return false;
            }
            const Vec3 face = cross(bin[1] - bin[0], bin[2] - bin[0]);
            const Real full = length(face);
            // Do not change the proposal if a world-space visibility endpoint
            // cannot resolve even the shortest bin altitude. Clip relative to x.
            const Real span = std::max({length(bin[1] - bin[0]), length(bin[2] - bin[0]), length(bin[2] - bin[1])});
            const Real precision = std::sqrt(std::numeric_limits<Real>::epsilon());
            if (!(span > 0 && std::isnormal(dot(face, face)) && full / span > precision * std::max(scale, length(x)) &&
                  std::abs(dot(face, bin[0] - x)) > full * slack)) {
                return false;
            }
            for (const auto& p : pieces) {
                LitPolygon relative;
                relative.reserve(p.size());
                for (Vec3 y : p) {
                    relative.push_back(y - x);
                }
                if (stats) {
                    stats->shadow_clip_edges += 2LL * p.size();
                }
                for (int side = 0; side < 2; ++side) {
                    auto& part = side == 0 ? clear : rest;
                    LitPolygon clipped(2 * p.size());
                    const int n = clip_bin(relative.data(), static_cast<int>(p.size()), {},
                                           side == 0 ? normal : -1 * normal, 0, clipped.data());
                    for (int i = 2; i < n; ++i) {
                        const Triangle3 tri{clipped[0], clipped[i - 1], clipped[i]};
                        const Vec3 cross_area = cross(tri[1] - tri[0], tri[2] - tri[0]);
                        const Real a = length(cross_area);
                        if (!(std::isnormal(dot(cross_area, cross_area)) &&
                              a > std::numeric_limits<Real>::epsilon() * full) ||
                            budget == 0) {
                            return false;
                        }
                        if (side == 0) {
                            for (Vec3 y : tri) {
                                if (!(dot(y - c, normal) > (radius + slack) * length(normal))) {
                                    return false;
                                }
                            }
                        }
                        --budget;
                        part.area += a;
                        part.fan.push_back({tri, part.area});
                    }
                }
            }
            if (!(clear.area > 0 && rest.area > 0 &&
                  clear.area + rest.area <= (1 + numerics().gather_in_face) * full)) {
                return false;
            }
            clear.area /= full;
            rest.area /= full;
            for (auto* part : {&clear, &rest}) {
                for (auto& t : part->fan) {
                    t.end /= full;
                }
            }
            return true;
        }

        // A rounded zero is not a half-space certificate. Require strict separation
        // at all vertices before dropping an emitter or one side of the receiver.
        bool wholly_positive(const Triangle3& vertices, Vec3 x, Vec3 axis) {
            return std::all_of(vertices.begin(), vertices.end(), [&](Vec3 v) {
                const Real scale = (length(v) + length(x)) * length(axis);
                return dot(axis, v - x) > 32 * std::numeric_limits<Real>::epsilon() * scale &&
                       scale >= std::numeric_limits<Real>::min();
            });
        }

        struct AreaPoint {
            Vec3 delta;
            Real relative_pdf;  // area density times triangle area
        };

        // On a long bin the uniform envelope can spend all 16 attempts far from
        // the receiver. Split across its length at the receiver, then warp each
        // triangle by reciprocal vertex distances. No visibility or law queries.
        struct ChordPiece {
            Triangle3 direction;
            Vec3 inverse;
            Real bound, weight;
        };

        bool chord_point(const Triangle3& v, Vec3 n, Real span, Real scale, Real upper, std::uint64_t key,
                         int s, std::size_t k, ReadStats* stats, AreaPoint& result) {
            int a = 0, b = 1;
            for (int i = 1; i < 3; ++i) {
                if (length(v[i] - v[(i + 1) % 3]) == span) {
                    a = i;
                    b = (i + 1) % 3;
                }
            }
            const Vec3 axis = (1 / span) * (v[b] - v[a]);
            const int c = 3 - a - b;
            ChordPiece pieces[3];
            int count = 0;
            Real total = 0;
            const auto add = [&](Vec3 p, Vec3 q, Vec3 r, Real fraction) {
                if (fraction == 0) {
                    return true;
                }
                const Vec3 inv{1 / length(p), 1 / length(q), 1 / length(r)};
                const Triangle3 t{inv.x * p, inv.y * q, inv.z * r};
                // For barycentrics u, z = sum u_i t_i. Then |z| is at least
                // its projection on any unit axis, and |n.z| <= |z|.
                const Real xy = dot(t[0], t[1]), yz = dot(t[1], t[2]), zx = dot(t[2], t[0]);
                const Vec3 pair = xy <= yz && xy <= zx ? t[0] + t[1] : (yz <= zx ? t[1] + t[2] : t[2] + t[0]);
                if (!(length(pair) > Real(0.5))) {
                    return false;
                }
                const Vec3 pole = normalize(pair);
                const Real d = std::min({dot(t[0], pole), dot(t[1], pole), dot(t[2], pole)});
                if (!(d > Real(0.4))) {
                    return false;
                }
                const Real bound = Real(1.00001) / (d * d * d);
                const Real weight = fraction * inv.x * inv.y * inv.z * bound;
                if (!(weight > 0 && total + weight > total)) {
                    return false;
                }
                pieces[count++] = {t, inv, bound, weight};
                total += weight;
                return true;
            };
            if (dot(axis, v[a]) < 0 && dot(axis, v[b]) > 0) {
                if (dot(axis, v[c]) < 0) {
                    std::swap(a, b);
                }
                const Real x = dot(axis, v[a]), y = dot(axis, v[b]), z = dot(axis, v[c]);
                const Real u = x / (x - y), w = x / (x - z);
                const Vec3 p = (1 - u) * v[a] + u * v[b], q = (1 - w) * v[a] + w * v[c];
                if (!add(v[a], p, q, u * w) || !add(p, v[b], v[c], 1 - u) || !add(p, v[c], q, u * (1 - w))) {
                    return false;
                }
            } else if (!add(v[a], v[b], v[c], 1)) {
                return false;
            }
            if (!(scale * total >= Real(0.99) && scale * total < Real(0.75) * upper)) {
                return false;
            }
            for (int j = 0; j < count; ++j) {
                if (pieces[j].weight < 64 * std::numeric_limits<Real>::epsilon() * total) {
                    return false;
                }
            }
            // Map u to y=z/D, D=sum u_i/r_i. Its area Jacobian relative to
            // the piece is 1/(D^3 prod r_i); thus the projected target divided
            // by proposal density is scale * total * |n.z|/(bound |z|^4).
            for (int i = 0; i <= 16; ++i) {
                const std::uint64_t tag = 0x43484f5200ULL + 4 * i;
                const Real pick = keyed_uniform(key, s, k, tag) * total;
                int j = 0;
                Real end = pieces[0].weight;
                while (j + 1 < count && pick >= end) {
                    end += pieces[++j].weight;
                }
                const auto& p = pieces[j];
                const Real r = std::sqrt(keyed_uniform(key, s, k, tag + 1)), t = keyed_uniform(key, s, k, tag + 2);
                const Vec3 u{1 - r, r * (1 - t), r * t};
                const Vec3 z = u.x * p.direction[0] + u.y * p.direction[1] + u.z * p.direction[2];
                const Real D = dot(u, p.inverse);
                if (i == 16) {
                    // Independent full-support draw, not the last rejected point.
                    result = {(1 / D) * z, p.bound * D * D * D / total};
                    return true;
                }
                if (stats) {
                    ++stats->area_proposals;
                }
                const Real z2 = dot(z, z), density = std::abs(dot(n, z)) / (z2 * z2);
                if (keyed_uniform(key, s, k, tag + 3) * p.bound < density) {
                    if (stats) {
                        ++stats->area_accepted;
                    }
                    result = {(1 / D) * z, scale * density * D * D * D};
                    return true;
                }
            }
            return false;
        }

        // Projected solid angle on both sides of the shading horizon. A uniform
        // component when the triangle straddles the horizon also covers kernels
        // whose support there differs from a Lambertian. No visibility probes.
        AreaPoint projected_point(const std::array<Vec3, 3>& world, Vec3 receiver, Vec3 n, std::uint64_t key, int s,
                                  std::size_t k, ReadStats* stats) {
            const std::array<Vec3, 3> v{world[0] - receiver, world[1] - receiver, world[2] - receiver};
            const Vec3 x{};
            const auto uniform = [&](std::uint64_t tag) {
                const Real u = std::sqrt(keyed_uniform(key, s, k, tag));
                const Real w = keyed_uniform(key, s, k, tag + 1);
                return (1 - u) * v[0] + (u * (1 - w)) * v[1] + (u * w) * v[2];
            };
            const auto fresh = [&]() { return AreaPoint{uniform(0x4152454100ULL), 1}; };
            const Vec3 face = cross(v[1] - v[0], v[2] - v[0]);
            const Real twice = length(face);
            if (!(twice > 0 && length(n) > 0)) {
                return fresh();
            }
            n = normalize(n);
            const Real h = std::abs(dot(face, v[0] - x)) / twice;
            const Real a = dot(v[0] - x, n), b = dot(v[1] - x, n), c = dot(v[2] - x, n);
            const Real low = std::min({a, b, c}), high = std::max({a, b, c});
            const bool crosses = low <= 0 && high >= 0;
            Real mass = 0;
            if (high > 0) {
                mass += dot(n, bin_moment(v.data(), 3, x, n));
            }
            if (low < 0) {
                mass -= dot(n, bin_moment(v.data(), 3, x, -1 * n));
            }
            // Distance to the plane and to the triangle's AABB both bound r below.
            Real box2 = 0;
            for (int i = 0; i < 3; ++i) {
                const Real gap = std::max({Real(0), std::min({v[0][i], v[1][i], v[2][i]}) - x[i],
                                           x[i] - std::max({v[0][i], v[1][i], v[2][i]})});
                box2 += gap * gap;
            }
            const Real rmin = std::max(h, std::sqrt(box2));
            // Avoid normalizing by a tiny difference of O(1) edge terms:
            // preserve at least half the significand or use uniform area.
            const Real reliable = std::sqrt(std::numeric_limits<Real>::epsilon());
            // Before drawing, check whether the visibility API's world endpoint
            // would lose more than half the significant digits of the bin scale.
            const Real span = std::max({length(v[0] - v[1]), length(v[1] - v[2]), length(v[2] - v[0])});
            const Real extent = std::max({length(receiver), length(v[0]), length(v[1]), length(v[2])});
            if (!(span > 0 && std::min(h, twice / span) > reliable * extent && mass > reliable && rmin > 0)) {
                return fresh();
            }
            const Real base = crosses ? Real(0.125) : Real(0);
            const Real scale = (1 - base) * (twice / 2) * h / mass;
            const Real upper = base + scale * std::min(rmin, std::max(-low, high)) / (rmin * rmin * rmin * rmin);
            if (!(upper > 0 && std::isfinite(upper))) {
                return fresh();
            }
            AreaPoint chord;
            if (!crosses && upper > 4 && span * span > 8 * twice &&
                chord_point(v, n, span, scale, upper, key, s, k, stats, chord)) {
                return chord;
            }
            for (int i = 0; i < 16; ++i) {
                if (stats) {
                    ++stats->area_proposals;
                }
                const std::uint64_t tag = 0x50524f4a00ULL + 3 * i;
                const Vec3 y = uniform(tag), d = y - x;
                const Real r2 = dot(d, d);
                const Real pdf = base + scale * std::abs(dot(n, d)) / (r2 * r2);
                if (keyed_uniform(key, s, k, tag + 2) * upper < pdf) {
                    if (stats) {
                        ++stats->area_accepted;
                    }
                    return {y, pdf};
                }
            }
            // Conditioned on success the sample has the target PDF, independent
            // of attempt count. On exhaustion draw an independent uniform point.
            return fresh();
        }
    }  // namespace

    // Every shadow segment is inside conv(x, bin). Reject an enclosing ball only on a
    // strict separating axis; failure to prove separation returns to the original map.
    bool LightMaps::separated(const std::array<Vec3, 3>& bin, Vec3 x, ReadStats* stats) const {
        for (const auto& b : excluded_) {
            if (stats) {
                ++stats->support_bounds;
            }
            const Vec3 c = b.centre;
            const Real scale =
                b.radius + std::max({length(c - x), length(c - bin[0]), length(c - bin[1]), length(c - bin[2])});
            const Real radius = b.radius + numerics().gather_in_face * scale;
            const auto apart = [&](Vec3 axis) {
                // A triple-cross axis can have a subnormal squared norm even
                // while its projections are nonzero. Never certify in that case.
                const Real axis2 = dot(axis, axis);
                if (!std::isnormal(axis2)) {
                    return false;
                }
                const Real r = radius * std::sqrt(axis2);
                if (!std::isnormal(r)) {
                    return false;
                }
                if (dot(x - c, axis) < 0) {
                    axis = -1 * axis;
                }
                return dot(x - c, axis) > r && dot(bin[0] - c, axis) > r && dot(bin[1] - c, axis) > r &&
                       dot(bin[2] - c, axis) > r;
            };
            bool ok = apart(x - c) || apart(cross(bin[1] - bin[0], bin[2] - bin[0]));
            for (int j = 0; j < 3 && !ok; ++j) {
                const Vec3 edge = bin[j] - x;
                ok = apart(cross(edge, bin[(j + 1) % 3] - x)) || apart(cross(edge, cross(c - x, edge)));
            }
            if (!ok) {
                return false;
            }
        }
        return true;
    }

    Colour LightMaps::direct(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key,
                             ReadStats* stats) const {
        const UnifiedCell& E = carrier_.cell(e);
        Colour total{};
        if (!E.rays.kernel) {
            return total;
        }
        // One event took the sources' emission term by the maps (counted here, wherever the event is: a camera's, a
        // reader's, a fragment's, a box's).
        if (stats != nullptr) {
            stats->arrival_map += 1;
        }
        const bool formed =
            direct_.form == DirectForm::SHARE || direct_.form == DirectForm::MARCH || direct_.form == DirectForm::LINES;
        BinTally tally;
        for (const int s : cells_) {
            const UnifiedCell& S = carrier_.cell(s);
            BinWork work;
            if (formed) {
                work.t.assign(S.source.pencils.size(), Colour{});
                work.have.assign(S.source.pencils.size(), 0);
            }
            for (std::size_t k = 0; k < S.source.pencils.size(); ++k) {
                const SourcePencil& sp = S.source.pencils[k];
                const auto& bin = bins_[static_cast<std::size_t>(s)][k];
                const bool finite = bin.shaped && sp.shape == SourcePencil::Shape::HEMISPHERE;
                const bool recover = finite && edge_ramp_ && direct_.form == DirectForm::RAMP;
                const Vec3 xl = S.placement.to_local(xw);
                Vec3 target;
                Colour radiance{};
                if (sp.shape == SourcePencil::Shape::PARALLEL) {
                    // The point beyond the scene's sphere along the direction the light comes
                    // from; the radiance the irradiance on a surface across the lines.
                    const Vec3 look = -1.0 * sp.axis;
                    target = xl + (2.0 * sp.radius + length(xl - sp.centre)) * look;
                    radiance = sp.strength;
                } else {
                    const Vec3 d = sp.origin - xl;
                    const Real r2 = dot(d, d);
                    if (!(r2 > 0.0) && !recover) {
                        continue;
                    }
                    Real law = 1.0;
                    if (sp.shape == SourcePencil::Shape::CONE && sp.law) {
                        law = sp.law(dot(sp.axis, (-1.0 / std::sqrt(r2)) * d));
                    } else if (sp.shape == SourcePencil::Shape::HEMISPHERE && r2 > 0) {
                        // The hemisphere about the axis to the horizon: nothing behind it.
                        const Real cosine = dot(sp.axis, (-1.0 / std::sqrt(r2)) * d);
                        law = cosine > 0.0 ? (sp.law ? sp.law(cosine) : cosine) : Real(0.0);
                    }
                    target = sp.origin;
                    radiance = r2 > 0 ? (law / r2) * sp.strength : Colour{};
                }
                const bool dark = radiance.x <= 0 && radiance.y <= 0 && radiance.z <= 0;
                if (dark) {
                    // The hemisphere is a contract; a zero of its angular law is not.
                    if (!recover || wholly_positive(bin.vertex, xw, S.placement.to_world_direction(sp.axis))) {
                        continue;
                    }
                }
                const Vec3 pw = S.placement.to_world(target);
                std::vector<LitPolygon> pieces;
                const auto& face = maps_[static_cast<std::size_t>(s)][k]->pencil.views.front();
                const std::size_t budget = static_cast<std::size_t>(face.width) * face.height;
                const bool clipped = finite && complete_support_ && edge_ramp_ && direct_.form == DirectForm::RAMP &&
                                     opaque_support_.size() + excluded_.size() <= budget &&
                                     lit_pieces(bin.vertex, xw, opaque_support_, budget, pieces, stats, support_boxes_);
                // Only the surviving convex polygons can see an omitted cell.
                // A rejected fragment invalidates the whole certificate; never
                // mix a partial moment with the original full-bin fallback.
                bool resolved = clipped;
                if (clipped && !pieces.empty() && !separated(bin.vertex, xw, stats)) {
                    std::size_t work = budget;
                    for (const auto& piece : pieces) {
                        for (std::size_t j = 2; j < piece.size(); ++j) {
                            if (excluded_.size() > work || !separated({piece[0], piece[j - 1], piece[j]}, xw, stats)) {
                                resolved = false;
                                break;
                            }
                            work -= excluded_.size();
                        }
                        if (!resolved) {
                            break;
                        }
                    }
                }
                if (stats && finite && edge_ramp_ && direct_.form == DirectForm::RAMP) {
                    ++stats->support_requests;
                    stats->support_success += resolved;
                }
                if (resolved && pieces.empty()) {
                    continue;
                }
                // Keep the moment of every nonzero side/channel. Only its complement
                // needs a sample; a response on the opposite side proves nothing.
                Colour missing[2]{};
                bool needs_draw = false;
                const Vec3 horizon = E.placement.to_world_direction(a.visibility.shading_normal);
                const auto integrate = [&](const Vec3* visible, int count) {
                    Colour integral{};
                    missing[0] = missing[1] = {};
                    needs_draw = false;
                    const auto& v = bin.vertex;
                    const Real area = 0.5 * length(cross(v[1] - v[0], v[2] - v[0]));
                    const Vec3 axis = S.placement.to_world_direction(sp.axis);
                    const Vec3 normal = E.placement.to_world_direction(a.visibility.shading_normal);
                    if (!(area > 0)) {
                        throw std::invalid_argument("LightMaps: degenerate finite emitter bin");
                    }
                    const int sides = length(normal) > 0 ? 2 : 1;
                    for (int side = 0; side < sides; ++side) {
                        const Vec3 ns = side == 0 ? normal : -1 * normal;
                        Vec3 m{};
                        if (resolved) {
                            for (const LitPolygon& piece : pieces) {
                                for (std::size_t j = 2; j < piece.size(); ++j) {
                                    const Vec3 tri[] = {piece[0], piece[j - 1], piece[j]};
                                    m = m + bin_moment(tri, 3, xw, ns);
                                }
                            }
                        } else {
                            m = bin_moment(visible, count, xw, ns);
                        }
                        const Real measure = length(m);
                        Colour part{};
                        if (measure > 0 && !dark) {
                            const Vec3 d = (1 / measure) * m;
                            const Real cosine = -dot(axis, d);
                            if (cosine > 0) {
                                const Real law = sp.law ? sp.law(cosine) / cosine : Real(1);
                                const Toward toward{false, E.placement.to_local_direction(d)};
                                part = (measure * law / area) * sp.strength * E.rays.kernel(a.handle, toward).value;
                                integral = integral + part;
                            }
                        }
                        if (!recover || (part.x != 0 && part.y != 0 && part.z != 0)) {
                            continue;
                        }
                        if (sides == 2 && wholly_positive(v, xw, -1 * ns)) {
                            continue;
                        }
                        Colour rho{1, 1, 1};
                        if (E.abilities.has(Ability::ANALYTIC_KERNEL) && E.abilities.albedo) {
                            rho = E.abilities.albedo(a.handle);
                        }
                        const auto absent = [&](int ch) -> Real {
                            return part[ch] == 0 && sp.strength[ch] != 0 && weight[ch] != 0 && rho[ch] != 0;
                        };
                        missing[side] = {absent(0), absent(1), absent(2)};
                        const auto mask = missing[side];
                        needs_draw = needs_draw || mask.x != 0 || mask.y != 0 || mask.z != 0;
                    }
                    return integral;
                };
                if (recover && !resolved) {
                    // A centre ray (or patch of such rays) does not certify a finite
                    // light bin. Integrate the unproven support with real connections.
                    ++tally.summed;
                    ++tally.undecided;
                    const auto& map = *maps_[static_cast<std::size_t>(s)][k];
                    const int target_cell = map.origin_cell.empty() ? -1 : map.origin_cell.front();
                    const Vec3 axis = S.placement.to_world_direction(sp.axis);
                    const auto sample = [&](const Triangle3& triangle, Vec3 origin, Real share, std::uint64_t seed,
                                            bool query) -> Colour {
                        const auto draw = projected_point(triangle, origin, horizon, seed, s, k, stats);
                        const Vec3 y = xw + draw.delta;
                        const Vec3 delta = y - xw;
                        const Real r2 = dot(delta, delta);
                        if (!(r2 > 0)) {
                            return {};
                        }
                        const Real cosine = -dot(axis, (1 / std::sqrt(r2)) * delta);
                        if (!(cosine > 0)) {
                            return {};
                        }
                        const Real law = sp.law ? sp.law(cosine) : cosine;
                        const Toward toward{true, E.placement.to_local(y)};
                        const Colour at = (share * law / r2 / draw.relative_pdf) * sp.strength *
                                          E.rays.kernel(a.handle, toward).value;
                        if (!query || ((at.x == 0 || weight.x == 0) && (at.y == 0 || weight.y == 0) &&
                                       (at.z == 0 || weight.z == 0))) {
                            return at;
                        }
                        ++tally.lines;
                        return at * general_transmittance(carrier_, e, xw, y, target_cell, seed);
                    };
                    if (stats) {
                        ++stats->area_draws;
                    }
                    AreaPartition clear, rest;
                    if (clipped && excluded_.size() == 1 &&
                        split_support(bin.vertex, xw, excluded_[0].centre, excluded_[0].radius, pieces, budget, clear,
                                      rest, stats)) {
                        const auto& p = clear.choose(keyed_uniform(key, s, k, 0x434c454152ULL));
                        const auto& q = rest.choose(keyed_uniform(key, s, k, 0x52455354ULL));
                        const auto lit = sample(p, {}, clear.area, mix64(key ^ 0x434c454152ULL), false);
                        total = total + weight * (lit + sample(q, {}, rest.area, key, true));
                        if (stats) {
                            ++stats->area_splits;
                        }
                    } else {
                        total = total + weight * sample(bin.vertex, xw, 1, key, true);
                    }
                    continue;
                }
                Colour term = finite ? integrate(bin.vertex.data(), 3)
                                     : E.rays.kernel(a.handle, Toward{true, E.placement.to_local(pw)}).value * radiance;
                const auto residual = [&]() -> Colour {
                    if (!needs_draw) {
                        return {};
                    }
                    // Select a fan by area on proven support; otherwise use the
                    // original triangle, never the map's approximate half-plane.
                    const Triangle3* domain = &bin.vertex;
                    Triangle3 selected{};
                    Real share = 1;
                    if (resolved) {
                        const auto twice = [](Vec3 p, Vec3 q, Vec3 r) {
                            const auto n = cross(q - p, r - p);
                            return std::hypot(double(n.x), double(n.y), double(n.z));
                        };
                        double area = 0;
                        std::uint64_t index = 0;
                        for (const auto& poly : pieces) {
                            for (std::size_t j = 2; j < poly.size(); ++j) {
                                const double part = twice(poly[0], poly[j - 1], poly[j]);
                                if (!(part > 0)) {
                                    continue;
                                }
                                area += part;
                                if (keyed_uniform(key, s, k, 0x5a45524f0000ULL + index++) * area < part) {
                                    selected = {poly[0], poly[j - 1], poly[j]};
                                }
                            }
                        }
                        if (!(area > 0)) {
                            return {};
                        }
                        const auto& v = bin.vertex;
                        share = static_cast<Real>(area / twice(v[0], v[1], v[2]));
                        domain = &selected;
                    }
                    if (stats) {
                        ++stats->area_draws;
                    }
                    const auto draw = projected_point(*domain, xw, {}, key, s, k, stats);
                    const Vec3 y = xw + draw.delta;
                    const Vec3 delta = y - xw;
                    const Colour mask = missing[dot(horizon, delta) < 0 ? 1 : 0];
                    const Real r2 = dot(delta, delta);
                    if (!(r2 > 0) || (mask.x == 0 && mask.y == 0 && mask.z == 0)) {
                        return {};
                    }
                    const Vec3 d = (1 / std::sqrt(r2)) * delta;
                    const Real cosine = -dot(S.placement.to_world_direction(sp.axis), d);
                    if (!(cosine > 0)) {
                        return {};
                    }
                    const Real law = sp.law ? sp.law(cosine) : cosine;
                    const Toward sampled{true, E.placement.to_local(y)};
                    const Colour value =
                        (share * law / r2) * (mask * sp.strength) * E.rays.kernel(a.handle, sampled).value;
                    if (resolved || (value.x == 0 && value.y == 0 && value.z == 0)) {
                        return value;
                    }
                    const auto& map = *maps_[static_cast<std::size_t>(s)][k];
                    const int cell = map.origin_cell.empty() ? -1 : map.origin_cell.front();
                    ++tally.lines;
                    return value * general_transmittance(carrier_, e, xw, y, cell, key);
                };
                if (term.x <= 0.0 && term.y <= 0.0 && term.z <= 0.0) {
                    if (needs_draw) {
                        ++tally.summed;
                        total = total + weight * residual();
                    }
                    continue;
                }
                // A bin of an area lamp: its term is read (the form's share is taken below).
                const bool is_bin = bins_[static_cast<std::size_t>(s)][k].group >= 0;
                if (is_bin) {
                    ++tally.summed;
                }
                if (resolved) {
                    total = total + weight * (term + residual());
                    continue;
                }
                Colour transmittance;
                const PatchState state =
                    patch_split_ > 0 ? patch_state(s, k, e, a, xw, key, stats) : PatchState::UNKNOWN;
                if (state == PatchState::LIT) {
                    ++stats->patch_lit;
                    transmittance = {1.0, 1.0, 1.0};
                } else if (state == PatchState::SHADOW) {
                    ++stats->patch_shadow;
                    total = total + weight * residual();
                    continue;
                } else {
                    if (patch_split_ > 0) {
                        ++stats->patch_mixed;
                    }
                    if (formed && is_bin) {
                        transmittance = bin_transmittance(s, k, e, a, xw, key, stats, work, tally);
                    } else {
                        PencilLookupCounts counts;
                        transmittance = visibility(s, k, e, a, xw, key, &counts);
                        add_lookup(stats, counts);
                    }
                }
                if (needs_draw) {
                    total = total + weight * residual();
                }
                if (transmittance.x <= 0.0 && transmittance.y <= 0.0 && transmittance.z <= 0.0) {
                    continue;
                }
                total = total + weight * term * transmittance;
            }
        }
        if (stats != nullptr) {
            stats->bin_visibility += tally.lines;
        }
        if (tally.summed > 0) {
            tally_summed_ += tally.summed;
            tally_cut_ += tally.cut;
            tally_undecided_ += tally.undecided;
            tally_lines_ += tally.lines;
        }
        return total;
    }

}  // namespace bolt
