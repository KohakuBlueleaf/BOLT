// Check (docs/implementation.md 9, interface): the parts of a face sum to its area; the pieces
// of a part (with the dropped ones) sum to its open support; every sampled face point and
// direction falls in exactly one entry, on both sides of a shared part, and the two agree
// (away from the part's boundary, a null set where the sides see different parts);
// hand-over columns sum to 1, its direction part is a permutation for aligned boxes, and the
// hand-over is the identity when both cells cut alike; a configuration scaled, turned and
// moved gives the same pieces, entries and hand-over to rounding.
// On small region configurations, as given and scaled by 10, turned and moved.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>

#include "bolt/cells/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/empty/table.hpp"
#include "bolt/interface/interface.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/scene/regions.hpp"
#include "configs.hpp"

using namespace bolt;

namespace {

    // A face's area: its rectangle's for a box, its polygon's otherwise.
    Real face_area(const Region& r, int f) {
        if (r.is_box()) {
            return r.face(f).area();
        }
        const std::vector<Vec3> p = r.polygon(f);
        Vec3 sum{};
        for (std::size_t i = 1; i + 1 < p.size(); ++i) {
            sum = sum + cross(p[i] - p[0], p[i + 1] - p[0]);
        }
        return 0.5 * length(sum);
    }

    struct Tally {
        Real parts = 0.0, pieces = 0.0, columns = 0.0;
        long samples = 0, not_one = 0, settled = 0, disagree = 0, missing = 0;
        int failures = 0;
    };

    void check(const Scene& scene, int n, int K, Tally& t, bool identity, bool aligned,
               const std::vector<CellCounts>& counts = {},
               const std::vector<LeafSplit>& splits = {}) {
        const Interface itf = build_interface(scene, n, K, counts, splits);
        const int R = static_cast<int>(itf.regions.size());
        // Parts of a face sum to its area.
        Real parts = 0.0;
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                Real sum = 0.0;
                for (const int pid : itf.face_parts[itf.face_index(c, f)]) {
                    sum += itf.parts[pid].area;
                }
                const Real a = face_area(itf.regions[c], f);
                parts = std::max<Real>(parts, std::fabs(sum - a) / a);
            }
        }
        // Pieces of a part, on each of its sides, sum to its open support.
        Real pieces = 0.0, blocked = 0.0, dropped = 0.0;
        for (size_t pid = 0; pid < itf.parts.size(); ++pid) {
            const Part& p = itf.parts[pid];
            Real side[2] = {0.0, 0.0};
            for (const PositionPiece& q : itf.pieces) {
                if (q.part == static_cast<int>(pid)) {
                    side[q.cell == p.cell_a ? 0 : 1] += q.area;
                }
            }
            for (const DroppedPiece& q : itf.dropped) {
                if (q.part == static_cast<int>(pid)) {
                    side[q.cell == p.cell_a ? 0 : 1] += q.area;
                    dropped += q.area;
                }
            }
            blocked += p.area - p.open_area;
            pieces = std::max<Real>(pieces, std::fabs(side[0] - p.open_area) / p.area);
            if (p.shared) {
                pieces = std::max<Real>(pieces, std::fabs(side[1] - p.open_area) / p.area);
            }
        }
        // The direction parts of the shared parts, both ways.
        std::vector<std::vector<Real>> qa(itf.parts.size()), qb(itf.parts.size());
        for (size_t pid = 0; pid < itf.parts.size(); ++pid) {
            if (itf.parts[pid].shared) {
                qa[pid] = direction_hand_over(itf, itf.parts[pid], true, 32);
                qb[pid] = direction_hand_over(itf, itf.parts[pid], false, 32);
            }
        }
        long off_image = 0;
        // Sampled face points and directions: one entry, both sides agree.
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<Real> u(0.0, 1.0);
        // Every piece is one connected component.
        int disconnected = 0;
        for (const PositionPiece& q : itf.pieces) {
            disconnected += components(q.polygons).size() == 1 ? 0 : 1;
        }
        if (disconnected > 0) {
            std::printf("    %d pieces are not connected\n", disconnected);
            t.failures += disconnected;
        }
        long samples = 0, not_one = 0, settled = 0, disagree = 0, missing = 0;
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const PlaneCoords pc = itf.plane(c, f);
                const int fi = itf.face_index(c, f);
                const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
                for (int s = 0; s < 4000; ++s) {
                    // Random points, and points on the grid lines and on the face's edges.
                    Vec2 st{u(rng), u(rng)};
                    if (s % 4 == 1) {
                        st.x = std::floor(st.x * nu) / nu;
                    } else if (s % 4 == 2) {
                        st.y = std::floor(st.y * nv + 1.0) / nv;
                    }
                    const Real z = 2.0 * u(rng) - 1.0, phi = 2.0 * PI * u(rng);
                    const Real r = std::sqrt(1.0 - z * z);
                    const Vec3 w{r * std::cos(phi), r * std::sin(phi), z};
                    bool settle = false;
                    const int e = find_entry(itf, c, f, st, w, &settle);
                    samples += 1;
                    settled += settle ? 1 : 0;
                    // Exactly one tile of the grid cell by the half-open rule (closed on the
                    // grid cell's own sides): counted directly.
                    const int iu = interval_of(st.x, nu), iv = interval_of(st.y, nv);
                    int holding = 0;
                    for (const int pid : itf.grid[fi][iu + nu * iv]) {
                        bool h = false;
                        for (const Polygon& poly : itf.pieces[pid].polygons) {
                            h = h || inside_margin(poly, st) >= -numerics().entry_settle / std::max(nu, nv);
                        }
                        holding += h ? 1 : 0;
                    }
                    if (e < 0) {
                        if (holding != 0) {
                            missing += 1;
                        }
                        continue;
                    }
                    if (holding < 1) {
                        not_one += 1;
                    }
                    const PositionPiece& piece = itf.pieces[itf.entry_piece(e)];
                    const Part& part = itf.parts[piece.part];
                    if (!part.shared) {
                        continue;
                    }
                    // The other side: the same point of space, the same direction.
                    const bool on_a = (part.cell_a == c && part.face_a == f);
                    const int oc = on_a ? part.cell_b : part.cell_a;
                    const int of = on_a ? part.face_b : part.face_a;
                    // A point on either face's edge is on the part's boundary (a null set
                    // where the two sides see different parts): not compared.
                    const Vec2 st2 = itf.plane(oc, of).coords(pc.point(st));
                    auto edge = [](Vec2 p) {
                        return std::min<Real>({p.x, p.y, 1.0 - p.x, 1.0 - p.y}) < numerics().check_face_edge_skip;
                    };
                    if (edge(st) || edge(st2)) {
                        continue;
                    }
                    // The other side: the same part, the other side, and its square one that
                    // the direction part sends this square to (or that sends to it).
                    const int e2 = find_entry(itf, oc, of, st2, w);
                    if (e2 < 0 || itf.entry_side(e2) == itf.entry_side(e) ||
                        itf.pieces[itf.entry_piece(e2)].part != piece.part) {
                        disagree += 1;
                        continue;
                    }
                    const bool out = itf.entry_side(e) == SIDE_OUT;
                    const bool from_a = (out == on_a);
                    const std::vector<Real>& q = from_a ? qa[piece.part] : qb[piece.part];
                    const int ks = out ? itf.entry_square(e) : itf.entry_square(e2);
                    const int kr = out ? itf.entry_square(e2) : itf.entry_square(e);
                    const Part& pp = itf.parts[piece.part];
                    const int KKr = itf.squares_of(from_a ? pp.cell_b : pp.cell_a);
                    if (!(q[kr + KKr * ks] > 0.0)) {
                        off_image += 1;
                    }
                }
            }
        }
        // The direction part: columns sum to 1 exactly; when the two faces' axes differ by a
        // symmetry of the square (aligned boxes) the expected pattern: one K a permutation;
        // a coarse K_s to a fine K_r = r K_s each coarse square to r^2 fine ones, 1 / r^2
        // each; a fine to a coarse each fine square to one coarse one.
        long on_boundary = 0;
        int not_perm = 0, dir_cols = 0, mixed_cols = 0;
        Real dir_sum = 0.0;
        for (const Part& p : itf.parts) {
            if (!p.shared) {
                continue;
            }
            for (const bool ab : {true, false}) {
                const int Ks = itf.K_of(ab ? p.cell_a : p.cell_b);
                const int Kr = itf.K_of(ab ? p.cell_b : p.cell_a);
                const int KKs = Ks * Ks, KKr = Kr * Kr;
                const int r = Kr % Ks == 0 ? Kr / Ks : 1;
                const Real want = 1.0 / (static_cast<Real>(r) * r);
                mixed_cols += Ks != Kr ? KKs : 0;
                const std::vector<Real> q = direction_hand_over(itf, p, ab, 32, &on_boundary);
                for (int k = 0; k < KKs; ++k) {
                    Real sum = 0.0;
                    int hits = 0, nonzero = 0;
                    for (int k2 = 0; k2 < KKr; ++k2) {
                        const Real v = q[k2 + KKr * k];
                        sum += v;
                        hits += v == want ? 1 : 0;
                        nonzero += v != 0.0 ? 1 : 0;
                    }
                    dir_cols += 1;
                    dir_sum = std::max<Real>(dir_sum, std::fabs(sum - 1.0));
                    if (Kr % Ks == 0 || Ks % Kr == 0) {
                        not_perm += (hits == r * r && nonzero == r * r) ? 0 : 1;
                    }
                }
            }
        }
        if (mixed_cols > 0) {
            std::printf("    direction parts between unequal K: %d columns of the sending side; "
                        "not the expected block pattern %d (of all columns, aligned or not)\n",
                        mixed_cols, not_perm);
        }
        // Hand-over columns sum to 1; identity when both cut alike.
        const Triplets h = hand_over(itf, 32);
        std::vector<Real> col(itf.entry_count(), 0.0);
        std::vector<int> col_n(itf.entry_count(), 0);
        int not_identity = 0;
        for (size_t k = 0; k < h.vals.size(); ++k) {
            col[h.cols[k]] += h.vals[k];
            col_n[h.cols[k]] += 1;
        }
        Real columns = 0.0;
        int shared_out = 0;
        for (int e = 0; e < itf.entry_count(); ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            if (itf.entry_side(e) != SIDE_OUT || !itf.parts[p.part].shared) {
                continue;
            }
            shared_out += 1;
            columns = std::max<Real>(columns, std::fabs(col[e] - 1.0));
            if (identity && (col_n[e] != 1 || std::fabs(col[e] - 1.0) > numerics().check_handover_identity)) {
                not_identity += 1;
            }
        }
        std::printf("  %-14s n %d K %d: parts %zu pieces %zu dropped %zu (%.2e) blocked %.6f | "
                    "parts %.2e pieces %.2e | samples %ld not-one %ld settled %ld missing %ld "
                    "disagree %ld | direction cols %d |sum-1| %.1e not-permutation %d on-boundary "
                    "%ld | hand-over cols %d, worst |sum-1| %.2e%s\n",
                    scene.name.c_str(), n, K, itf.parts.size(), itf.pieces.size(),
                    itf.dropped.size(), dropped, blocked, parts, pieces, samples, not_one,
                    settled, missing, disagree, dir_cols, dir_sum, not_perm, on_boundary,
                    shared_out, columns,
                    identity ? (not_identity == 0 ? ", identity" : ", NOT identity") : "");
        t.parts = std::max(t.parts, parts);
        t.pieces = std::max(t.pieces, pieces);
        t.columns = std::max(t.columns, columns);
        t.samples += samples;
        t.not_one += not_one;
        t.settled += settled;
        t.disagree += disagree;
        t.missing += missing;
        t.failures += not_identity;
        t.columns = std::max(t.columns, dir_sum);
        if (aligned) {
            t.failures += not_perm + static_cast<int>(off_image);
        }
        if (off_image > 0) {
            std::printf("    %ld samples' squares outside the direction part's image (its 32 x 32 "
                        "lattice)\n", off_image);
        }
    }

    // Pieces against grid-cell shares (one share = cell, face, part, grid cell): how many
    // shares, pieces, and shares split into several pieces.
    void split_counts(const Interface& itf, long& shares, long& pieces, long& split) {
        std::vector<std::array<int, 5>> keys;
        for (const PositionPiece& q : itf.pieces) {
            keys.push_back({q.cell, q.face, q.part, q.iu, q.iv});
        }
        std::sort(keys.begin(), keys.end());
        pieces = static_cast<long>(keys.size());
        shares = 0;
        split = 0;
        for (size_t i = 0; i < keys.size();) {
            size_t j = i;
            while (j < keys.size() && keys[j] == keys[i]) {
                ++j;
            }
            shares += 1;
            split += (j - i > 1) ? 1 : 0;
            i = j;
        }
    }

    // A slab with a thin wall standing across its top face: grid cells the wall crosses are
    // split into a piece on each side; no value of G links the floor on one side with the
    // wall's face on the other (only the wall's top sees both), and no piece lies on both.
    int partition(int n) {
        Scene s;
        s.name = "partition";
        s.regions.push_back(configs::span("floor", {0, -0.2, 0}, {4, 0, 4}));
        s.regions.push_back(configs::span("wall", {1.95, 0, 0}, {2.05, 1, 4}));
        const Interface itf = build_interface(s, n, 2);
        const PlaneCoords top = itf.plane(0, 3);  // the floor's +y face
        // The side of a floor piece: -1 left of the wall, +1 right, 0 both or neither.
        auto side = [&](int pid) {
            const PositionPiece& q = itf.pieces[pid];
            bool left = false, right = false;
            for (const Polygon& poly : q.polygons) {
                for (const Vec2 v : poly) {
                    const Real x = top.point(v).x;
                    left = left || x < 1.95 - numerics().check_partition_side;
                    right = right || x > 2.05 + numerics().check_partition_side;
                }
            }
            return left && right ? 0 : left ? -1 : right ? 1 : 2;
        };
        long shares, pieces, split;
        split_counts(itf, shares, pieces, split);
        int both = 0;
        int shown = -1;
        for (int pid = 0; pid < static_cast<int>(itf.pieces.size()); ++pid) {
            const PositionPiece& q = itf.pieces[pid];
            if (q.cell == 0 && q.face == 3) {
                both += side(pid) == 0 ? 1 : 0;
                const auto& here = itf.grid[itf.face_index(0, 3)][q.iu + itf.face_nu[3] * q.iv];
                if (shown < 0 && here.size() > 1 && !itf.parts[q.part].shared) {
                    shown = pid;
                }
            }
        }
        if (shown >= 0) {
            const PositionPiece& q = itf.pieces[shown];
            std::printf("    a split grid cell (%d, %d) of the floor's top face holds:\n", q.iu,
                        q.iv);
            for (const int pid : itf.grid[itf.face_index(0, 3)][q.iu + itf.face_nu[3] * q.iv]) {
                const PositionPiece& r = itf.pieces[pid];
                std::printf("      piece %d (part %d, %s, area %.4f):", pid, r.part,
                            itf.parts[r.part].shared ? "shared" : "exposed", r.area);
                for (const Polygon& poly : r.polygons) {
                    std::printf(" [");
                    for (const Vec2 v : poly) {
                        const Vec3 x = top.point(v);
                        std::printf(" (%.3f, %.3f)", x.x, x.z);
                    }
                    std::printf(" ]");
                }
                std::printf("\n");
            }
        }
        // G between the floor's top face and the wall's two long faces.
        const EmptyTable g = empty_table(itf, 3);
        int crossing = 0, links = 0;
        for (size_t k = 0; k < g.G.vals.size(); ++k) {
            const int a = itf.entry_piece(g.G.cols[k]), b = itf.entry_piece(g.G.rows[k]);
            const PositionPiece& pa = itf.pieces[a];
            const PositionPiece& pb = itf.pieces[b];
            int floor_piece = -1, wall_face = -1;
            if (pa.cell == 0 && pa.face == 3 && pb.cell == 1) {
                floor_piece = a;
                wall_face = pb.face;
            } else if (pb.cell == 0 && pb.face == 3 && pa.cell == 1) {
                floor_piece = b;
                wall_face = pa.face;
            }
            if (floor_piece < 0 || (wall_face != 0 && wall_face != 1)) {
                continue;  // the wall's top or ends see both sides
            }
            links += 1;
            const int want = wall_face == 0 ? -1 : 1;  // face 0 looks to -x, face 1 to +x
            crossing += side(floor_piece) == want ? 0 : 1;
        }
        std::printf("  partition n %d: grid-cell shares %ld, pieces %ld, split %ld; floor "
                    "pieces on both sides %d; G values floor <-> wall faces %d, linking the "
                    "other side %d\n", n, shares, pieces, split, both, links, crossing);
        return (split > 0 ? 0 : 1) + both + crossing;
    }

    // Pieces with points on both sides of one of their face's cut lines inside its stretch
    // (each piece's polygons clipped to the stretch, then to the two sides, both of area
    // above 1e-12 of the polygon): must be none.
    long across_cuts(const Interface& itf, long& lines) {
        long bad = 0;
        lines = 0;
        for (const auto& c : itf.face_cuts) {
            lines += static_cast<long>(c.size());
        }
        for (const PositionPiece& p : itf.pieces) {
            for (const FaceCut& l : itf.face_cuts[itf.face_index(p.cell, p.face)]) {
                const Vec2 dir = l.b - l.a;
                bool both = false;
                for (const Polygon& poly : p.polygons) {
                    const Polygon q = clip(clip(poly, HalfPlane{dir, l.a}),
                                           HalfPlane{-1.0 * dir, l.b});
                    if (q.empty()) {
                        continue;
                    }
                    const Real a = area(poly);
                    both = both || (area(clip(q, l.line)) > numerics().check_cut_side_area * a &&
                                    area(clip(q, l.line.flipped())) >
                                        numerics().check_cut_side_area * a);
                }
                bad += both ? 1 : 0;
            }
        }
        return bad;
    }

    // The scene that would have caught the missing cut: on every face a partition touches,
    // no piece has points on both sides of a partition face's plane within the stretch of
    // the partitions' contacts on that plane's line (computed here from the partitions'
    // own regions, not from the interface's cut lines).
    long across_partitions(const Interface& itf) {
        auto partition = [](const std::string& n) {
            return n.rfind("wall_left", 0) == 0 || n.rfind("wall_right", 0) == 0 ||
                   n.rfind("mid_", 0) == 0 || n.rfind("door_wall_", 0) == 0;
        };
        struct Line {
            Vec2 n;
            Real c, lo, hi;
            Vec2 dir, base;
        };
        long bad = 0;
        const int R = static_cast<int>(itf.regions.size());
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const int fi = itf.face_index(c, f);
                const PlaneCoords pc = itf.plane(c, f);
                std::vector<Line> lines;
                for (const int pid : itf.face_parts[fi]) {
                    const Part& pt = itf.parts[pid];
                    if (!pt.shared) {
                        continue;
                    }
                    const int other = pt.cell_a == c ? pt.cell_b : pt.cell_a;
                    if (!partition(itf.regions[other].name)) {
                        continue;
                    }
                    const PlaneCoords pa = itf.plane(pt.cell_a, pt.face_a);
                    for (int g = 0; g < itf.face_count(other); ++g) {
                        const RegionFace rg = itf.regions[other].face(g);
                        Vec2 n{dot(pc.eu, rg.normal), dot(pc.ev, rg.normal)};
                        Real cc = dot(pc.origin - rg.origin, rg.normal);
                        const Real len = std::sqrt(dot(n, n));
                        if (len <= numerics().cut_plane_parallel) {
                            continue;
                        }
                        n = (1.0 / len) * n;
                        cc /= len;
                        const Vec2 dir{-n.y, n.x}, base = (-cc) * n;
                        Real lo = INFINITY, hi = -INFINITY;
                        for (const Polygon& poly : pt.region) {
                            for (const Vec2 v0 : poly) {
                                const Vec2 v = pc.coords(pa.point(v0));
                                if (std::fabs(dot(n, v) + cc) <= numerics().cut_on_contact) {
                                    lo = std::min(lo, dot(dir, v - base));
                                    hi = std::max(hi, dot(dir, v - base));
                                }
                            }
                        }
                        if (!(hi - lo > numerics().cut_stretch_length)) {
                            continue;
                        }
                        bool merged = false;
                        for (Line& l : lines) {
                            if (std::fabs(l.n.x - n.x) + std::fabs(l.n.y - n.y) < numerics().cut_same_line &&
                                std::fabs(l.c - cc) < numerics().cut_same_line) {
                                l.lo = std::min(l.lo, lo);
                                l.hi = std::max(l.hi, hi);
                                merged = true;
                            } else if (std::fabs(l.n.x + n.x) + std::fabs(l.n.y + n.y) < numerics().cut_same_line &&
                                       std::fabs(l.c + cc) < numerics().cut_same_line) {
                                l.lo = std::min(l.lo, -hi);
                                l.hi = std::max(l.hi, -lo);
                                merged = true;
                            }
                        }
                        if (!merged) {
                            lines.push_back({n, cc, lo, hi, dir, base});
                        }
                    }
                }
                for (const PositionPiece& p : itf.pieces) {
                    if (p.cell != c || p.face != f) {
                        continue;
                    }
                    bool both = false;
                    for (const Line& l : lines) {
                        for (const Polygon& poly : p.polygons) {
                            const Polygon q =
                                clip(clip(poly, HalfPlane{l.dir, l.base + l.lo * l.dir}),
                                     HalfPlane{-1.0 * l.dir, l.base + l.hi * l.dir});
                            if (q.empty()) {
                                continue;
                            }
                            const Real a = area(poly);
                            const Real side = numerics().check_cut_side_area * a;
                            both = both || (area(clip(q, HalfPlane{l.n, l.base})) > side &&
                                            area(clip(q, HalfPlane{-1.0 * l.n, l.base})) > side);
                        }
                    }
                    bad += both ? 1 : 0;
                }
            }
        }
        return bad;
    }

    // A box given by planes (cut by no plane) against the box: on its faces 0, 2, 4
    // (normal minus an axis) the plane-given face has v = n x u = -the box's v, so its
    // (s, t) is the box's (s, 1 - t), its grid row iv is the box's nv - 1 - iv and its
    // square (ku, kv) the box's (ku, K - 1 - kv); faces 1, 3, 5 are the same. Pieces are
    // matched by that and by their centre; every entry, hand-over value and table value is
    // compared through the map.
    int box_by_planes(const char* name) {
        const Scene a = scene_by_name(name, 4, 4);
        Scene b = a;
        for (Region& r : b.regions) {
            const int n = r.n, K = r.K;
            r = cut_box_region(r, {});
            r.n = n;
            r.K = K;
        }
        const Interface ia = build_interface(a, 8, 4), ib = build_interface(b, 8, 4);
        int bad = 0;
        if (ia.pieces.size() != ib.pieces.size() || ia.face_total() != ib.face_total()) {
            std::printf("  box by planes, %s: %zu pieces against %zu\n", name, ia.pieces.size(),
                        ib.pieces.size());
            return 1;
        }
        for (int fi = 0; fi < ia.face_total(); ++fi) {
            bad += (ia.face_nu[fi] != ib.face_nu[fi] || ia.face_nv[fi] != ib.face_nv[fi]) ? 1 : 0;
        }
        auto centre = [](const Interface& itf, const PositionPiece& p) {
            const PlaneCoords pc = itf.plane(p.cell, p.face);
            Vec3 c{};
            Real w = 0.0;
            for (const Polygon& poly : p.polygons) {
                const Real a = area(poly);
                Vec2 m{};
                for (const Vec2 v : poly) {
                    m = m + (1.0 / poly.size()) * v;
                }
                c = c + a * pc.point(m);
                w += a;
            }
            return (1.0 / w) * c;
        };
        std::vector<int> map(ia.pieces.size(), -1);
        Real worst_area = 0.0;
        for (std::size_t i = 0; i < ia.pieces.size(); ++i) {
            const PositionPiece& p = ia.pieces[i];
            const int fi = ia.face_index(p.cell, p.face);
            const int iv = p.face % 2 == 0 ? ia.face_nv[fi] - 1 - p.iv : p.iv;
            const Vec3 cp = centre(ia, p);
            Real best = INFINITY;
            for (const int j : ib.grid[fi][p.iu + ib.face_nu[fi] * iv]) {
                if (ib.pieces[j].part != p.part) {
                    continue;
                }
                const Real d = length(centre(ib, ib.pieces[j]) - cp);
                if (d < best) {
                    best = d;
                    map[i] = j;
                }
            }
            if (map[i] < 0 || best > numerics().check_piece_match * std::sqrt(p.area)) {
                bad += 1;
                continue;
            }
            worst_area = std::max<Real>(worst_area, std::fabs(ib.pieces[map[i]].area - p.area) / p.area);
        }
        auto entry = [&](int e) {
            const int p = ia.entry_piece(e), K = ia.K_of(ia.pieces[p].cell);
            int k = ia.entry_square(e);
            if (ia.pieces[p].face % 2 == 0) {
                k = k % K + K * (K - 1 - k / K);
            }
            return ib.entry(map[p], ia.entry_side(e), k);
        };
        auto compare = [&](const Triplets& ta, const Triplets& tb, Real& worst) {
            std::unordered_map<long, Real> mb;
            const long ne = ib.entry_count();
            for (std::size_t k = 0; k < tb.vals.size(); ++k) {
                mb[static_cast<long>(tb.rows[k]) * ne + tb.cols[k]] += tb.vals[k];
            }
            long matched = 0;
            for (std::size_t k = 0; k < ta.vals.size(); ++k) {
                const long key = static_cast<long>(entry(ta.rows[k])) * ne + entry(ta.cols[k]);
                const auto it = mb.find(key);
                worst = std::max<Real>(worst, std::fabs(ta.vals[k] - (it == mb.end() ? 0.0 : it->second)));
                matched += it == mb.end() ? 0 : 1;
            }
            return matched == static_cast<long>(ta.vals.size()) &&
                   ta.vals.size() == tb.vals.size();
        };
        Real worst_h = 0.0, worst_g = 0.0, worst_s = 0.0;
        const bool h_same = compare(hand_over(ia, 32), hand_over(ib, 32), worst_h);
        const EmptyTable ga = empty_table(ia, 4), gb = empty_table(ib, 4);
        const bool g_same = compare(ga.G, gb.G, worst_g);
        for (int e = 0; e < ia.entry_count(); ++e) {
            worst_s = std::max<Real>(worst_s, std::fabs(ga.sink[e] - gb.sink[entry(e)]));
        }
        std::printf("  box by planes, %-9s n 8 K 4: %zu pieces matched (%d not), worst area %.2e; "
                    "hand-over values %s, worst %.2e; table q 4 values %s, worst %.2e, sink "
                    "%.2e\n", name, ia.pieces.size(), bad, worst_area,
                    h_same ? "all matched" : "NOT matched", worst_h,
                    g_same ? "all matched" : "NOT matched", worst_g, worst_s);
        const Real same = numerics().check_same_values;
        const bool ok = bad == 0 && h_same && g_same && worst_area <= same &&
                        worst_h <= same && worst_g <= same && worst_s <= same;
        return ok ? 0 : 1;
    }

    // The refinement made by hand for the checks: on the floor's top face every leaf under and
    // around (one base cell beyond) the first region standing on it split twice (the 3 x 3
    // base cells at the face's centre where none stands); the whole of the last region's
    // face 1 split once; the base cell (0, 0) of the ceiling's face 2 split three times down
    // one corner.
    std::vector<LeafSplit> hand_refinement(const Scene& scene, int n, int K) {
        const Interface itf = build_interface(scene, n, K);
        std::vector<LeafSplit> out;
        int floor = -1, ceiling = -1;
        for (std::size_t r = 0; r < itf.regions.size(); ++r) {
            floor = itf.regions[r].name == "floor" ? static_cast<int>(r) : floor;
            ceiling = itf.regions[r].name == "ceiling" ? static_cast<int>(r) : ceiling;
        }
        if (floor >= 0) {
            const int fi = itf.face_index(floor, 3);
            const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
            int u0 = nu / 2 - 1, u1 = nu / 2 + 1, v0 = nv / 2 - 1, v1 = nv / 2 + 1;
            for (const int pid : itf.face_parts[fi]) {
                const Part& p = itf.parts[pid];
                if (!p.shared || p.cell_b < 0 || itf.regions[p.cell_a == floor ? p.cell_b : p.cell_a].name.rfind("wall", 0) == 0 ||
                    itf.regions[p.cell_a == floor ? p.cell_b : p.cell_a].name == "ceiling") {
                    continue;
                }
                // The base cells of this contact, one more around.
                int a0 = nu, a1 = -1, b0 = nv, b1 = -1;
                for (const PositionPiece& q : itf.pieces) {
                    if (q.cell == floor && q.face == 3 && q.part == pid) {
                        a0 = std::min(a0, q.iu);
                        a1 = std::max(a1, q.iu);
                        b0 = std::min(b0, q.iv);
                        b1 = std::max(b1, q.iv);
                    }
                }
                if (a1 >= 0) {
                    u0 = a0 - 1;
                    u1 = a1 + 1;
                    v0 = b0 - 1;
                    v1 = b1 + 1;
                    break;
                }
            }
            for (int iv = std::max(0, v0); iv <= std::min(nv - 1, v1); ++iv) {
                for (int iu = std::max(0, u0); iu <= std::min(nu - 1, u1); ++iu) {
                    out.push_back({floor, 3, iu, iv, {0, 0, 0}});
                    for (int c = 0; c < 4; ++c) {
                        out.push_back({floor, 3, iu, iv, {1, c % 2, c / 2}});
                    }
                }
            }
        }
        const int last = static_cast<int>(itf.regions.size()) - 1;
        const int fl = itf.face_index(last, 1);
        for (int iv = 0; iv < itf.face_nv[fl]; ++iv) {
            for (int iu = 0; iu < itf.face_nu[fl]; ++iu) {
                out.push_back({last, 1, iu, iv, {0, 0, 0}});
            }
        }
        if (ceiling >= 0) {
            out.push_back({ceiling, 2, 0, 0, {0, 0, 0}});
            out.push_back({ceiling, 2, 0, 0, {1, 0, 0}});
            out.push_back({ceiling, 2, 0, 0, {2, 0, 0}});
        }
        return out;
    }

    // Neighbours: symmetric with the same length, and for each piece the lengths it shares
    // summing to its inner perimeter (its boundary less what lies on its part's open
    // support's boundary on that face). Returns the worst relative difference.
    Real neighbours_hold(const Interface& itf, long& pairs, int& asym) {
        const std::vector<std::vector<Neighbour>> nb = piece_neighbours(itf);
        pairs = 0;
        asym = 0;
        // The length of a set's boundary: its polygons' edges less the parts two of its
        // polygons share (counted from both), in the scene's units.
        auto edge_overlap = [](const Polygon& a, const Polygon& b, const PlaneCoords& pc,
                               Real tol) {
            Real total = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                const Vec2 p1 = a[i], p2 = a[(i + 1) % a.size()];
                const Vec2 e = p2 - p1;
                const Real len = std::sqrt(dot(e, e));
                if (len <= tol) {
                    continue;
                }
                const Vec2 u = (1.0 / len) * e;
                for (std::size_t j = 0; j < b.size(); ++j) {
                    const Vec2 q1 = b[j], q2 = b[(j + 1) % b.size()];
                    if (std::fabs(cross(u, q1 - p1)) > tol || std::fabs(cross(u, q2 - p1)) > tol) {
                        continue;
                    }
                    const Real a0 = dot(u, q1 - p1), a1 = dot(u, q2 - p1);
                    const Real lo = std::max<Real>(0.0, std::min(a0, a1));
                    const Real hi = std::min(len, std::max(a0, a1));
                    if (hi - lo > tol) {
                        total += length(pc.point(p1 + hi * u) - pc.point(p1 + lo * u));
                    }
                }
            }
            return total;
        };
        auto perimeter = [&](const ConvexSet& s, const PlaneCoords& pc, Real tol) {
            Real total = 0.0;
            for (std::size_t i = 0; i < s.size(); ++i) {
                for (std::size_t k = 0; k < s[i].size(); ++k) {
                    total += length(pc.point(s[i][(k + 1) % s[i].size()]) - pc.point(s[i][k]));
                }
                for (std::size_t j = 0; j < s.size(); ++j) {
                    if (j != i) {
                        total -= edge_overlap(s[i], s[j], pc, tol);
                    }
                }
            }
            return total;
        };
        Real worst = 0.0;
        for (std::size_t a = 0; a < nb.size(); ++a) {
            for (const Neighbour& x : nb[a]) {
                pairs += 1;
                bool found = false;
                for (const Neighbour& y : nb[x.piece]) {
                    if (y.piece == static_cast<int>(a)) {
                        found = std::fabs(y.length - x.length) <=
                                numerics().check_neighbour_symmetric * x.length;
                    }
                }
                asym += found ? 0 : 1;
            }
        }
        // Inner perimeter: the piece's boundary less its overlap with the boundary of its
        // part's open support (that support's polygons on this face, their outer edges).
        for (std::size_t a = 0; a < nb.size(); ++a) {
            const PositionPiece& p = itf.pieces[a];
            const PlaneCoords pc = itf.plane(p.cell, p.face);
            const Part& part = itf.parts[p.part];
            const bool on_a = part.cell_a == p.cell && part.face_a == p.face;
            ConvexSet open = part.open;
            if (!on_a) {
                ConvexSet carried;
                const PlaneCoords from = itf.plane(part.cell_a, part.face_a);
                for (const Polygon& poly : open) {
                    Polygon q;
                    for (const Vec2 v : poly) {
                        q.push_back(pc.coords(from.point(v)));
                    }
                    carried.push_back(counter_clockwise(q));
                }
                open = carried;
            }
            const Real ext = extent(p.polygons[0]) + 1.0 / 1024.0 * 0.0;
            const Real tol = numerics().neighbour_edge * std::max<Real>(1.0, ext);
            // The open support's outer boundary, exactly: along each edge of its polygons, the
            // complement of the intervals that the other polygons' edges cover.
            struct Seg {
                Vec2 a, b;
            };
            std::vector<Seg> outer;
            for (std::size_t i = 0; i < open.size(); ++i) {
                for (std::size_t k = 0; k < open[i].size(); ++k) {
                    const Vec2 e0 = open[i][k], e1 = open[i][(k + 1) % open[i].size()];
                    const Vec2 e = e1 - e0;
                    const Real len = std::sqrt(dot(e, e));
                    if (len <= tol) {
                        continue;
                    }
                    const Vec2 u = (1.0 / len) * e;
                    std::vector<std::pair<Real, Real>> cov;
                    for (std::size_t j = 0; j < open.size(); ++j) {
                        if (j == i) {
                            continue;
                        }
                        for (std::size_t l = 0; l < open[j].size(); ++l) {
                            const Vec2 q1 = open[j][l], q2 = open[j][(l + 1) % open[j].size()];
                            if (std::fabs(cross(u, q1 - e0)) > tol ||
                                std::fabs(cross(u, q2 - e0)) > tol) {
                                continue;
                            }
                            const Real t0 = std::max<Real>(0.0, std::min(dot(u, q1 - e0), dot(u, q2 - e0)));
                            const Real t1 = std::min(len, std::max(dot(u, q1 - e0), dot(u, q2 - e0)));
                            if (t1 > t0) {
                                cov.push_back({t0, t1});
                            }
                        }
                    }
                    std::sort(cov.begin(), cov.end());
                    Real at = 0.0;
                    for (const auto& [t0, t1] : cov) {
                        if (t0 > at + tol) {
                            outer.push_back({e0 + at * u, e0 + t0 * u});
                        }
                        at = std::max(at, t1);
                    }
                    if (len > at + tol) {
                        outer.push_back({e0 + at * u, e1});
                    }
                }
            }
            const Real whole = perimeter(p.polygons, pc, tol);
            Real on_support = 0.0;
            for (const Polygon& poly : p.polygons) {
                for (const Seg& sg : outer) {
                    on_support += edge_overlap(poly, Polygon{sg.a, sg.b}, pc, tol) / 2.0;
                }
            }
            Real shared = 0.0;
            for (const Neighbour& x : nb[a]) {
                shared += x.length;
            }
            const Real inner = whole - on_support;
            worst = std::max<Real>(worst, std::fabs(shared - inner) / whole);
        }
        return worst;
    }

    // The same configuration scaled, turned and moved: the same pieces (areas scaled by
    // scale^2), the same entries and the same hand-over, to rounding.
    Real compare_interfaces(const Interface& a, const Interface& b, Real scale) {
        if (a.entry_count() != b.entry_count() || a.pieces.size() != b.pieces.size()) {
            return INFINITY;
        }
        Real worst = 0.0, vertex = 0.0, polys = 0.0;
        long near_ties = 0, vertices = 0;
        for (size_t i = 0; i < a.pieces.size(); ++i) {
            const PositionPiece& p = a.pieces[i];
            const PositionPiece& q = b.pieces[i];
            if (p.cell != q.cell || p.face != q.face || p.iu != q.iu || p.iv != q.iv ||
                !(p.leaf == q.leaf)) {
                return INFINITY;
            }
            worst = std::max<Real>(worst, std::fabs(q.area / (scale * scale) - p.area) / p.area);
            // The canonical form: the same polygons, vertex by vertex (face coordinates).
            if (p.polygons.size() != q.polygons.size()) {
                std::printf("    piece %zu: %zu polygons against %zu\n", i, p.polygons.size(),
                            q.polygons.size());
                return INFINITY;
            }
            const Real scale_st = 1.0 / std::max(a.face_nu[a.face_index(p.cell, p.face)],
                                                   a.face_nv[a.face_index(p.cell, p.face)]);
            for (size_t k = 0; k < p.polygons.size(); ++k) {
                const Polygon& u = p.polygons[k];
                const Polygon& w = q.polygons[k];
                if (u.size() != w.size()) {
                    std::printf("    piece %zu polygon %zu: %zu vertices against %zu\n", i, k,
                                u.size(), w.size());
                    return INFINITY;
                }
                std::vector<Real> keys;
                for (size_t v = 0; v < u.size(); ++v) {
                    vertex = std::max({vertex, std::fabs(u[v].x - w[v].x) / scale_st,
                                       std::fabs(u[v].y - w[v].y) / scale_st});
                    keys.push_back(canonical_key(u[v]));
                    vertices += 1;
                }
                std::sort(keys.begin(), keys.end());
                near_ties += (keys.size() > 1 && keys[1] - keys[0] < numerics().check_start_key_tie * scale_st) ? 1 : 0;
            }
            const PlaneCoords pc = a.plane(p.cell, p.face);
            const Real held = area(p.polygons) * length(pc.eu) * length(pc.ev);
            polys = std::max<Real>(polys, std::fabs(held - p.area) / p.area);
        }
        std::printf("    canonical polygons: %zu pieces, %ld vertices equal one by one, largest "
                    "difference %.2e of the grid cell's side; start-key near ties %ld; "
                    "polygons' area against the piece's %.2e\n",
                    a.pieces.size(), vertices, vertex, near_ties, polys);
        if (!(vertex <= numerics().check_same_values) || near_ties > 0 ||
            !(polys <= numerics().check_piece_area)) {
            return INFINITY;
        }
        const Triplets ha = hand_over(a, 32), hb = hand_over(b, 32);
        if (ha.vals.size() != hb.vals.size()) {
            return INFINITY;
        }
        for (size_t k = 0; k < ha.vals.size(); ++k) {
            if (ha.rows[k] != hb.rows[k] || ha.cols[k] != hb.cols[k]) {
                return INFINITY;
            }
            worst = std::max<Real>(worst, std::fabs(ha.vals[k] - hb.vals[k]));
        }
        return worst;
    }

    Real compare_moved(const Scene& scene, int n, int K,
                         const std::vector<CellCounts>& counts = {},
                         const std::vector<LeafSplit>& splits = {}) {
        const Real scale = 10.0;
        return compare_interfaces(
            build_interface(scene, n, K, counts, splits),
            build_interface(configs::moved(scene, scale, normalize({1.0, 2.0, -0.7}),
                                           37.0 * PI / 180.0, {3.0, -7.0, 11.0}),
                            n, K, counts, splits),
            scale);
    }

    // The same scene given as cells whose regions are each in its own frame and placed by
    // its own rigid placement (configs::placed_cells): the assembly from the placements and
    // the geometry alone gives the same pieces and the same hand-over, to rounding. Returns
    // the worst difference (INFINITY: the structure differs).
    Real compare_placed(const Scene& scene, int n, int K) {
        const std::vector<AssemblyCell> world = assembly_cells(scene, n, K);
        return compare_interfaces(build_interface(world),
                                  build_interface(configs::placed_cells(world)), 1.0);
    }

    // What the assembly gives each cell back (AssembledEntries): its pieces face by face, its own
    // numbering of in-entries and of out-entries, and the map to the interface's. Every
    // interface entry is some cell's in-entry or out-entry once; the entry the map names is
    // the piece's, the side's and the square's. Returns the number of faults.
    int cell_entries_hold(const Interface& itf) {
        int bad = 0;
        std::vector<int> seen(itf.entry_count(), 0);
        if (itf.cell_entries.size() != itf.regions.size()) {
            return 1;
        }
        for (std::size_t c = 0; c < itf.cell_entries.size(); ++c) {
            const AssembledEntries& ce = itf.cell_entries[c];
            const int KK = itf.squares_of(static_cast<int>(c));
            bad += ce.K != itf.K_of(static_cast<int>(c)) ? 1 : 0;
            bad += static_cast<int>(ce.face_first.size()) !=
                           itf.face_count(static_cast<int>(c)) + 1
                       ? 1
                       : 0;
            bad += ce.in_global.size() != ce.pieces.size() * KK ||
                           ce.out_global.size() != ce.pieces.size() * KK
                       ? 1
                       : 0;
            if (bad > 0) {
                return bad;
            }
            for (int f = 0; f < itf.face_count(static_cast<int>(c)); ++f) {
                for (int i = ce.face_first[f]; i < ce.face_first[f + 1]; ++i) {
                    const PositionPiece& p = itf.pieces[ce.pieces[i]];
                    bad += (p.cell != static_cast<int>(c) || p.face != f) ? 1 : 0;
                    for (int k = 0; k < KK; ++k) {
                        const int in = ce.in_global[i * KK + k], out = ce.out_global[i * KK + k];
                        bad += (in != itf.entry(ce.pieces[i], SIDE_IN, k) ||
                                out != itf.entry(ce.pieces[i], SIDE_OUT, k))
                                   ? 1
                                   : 0;
                        seen[in] += 1;
                        seen[out] += 1;
                    }
                }
            }
        }
        for (const int s : seen) {
            bad += s != 1 ? 1 : 0;
        }
        return bad;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    Tally t;
    const Vec3 axis = normalize({1.0, 2.0, -0.7});
    Real moved = 0.0;
    for (const Scene& s : configs::all()) {
        const bool twin = s.name == "twin_boxes";
        const bool aligned = s.name != "turned_box";
        check(s, 4, 3, t, twin, aligned);
        check(s, 5, 2, t, false, aligned);
        check(configs::moved(s, 10.0, axis, 37.0 * PI / 180.0, {3.0, -7.0, 11.0}), 4, 3, t, twin,
              aligned);
        const Real m = compare_moved(s, 4, 3);
        std::printf("  %-14s scaled by 10, turned by 37 degrees, moved: worst relative piece area "
                    "and |hand-over value| difference %.2e\n", s.name.c_str(), m);
        moved = std::max<Real>(moved, m);
    }
    // The scenes of the specification (regions and meshes; the camera is not used).
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box"}) {
        const Scene s = scene_by_name(name, 4, 4);
        // Scene 5 holds a region turned by 30 degrees: its direction parts are no permutation.
        const bool aligned = std::string(name) != "wall_box";
        check(s, 8, 4, t, false, aligned);
        check(s, 5, 2, t, false, aligned);
        const Real m = compare_moved(s, 8, 4);
        std::printf("  %-14s scaled by 10, turned by 37 degrees, moved: worst relative piece area "
                    "and |hand-over value| difference %.2e\n", name, m);
        moved = std::max<Real>(moved, m);
    }
    // The assembly takes cells, not a scene: every cell its own frame and its own rigid
    // placement gives the scene's pieces and hand-over (boxes, regions of planes and the
    // turned region of wall_box); and what it gives each cell back is consistent.
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box", "prism", "ramp",
                             "sphere_tight"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const Real m = compare_placed(s, 8, 4);
        const int entries = cell_entries_hold(build_interface(s, 8, 4));
        std::printf("  %-14s each cell in its own frame and placed: worst difference %.2e; cell "
                    "entries (pieces by face, numbering, map) faults %d\n", name, m, entries);
        moved = std::max<Real>(moved, m);
        t.failures += entries;
    }
    for (const Scene& s : configs::all()) {
        const Real m = compare_placed(s, 4, 3);
        const int entries = cell_entries_hold(build_interface(s, 4, 3));
        std::printf("  %-14s each cell in its own frame and placed: worst difference %.2e; cell "
                    "entries faults %d\n", s.name.c_str(), m, entries);
        moved = std::max<Real>(moved, m);
        t.failures += entries;
    }
    // Each cell its own counts: scene box with the box at K 8 and the slabs at K 2, and the
    // reverse; scene sphere with the ball's box at n 8, K 8 and the slabs at n 16, K 4.
    {
        struct Mixed {
            const char* scene;
            const char* special;
            CellCounts own, rest;
        };
        const Mixed runs[] = {{"box", "box", {0, 8}, {0, 2}},
                              {"box", "box", {0, 2}, {0, 8}},
                              {"sphere", "sphere", {8, 8}, {16, 4}}};
        for (const Mixed& run : runs) {
            const Scene s = scene_by_name(run.scene, 4, 4);
            std::vector<CellCounts> counts;
            for (const Region& r : s.regions) {
                counts.push_back(r.name == run.special ? run.own : run.rest);
            }
            std::printf("  mixed: scene %s, region %s n %d K %d, the others n %d K %d\n",
                        run.scene, run.special, run.own.n, run.own.K, run.rest.n, run.rest.K);
            check(s, 8, 4, t, false, true, counts);
            t.failures += cell_entries_hold(build_interface(s, 8, 4, counts));
            const Real m = compare_moved(s, 8, 4, counts);
            std::printf("  %-14s mixed, scaled by 10, turned by 37 degrees, moved: worst "
                        "relative piece area and |hand-over value| difference %.2e\n",
                        run.scene, m);
            moved = std::max<Real>(moved, m);
        }
    }
    // The cut by the planes of the cells that touch a face, on every configuration and every
    // scene: no piece across a cut line inside its stretch, connected pieces, the moved
    // scene vertex by vertex; the count of pieces and cut lines a scene.
    {
        std::vector<Scene> all = configs::all();
        for (const char* name :
             {"room", "box", "sphere", "two_rooms", "wall_box", "big_lamp", "small_lamp",
              "two_lamps", "steps", "slit", "three_rooms", "two_boxes", "enclosure",
              "emitting_box", "open_sky", "sphere_tight", "prism", "ramp"}) {
            all.push_back(scene_by_name(name, 4, 4));
        }
        long across = 0;
        for (const Scene& s : all) {
            for (const int n : {8, 16}) {
                const Interface itf = build_interface(s, n, 4);
                long lines = 0;
                const long bad = across_cuts(itf, lines);
                int disconnected = 0;
                for (const PositionPiece& q : itf.pieces) {
                    disconnected += components(q.polygons).size() == 1 ? 0 : 1;
                }
                std::printf("  cut: %-13s n %2d: pieces %5zu, cut lines %3ld, pieces across a "
                            "cut line in its stretch %ld, disconnected %d\n",
                            s.name.c_str(), n, itf.pieces.size(), lines, bad, disconnected);
                across += bad + disconnected;
            }
            const Real m = compare_moved(s, 8, 4);
            moved = std::max<Real>(moved, m);
        }
        t.failures += static_cast<int>(across);
        // The scenes that would have caught it.
        for (const char* name : {"two_rooms", "slit", "three_rooms"}) {
            for (const int n : {8, 16}) {
                const Interface itf = build_interface(scene_by_name(name, 4, 4), n, 4);
                const long bad = across_partitions(itf);
                std::printf("  partitions: %-11s n %2d: pieces of the faces they touch with "
                            "points on both sides of a partition's face plane in its stretch: "
                            "%ld\n", name, n, bad);
                t.failures += static_cast<int>(bad);
            }
        }
    }
    // A piece is one connected component: the configuration that isolates it, and the
    // scenes with walls across other regions' faces.
    for (const int n : {5, 7}) {
        t.failures += partition(n);
    }
    for (const char* name :
         {"room", "box", "sphere", "two_rooms", "wall_box", "slit", "three_rooms"}) {
        const Scene s = scene_by_name(name, 4, 4);
        for (const int n : {8, 16}) {
            const Interface itf = build_interface(s, n, 2);
            long shares, pieces, split;
            split_counts(itf, shares, pieces, split);
            std::printf("  %-12s n %2d: pieces before (one a grid-cell share) %ld, after %ld; "
                        "grid cells split %ld\n", name, n, shares, pieces, split);
        }
    }
    // Regions that are not boxes: scenes sphere_tight, prism, ramp at n 8 and 16 (their
    // turned faces give direction parts that are no permutation), moved vertex by vertex;
    // and a box given by planes against the box.
    for (const char* name : {"sphere_tight", "prism", "ramp"}) {
        const Scene s = scene_by_name(name, 4, 4);
        check(s, 8, 4, t, false, false);
        check(s, 16, 4, t, false, false);
        const Real m = compare_moved(s, 8, 4);
        std::printf("  %-14s scaled by 10, turned by 37 degrees, moved: worst relative piece area "
                    "and |hand-over value| difference %.2e\n", name, m);
        moved = std::max<Real>(moved, m);
    }
    for (const char* name : {"box", "room", "two_rooms"}) {
        t.failures += box_by_planes(name);
    }
    // Refined grids (leaves): the hand-made refinement on six scenes, every identity as on
    // the uniform grid, the moved scene vertex by vertex, the neighbours.
    for (const char* name : {"room", "box", "sphere", "two_rooms", "grid_4", "prism"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const std::vector<LeafSplit> splits = hand_refinement(s, 8, 4);
        const bool aligned = std::string(name) != "prism";
        std::printf("  leaves: %s, %zu splits\n", name, splits.size());
        check(s, 8, 4, t, false, aligned, {}, splits);
        const Interface itf = build_interface(s, 8, 4, {}, splits);
        long lines = 0;
        const long across = across_cuts(itf, lines);
        int disconnected = 0;
        for (const PositionPiece& q : itf.pieces) {
            disconnected += components(q.polygons).size() == 1 ? 0 : 1;
        }
        long pairs = 0;
        int asym = 0;
        const Real nbw = neighbours_hold(itf, pairs, asym);
        const Real m = compare_moved(s, 8, 4, {}, splits);
        std::printf("  leaves: %-10s pieces %zu (uniform %zu); across a cut line %ld, "
                    "disconnected %d; neighbour pairs %ld, not symmetric %d, worst |shared - "
                    "inner perimeter| %.2e of the perimeter; moved %.2e\n",
                    name, itf.pieces.size(), build_interface(s, 8, 4).pieces.size(), across,
                    disconnected, pairs, asym, nbw, m);
        t.failures += static_cast<int>(across) + disconnected + asym + (nbw <= numerics().check_neighbour_perimeter ? 0 : 1);
        moved = std::max<Real>(moved, m);
    }
    // A cell whose every face is split once everywhere against the same cell given twice the
    // count (the twin boxes: cubes, so the counts are twice the others exactly): leaf (iu, iv, 1, x, y) is
    // base cell (2 iu + x, 2 iv + y); pieces, entries, hand-over and table compared.
    {
        const Scene s = configs::twin_boxes();
        std::vector<LeafSplit> splits;
        const Interface base = build_interface(s, 4, 3);
        for (int f = 0; f < base.face_count(1); ++f) {
            const int fi = base.face_index(1, f);
            for (int iv = 0; iv < base.face_nv[fi]; ++iv) {
                for (int iu = 0; iu < base.face_nu[fi]; ++iu) {
                    splits.push_back({1, f, iu, iv, {0, 0, 0}});
                }
            }
        }
        const Interface a = build_interface(s, 4, 3, {}, splits);
        const Interface b = build_interface(s, 4, 3, {{0, 0}, {8, 0}});
        int bad = 0;
        std::vector<int> map(a.pieces.size(), -1);
        Real worst_area = 0.0;
        for (std::size_t i = 0; i < a.pieces.size(); ++i) {
            const PositionPiece& p = a.pieces[i];
            const int fi = a.face_index(p.cell, p.face);
            const int iu = p.leaf.level == 1 ? 2 * p.iu + p.leaf.x : p.iu;
            const int iv = p.leaf.level == 1 ? 2 * p.iv + p.leaf.y : p.iv;
            for (const int j : b.grid[fi][iu + b.face_nu[fi] * iv]) {
                if (b.pieces[j].part == p.part) {
                    map[i] = j;
                }
            }
            if (map[i] < 0) {
                bad += 1;
                continue;
            }
            worst_area = std::max<Real>(worst_area, std::fabs(b.pieces[map[i]].area - p.area) / p.area);
        }
        auto entry = [&](int e) {
            return b.entry(map[a.entry_piece(e)], a.entry_side(e), a.entry_square(e));
        };
        auto compare = [&](const Triplets& ta, const Triplets& tb, Real& worst) {
            std::unordered_map<long, Real> mb;
            const long ne = b.entry_count();
            for (std::size_t k = 0; k < tb.vals.size(); ++k) {
                mb[static_cast<long>(tb.rows[k]) * ne + tb.cols[k]] += tb.vals[k];
            }
            for (std::size_t k = 0; k < ta.vals.size(); ++k) {
                const auto it = mb.find(static_cast<long>(entry(ta.rows[k])) * ne + entry(ta.cols[k]));
                worst = std::max<Real>(worst, std::fabs(ta.vals[k] - (it == mb.end() ? 0.0 : it->second)));
            }
            return ta.vals.size() == tb.vals.size();
        };
        Real wh = 0.0, wg = 0.0, ws = 0.0;
        const bool hs = compare(hand_over(a, 32), hand_over(b, 32), wh);
        const EmptyTable ga = empty_table(a, 3), gb = empty_table(b, 3);
        const bool gs = compare(ga.G, gb.G, wg);
        for (int e = 0; e < a.entry_count(); ++e) {
            ws = std::max<Real>(ws, std::fabs(ga.sink[e] - gb.sink[entry(e)]));
        }
        const Real same = numerics().check_same_values;
        std::printf("  leaves: a cell split once everywhere against the cell at twice the count: "
                    "pieces %zu / %zu, unmatched %d, worst area %.2e; hand-over %s %.2e; table "
                    "%s %.2e, sink %.2e\n",
                    a.pieces.size(), b.pieces.size(), bad, worst_area,
                    hs ? "same sparsity, worst" : "OTHER sparsity", wh,
                    gs ? "same sparsity, worst" : "OTHER sparsity", wg, ws);
        t.failures += (bad == 0 && a.pieces.size() == b.pieces.size() && hs && gs &&
                       worst_area <= same && wh <= same && wg <= same && ws <= same)
                          ? 0
                          : 1;
    }
    // The grid counts a face, for one scene.
    {
        const Scene s = scene_by_name("box", 4, 4);
        const Interface itf = build_interface(s, 8, 4);
        std::printf("grid counts (n = 8), scene box:\n");
        for (size_t c = 0; c < itf.regions.size(); ++c) {
            std::printf("  %-10s", itf.regions[c].name.c_str());
            for (int f = 0; f < itf.face_count(static_cast<int>(c)); ++f) {
                const int fi = itf.face_index(static_cast<int>(c), f);
                std::printf(" f%d %dx%d", f, itf.face_nu[fi], itf.face_nv[fi]);
            }
            std::printf("\n");
        }
    }
    const bool ok = moved <= numerics().check_same_values &&
                    t.parts < numerics().check_parts_area &&
                    t.pieces < numerics().check_pieces_area &&
                    t.columns < numerics().check_handover_columns &&
                    t.not_one == 0 && t.disagree == 0 && t.missing == 0 && t.failures == 0;
    std::printf("worst: moved %.3e parts %.3e pieces %.3e hand-over %.3e; samples %ld not-one %ld "
                "settled %ld missing %ld disagree %ld identity failures %d -> %s\n",
                moved, t.parts, t.pieces, t.columns, t.samples, t.not_one, t.settled, t.missing,
                t.disagree, t.failures, ok ? "holds" : "FAILS");
    return ok ? 0 : 1;
}
