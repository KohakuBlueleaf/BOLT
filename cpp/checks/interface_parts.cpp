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

#include "bolt/core/squares.hpp"
#include "bolt/empty/table.hpp"
#include "bolt/interface/interface.hpp"
#include "bolt/scene/scenes.hpp"
#include "configs.hpp"

using namespace bolt;

namespace {

    struct Tally {
        double parts = 0.0, pieces = 0.0, columns = 0.0;
        long samples = 0, not_one = 0, settled = 0, disagree = 0, missing = 0;
        int failures = 0;
    };

    void check(const Scene& scene, int n, int K, Tally& t, bool identity, bool aligned,
               const std::vector<CellCounts>& counts = {}) {
        const Interface itf = build_interface(scene, n, K, counts);
        const int R = static_cast<int>(itf.regions.size());
        // Parts of a face sum to its area.
        double parts = 0.0;
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < Region::FACES; ++f) {
                double sum = 0.0;
                for (const int pid : itf.face_parts[itf.face_index(c, f)]) {
                    sum += itf.parts[pid].area;
                }
                const double a = itf.regions[c].face(f).area();
                parts = std::max(parts, std::fabs(sum - a) / a);
            }
        }
        // Pieces of a part, on each of its sides, sum to its open support.
        double pieces = 0.0, blocked = 0.0, dropped = 0.0;
        for (size_t pid = 0; pid < itf.parts.size(); ++pid) {
            const Part& p = itf.parts[pid];
            double side[2] = {0.0, 0.0};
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
            pieces = std::max(pieces, std::fabs(side[0] - p.open_area) / p.area);
            if (p.shared) {
                pieces = std::max(pieces, std::fabs(side[1] - p.open_area) / p.area);
            }
        }
        // The direction parts of the shared parts, both ways.
        std::vector<std::vector<double>> qa(itf.parts.size()), qb(itf.parts.size());
        for (size_t pid = 0; pid < itf.parts.size(); ++pid) {
            if (itf.parts[pid].shared) {
                qa[pid] = direction_hand_over(itf, itf.parts[pid], true, 32);
                qb[pid] = direction_hand_over(itf, itf.parts[pid], false, 32);
            }
        }
        long off_image = 0;
        // Sampled face points and directions: one entry, both sides agree.
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<double> u(0.0, 1.0);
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
            for (int f = 0; f < Region::FACES; ++f) {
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
                    const double z = 2.0 * u(rng) - 1.0, phi = 2.0 * PI * u(rng);
                    const double r = std::sqrt(1.0 - z * z);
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
                            h = h || inside_margin(poly, st) >= -1e-12 / std::max(nu, nv);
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
                        return std::min({p.x, p.y, 1.0 - p.x, 1.0 - p.y}) < 1e-9;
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
                    const std::vector<double>& q = from_a ? qa[piece.part] : qb[piece.part];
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
        double dir_sum = 0.0;
        for (const Part& p : itf.parts) {
            if (!p.shared) {
                continue;
            }
            for (const bool ab : {true, false}) {
                const int Ks = itf.K_of(ab ? p.cell_a : p.cell_b);
                const int Kr = itf.K_of(ab ? p.cell_b : p.cell_a);
                const int KKs = Ks * Ks, KKr = Kr * Kr;
                const int r = Kr % Ks == 0 ? Kr / Ks : 1;
                const double want = 1.0 / (static_cast<double>(r) * r);
                mixed_cols += Ks != Kr ? KKs : 0;
                const std::vector<double> q = direction_hand_over(itf, p, ab, 32, &on_boundary);
                for (int k = 0; k < KKs; ++k) {
                    double sum = 0.0;
                    int hits = 0, nonzero = 0;
                    for (int k2 = 0; k2 < KKr; ++k2) {
                        const double v = q[k2 + KKr * k];
                        sum += v;
                        hits += v == want ? 1 : 0;
                        nonzero += v != 0.0 ? 1 : 0;
                    }
                    dir_cols += 1;
                    dir_sum = std::max(dir_sum, std::fabs(sum - 1.0));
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
        std::vector<double> col(itf.entry_count(), 0.0);
        std::vector<int> col_n(itf.entry_count(), 0);
        int not_identity = 0;
        for (size_t k = 0; k < h.vals.size(); ++k) {
            col[h.cols[k]] += h.vals[k];
            col_n[h.cols[k]] += 1;
        }
        double columns = 0.0;
        int shared_out = 0;
        for (int e = 0; e < itf.entry_count(); ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            if (itf.entry_side(e) != SIDE_OUT || !itf.parts[p.part].shared) {
                continue;
            }
            shared_out += 1;
            columns = std::max(columns, std::fabs(col[e] - 1.0));
            if (identity && (col_n[e] != 1 || std::fabs(col[e] - 1.0) > 1e-12)) {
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
                    const double x = top.point(v).x;
                    left = left || x < 1.95 - 1e-9;
                    right = right || x > 2.05 + 1e-9;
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
                    const double a = area(poly);
                    both = both || (area(clip(q, l.line)) > 1e-12 * a &&
                                    area(clip(q, l.line.flipped())) > 1e-12 * a);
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
            double c, lo, hi;
            Vec2 dir, base;
        };
        long bad = 0;
        const int R = static_cast<int>(itf.regions.size());
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < Region::FACES; ++f) {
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
                    for (int g = 0; g < Region::FACES; ++g) {
                        const RegionFace rg = itf.regions[other].face(g);
                        Vec2 n{dot(pc.eu, rg.normal), dot(pc.ev, rg.normal)};
                        double cc = dot(pc.origin - rg.origin, rg.normal);
                        const double len = std::sqrt(dot(n, n));
                        if (len <= 1e-9) {
                            continue;
                        }
                        n = (1.0 / len) * n;
                        cc /= len;
                        const Vec2 dir{-n.y, n.x}, base = (-cc) * n;
                        double lo = INFINITY, hi = -INFINITY;
                        for (const Polygon& poly : pt.region) {
                            for (const Vec2 v0 : poly) {
                                const Vec2 v = pc.coords(pa.point(v0));
                                if (std::fabs(dot(n, v) + cc) <= 1e-9) {
                                    lo = std::min(lo, dot(dir, v - base));
                                    hi = std::max(hi, dot(dir, v - base));
                                }
                            }
                        }
                        if (!(hi - lo > 1e-9)) {
                            continue;
                        }
                        bool merged = false;
                        for (Line& l : lines) {
                            if (std::fabs(l.n.x - n.x) + std::fabs(l.n.y - n.y) < 1e-9 &&
                                std::fabs(l.c - cc) < 1e-9) {
                                l.lo = std::min(l.lo, lo);
                                l.hi = std::max(l.hi, hi);
                                merged = true;
                            } else if (std::fabs(l.n.x + n.x) + std::fabs(l.n.y + n.y) < 1e-9 &&
                                       std::fabs(l.c + cc) < 1e-9) {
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
                            const double a = area(poly);
                            both = both || (area(clip(q, HalfPlane{l.n, l.base})) > 1e-12 * a &&
                                            area(clip(q, HalfPlane{-1.0 * l.n, l.base})) >
                                                1e-12 * a);
                        }
                    }
                    bad += both ? 1 : 0;
                }
            }
        }
        return bad;
    }

    // The same configuration scaled, turned and moved: the same pieces (areas scaled by
    // scale^2), the same entries and the same hand-over, to rounding.
    double compare_moved(const Scene& scene, int n, int K,
                         const std::vector<CellCounts>& counts = {}) {
        const double scale = 10.0;
        const Interface a = build_interface(scene, n, K, counts);
        const Interface b = build_interface(
            configs::moved(scene, scale, normalize({1.0, 2.0, -0.7}), 37.0 * PI / 180.0,
                           {3.0, -7.0, 11.0}),
            n, K, counts);
        if (a.entry_count() != b.entry_count() || a.pieces.size() != b.pieces.size()) {
            return INFINITY;
        }
        double worst = 0.0, vertex = 0.0, polys = 0.0;
        long near_ties = 0, vertices = 0;
        for (size_t i = 0; i < a.pieces.size(); ++i) {
            const PositionPiece& p = a.pieces[i];
            const PositionPiece& q = b.pieces[i];
            if (p.cell != q.cell || p.face != q.face || p.iu != q.iu || p.iv != q.iv) {
                return INFINITY;
            }
            worst = std::max(worst, std::fabs(q.area / (scale * scale) - p.area) / p.area);
            // The canonical form: the same polygons, vertex by vertex (face coordinates).
            if (p.polygons.size() != q.polygons.size()) {
                std::printf("    piece %zu: %zu polygons against %zu\n", i, p.polygons.size(),
                            q.polygons.size());
                return INFINITY;
            }
            const double scale_st = 1.0 / std::max(a.face_nu[a.face_index(p.cell, p.face)],
                                                   a.face_nv[a.face_index(p.cell, p.face)]);
            for (size_t k = 0; k < p.polygons.size(); ++k) {
                const Polygon& u = p.polygons[k];
                const Polygon& w = q.polygons[k];
                if (u.size() != w.size()) {
                    std::printf("    piece %zu polygon %zu: %zu vertices against %zu\n", i, k,
                                u.size(), w.size());
                    return INFINITY;
                }
                std::vector<double> keys;
                for (size_t v = 0; v < u.size(); ++v) {
                    vertex = std::max({vertex, std::fabs(u[v].x - w[v].x) / scale_st,
                                       std::fabs(u[v].y - w[v].y) / scale_st});
                    keys.push_back(canonical_key(u[v]));
                    vertices += 1;
                }
                std::sort(keys.begin(), keys.end());
                near_ties += (keys.size() > 1 && keys[1] - keys[0] < 1e-12 * scale_st) ? 1 : 0;
            }
            const PlaneCoords pc = a.plane(p.cell, p.face);
            const double held = area(p.polygons) * length(pc.eu) * length(pc.ev);
            polys = std::max(polys, std::fabs(held - p.area) / p.area);
        }
        std::printf("    canonical polygons: %zu pieces, %ld vertices equal one by one, largest "
                    "difference %.2e of the grid cell's side; start-key near ties %ld; "
                    "polygons' area against the piece's %.2e\n",
                    a.pieces.size(), vertices, vertex, near_ties, polys);
        if (!(vertex <= 1e-12) || near_ties > 0 || !(polys <= 1e-12)) {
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
            worst = std::max(worst, std::fabs(ha.vals[k] - hb.vals[k]));
        }
        return worst;
    }

}  // namespace

int main() {
    Tally t;
    const Vec3 axis = normalize({1.0, 2.0, -0.7});
    double moved = 0.0;
    for (const Scene& s : configs::all()) {
        const bool twin = s.name == "twin_boxes";
        const bool aligned = s.name != "turned_box";
        check(s, 4, 3, t, twin, aligned);
        check(s, 5, 2, t, false, aligned);
        check(configs::moved(s, 10.0, axis, 37.0 * PI / 180.0, {3.0, -7.0, 11.0}), 4, 3, t, twin,
              aligned);
        const double m = compare_moved(s, 4, 3);
        std::printf("  %-14s scaled by 10, turned by 37 degrees, moved: worst relative piece area "
                    "and |hand-over value| difference %.2e\n", s.name.c_str(), m);
        moved = std::max(moved, m);
    }
    // The scenes of the specification (regions and meshes; the camera is not used).
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box"}) {
        const Scene s = scene_by_name(name, 4, 4);
        // Scene 5 holds a region turned by 30 degrees: its direction parts are no permutation.
        const bool aligned = std::string(name) != "wall_box";
        check(s, 8, 4, t, false, aligned);
        check(s, 5, 2, t, false, aligned);
        const double m = compare_moved(s, 8, 4);
        std::printf("  %-14s scaled by 10, turned by 37 degrees, moved: worst relative piece area "
                    "and |hand-over value| difference %.2e\n", name, m);
        moved = std::max(moved, m);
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
            const double m = compare_moved(s, 8, 4, counts);
            std::printf("  %-14s mixed, scaled by 10, turned by 37 degrees, moved: worst "
                        "relative piece area and |hand-over value| difference %.2e\n",
                        run.scene, m);
            moved = std::max(moved, m);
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
              "emitting_box", "open_sky"}) {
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
            const double m = compare_moved(s, 8, 4);
            moved = std::max(moved, m);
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
    // The grid counts a face, for one scene.
    {
        const Scene s = scene_by_name("box", 4, 4);
        const Interface itf = build_interface(s, 8, 4);
        std::printf("grid counts (n = 8), scene box:\n");
        for (size_t c = 0; c < itf.regions.size(); ++c) {
            std::printf("  %-10s", itf.regions[c].name.c_str());
            for (int f = 0; f < Region::FACES; ++f) {
                const int fi = itf.face_index(static_cast<int>(c), f);
                std::printf(" f%d %dx%d", f, itf.face_nu[fi], itf.face_nv[fi]);
            }
            std::printf("\n");
        }
    }
    const bool ok = moved <= 1e-12 && t.parts < 1e-12 && t.pieces < 1e-12 && t.columns < 1e-12 &&
                    t.not_one == 0 && t.disagree == 0 && t.missing == 0 && t.failures == 0;
    std::printf("worst: moved %.3e parts %.3e pieces %.3e hand-over %.3e; samples %ld not-one %ld "
                "settled %ld missing %ld disagree %ld identity failures %d -> %s\n",
                moved, t.parts, t.pieces, t.columns, t.samples, t.not_one, t.settled, t.missing,
                t.disagree, t.failures, ok ? "holds" : "FAILS");
    return ok ? 0 : 1;
}
