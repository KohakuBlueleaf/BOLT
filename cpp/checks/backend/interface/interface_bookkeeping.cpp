// Check (docs/implementation.md 9, interface): the interface's bookkeeping on small region
// configurations and on the scenes: the parts of a face sum to its area; the pieces of a
// part (with the dropped ones) sum to its open support; every sampled face point and
// direction falls in exactly one entry, on both sides of a shared part, and the two agree
// (away from the part's boundary, a null set where the sides see different parts);
// hand-over columns sum to 1, its direction part is a permutation for aligned boxes, and the
// hand-over is the identity when both cells cut alike. On the configurations, the scenes of
// the specification, cells with their own counts, regions given by planes and refined grids.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>

#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/regions.hpp"
#include "bolt/scene/scenes.hpp"
#include "common/configs.hpp"
#include "interface_checks.hpp"

using namespace bolt;
using namespace bolt::interface_checks;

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

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    Tally t;
    for (const Scene& s : configs::all()) {
        const bool twin = s.name == "twin_boxes";
        const bool aligned = s.name != "turned_box";
        check(s, 4, 3, t, twin, aligned);
        check(s, 5, 2, t, false, aligned);
        check(configs::moved(s, 10.0, normalize({1.0, 2.0, -0.7}), 37.0 * PI / 180.0,
                             {3.0, -7.0, 11.0}),
              4, 3, t, twin, aligned);
    }
    // The scenes of the specification (regions and meshes; the camera is not used).
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box"}) {
        const Scene s = scene_by_name(name, 4, 4);
        // Scene 5 holds a region turned by 30 degrees: its direction parts are no permutation.
        const bool aligned = std::string(name) != "wall_box";
        check(s, 8, 4, t, false, aligned);
        check(s, 5, 2, t, false, aligned);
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
        }
    }
    // Regions that are not boxes: scenes sphere_tight, prism, ramp at n 8 and 16 (their
    // turned faces give direction parts that are no permutation).
    for (const char* name : {"sphere_tight", "prism", "ramp"}) {
        const Scene s = scene_by_name(name, 4, 4);
        check(s, 8, 4, t, false, false);
        check(s, 16, 4, t, false, false);
    }
    // Refined grids (leaves): the hand-made refinement on six scenes, every identity as on
    // the uniform grid.
    for (const char* name : {"room", "box", "sphere", "two_rooms", "grid_4", "prism"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const std::vector<LeafSplit> splits = hand_refinement(s, 8, 4);
        const bool aligned = std::string(name) != "prism";
        std::printf("  leaves: %s, %zu splits\n", name, splits.size());
        check(s, 8, 4, t, false, aligned, {}, splits);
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
    const bool ok = t.parts < numerics().check_parts_area &&
                    t.pieces < numerics().check_pieces_area &&
                    t.columns < numerics().check_handover_columns &&
                    t.not_one == 0 && t.disagree == 0 && t.missing == 0 && t.failures == 0;
    std::printf("worst: parts %.3e pieces %.3e hand-over %.3e; samples %ld not-one %ld "
                "settled %ld missing %ld disagree %ld identity failures %d -> %s\n",
                t.parts, t.pieces, t.columns, t.samples, t.not_one, t.settled, t.missing,
                t.disagree, t.failures, ok ? "holds" : "FAILS");
    return ok ? 0 : 1;
}
