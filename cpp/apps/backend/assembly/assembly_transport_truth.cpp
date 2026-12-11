// The transport H (the hand-over across shared parts and the empty space's table)
// against an independent truth that needs no solve, no lamp and no picture
// (docs/implementation.md 3, 3.2, 4): lines. For an out-entry (a position piece and a
// direction square), lines drawn uniformly in its measure (a point uniform in the
// piece, a direction uniform in the square: the concentric map is uniform in projected
// solid angle) are followed in a straight line (across a shared part into the touching
// cell; from an exposed part to the first region they enter) and counted where they
// enter a cell's face: that count over the number of lines is the column of H.
//
// What is printed, with every real the model's or the lines' by pairs of faces:
//   1. the model's own identities: the columns (hand-over alone 1, table plus sink plus
//   lost
//      1), the rows (light of radiance 1 leaving every out-entry arrives as radiance 1
//      on every in-entry that sees only the scene: sum_o H[e, o] nu(o) = nu(e)), by
//      face;
//   2. the flux between faces, FLUX(A -> B) = sum_{o in A} nu(o) sum_{e in B} H[e, o]:
//   the
//      model's against the lines', with the lines' standard error and z, split into the
//      hand-over's and the table's share of the model; the geometry is reciprocal, so
//      FLUX(A -> B) = FLUX(B -> A) in the model and in the lines;
//   3. the same one level finer (an out-piece to an in-face; an out-entry to an
//   in-entry)
//      for the pairs held beyond 3 errors.
//
// Usage: assembly_transport_truth [--numerics=FILE] SCENE [key=value ...]
// Keys (every count is an argument): n, K (the cells' bins), hm, q, s (the assembly's
// lattices), lines (lines for each out-entry), seed, top (pairs listed), focus (a list
// cell:face,cell:face of in-faces whose senders are listed in full), fine=1 (the finer
// levels), landface=cell:face (the table's partition for one direction at a time on a
// face's pieces, against lines), c (the strata's c in thousandths, 0: no strata; the
// table made again with it), rimface=cell:face (the rim sub-squares
// of a face: what the table's rule does with them), rimtest=R:r (the outer R rings of
// sub-squares refined to r x r), only (1: refine only those the table does not divide,
// 2: only those it does), tally=PATH (the flux the particles carry out of every entry,
// as the weights of the radiance instead of 1: run once through the frame and the tally
// as solve_truth does and kept in PATH; tallyn, tallyp: batches and particles a batch,
// lamp: the lamp end's lines).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "common/fog_room.hpp"
#include "frontend/kinds_solve_scenes.hpp"

using namespace bolt;

namespace {

    bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() &&
               s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    Scene load_scene(const std::string& name) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, 16, 16) : scene_by_name(name, 16, 16);
    }

    // A small generator (splitmix64) and its uniform in [0, 1).
    struct Rng {
        std::uint64_t s;
        std::uint64_t next() {
            std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }
        Real uniform() {
            return static_cast<Real>(next() >> 11) / static_cast<Real>(1ULL << 53);
        }
    };

    // A point uniform in the area of a set of convex polygons (their coordinates are
    // affine in the plane, so uniform in these is uniform in the plane).
    Vec2 sample_set(const ConvexSet& set, const std::vector<Real>& cumulative,
                    Rng& rng) {
        const Real pick = rng.uniform() * cumulative.back();
        std::size_t i = 0;
        while (i + 1 < set.size() && cumulative[i] < pick) {
            ++i;
        }
        const Polygon& p = set[i];
        // A fan of triangles about the first vertex, by area.
        std::vector<Real> tri;
        Real sum = 0.0;
        for (std::size_t k = 1; k + 1 < p.size(); ++k) {
            const Vec2 a = p[k] - p[0], b = p[k + 1] - p[0];
            sum += 0.5 * std::fabs(a.x * b.y - a.y * b.x);
            tri.push_back(sum);
        }
        const Real t = rng.uniform() * sum;
        std::size_t k = 0;
        while (k + 1 < tri.size() && tri[k] < t) {
            ++k;
        }
        Real u = rng.uniform(), v = rng.uniform();
        if (u + v > 1.0) {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        return p[0] + u * (p[k + 1] - p[0]) + v * (p[k + 2] - p[0]);
    }

    // The first region a line from x along w enters (a region other than `own`): its
    // index, the face through which it enters and the distance; region -1 when none.
    struct Hit {
        int region = -1, face = -1;
        Real t = 0.0;
    };

    Hit first_region(const Interface& itf, int own, Vec3 x, Vec3 w) {
        Hit best;
        for (int r = 0; r < static_cast<int>(itf.regions.size()); ++r) {
            if (r == own) {
                continue;
            }
            Real t_in = 0.0, t_out = INFINITY;
            int in_face = -1;
            bool miss = false;
            for (int f = 0; f < itf.face_count(r) && !miss; ++f) {
                const Region::Plane pl = itf.regions[r].plane(f);
                const Real dn = dot(w, pl.normal);
                const Real h = dot(pl.point - x, pl.normal);
                if (dn < 0.0) {
                    const Real t = h / dn;
                    if (t > t_in) {
                        t_in = t;
                        in_face = f;
                    }
                } else if (dn > 0.0) {
                    t_out = std::min(t_out, h / dn);
                } else if (h < 0.0) {
                    miss = true;
                }
            }
            if (miss || in_face < 0 || !(t_in < t_out)) {
                continue;
            }
            if (best.region < 0 || t_in < best.t) {
                best = {r, in_face, t_in};
            }
        }
        return best;
    }

    // The table's own decision for the sub-square (gu, gv) of the N x N sub-squares of
    // a piece's squares (table.cpp, empty_table: "near the rim"): whether it is divided
    // into strata, written out from section 4; `skipped` counts the receivers of the
    // centre's landing that the move leaves out (the sub-square's inner or outer edge
    // does not reach their plane), `parallel` those among them the outer edge runs
    // parallel to.
    struct StrataDecision {
        bool strata = false;
        long skipped = 0, parallel = 0;
        std::vector<int> centre_faces;
    };

    Vec3 piece_centroid(const Interface& itf, const PositionPiece& pp) {
        const PlaneCoords pl = itf.plane(pp.cell, pp.face);
        Real twice = 0.0;
        Vec2 m{0.0, 0.0};
        for (const Polygon& poly : pp.polygons) {
            for (std::size_t i = 0; i < poly.size(); ++i) {
                const Vec2 u = poly[i], v = poly[(i + 1) % poly.size()];
                const Real cr = u.x * v.y - v.x * u.y;
                twice += cr;
                m = m + cr * (u + v);
            }
        }
        return pl.point((1.0 / (3.0 * twice)) * m);
    }

    StrataDecision strata_decision(const Interface& itf, const ReceiverIndex& index,
                                   int pid, const Frame& frame, Vec3 centroid, int gu,
                                   int gv, int N, Real cc) {
        StrataDecision out;
        const Real reach = numerics().strata_plane_reach;
        const Vec2 ctr{Real((gu + 0.5) / N), Real((gv + 0.5) / N)};
        const Landing l =
            land(itf, index, pid, face_square_direction(frame, ctr, true));
        const bool across_u = std::fabs(2 * ctr.x - 1) >= std::fabs(2 * ctr.y - 1);
        const Vec2 in_edge = across_u ? Vec2{Real(static_cast<Real>(gu) / N), ctr.y}
                                      : Vec2{ctr.x, Real(static_cast<Real>(gv) / N)};
        const Vec2 out_edge = across_u
                                  ? Vec2{Real(static_cast<Real>(gu + 1) / N), ctr.y}
                                  : Vec2{ctr.x, Real(static_cast<Real>(gv + 1) / N)};
        const Vec3 e1 = face_square_direction(frame, in_edge, true);
        const Vec3 e2 = face_square_direction(frame, out_edge, true);
        Real move = 0.0;
        for (const int e : l.entries) {
            const PositionPiece& rp =
                itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))];
            out.centre_faces.push_back(itf.face_index(rp.cell, rp.face));
            const RegionFace rf =
                itf.regions[static_cast<std::size_t>(rp.cell)].face(rp.face);
            const Real g1 = dot(e1, rf.normal), g2 = dot(e2, rf.normal);
            if (!(g1 < -reach) || !(g2 < -reach)) {
                ++out.skipped;
                out.parallel += std::fabs(g2) <= reach ? 1 : 0;
                continue;
            }
            const Real h = dot(rf.origin - centroid, rf.normal);
            const Real t1 = h / g1, t2 = h / g2;
            if (!(t1 > 0.0) || !(t2 > 0.0)) {
                continue;
            }
            move = std::max<Real>(move, length(t1 * e1 - t2 * e2) / std::sqrt(rp.area));
        }
        out.strata = move / cc * (1.0 - numerics().strata_count_tie) > 1.0;
        return out;
    }

    // Statistics of one flux: the model's value, the lines' value and the lines'
    // variance.
    struct Flux {
        Real model = 0.0, model_hand = 0.0, model_table = 0.0, lines = 0.0, var = 0.0;
    };

} // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int k = 1; k < argc; ++k) {
        const char* eq = std::strchr(argv[k], '=');
        if (eq && std::strncmp(argv[k], "--", 2) != 0) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else if (std::strncmp(argv[k], "--", 2) != 0) {
            positional.push_back(argv[k]);
        }
    }
    if (positional.size() != 1) {
        std::fprintf(stderr, "usage: %s SCENE [key=value ...]\n", argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)), q = static_cast<int>(key("q", 4)),
              s = static_cast<int>(key("s", 8));
    const long lines = key("lines", 4000);
    const std::uint64_t seed = static_cast<std::uint64_t>(key("seed", 5));
    const int top = static_cast<int>(key("top", 25));
    const bool fine = key("fine", 1) != 0;
    std::vector<int> focus; // face indices of the interface (cell * faces + face)

    // The scene: a kind's own (kinds_solve, by name) or a scene of scenes.hpp or the kit (the
    // triangle kind). The walks' cut: the scene's, or 64 events for a kind's own.
    std::vector<UnifiedCell> cells;
    int events_cut = 64;
    {
        kinds_solve::Counts kc;
        kc.n = n, kc.K = K, kc.hm = hm, kc.q = q, kc.s = s;
        cells = kinds_solve::scene(positional[0], kc);
        if (cells.empty() && positional[0].rfind("fog:", 0) == 0) {
            // The fog room (checks/common/fog_room.hpp): fog:SIGMA:G, albedo 0.8.
            const std::size_t second = positional[0].find(':', 4);
            const Real sigma = static_cast<Real>(std::atof(positional[0].substr(4, second - 4).c_str()));
            const Real g = static_cast<Real>(std::atof(positional[0].substr(second + 1).c_str()));
            cells = fog_room::cells({sigma, {0.8, 0.8, 0.8}, g}, n, K, 3, 6, 11);
        }
        if (cells.empty()) {
            const std::shared_ptr<const Scene> scene =
                std::make_shared<const Scene>(load_scene(positional[0]));
            UnifiedScene unified = unified_scene(scene, n, K);
            cells = std::move(unified.cells);
            events_cut = walk_cut(largest_albedo(*scene));
        }
    }
    const AssembledScene as = assemble(cells, hm, q, s);
    const Interface& itf = as.faces;
    // The table as the assembly made it, or, with c (in thousandths) given, made again with
    // that c (0: no strata), to see what the rule does.
    const EmptyTable table =
        keys.count("c") ? empty_table(itf, q, s, static_cast<Real>(key("c", 250)) / 1000.0)
                        : as.table;
    const int E = itf.entry_count();
    const int F = itf.face_total();
    std::printf("scene %s: %zu cells, %d faces, %zu pieces, %d entries; n %d K %d hm "
                "%d q %d s %d; "
                "%ld lines an out-entry\n",
                positional[0].c_str(), as.faces.regions.size(), F, itf.pieces.size(), E,
                n, K, hm, q, s, lines);

    // Face labels: the unified cell's number and its face (as the solve_truth prints
    // them).
    std::vector<std::pair<int, int>> face_label(static_cast<std::size_t>(F));
    for (int c = 0; c < static_cast<int>(itf.regions.size()); ++c) {
        for (int f = 0; f < itf.face_count(c); ++f) {
            face_label[static_cast<std::size_t>(itf.face_index(c, f))] = {
                as.cell_of_face_cell[c], f};
        }
    }
    const auto label = [&](int fi) {
        char b[32];
        std::snprintf(b, sizeof b, "(%d,%d)",
                      face_label[static_cast<std::size_t>(fi)].first,
                      face_label[static_cast<std::size_t>(fi)].second);
        return std::string(b);
    };
    const auto face_of_entry = [&](int e) {
        const PositionPiece& p =
            itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))];
        return itf.face_index(p.cell, p.face);
    };
    if (const auto it = keys.find("focus"); it != keys.end()) {
        std::string list = it->second + ",";
        std::size_t at = 0;
        while (at < list.size()) {
            const std::size_t comma = list.find(',', at);
            const std::string item = list.substr(at, comma - at);
            const std::size_t colon = item.find(':');
            const int uc = std::atoi(item.substr(0, colon).c_str());
            const int uf = std::atoi(item.substr(colon + 1).c_str());
            for (int fi = 0; fi < F; ++fi) {
                if (face_label[static_cast<std::size_t>(fi)] ==
                    std::make_pair(uc, uf)) {
                    focus.push_back(fi);
                }
            }
            at = comma + 1;
        }
    }

    // The flux each out-entry sends (the radiance's weight): its measure (radiance 1),
    // or the flux the particles carry out of it (tally=PATH), with each face's in-flux
    // and its error.
    std::vector<Real> flux(static_cast<std::size_t>(E), 0.0);
    std::vector<Real> tally_in(static_cast<std::size_t>(F), 0.0),
        tally_in_err(static_cast<std::size_t>(F), 0.0);
    std::vector<Real> after_all(static_cast<std::size_t>(E), 0.0),
        after_err_all(static_cast<std::size_t>(E), 0.0);
    const bool use_tally = keys.count("tally") > 0;
    for (int e = 0; e < E; ++e) {
        if (itf.entry_side(e) == SIDE_OUT) {
            flux[static_cast<std::size_t>(e)] = itf.measure(e);
        }
    }
    if (use_tally) {
        const std::string path = keys["tally"];
        std::vector<Real>& after = after_all;
        std::ifstream in(path, std::ios::binary);
        if (in) {
            in.read(reinterpret_cast<char*>(after.data()),
                    static_cast<std::streamsize>(E * sizeof(Real)));
            in.read(reinterpret_cast<char*>(after_err_all.data()),
                    static_cast<std::streamsize>(E * sizeof(Real)));
            in.read(reinterpret_cast<char*>(tally_in.data()),
                    static_cast<std::streamsize>(F * sizeof(Real)));
            in.read(reinterpret_cast<char*>(tally_in_err.data()),
                    static_cast<std::streamsize>(F * sizeof(Real)));
            std::printf("tally: read from %s\n", path.c_str());
        } else {
            const int batches = static_cast<int>(key("tallyn", 32));
            const long particles = key("tallyp", 262144);
            const long lamp_lines = key("lamp", 4000000);
            const int events = events_cut, steps = 4 * events;
            LampCounts lamp;
            lamp.lines = lamp_lines;
            lamp.direction_side = 16;
            lamp.max_events = events;
            lamp.max_steps = steps;
            lamp.channel_length = 4;
            lamp.stream = 11;
            FrameCounts fc;
            fc.handover_m = hm;
            fc.table_q = q;
            fc.table_s = s;
            fc.builder.l_p = 3;
            fc.builder.l_d = 6;
            fc.builder.max_events = events;
            fc.builder.stream = 11;
            fc.solve.max_rounds = 2000;
            FrameResult frame = run_frame(cells, fc, standard_stages(lamp));
            const AssembledScene& fs = frame.scene();
            std::vector<std::vector<int>> lists(static_cast<std::size_t>(F));
            std::vector<int> list_face;
            for (int e = 0; e < E; ++e) {
                if (itf.entry_side(e) == SIDE_IN) {
                    lists[static_cast<std::size_t>(face_of_entry(e))].push_back(e);
                }
            }
            TallyCounts tc;
            tc.batches = batches;
            tc.particles = particles;
            tc.max_events = events;
            tc.max_steps = steps;
            tc.stream = 11 + 1000;
            const ParticleTally tally = particle_tally(frame.carrier(), fs, tc, lists);
            for (int e = 0; e < E; ++e) {
                const Colour c = tally.after.mean[static_cast<std::size_t>(e)];
                after[static_cast<std::size_t>(e)] = (c.x + c.y + c.z) / 3.0;
                const Colour ce = tally.after.error[static_cast<std::size_t>(e)];
                after_err_all[static_cast<std::size_t>(e)] = (ce.x + ce.y + ce.z) / 3.0;
            }
            for (int fi = 0; fi < F; ++fi) {
                const Colour c = tally.block_after.mean[static_cast<std::size_t>(fi)];
                const Colour er = tally.block_after.error[static_cast<std::size_t>(fi)];
                tally_in[static_cast<std::size_t>(fi)] = (c.x + c.y + c.z) / 3.0;
                tally_in_err[static_cast<std::size_t>(fi)] = (er.x + er.y + er.z) / 3.0;
            }
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(after.data()),
                      static_cast<std::streamsize>(E * sizeof(Real)));
            out.write(reinterpret_cast<const char*>(after_err_all.data()),
                      static_cast<std::streamsize>(E * sizeof(Real)));
            out.write(reinterpret_cast<const char*>(tally_in.data()),
                      static_cast<std::streamsize>(F * sizeof(Real)));
            out.write(reinterpret_cast<const char*>(tally_in_err.data()),
                      static_cast<std::streamsize>(F * sizeof(Real)));
            std::printf("tally: %d batches x %ld particles, kept in %s\n", batches,
                        particles, path.c_str());
        }
        for (int e = 0; e < E; ++e) {
            if (itf.entry_side(e) == SIDE_OUT) {
                flux[static_cast<std::size_t>(e)] = after[static_cast<std::size_t>(e)];
            }
        }
    }

    // ---- 1. the model's identities ----
    // H = hand-over + table, by out-entry; the columns and the rows.
    std::vector<Real> col_hand(static_cast<std::size_t>(E), 0.0),
        col_table(static_cast<std::size_t>(E), 0.0);
    std::vector<Real> row_hand(static_cast<std::size_t>(E), 0.0),
        row_table(static_cast<std::size_t>(E), 0.0);
    for (std::size_t i = 0; i < as.handover.vals.size(); ++i) {
        col_hand[static_cast<std::size_t>(as.handover.cols[i])] += as.handover.vals[i];
        row_hand[static_cast<std::size_t>(as.handover.rows[i])] +=
            as.handover.vals[i] * itf.measure(as.handover.cols[i]);
    }
    for (std::size_t i = 0; i < table.G.vals.size(); ++i) {
        col_table[static_cast<std::size_t>(table.G.cols[i])] += table.G.vals[i];
        row_table[static_cast<std::size_t>(table.G.rows[i])] +=
            table.G.vals[i] * itf.measure(table.G.cols[i]);
    }
    Real worst_hand = 0.0, worst_table = 0.0;
    int worst_hand_e = -1, worst_table_e = -1;
    for (int e = 0; e < E; ++e) {
        if (itf.entry_side(e) != SIDE_OUT) {
            continue;
        }
        const std::size_t u = static_cast<std::size_t>(e);
        const bool shared =
            itf.parts[itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))].part]
                .shared;
        if (shared) {
            const Real d = std::fabs(col_hand[u] - 1.0);
            if (d > worst_hand) {
                worst_hand = d;
                worst_hand_e = e;
            }
        } else {
            const Real d =
                std::fabs(col_table[u] + table.sink[u] + table.lost[u] - 1.0);
            if (d > worst_table) {
                worst_table = d;
                worst_table_e = e;
            }
        }
    }
    std::printf("\n1. THE MODEL'S IDENTITIES\n  columns: hand-over alone, worst |sum - "
                "1| %.3g (entry %d); table + sink + "
                "lost, worst |sum - 1| %.3g (entry %d)\n",
                worst_hand, worst_hand_e, worst_table, worst_table_e);
    // By in-face: the rows' sum against the measure.
    std::vector<Real> face_nu_in(static_cast<std::size_t>(F), 0.0),
        face_row_hand(static_cast<std::size_t>(F), 0.0),
        face_row_table(static_cast<std::size_t>(F), 0.0),
        face_nu_out(static_cast<std::size_t>(F), 0.0),
        face_sink(static_cast<std::size_t>(F), 0.0),
        face_lost(static_cast<std::size_t>(F), 0.0);
    std::vector<char> face_shared_any(static_cast<std::size_t>(F), 0);
    for (int e = 0; e < E; ++e) {
        const int fi = face_of_entry(e);
        const std::size_t u = static_cast<std::size_t>(e);
        const bool shared =
            itf.parts[itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))].part]
                .shared;
        if (itf.entry_side(e) == SIDE_IN) {
            face_nu_in[static_cast<std::size_t>(fi)] += itf.measure(e);
            face_row_hand[static_cast<std::size_t>(fi)] += row_hand[u];
            face_row_table[static_cast<std::size_t>(fi)] += row_table[u];
        } else {
            face_nu_out[static_cast<std::size_t>(fi)] += itf.measure(e);
            face_sink[static_cast<std::size_t>(fi)] += table.sink[u] * itf.measure(e);
            face_lost[static_cast<std::size_t>(fi)] += table.lost[u] * itf.measure(e);
        }
        if (shared) {
            face_shared_any[static_cast<std::size_t>(fi)] = 1;
        }
    }
    {
        Real w = 0.0, w2 = 0.0, wmax = 0.0;
        int at = -1;
        for (int fi = 0; fi < F; ++fi) {
            const Real nu = face_nu_in[static_cast<std::size_t>(fi)];
            const Real row = (face_row_hand[static_cast<std::size_t>(fi)] +
                              face_row_table[static_cast<std::size_t>(fi)]) /
                             std::max<Real>(1e-300, nu);
            if (nu > 0.0 && row > 0.5) {
                w += nu;
                w2 += nu * (row - 1.0) * (row - 1.0);
                if (std::fabs(row - 1.0) > wmax) {
                    wmax = std::fabs(row - 1.0);
                    at = fi;
                }
            }
        }
        std::printf("  rows: flux-weighted rms of (row - 1) over the faces that see "
                    "the scene: %.5f; the largest |row - 1| "
                    "%.5f at face %s\n",
                    w > 0.0 ? std::sqrt(w2 / w) : 0.0, wmax,
                    at >= 0 ? label(at).c_str() : "-");
    }
    std::vector<Real> ref_in = face_nu_in;
    if (use_tally) {
        ref_in = tally_in;
    }
    std::printf("  rows by face (in-flux the model gives a face when every out-entry "
                "radiates radiance 1, over the "
                "face's measure; hand-over's part + table's part; the face's sink "
                "share of its own out-flux):\n");
    for (int fi = 0; fi < F; ++fi) {
        const Real nu = face_nu_in[static_cast<std::size_t>(fi)];
        if (!(nu > 0.0)) {
            continue;
        }
        std::printf(
            "   face %-8s in-measure %.4f: row %.5f = hand %.5f + table %.5f%s; sink "
            "share of out %.4f, "
            "lost %.2e\n",
            label(fi).c_str(), nu,
            (face_row_hand[static_cast<std::size_t>(fi)] +
             face_row_table[static_cast<std::size_t>(fi)]) /
                nu,
            face_row_hand[static_cast<std::size_t>(fi)] / nu,
            face_row_table[static_cast<std::size_t>(fi)] / nu,
            face_shared_any[static_cast<std::size_t>(fi)] ? " (has a shared part)" : "",
            face_sink[static_cast<std::size_t>(fi)] /
                face_nu_out[static_cast<std::size_t>(fi)],
            face_lost[static_cast<std::size_t>(fi)] /
                face_nu_out[static_cast<std::size_t>(fi)]);
    }

    // ---- 2. the lines ----
    // The out-entries; for each the lines' landing counts by in-entry.
    std::vector<int> outs;
    for (int e = 0; e < E; ++e) {
        if (itf.entry_side(e) == SIDE_OUT) {
            outs.push_back(e);
        }
    }
    std::vector<std::vector<std::pair<int, long>>> landed(static_cast<std::size_t>(E));
    std::vector<long> sink_count(static_cast<std::size_t>(E), 0),
        none_count(static_cast<std::size_t>(E), 0);
    const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 8)
    for (int oi = 0; oi < static_cast<int>(outs.size()); ++oi) {
        const int e = outs[static_cast<std::size_t>(oi)];
        const int pid = itf.entry_piece(e);
        const PositionPiece& piece = itf.pieces[static_cast<std::size_t>(pid)];
        const Part& part = itf.parts[static_cast<std::size_t>(piece.part)];
        const int cell = piece.cell, face = piece.face;
        const PlaneCoords pe = itf.plane(cell, face);
        const Frame frame = itf.regions[static_cast<std::size_t>(cell)].frame(face);
        const int Kc = itf.K_of(cell);
        const int k = itf.entry_square(e);
        const int ku = k % Kc, kv = k / Kc;
        std::vector<Real> cumulative;
        Real acc = 0.0;
        for (const Polygon& p : piece.polygons) {
            acc += area(p);
            cumulative.push_back(acc);
        }
        Rng rng{seed * 1000003ULL + static_cast<std::uint64_t>(e) * 7919ULL + 17ULL};
        std::map<int, long> counts;
        long sink = 0, none = 0;
        for (long l = 0; l < lines; ++l) {
            const Vec2 st = sample_set(piece.polygons, cumulative, rng);
            const Vec3 x = pe.point(st);
            const Vec2 sq{Real((ku + rng.uniform()) / Kc),
                          Real((kv + rng.uniform()) / Kc)};
            const Vec3 w = face_square_direction(frame, sq, true);
            int tc, tf;
            Vec3 y = x;
            if (part.shared) {
                tc = part.cell_a == cell ? part.cell_b : part.cell_a;
                tf = part.cell_a == cell ? part.face_b : part.face_a;
            } else {
                const Hit h = first_region(itf, cell, x, w);
                if (h.region < 0) {
                    sink += 1;
                    continue;
                }
                tc = h.region;
                tf = h.face;
                y = x + h.t * w;
            }
            // The direction w points into the cell (against the face's normal): an
            // in-entry.
            const int ent = find_entry_at(itf, tc, tf, y, w);
            if (ent < 0) {
                none += 1;
                continue;
            }
            counts[ent] += 1;
        }
        landed[static_cast<std::size_t>(e)].assign(counts.begin(), counts.end());
        sink_count[static_cast<std::size_t>(e)] = sink;
        none_count[static_cast<std::size_t>(e)] = none;
    }
    std::printf(
        "\n2. THE LINES: %zu out-entries x %ld lines, %.1f s\n", outs.size(), lines,
        std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count());

    // Flux between faces.
    std::map<std::pair<int, int>, Flux> pair;
    std::vector<Real> out_lines_total(static_cast<std::size_t>(F), 0.0);
    Real none_flux = 0.0, sink_flux_lines = 0.0, sink_flux_model = 0.0, all_flux = 0.0;
    // The model's column of an out-entry, by in-entry.
    std::vector<std::vector<std::pair<int, std::pair<Real, int>>>> model_col(
        static_cast<std::size_t>(E));
    for (std::size_t i = 0; i < as.handover.vals.size(); ++i) {
        model_col[static_cast<std::size_t>(as.handover.cols[i])].push_back(
            {as.handover.rows[i], {as.handover.vals[i], 0}});
    }
    for (std::size_t i = 0; i < table.G.vals.size(); ++i) {
        model_col[static_cast<std::size_t>(table.G.cols[i])].push_back(
            {table.G.rows[i], {table.G.vals[i], 1}});
    }
    for (const int e : outs) {
        const std::size_t u = static_cast<std::size_t>(e);
        const Real nu = flux[u];
        const int A = face_of_entry(e);
        all_flux += nu;
        sink_flux_model += nu * table.sink[u];
        sink_flux_lines +=
            nu * static_cast<Real>(sink_count[u]) / static_cast<Real>(lines);
        none_flux += nu * static_cast<Real>(none_count[u]) / static_cast<Real>(lines);
        // By target face: the lines' fraction and its variance.
        std::map<int, long> by_face;
        for (const auto& [ent, c] : landed[u]) {
            by_face[face_of_entry(ent)] += c;
        }
        for (const auto& [B, c] : by_face) {
            Flux& f = pair[{A, B}];
            const Real frac = static_cast<Real>(c) / static_cast<Real>(lines);
            f.lines += nu * frac;
            f.var += nu * nu * frac * (1.0 - frac) / static_cast<Real>(lines);
        }
    }
    // The model's fluxes.
    for (const int e : outs) {
        const std::size_t u = static_cast<std::size_t>(e);
        const Real nu = flux[u];
        const int A = face_of_entry(e);
        for (const auto& [row, vk] : model_col[u]) {
            Flux& f = pair[{A, face_of_entry(row)}];
            const Real v = nu * vk.first;
            f.model += v;
            (vk.second == 0 ? f.model_hand : f.model_table) += v;
        }
    }
    std::printf("  total out-flux (radiance 1): %.5f; sink: model %.5f lines %.5f; "
                "lines that land on no entry "
                "(blocked, a dropped piece, a plane): %.2e\n",
                all_flux, sink_flux_model, sink_flux_lines, none_flux);

    // By in-face: the model's and the lines' in-flux against the in-measure.
    std::vector<Flux> in_face(static_cast<std::size_t>(F));
    for (const auto& [ab, f] : pair) {
        Flux& g = in_face[static_cast<std::size_t>(ab.second)];
        g.model += f.model;
        g.model_hand += f.model_hand;
        g.model_table += f.model_table;
        g.lines += f.lines;
        g.var += f.var;
    }
    std::printf("  in-flux by face over the face's in-measure (uniform radiance: 1 "
                "where the face sees only the "
                "scene): model | lines +- error | z\n");
    for (int fi = 0; fi < F; ++fi) {
        const Real nu = ref_in[static_cast<std::size_t>(fi)];
        const Flux& g = in_face[static_cast<std::size_t>(fi)];
        if (!(nu > 0.0)) {
            continue;
        }
        const Real err = std::sqrt(g.var);
        std::printf("   face %-8s model %.5f | lines %.5f +- %.5f | model - lines "
                    "%+.5f (%+.1f errors)",
                    label(fi).c_str(), g.model / nu, g.lines / nu, err / nu,
                    (g.model - g.lines) / nu,
                    err > 0.0 ? (g.model - g.lines) / err : 0.0);
        if (use_tally && tally_in_err[static_cast<std::size_t>(fi)] > 0.0) {
            const Real te = tally_in_err[static_cast<std::size_t>(fi)];
            // the tally's flux is the reference (1); the model's and the lines' flux
            // against it
            std::printf(" | against the particles' in-flux (error %.5f): model %+.5f "
                        "(%+.1f errors), lines %+.5f (%+.1f errors)",
                        te / nu, (g.model - nu) / nu,
                        (g.model - nu) / std::sqrt(te * te + 1e-300),
                        (g.lines - nu) / nu,
                        (g.lines - nu) / std::sqrt(te * te + g.var + 1e-300));
        }
        std::printf("\n");
    }

    // Pairs, by |z|.
    struct Row {
        int A, B;
        Flux f;
        Real z;
    };
    std::vector<Row> rows;
    for (const auto& [ab, f] : pair) {
        const Real err = std::sqrt(f.var);
        // A model value with no line on it has no error: the rule's own scatter: show
        // the error as the one line's worth.
        const Real e2 = err > 0.0 ? err
                                  : std::sqrt(f.model * f.model) /
                                        std::sqrt(static_cast<Real>(lines));
        rows.push_back(
            {ab.first, ab.second, f, e2 > 0.0 ? (f.model - f.lines) / e2 : Real(0)});
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        return std::fabs(a.z) > std::fabs(b.z);
    });
    {
        Real sq = 0.0, sq_hand = 0.0;
        long n_pairs = 0, n_hand = 0, beyond3 = 0;
        for (const Row& r : rows) {
            if (r.f.var > 0.0) {
                (r.f.model_table > 0.0 ? sq : sq_hand) += r.z * r.z;
                (r.f.model_table > 0.0 ? n_pairs : n_hand) += 1;
                beyond3 += std::fabs(r.z) > 3.0 && r.f.model_table > 0.0 ? 1 : 0;
            }
        }
        std::printf("  pairs with a table part: %ld, rms z %.2f, beyond 3 errors %ld\n", n_pairs,
                    n_pairs > 0 ? std::sqrt(sq / static_cast<Real>(n_pairs)) : 0.0, beyond3);
        const EmptyTable::Counts& c = table.counts;
        std::printf("  table: q %d s %d c %.3f, values %ld, directions %ld, strata samples %ld, strata %ld, at "
                    "cap %ld\n", table.q, table.s, table.c, c.values, c.directions, c.strata_samples, c.strata,
                    c.at_cap);
        if (key("tabletime", 0) != 0) {
            const auto t1 = std::chrono::steady_clock::now();
            const EmptyTable again = empty_table(itf, q, s, table.c);
            std::printf("  table again: %.2f s (%ld values)\n",
                        std::chrono::duration<Real>(std::chrono::steady_clock::now() - t1).count(),
                        again.counts.values);
        }
    }
    std::printf("\n  FLUX(A -> B) by pairs of faces, the largest |z| first (model = "
                "hand-over + table; lines +- "
                "error; share of the receiving face's in-measure):\n");
    for (int i = 0; i < top && i < static_cast<int>(rows.size()); ++i) {
        const Row& r = rows[static_cast<std::size_t>(i)];
        const Real nu = ref_in[static_cast<std::size_t>(r.B)];
        std::printf("   %-8s -> %-8s model %.6f (hand %.6f table %.6f) lines %.6f +- "
                    "%.6f  z %+.1f   rel dev %+.4f  "
                    "of B's in %.4f\n",
                    label(r.A).c_str(), label(r.B).c_str(), r.f.model, r.f.model_hand,
                    r.f.model_table, r.f.lines, std::sqrt(r.f.var), r.z,
                    r.f.lines > 0.0 ? r.f.model / r.f.lines - 1.0 : 0.0,
                    nu > 0.0 ? r.f.lines / nu : 0.0);
    }
    // Reciprocity of the pairs.
    {
        Real worst = 0.0, worst_lines = 0.0;
        std::pair<int, int> at{-1, -1}, at_lines{-1, -1};
        for (const auto& [ab, f] : pair) {
            const auto it = pair.find({ab.second, ab.first});
            if (it == pair.end() || ab.first > ab.second) {
                continue;
            }
            const Real big = std::max(f.model, it->second.model);
            if (big > 1e-3) {
                const Real d = std::fabs(f.model - it->second.model) / big;
                if (d > worst) {
                    worst = d;
                    at = ab;
                }
            }
            const Real bl = std::max(f.lines, it->second.lines);
            if (bl > 1e-3) {
                const Real d = std::fabs(f.lines - it->second.lines) / bl;
                if (d > worst_lines) {
                    worst_lines = d;
                    at_lines = ab;
                }
            }
        }
        std::printf("  reciprocity FLUX(A -> B) = FLUX(B -> A), worst relative "
                    "difference over pairs above 1e-3: "
                    "model %.4f at %s-%s; lines %.4f at %s-%s\n",
                    worst, at.first >= 0 ? label(at.first).c_str() : "-",
                    at.second >= 0 ? label(at.second).c_str() : "-", worst_lines,
                    at_lines.first >= 0 ? label(at_lines.first).c_str() : "-",
                    at_lines.second >= 0 ? label(at_lines.second).c_str() : "-");
    }
    // The senders of the focus faces, in full.
    for (const int B : focus) {
        const Real nu = ref_in[static_cast<std::size_t>(B)];
        std::printf("\n  SENDERS of face %s (in-measure %.5f): A: model hand/table | "
                    "lines +- error | z | A's share "
                    "of B's in-flux, model vs lines\n",
                    label(B).c_str(), nu);
        std::vector<Row> senders;
        for (const Row& r : rows) {
            if (r.B == B) {
                senders.push_back(r);
            }
        }
        std::sort(senders.begin(), senders.end(), [](const Row& a, const Row& b) {
            return a.f.lines + a.f.model > b.f.lines + b.f.model;
        });
        for (const Row& r : senders) {
            std::printf("   from %-8s model %.6f (%.6f / %.6f) | lines %.6f +- %.6f | "
                        "z %+.1f | %.4f vs %.4f\n",
                        label(r.A).c_str(), r.f.model, r.f.model_hand, r.f.model_table,
                        r.f.lines, std::sqrt(r.f.var), r.z, r.f.model / nu,
                        r.f.lines / nu);
        }
    }

    // ---- 3b. the hand-over alone, entry by entry: for every out-entry on a shared
    // part, the model's share to each in-entry against the lines', with the binomial
    // error of the model's own share (an in-entry the lines reach and the model gives 0
    // is counted apart).
    {
        Real wz2 = 0.0, w = 0.0;
        long pairs_n = 0, beyond4 = 0, unfed = 0, unfed_lines = 0;
        Real unfed_flux = 0.0, worst_z = 0.0;
        int worst_e = -1;
        for (const int e : outs) {
            const Part& part = itf.parts[static_cast<std::size_t>(
                itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))].part)];
            if (!part.shared) {
                continue;
            }
            const std::size_t u = static_cast<std::size_t>(e);
            const Real nu = flux[u];
            std::map<int, std::pair<Real, long>> by_in;
            for (const auto& [row, vk] : model_col[u]) {
                by_in[row].first += vk.first;
            }
            for (const auto& [ent, c] : landed[u]) {
                by_in[ent].second += c;
            }
            for (const auto& [ent, ml] : by_in) {
                const Real p = ml.first,
                           f = static_cast<Real>(ml.second) / static_cast<Real>(lines);
                if (!(p > 0.0)) {
                    unfed += 1;
                    unfed_lines += ml.second;
                    unfed_flux += nu * f;
                    continue;
                }
                const Real err = std::sqrt(p * (1.0 - p) / static_cast<Real>(lines));
                if (!(err > 0.0)) {
                    continue;
                }
                const Real z = (p - f) / err;
                pairs_n += 1;
                wz2 += nu * z * z;
                w += nu;
                beyond4 += std::fabs(z) > 4.0 ? 1 : 0;
                if (std::fabs(z) > worst_z) {
                    worst_z = std::fabs(z);
                    worst_e = e;
                }
            }
        }
        std::printf("\n3b. THE HAND-OVER ALONE, entry by entry: %ld (out-entry, "
                    "in-entry) pairs fed by the model: "
                    "flux-weighted rms z %.3f, beyond 4 errors %ld (the largest |z| "
                    "%.2f, out-entry %d); pairs the lines "
                    "reach and the model does not feed: %ld (%ld lines, flux %.3g)\n",
                    pairs_n, w > 0.0 ? std::sqrt(wz2 / w) : 0.0, beyond4, worst_z,
                    worst_e, unfed, unfed_lines, unfed_flux);
    }

    // ---- 3. one level finer, for the pairs beyond 3 errors ----
    if (fine) {
        std::printf("\n3. FINER, for the pairs beyond 3 errors\n");
        int shown = 0;
        for (const Row& r : rows) {
            if (std::fabs(r.z) <= 3.0 || shown >= top / 5 + 3) {
                continue;
            }
            ++shown;
            // (a) out-piece -> in-face B: model against the lines, by out-piece.
            struct PieceStat {
                Real model = 0.0, lines = 0.0, var = 0.0, nu = 0.0;
                int entries = 0;
            };
            std::map<int, PieceStat> by_piece;
            // (b) the same by the out-entry's square.
            std::map<int, PieceStat> by_square;
            // (c) the same by the in-entry's square of B.
            std::map<int, PieceStat> by_in_square;
            Real entry_wz2 = 0.0, entry_w = 0.0;
            for (const int e : outs) {
                if (face_of_entry(e) != r.A) {
                    continue;
                }
                const std::size_t u = static_cast<std::size_t>(e);
                const Real nu = flux[u];
                Real model = 0.0, lines_f = 0.0, var = 0.0;
                std::map<int, std::pair<Real, Real>>
                    in_e; // in-entry: model share, lines share
                for (const auto& [row, vk] : model_col[u]) {
                    if (face_of_entry(row) == r.B) {
                        model += vk.first;
                        in_e[row].first += vk.first;
                    }
                }
                for (const auto& [ent, c] : landed[u]) {
                    if (face_of_entry(ent) == r.B) {
                        lines_f += static_cast<Real>(c) / static_cast<Real>(lines);
                        in_e[ent].second +=
                            static_cast<Real>(c) / static_cast<Real>(lines);
                    }
                }
                var = lines_f * (1.0 - lines_f) / static_cast<Real>(lines);
                for (PieceStat* ps :
                     {&by_piece[itf.entry_piece(e)], &by_square[itf.entry_square(e)]}) {
                    ps->model += nu * model;
                    ps->lines += nu * lines_f;
                    ps->var += nu * nu * var;
                    ps->nu += nu;
                    ps->entries += 1;
                }
                for (const auto& [row, ml] : in_e) {
                    PieceStat& ps = by_in_square[itf.entry_square(row)];
                    ps.model += nu * ml.first;
                    ps.lines += nu * ml.second;
                    ps.var += nu * nu * ml.second * (1.0 - ml.second) /
                              static_cast<Real>(lines);
                    ps.nu += nu;
                    ps.entries += 1;
                    const Real err2 =
                        ml.second * (1.0 - ml.second) / static_cast<Real>(lines);
                    if (err2 > 0.0) {
                        const Real d = ml.first - ml.second;
                        entry_wz2 += nu * d * d / err2;
                        entry_w += nu;
                    }
                }
            }
            std::printf("\n  pair %s -> %s: model %.6f, lines %.6f +- %.6f (z %+.1f)\n",
                        label(r.A).c_str(), label(r.B).c_str(), r.f.model, r.f.lines,
                        std::sqrt(r.f.var), r.z);
            std::printf("    by the out-entry's square (K x K, row-major in the "
                        "sender's own axes): model | lines +- "
                        "err | z\n");
            for (const auto& [k, ps] : by_square) {
                const Real err = std::sqrt(ps.var);
                std::printf("      sq %2d: %.6f | %.6f +- %.6f | %+.1f\n", k, ps.model,
                            ps.lines, err,
                            err > 0.0 ? (ps.model - ps.lines) / err : 0.0);
            }
            std::printf("    by the in-entry's square at B: model | lines | z\n");
            for (const auto& [k, ps] : by_in_square) {
                const Real err = std::sqrt(ps.var);
                std::printf("      sq %2d: %.6f | %.6f +- %.6f | %+.1f\n", k, ps.model,
                            ps.lines, err,
                            err > 0.0 ? (ps.model - ps.lines) / err : 0.0);
            }
            std::vector<std::pair<Real, int>> worst;
            for (const auto& [pid, ps] : by_piece) {
                const Real err = std::sqrt(ps.var);
                worst.push_back(
                    {err > 0.0 ? std::fabs(ps.model - ps.lines) / err : 0.0, pid});
            }
            std::sort(worst.rbegin(), worst.rend());
            std::printf("    by out-piece (the 5 of the largest |z|; face coordinates "
                        "of the piece's first vertex): "
                        "model | lines +- err | z\n");
            for (int i = 0; i < 5 && i < static_cast<int>(worst.size()); ++i) {
                const PieceStat& ps =
                    by_piece[worst[static_cast<std::size_t>(i)].second];
                const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(
                    worst[static_cast<std::size_t>(i)].second)];
                std::printf(
                    "      piece %d at (%.3f, %.3f) area %.5f: %.6f | %.6f +- %.6f | "
                    "%+.1f\n",
                    worst[static_cast<std::size_t>(i)].second, pp.polygons[0][0].x,
                    pp.polygons[0][0].y, pp.area, ps.model, ps.lines, std::sqrt(ps.var),
                    (ps.model - ps.lines) / std::max<Real>(1e-300, std::sqrt(ps.var)));
            }
            std::printf("    entries of this pair: flux-weighted rms z of the in-entry "
                        "shares %.2f\n",
                        entry_w > 0.0 ? std::sqrt(entry_wz2 / entry_w) : 0.0);
        }
    }

    // ---- 4. one direction at a time (landface=cell:face): the position partition of
    // the table (land) for the q x q centre directions of every square of a face's
    // exposed pieces, against lines along that same direction from uniform points of
    // the piece.
    if (const auto it = keys.find("landface"); it != keys.end()) {
        const std::size_t colon = it->second.find(':');
        const int uc = std::atoi(it->second.substr(0, colon).c_str());
        const int uf = std::atoi(it->second.substr(colon + 1).c_str());
        int fi = -1;
        for (int g = 0; g < F; ++g) {
            if (face_label[static_cast<std::size_t>(g)] == std::make_pair(uc, uf)) {
                fi = g;
            }
        }
        const long dlines = key("landlines", 2000);
        if (fi < 0) {
            std::printf("landface: no such face\n");
            return 1;
        }
        const ReceiverIndex index(itf);
        struct Dir {
            int sq = 0, a = 0, b = 0;
            Vec3 d;
            Real tv = 0.0, area = 0.0;
            std::map<int, std::pair<Real, Real>> by_face; // area-weighted model, lines
            Real sink_model = 0.0, sink_lines = 0.0;
        };
        std::vector<Dir> dirs;
        std::vector<int> pieces_of;
        for (int pid = 0; pid < static_cast<int>(itf.pieces.size()); ++pid) {
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
            if (itf.face_index(pp.cell, pp.face) == fi &&
                !itf.parts[static_cast<std::size_t>(pp.part)].shared) {
                pieces_of.push_back(pid);
            }
        }
        const PositionPiece& first =
            itf.pieces[static_cast<std::size_t>(pieces_of.front())];
        const Frame frame =
            itf.regions[static_cast<std::size_t>(first.cell)].frame(first.face);
        const int Kc = itf.K_of(first.cell);
        for (int k = 0; k < Kc * Kc; ++k) {
            for (int b = 0; b < q; ++b) {
                for (int a = 0; a < q; ++a) {
                    Dir d;
                    d.sq = k;
                    d.a = a;
                    d.b = b;
                    d.d = face_square_direction(frame,
                                                {Real(((k % Kc) + (a + 0.5) / q) / Kc),
                                                 Real(((k / Kc) + (b + 0.5) / q) / Kc)},
                                                true);
                    dirs.push_back(d);
                }
            }
        }
#pragma omp parallel for schedule(dynamic, 4)
        for (int di = 0; di < static_cast<int>(dirs.size()); ++di) {
            Dir& d = dirs[static_cast<std::size_t>(di)];
            for (const int pid : pieces_of) {
                const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
                const PlaneCoords pe = itf.plane(pp.cell, pp.face);
                const Real w = pp.area;
                d.area += w;
                const Landing l = land(itf, index, pid, d.d);
                for (std::size_t i = 0; i < l.entries.size(); ++i) {
                    d.by_face[face_of_entry(l.entries[i])].first += w * l.shares[i];
                }
                d.sink_model += w * l.sink;
                std::vector<Real> cumulative;
                Real acc = 0.0;
                for (const Polygon& poly : pp.polygons) {
                    acc += area(poly);
                    cumulative.push_back(acc);
                }
                Rng rng{seed * 7919ULL + static_cast<std::uint64_t>(pid) * 104729ULL +
                        static_cast<std::uint64_t>(di)};
                for (long ln = 0; ln < dlines; ++ln) {
                    const Vec3 x = pe.point(sample_set(pp.polygons, cumulative, rng));
                    const Hit h = first_region(itf, pp.cell, x, d.d);
                    if (h.region < 0) {
                        d.sink_lines += w / static_cast<Real>(dlines);
                    } else {
                        d.by_face[itf.face_index(h.region, h.face)].second +=
                            w / static_cast<Real>(dlines);
                    }
                }
            }
            Real tv = std::fabs(d.sink_model - d.sink_lines);
            for (const auto& [g, ml] : d.by_face) {
                tv += std::fabs(ml.first - ml.second);
            }
            d.tv = 0.5 * tv / d.area;
        }
        std::vector<int> order(dirs.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            order[i] = static_cast<int>(i);
        }
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            return dirs[static_cast<std::size_t>(x)].tv >
                   dirs[static_cast<std::size_t>(y)].tv;
        });
        Real mean_tv = 0.0;
        Real tot_model[2] = {0.0, 0.0};
        std::map<int, std::pair<Real, Real>> total_by_face;
        for (const Dir& d : dirs) {
            mean_tv += d.tv;
            for (const auto& [g, ml] : d.by_face) {
                total_by_face[g].first += ml.first / d.area;
                total_by_face[g].second += ml.second / d.area;
            }
        }
        (void)tot_model;
        std::printf("\n4. ONE DIRECTION AT A TIME, face %s: %zu exposed pieces, %zu "
                    "directions (q x q centres in "
                    "each square), %ld lines a piece and direction; mean total "
                    "variation of the shares per "
                    "direction %.5f (noise level about %.5f)\n",
                    label(fi).c_str(), pieces_of.size(), dirs.size(), dlines,
                    mean_tv / static_cast<Real>(dirs.size()),
                    0.5 / std::sqrt(static_cast<Real>(
                              dlines * static_cast<long>(pieces_of.size()))));
        std::printf("  the face's mean over its directions, by receiving face: model | "
                    "lines\n");
        for (const auto& [g, ml] : total_by_face) {
            std::printf("    -> %-8s %.5f | %.5f\n", label(g).c_str(),
                        ml.first / static_cast<Real>(dirs.size()),
                        ml.second / static_cast<Real>(dirs.size()));
        }
        std::printf("  the directions of the largest total variation (square, a, b; "
                    "the direction in the world; "
                    "shares by receiving face, model | lines):\n");
        for (int i = 0; i < 12 && i < static_cast<int>(order.size()); ++i) {
            const Dir& d =
                dirs[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])];
            std::printf("   sq %2d (%d,%d) d (%+.3f %+.3f %+.3f) tv %.4f:", d.sq, d.a,
                        d.b, d.d.x, d.d.y, d.d.z, d.tv);
            for (const auto& [g, ml] : d.by_face) {
                if (ml.first > 1e-9 || ml.second > 1e-9) {
                    std::printf(" %s %.4f|%.4f", label(g).c_str(), ml.first / d.area,
                                ml.second / d.area);
                }
            }
            std::printf(" sink %.4f|%.4f\n", d.sink_model / d.area,
                        d.sink_lines / d.area);
        }
    }

    // ---- 5. the rim samples (rimface=cell:face): for the outer rings of the q x q
    // sub-squares of a face's exposed pieces, whether the table divided the sample into
    // strata (the decision of the table's own rule, written out here from section 4)
    // and how much of the sub-square's lines land on a face the sample's centre does
    // not reach.
    if (const auto it = keys.find("rimface"); it != keys.end()) {
        const std::size_t colon = it->second.find(':');
        const int uc = std::atoi(it->second.substr(0, colon).c_str());
        const int uf = std::atoi(it->second.substr(colon + 1).c_str());
        int fi = -1;
        for (int g = 0; g < F; ++g) {
            if (face_label[static_cast<std::size_t>(g)] == std::make_pair(uc, uf)) {
                fi = g;
            }
        }
        const long rlines = key("rimlines", 400);
        const Real cc = static_cast<Real>(key("c", 250)) / 1000.0;
        const ReceiverIndex index(itf);
        struct RingStat {
            long samples = 0, with_strata = 0, skipped_receiver = 0,
                 parallel_receiver = 0;
            Real spill_strata = 0.0, spill_plain = 0.0, spill_plain_skipped = 0.0;
            long n_plain = 0, n_plain_skipped = 0;
        };
        std::vector<RingStat> ring_stats(8);
        std::vector<int> pieces_of;
        for (int pid = 0; pid < static_cast<int>(itf.pieces.size()); ++pid) {
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
            if (itf.face_index(pp.cell, pp.face) == fi &&
                !itf.parts[static_cast<std::size_t>(pp.part)].shared) {
                pieces_of.push_back(pid);
            }
        }
        const PositionPiece& first =
            itf.pieces[static_cast<std::size_t>(pieces_of.front())];
        const Frame frame =
            itf.regions[static_cast<std::size_t>(first.cell)].frame(first.face);
        const int Kc = itf.K_of(first.cell);
        const int N = Kc * q;
#pragma omp parallel for schedule(dynamic, 1)
        for (int pi = 0; pi < static_cast<int>(pieces_of.size()); ++pi) {
            const int pid = pieces_of[static_cast<std::size_t>(pi)];
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
            const PlaneCoords pl = itf.plane(pp.cell, pp.face);
            const Vec3 centroid = piece_centroid(itf, pp);
            std::vector<Real> cumulative;
            Real acc = 0.0;
            for (const Polygon& poly : pp.polygons) {
                acc += area(poly);
                cumulative.push_back(acc);
            }
            Rng rng{seed * 31ULL + static_cast<std::uint64_t>(pid)};
            for (int gv = 0; gv < N; ++gv) {
                for (int gu = 0; gu < N; ++gu) {
                    const int ring = std::min({gu, gv, N - 1 - gu, N - 1 - gv});
                    if (ring >= 3) {
                        continue;
                    }
                    const StrataDecision dec = strata_decision(itf, index, pid, frame,
                                                               centroid, gu, gv, N, cc);
                    const bool strata = dec.strata;
                    const long skipped = dec.skipped, parallel = dec.parallel;
                    const std::vector<int>& centre_faces = dec.centre_faces;
                    // The lines of the sub-square.
                    long spill = 0;
                    for (long ln = 0; ln < rlines; ++ln) {
                        const Vec3 x =
                            pl.point(sample_set(pp.polygons, cumulative, rng));
                        const Vec2 sq{Real((gu + rng.uniform()) / N),
                                      Real((gv + rng.uniform()) / N)};
                        const Hit h = first_region(
                            itf, pp.cell, x, face_square_direction(frame, sq, true));
                        const int g =
                            h.region < 0 ? -1 : itf.face_index(h.region, h.face);
                        if (std::find(centre_faces.begin(), centre_faces.end(), g) ==
                            centre_faces.end()) {
                            ++spill;
                        }
                    }
                    const Real sp =
                        static_cast<Real>(spill) / static_cast<Real>(rlines);
#pragma omp critical
                    {
                        RingStat& rs = ring_stats[static_cast<std::size_t>(ring)];
                        rs.samples += 1;
                        rs.with_strata += strata ? 1 : 0;
                        rs.skipped_receiver += skipped > 0 ? 1 : 0;
                        rs.parallel_receiver += parallel > 0 ? 1 : 0;
                        (strata ? rs.spill_strata : rs.spill_plain) += sp;
                        rs.n_plain += strata ? 0 : 1;
                        if (!strata && skipped > 0) {
                            rs.n_plain_skipped += 1;
                            rs.spill_plain_skipped += sp;
                        }
                    }
                }
            }
        }
        std::printf("\n5. THE RIM SAMPLES, face %s (%zu exposed pieces; rings of the "
                    "%d x %d sub-squares; c %.3f): "
                    "samples | divided into strata | with a receiver left out of the "
                    "move | of those, one parallel to the "
                    "sending plane (the outer edge never reaches it) | mean share of "
                    "the sub-square's lines landing on a "
                    "face the centre's landing does not reach: of the samples with "
                    "strata, of the samples without\n",
                    label(fi).c_str(), pieces_of.size(), N, N, cc);
        for (int r = 0; r < 3; ++r) {
            const RingStat& rs = ring_stats[static_cast<std::size_t>(r)];
            std::printf(
                "   ring %d: %ld | %ld | %ld | %ld | %.4f | %.4f   (of the %ld samples "
                "without strata, %ld have a "
                "receiver left out of the move; their mean spill %.4f)\n",
                r, rs.samples, rs.with_strata, rs.skipped_receiver,
                rs.parallel_receiver,
                rs.with_strata > 0 ? rs.spill_strata / static_cast<Real>(rs.with_strata)
                                   : 0.0,
                rs.n_plain > 0 ? rs.spill_plain / static_cast<Real>(rs.n_plain) : 0.0,
                rs.n_plain, rs.n_plain_skipped,
                rs.n_plain_skipped > 0
                    ? rs.spill_plain_skipped / static_cast<Real>(rs.n_plain_skipped)
                    : 0.0);
        }
    }

    // ---- 6. the rim test (rimtest=R:r): the table's direction rule again, by faces
    // only and with the table's own land() for every direction, once as the table has
    // it (the centre of each of the q x q sub-squares of a square, no strata) and once
    // with the sub-squares of the outer R rings each taken as an r x r rule of
    // midpoints inside it; both against the lines. If the pairs the plain rule gets
    // wrong come right with the outer rings refined alone, those rings are where the
    // table's rule fails.
    if (const auto it = keys.find("rimtest"); it != keys.end()) {
        const std::size_t colon = it->second.find(':');
        const int R = std::atoi(it->second.substr(0, colon).c_str());
        const int r = std::atoi(it->second.substr(colon + 1).c_str());
        // only=1: refine only the sub-squares the table does NOT divide into strata (of
        // the outer R rings); only=2: only those it does divide.
        const long only = key("only", 0);
        const Real cc6 = static_cast<Real>(key("c", 250)) / 1000.0;
        const ReceiverIndex index(itf);
        std::vector<int> exposed;
        for (int pid = 0; pid < static_cast<int>(itf.pieces.size()); ++pid) {
            if (!itf.parts[static_cast<std::size_t>(
                               itf.pieces[static_cast<std::size_t>(pid)].part)]
                     .shared) {
                exposed.push_back(pid);
            }
        }
        std::map<std::pair<int, int>, std::pair<Real, Real>> plain,
            refined; // flux by face pair
        std::vector<std::map<std::pair<int, int>, std::pair<Real, Real>>> per_thread(
            static_cast<std::size_t>(omp_get_max_threads()));
#pragma omp parallel for schedule(dynamic, 1)
        for (int xi = 0; xi < static_cast<int>(exposed.size()); ++xi) {
            const int pid = exposed[static_cast<std::size_t>(xi)];
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
            const int A = itf.face_index(pp.cell, pp.face);
            const Frame frame =
                itf.regions[static_cast<std::size_t>(pp.cell)].frame(pp.face);
            const int Kc = itf.K_of(pp.cell);
            const int N = Kc * q;
            auto& acc = per_thread[static_cast<std::size_t>(omp_get_thread_num())];
            // flux of one sub-square = measure of the piece x mu / (q x q) per
            // sub-square.
            const Real nu_sub0 =
                pp.area * PI / static_cast<Real>(Kc * Kc) / static_cast<Real>(q * q);
            for (int gv = 0; gv < N; ++gv) {
                for (int gu = 0; gu < N; ++gu) {
                    const int ring = std::min({gu, gv, N - 1 - gu, N - 1 - gv});
                    // the sub-square's flux: the measure, or the particles' flux of its
                    // square's out-entry shared by the q x q sub-squares
                    const int sqk = gu / q + Kc * (gv / q);
                    const int oe = itf.entry(pid, SIDE_OUT, sqk);
                    const Real nu_sub = use_tally ? flux[static_cast<std::size_t>(oe)] /
                                                        static_cast<Real>(q * q)
                                                  : nu_sub0;
                    const Landing l0 = land(
                        itf, index, pid,
                        face_square_direction(
                            frame, {Real((gu + 0.5) / N), Real((gv + 0.5) / N)}, true));
                    for (std::size_t i = 0; i < l0.entries.size(); ++i) {
                        // a landed share is the share of the sub-square's flux; the
                        // squares of the receiving face do not matter at the level of
                        // faces.
                        const int B = face_of_entry(l0.entries[i]);
                        acc[{A, B}].first += nu_sub * l0.shares[i];
                    }
                    bool refine = ring < R;
                    if (refine && only != 0) {
                        const bool divided =
                            strata_decision(itf, index, pid, frame,
                                            piece_centroid(itf, pp), gu, gv, N, cc6)
                                .strata;
                        refine = only == 1 ? !divided : divided;
                    }
                    if (!refine) {
                        for (std::size_t i = 0; i < l0.entries.size(); ++i) {
                            acc[{A, face_of_entry(l0.entries[i])}].second +=
                                nu_sub * l0.shares[i];
                        }
                    } else {
                        for (int b = 0; b < r; ++b) {
                            for (int a = 0; a < r; ++a) {
                                const Landing l =
                                    land(itf, index, pid,
                                         face_square_direction(
                                             frame,
                                             {Real((gu + (a + 0.5) / r) / N),
                                              Real((gv + (b + 0.5) / r) / N)},
                                             true));
                                for (std::size_t i = 0; i < l.entries.size(); ++i) {
                                    acc[{A, face_of_entry(l.entries[i])}].second +=
                                        nu_sub * l.shares[i] / static_cast<Real>(r * r);
                                }
                            }
                        }
                    }
                }
            }
        }
        for (const auto& m : per_thread) {
            for (const auto& [ab, v] : m) {
                plain[ab].first += v.first;
                refined[ab].first += v.second;
            }
        }
        struct R6 {
            int A, B;
            Real plain, refined, lines, err;
        };
        std::vector<R6> rr;
        Real sq_plain = 0.0, sq_refined = 0.0, wsum = 0.0;
        for (const auto& [ab, f] : pair) {
            const Real err = std::sqrt(f.var);
            const Real pl = (plain.count(ab) ? plain[ab].first : 0.0) + f.model_hand,
                       rf =
                           (refined.count(ab) ? refined[ab].first : 0.0) + f.model_hand;
            rr.push_back({ab.first, ab.second, pl, rf, f.lines, err});
            if (itf.face_index(0, 0) >= 0 && err > 0.0) {
                sq_plain += (pl - f.lines) * (pl - f.lines) / (err * err);
                sq_refined += (rf - f.lines) * (rf - f.lines) / (err * err);
                wsum += 1.0;
            }
        }
        std::sort(rr.begin(), rr.end(), [](const R6& x, const R6& y) {
            return std::fabs(x.plain - x.lines) > std::fabs(y.plain - y.lines);
        });
        std::printf("\n6. THE RIM TEST: outer %d rings refined to %d x %d midpoints; "
                    "by pairs of faces (table's own land, "
                    "no strata): plain rule | refined | lines +- error; rms z over "
                    "%.0f pairs: plain %.1f, refined %.1f\n",
                    R, r, r, wsum, std::sqrt(sq_plain / std::max<Real>(1.0, wsum)),
                    std::sqrt(sq_refined / std::max<Real>(1.0, wsum)));
        for (int i = 0; i < 14 && i < static_cast<int>(rr.size()); ++i) {
            const R6& x = rr[static_cast<std::size_t>(i)];
            std::printf("   %-8s -> %-8s %.6f | %.6f | %.6f +- %.6f   (z plain %+.1f, "
                        "refined %+.1f)\n",
                        label(x.A).c_str(), label(x.B).c_str(), x.plain, x.refined,
                        x.lines, x.err, x.err > 0.0 ? (x.plain - x.lines) / x.err : 0.0,
                        x.err > 0.0 ? (x.refined - x.lines) / x.err : 0.0);
        }
    }

    // ---- 7. one receiving face entry by entry (entryface=cell:face, with tally): by
    // in-square and by piece, the particles' in-flux against the model's and the lines'
    // (from the particles' out-flux).
    if (const auto it = keys.find("entryface"); it != keys.end() && use_tally) {
        const std::size_t colon = it->second.find(':');
        const int uc = std::atoi(it->second.substr(0, colon).c_str());
        const int uf = std::atoi(it->second.substr(colon + 1).c_str());
        int fi = -1;
        for (int g = 0; g < F; ++g) {
            if (face_label[static_cast<std::size_t>(g)] == std::make_pair(uc, uf)) {
                fi = g;
            }
        }
        std::vector<Real> m_in(static_cast<std::size_t>(E), 0.0),
            l_in(static_cast<std::size_t>(E), 0.0),
            l_var(static_cast<std::size_t>(E), 0.0);
        for (const int o : outs) {
            const std::size_t u = static_cast<std::size_t>(o);
            for (const auto& [row, vk] : model_col[u]) {
                m_in[static_cast<std::size_t>(row)] += flux[u] * vk.first;
            }
            for (const auto& [ent, c] : landed[u]) {
                const Real f = static_cast<Real>(c) / static_cast<Real>(lines);
                l_in[static_cast<std::size_t>(ent)] += flux[u] * f;
                l_var[static_cast<std::size_t>(ent)] +=
                    flux[u] * flux[u] * f * (1.0 - f) / static_cast<Real>(lines);
            }
        }
        struct Acc {
            Real tally = 0.0, tvar = 0.0, model = 0.0, lines = 0.0, lvar = 0.0;
        };
        std::map<int, Acc> by_square, by_piece;
        for (int e = 0; e < E; ++e) {
            if (itf.entry_side(e) != SIDE_IN || face_of_entry(e) != fi) {
                continue;
            }
            const std::size_t u = static_cast<std::size_t>(e);
            for (Acc* a :
                 {&by_square[itf.entry_square(e)], &by_piece[itf.entry_piece(e)]}) {
                a->tally += after_all[u];
                a->tvar += after_err_all[u] * after_err_all[u];
                a->model += m_in[u];
                a->lines += l_in[u];
                a->lvar += l_var[u];
            }
        }
        std::printf("\n7. FACE %s ENTRY BY ENTRY (the particles' in-flux | the model's "
                    "| the lines' +- error, both from "
                    "the particles' out-flux; deviations in the particles' error):\n  "
                    "by in-square:\n",
                    label(fi).c_str());
        for (const auto& [k, a] : by_square) {
            std::printf(
                "    sq %2d: %.5f +- %.5f | %.5f (%+.1f) | %.5f +- %.5f (%+.1f)\n", k,
                a.tally, std::sqrt(a.tvar), a.model,
                (a.model - a.tally) / std::sqrt(a.tvar + 1e-300), a.lines,
                std::sqrt(a.lvar),
                (a.lines - a.tally) / std::sqrt(a.tvar + a.lvar + 1e-300));
        }
        std::printf("  by piece:\n");
        for (const auto& [pc, a] : by_piece) {
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pc)];
            std::printf("    piece %d at (%.3f, %.3f) area %.5f: %.5f +- %.5f | %.5f "
                        "(%+.1f) | %.5f +- %.5f (%+.1f)\n",
                        pc, pp.polygons[0][0].x, pp.polygons[0][0].y, pp.area, a.tally,
                        std::sqrt(a.tvar), a.model,
                        (a.model - a.tally) / std::sqrt(a.tvar + 1e-300), a.lines,
                        std::sqrt(a.lvar),
                        (a.lines - a.tally) / std::sqrt(a.tvar + a.lvar + 1e-300));
        }
    }

    // ---- 8. the rim scan (rimscan=1): over all the exposed pieces, of the sub-squares
    // of the outer ring (ring 0) of every square, the share (by the pieces' area) that
    // the table does not divide into strata because a receiver of the centre's landing
    // is left out of the move.
    if (key("rimscan", 0) != 0) {
        const ReceiverIndex index(itf);
        const Real cc = static_cast<Real>(key("c", 250)) / 1000.0;
        Real area_all = 0.0, area_undivided = 0.0, area_divided = 0.0;
        long samples = 0, undivided = 0;
        std::vector<int> exposed;
        for (int pid = 0; pid < static_cast<int>(itf.pieces.size()); ++pid) {
            if (!itf.parts[static_cast<std::size_t>(
                               itf.pieces[static_cast<std::size_t>(pid)].part)]
                     .shared) {
                exposed.push_back(pid);
            }
        }
#pragma omp parallel for schedule(dynamic, 4)                                          \
    reduction(+ : area_all, area_undivided, area_divided, samples, undivided)
        for (int xi = 0; xi < static_cast<int>(exposed.size()); ++xi) {
            const int pid = exposed[static_cast<std::size_t>(xi)];
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
            const Frame frame =
                itf.regions[static_cast<std::size_t>(pp.cell)].frame(pp.face);
            const int Kc = itf.K_of(pp.cell);
            const int N = Kc * q;
            const Vec3 centroid = piece_centroid(itf, pp);
            for (int gv = 0; gv < N; ++gv) {
                for (int gu = 0; gu < N; ++gu) {
                    if (std::min({gu, gv, N - 1 - gu, N - 1 - gv}) != 0) {
                        continue;
                    }
                    const StrataDecision dec = strata_decision(itf, index, pid, frame,
                                                               centroid, gu, gv, N, cc);
                    const Real a = pp.area;
                    samples += 1;
                    area_all += a;
                    if (!dec.strata && dec.skipped > 0) {
                        undivided += 1;
                        area_undivided += a;
                    }
                    if (dec.strata) {
                        area_divided += a;
                    }
                }
            }
        }
        std::printf("\n8. RIM SCAN: %ld ring-0 sub-squares of the exposed pieces; not "
                    "divided with a receiver left "
                    "out of the move: %ld (%.4f of them, %.4f by the pieces' area); "
                    "divided: %.4f by area\n",
                    samples, undivided,
                    static_cast<Real>(undivided) /
                        std::max<Real>(1.0, static_cast<Real>(samples)),
                    area_undivided / std::max<Real>(1e-300, area_all),
                    area_divided / std::max<Real>(1e-300, area_all));
    }

    // ---- 9. the ring scan (ringscan=1): over all the exposed pieces, by ring of the
    // sub-squares (0 the outermost), how many have a receiver of the centre's landing whose
    // plane an edge direction does not reach (the landing has no bound), by the pieces' area.
    if (key("ringscan", 0) != 0) {
        const ReceiverIndex index(itf);
        const Real cc = static_cast<Real>(key("c", 250)) / 1000.0;
        std::vector<Real> area_all(32, 0.0), area_unb(32, 0.0), area_div(32, 0.0);
        std::vector<int> exposed;
        for (int pid = 0; pid < static_cast<int>(itf.pieces.size()); ++pid) {
            if (!itf.parts[static_cast<std::size_t>(itf.pieces[static_cast<std::size_t>(pid)].part)].shared) {
                exposed.push_back(pid);
            }
        }
        std::vector<std::vector<Real>> per(static_cast<std::size_t>(omp_get_max_threads()),
                                           std::vector<Real>(96, 0.0));
#pragma omp parallel for schedule(dynamic, 4)
        for (int xi = 0; xi < static_cast<int>(exposed.size()); ++xi) {
            const int pid = exposed[static_cast<std::size_t>(xi)];
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
            const Frame frame = itf.regions[static_cast<std::size_t>(pp.cell)].frame(pp.face);
            const int Kc = itf.K_of(pp.cell);
            const int N = Kc * q;
            const Vec3 centroid = piece_centroid(itf, pp);
            std::vector<Real>& mine = per[static_cast<std::size_t>(omp_get_thread_num())];
            for (int gv = 0; gv < N; ++gv) {
                for (int gu = 0; gu < N; ++gu) {
                    const int ring = std::min({gu, gv, N - 1 - gu, N - 1 - gv});
                    if (ring >= 32) {
                        continue;
                    }
                    const StrataDecision dec = strata_decision(itf, index, pid, frame, centroid, gu, gv, N, cc);
                    mine[static_cast<std::size_t>(ring)] += pp.area;
                    if (dec.skipped > 0) {
                        mine[32 + static_cast<std::size_t>(ring)] += pp.area;
                    }
                    if (dec.strata) {
                        mine[64 + static_cast<std::size_t>(ring)] += pp.area;
                    }
                }
            }
        }
        for (const auto& m : per) {
            for (int r = 0; r < 32; ++r) {
                area_all[static_cast<std::size_t>(r)] += m[static_cast<std::size_t>(r)];
                area_unb[static_cast<std::size_t>(r)] += m[32 + static_cast<std::size_t>(r)];
                area_div[static_cast<std::size_t>(r)] += m[64 + static_cast<std::size_t>(r)];
            }
        }
        std::printf("\n9. RING SCAN (by the pieces' area; with the move of the rule as it is now: a receiver left out "
                    "= the landing has no bound; divided = m above c):\n");
        for (int r = 0; r < 32 && area_all[static_cast<std::size_t>(r)] > 0.0; ++r) {
            std::printf("   ring %2d: unbounded %.4f, divided %.4f\n", r,
                        area_unb[static_cast<std::size_t>(r)] / area_all[static_cast<std::size_t>(r)],
                        area_div[static_cast<std::size_t>(r)] / area_all[static_cast<std::size_t>(r)]);
        }
    }
    return 0;
}
