// THE CELLS' RAY FORM AGAINST CELL-FREE PARTICLES, BY FACE (no camera, no read).
// Two counts of the flux that crosses the faces of a scene's regions, independent of
// each other:
//  (1) THROUGH THE CELLS: the lamp side's particle tally (backend/lamp/particle_tally):
//      light particles from the cells' sources followed by the WHOLE ray form of the
//      unified cells, counted at the entries they cross (before + after = all the light
//      that crosses an entry).
//  (2) WITH NO CELL: the earlier chain's particles (earlier/read/particles: traced on
//      the Scene's own triangles and materials, counted where they cross the regions'
//      faces), used as a comparison only.
// Both are reported by FACE and DIRECTION (the flux entering and leaving a region by a
// face), and, for a scene of the triangle kind, by PIECE and by ENTRY: the cell-free
// crossings are binned with the assembly's own entry numbering (find_entry on the
// assembled faces: the crossing's region, face, face point and direction decide the
// entry). Each count has its standard error from independent batches; the cells' tally
// is run in `calls` independent calls of two batches (so that the error of before +
// after is the spread of that sum). The flux is the sum of the three channels.
// A face where the two disagree beyond their errors is a located fault of that cell's
// ray form.
// Usage: ray_form_truth [--numerics=FILE] SCENE [key=value ...]
//   SCENE   a scene (scenes.hpp or the kit; the triangle kind's cells are made as
//           render_scene makes them), or arr:NAME for a hand-written arrangement that
//           has a scene twin (room, mirror_wall, room_env, room_zero_field, room_twice,
//           room_fog, slab_env); its faces are compared by geometry (a face of the
//           scene against the cell faces that lie in it), no entries.
//   keys    n, K (the cells' bins), hm, q, s (the assembly's lattices), lp, ld (the
//           builder), events, steps (the walks' cuts; events 0 takes the scene's walk
//           cut), calls, per_call (the tally: calls of two batches of per_call
//           particles), cf_batches, cf_per_batch (the cell-free batches), cf_first (the
//           index of the first cell-free batch: another value is an independent run),
//           stream, show (how many worst items to print), probe (PIECE:SIDE:SQUARE,...:
//           print those entries' values in every call and batch).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <omp.h>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0)
            .count();
    }

    Real sum3(Colour c) {
        return c.x + c.y + c.z;
    }

    bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() &&
               s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    Scene load_scene(const std::string& name) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, 16, 9) : scene_by_name(name, 16, 9);
    }

    // The scene a hand-written arrangement stands for.
    Scene twin_scene(const std::string& name) {
        if (name == "room" || name == "mirror_wall") {
            return scene_by_name(name, 16, 9);
        }
        if (name == "room_zero_field") {
            Scene s = scene_by_name("room", 16, 9);
            s.materials[3].rho = Colour{};
            return s;
        }
        if (name == "room_twice") {
            Scene s = scene_by_name("room", 16, 9);
            s.materials[3].rho = s.materials[2].rho;
            return s;
        }
        if (name == "room_fog") {
            Scene s = scene_by_name("fog", 16, 9);
            s.media[0].g = 0.0;
            return s;
        }
        if (name == "room_env") {
            // The room under a constant environment: the scene open_sky without its box
            // and with the surfaces over the WHOLE of each face (a hand-written slab's
            // surface covers its face, also where another region touches it; under an
            // open sky light enters the walls' bodies and meets them there).
            Scene s = scene_by_name("open_sky", 16, 9);
            s.regions.pop_back();
            s.triangles.clear();
            const Real W = 4.0, H = 3.0, D = 5.0, T = 0.2;
            // The rectangle corner + a ea + b eb facing `front`, as two triangles.
            const auto quad = [&](Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front, int m) {
                if (dot(cross(ea, eb), front) < 0.0) {
                    std::swap(ea, eb);
                }
                const Vec3 p0 = corner, p1 = corner + ea, p2 = corner + ea + eb,
                           p3 = corner + eb;
                s.triangles.push_back({{p0, p1, p2}, m});
                s.triangles.push_back({{p0, p2, p3}, m});
            };
            const Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
            quad({-T, 0.0, -T}, (W + 2 * T) * X, (D + 2 * T) * Z, Y, 0);
            quad({0.0, 0.0, -T}, H * Y, (D + 2 * T) * Z, X, 2);
            quad({W, 0.0, -T}, H * Y, (D + 2 * T) * Z, -1.0 * X, 3);
            quad({0.0, 0.0, 0.0}, W * X, H * Y, Z, 4);
            quad({0.0, 0.0, D}, W * X, H * Y, -1.0 * Z, 5);
            return s;
        }
        if (name == "slab_env") {
            // One diffuse slab under a constant environment (its top face the surface).
            Scene s;
            s.name = "slab_env";
            s.materials.push_back({{0.60, 0.55, 0.50}, {}});
            s.regions.push_back({"slab",
                                 {0.0, -0.1, 0.0},
                                 {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0},
                                  Vec3{0.0, 0.0, 1.0}},
                                 {3.0, 0.1, 3.0}});
            const Vec3 a{-3, 0, -3}, b{-3, 0, 3}, c{3, 0, 3}, d{3, 0, -3};
            s.triangles.push_back({{a, b, c}, 0});
            s.triangles.push_back({{a, c, d}, 0});
            s.environment = {0.8, 0.8, 0.8};
            return s;
        }
        throw std::invalid_argument("no scene twin for the arrangement " + name);
    }

    // ---- the faces: scene faces and cell faces matched by geometry ----

    struct SceneFace {
        int region = 0, face = 0;
        std::vector<Vec3> polygon;
        Vec3 normal{}, point{};
        Real scale = 0.0;
    };

    // The faces the cells give, in the world: by cell and face, the polygon's vertices
    // and its outward normal.
    struct CellFace {
        std::vector<Vec3> polygon;
        Vec3 normal{}, centroid{};
    };

    CellFace cell_face(const UnifiedCell& cell, int g) {
        const FaceGeometry& f = cell.geometry.faces[static_cast<std::size_t>(g)];
        CellFace c;
        for (const Vec2& v : f.polygon) {
            c.polygon.push_back(cell.placement.to_world(f.point(v)));
        }
        c.normal = cell.placement.to_world_direction(f.normal());
        for (const Vec3& p : c.polygon) {
            c.centroid = c.centroid + p;
        }
        c.centroid = (1.0 / static_cast<Real>(c.polygon.size())) * c.centroid;
        return c;
    }

    // Whether a point of the face's plane lies in the convex polygon (closed, to a
    // slack of the face's scale squared times face_across_distance); the polygon runs
    // either way about the normal.
    bool inside_polygon(const std::vector<Vec3>& poly, Vec3 normal, Vec3 x,
                        Real slack) {
        Real turn = 0.0;
        for (std::size_t i = 0; i < poly.size(); ++i) {
            const Vec3 a = poly[i], b = poly[(i + 1) % poly.size()];
            turn += dot(cross(b - a, x - a), normal);
        }
        // `turn` is the sum over the edges of the signed area of (edge, point):
        // positive inside a polygon that runs counter-clockwise about the normal.
        const Real hand = turn >= 0.0 ? 1.0 : -1.0;
        for (std::size_t i = 0; i < poly.size(); ++i) {
            const Vec3 a = poly[i], b = poly[(i + 1) % poly.size()];
            if (hand * dot(cross(b - a, x - a), normal) < -slack) {
                return false;
            }
        }
        return true;
    }

    // Comparison faces: one for each (scene region, face); `of_cell_face[c][g]` the
    // comparison face a cell face lies in (-1: none), `of_scene[r][f]` its id.
    struct FaceMap {
        std::vector<SceneFace> faces;
        std::vector<std::vector<int>> of_scene;
        std::vector<std::vector<int>> of_cell_face;
    };

    FaceMap match_faces(const Scene& scene, const std::vector<UnifiedCell>& cells) {
        FaceMap m;
        m.of_scene.resize(scene.regions.size());
        for (std::size_t r = 0; r < scene.regions.size(); ++r) {
            const Region& reg = scene.regions[r];
            for (int f = 0; f < reg.face_count(); ++f) {
                SceneFace sf;
                sf.region = static_cast<int>(r);
                sf.face = f;
                sf.polygon = reg.polygon(f);
                sf.normal = reg.plane(f).normal;
                sf.point = reg.plane(f).point;
                for (const Vec3& a : sf.polygon) {
                    for (const Vec3& b : sf.polygon) {
                        sf.scale = std::max(sf.scale, length(a - b));
                    }
                }
                m.of_scene[r].push_back(static_cast<int>(m.faces.size()));
                m.faces.push_back(sf);
            }
        }
        m.of_cell_face.resize(cells.size());
        for (std::size_t c = 0; c < cells.size(); ++c) {
            if (!cells[c].geometry.has_region()) {
                continue;
            }
            for (std::size_t g = 0; g < cells[c].geometry.faces.size(); ++g) {
                const CellFace cf = cell_face(cells[c], static_cast<int>(g));
                int found = -1;
                for (std::size_t i = 0; i < m.faces.size(); ++i) {
                    const SceneFace& sf = m.faces[i];
                    const Real dist = std::fabs(dot(cf.centroid - sf.point, sf.normal));
                    const Real slack = numerics().face_across_distance * sf.scale;
                    if (dot(cf.normal, sf.normal) >=
                            1.0 - numerics().face_across_normal &&
                        dist <= slack &&
                        inside_polygon(sf.polygon, sf.normal, cf.centroid,
                                       slack * sf.scale)) {
                        found = static_cast<int>(i);
                        break;
                    }
                }
                m.of_cell_face[c].push_back(found);
            }
        }
        return m;
    }

    // ---- statistics ----

    // The probability that |t| exceeds 3 for Student's t of `dof` degrees of freedom
    // (Simpson's rule on its density).
    Real beyond_three(Real dof) {
        const Real c =
            std::exp(std::lgamma((dof + 1.0) / 2.0) - std::lgamma(dof / 2.0)) /
            std::sqrt(dof * PI);
        const auto f = [&](Real t) {
            return c * std::pow(1.0 + t * t / dof, -(dof + 1.0) / 2.0);
        };
        const int steps = 3000;
        const Real h = 3.0 / steps;
        Real sum = f(0.0) + f(3.0);
        for (int i = 1; i < steps; ++i) {
            sum += (i % 2 == 1 ? 4.0 : 2.0) * f(i * h);
        }
        return 1.0 - 2.0 * sum * h / 3.0;
    }

    // A quantity over items: `a[j]` the cells' value in call j, `b[k]` the cell-free
    // value in batch k.
    struct Estimate {
        std::vector<Real> mean, error;
    };

    Estimate estimate(const std::vector<std::vector<Real>>& x) {
        const std::size_t n = x.empty() ? 0 : x[0].size();
        const Real B = static_cast<Real>(x.size());
        Estimate e;
        e.mean.assign(n, 0.0);
        e.error.assign(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            Real s = 0.0, q = 0.0;
            for (const auto& row : x) {
                s += row[i];
                q += row[i] * row[i];
            }
            const Real m = s / B;
            const Real var = std::max<Real>(0.0, (q - s * m) / (B - 1.0));
            e.mean[i] = m;
            e.error[i] = std::sqrt(var / B);
        }
        return e;
    }

    struct Table {
        // The items compared (both means positive or either), the rms of z, the share
        // beyond 3 (and the share chance allows), the worst items, the totals.
        int items = 0, estimable = 0, beyond = 0, above = 0, below = 0;
        Real rms = 0.0, chance = 0.0, total_a = 0.0, total_b = 0.0, abs_diff = 0.0;
    };

    // Compares two estimates item by item; prints the summary and the `show` worst
    // items (by |z|), named by `name`.
    // `well`: an item counts in the z statistics only if both counts have a relative
    // standard error of at most `well` (a sparse item's error is itself too uncertain);
    // 0 takes every item.
    // With `sa` and `sb` (estimates from other rows of the same counts) the items are
    // chosen by them and tested by a and b.
    Table compare(const char* what, const Estimate& a, const Estimate& b, int calls,
                  int batches, int show, const std::function<std::string(int)>& name,
                  Real well = 0.0, const Estimate* sa = nullptr,
                  const Estimate* sb = nullptr) {
        Table t;
        std::vector<std::pair<Real, int>> worst;
        Real sq = 0.0;
        for (std::size_t i = 0; i < a.mean.size(); ++i) {
            if (!(a.mean[i] > 0.0 || b.mean[i] > 0.0)) {
                continue;
            }
            if (well > 0.0) {
                const Estimate& ca = sa ? *sa : a;
                const Estimate& cb = sb ? *sb : b;
                if (!(ca.mean[i] > 0.0 && cb.mean[i] > 0.0 &&
                      ca.error[i] <= well * ca.mean[i] &&
                      cb.error[i] <= well * cb.mean[i])) {
                    continue;
                }
            }
            t.items += 1;
            t.total_a += a.mean[i];
            t.total_b += b.mean[i];
            t.abs_diff += std::fabs(a.mean[i] - b.mean[i]);
            const Real den =
                std::sqrt(a.error[i] * a.error[i] + b.error[i] * b.error[i]);
            if (!(den > 0.0)) {
                continue;
            }
            const Real z = (a.mean[i] - b.mean[i]) / den;
            t.estimable += 1;
            sq += z * z;
            t.beyond += std::fabs(z) > 3.0 ? 1 : 0;
            t.above += z > 3.0 ? 1 : 0;
            t.below += z < -3.0 ? 1 : 0;
            worst.push_back({std::fabs(z), static_cast<int>(i)});
        }
        t.rms = t.estimable > 0 ? std::sqrt(sq / t.estimable) : 0.0;
        // The relative standard error of each count over the items it counts: the
        // median and the worst.
        std::vector<Real> rel_a, rel_b;
        for (std::size_t i = 0; i < a.mean.size(); ++i) {
            if (a.mean[i] > 0.0) {
                rel_a.push_back(a.error[i] / a.mean[i]);
            }
            if (b.mean[i] > 0.0) {
                rel_b.push_back(b.error[i] / b.mean[i]);
            }
        }
        std::sort(rel_a.begin(), rel_a.end());
        std::sort(rel_b.begin(), rel_b.end());
        const auto med = [](const std::vector<Real>& v) {
            return v.empty() ? 0.0 : v[v.size() / 2];
        };
        const auto top = [](const std::vector<Real>& v) {
            return v.empty() ? 0.0 : v.back();
        };
        t.chance = beyond_three(static_cast<Real>(std::min(calls, batches) - 1));
        std::printf("  %-8s %6d items (%d with an error), rms z %.2f, beyond 3 SE %d "
                    "(%.2f %%; chance %.2f %%), flux cells %.6g cell-free %.6g "
                    "(share of the flux that differs %.3f %%)\n",
                    what, t.items, t.estimable, t.rms, t.beyond,
                    t.estimable > 0 ? 100.0 * t.beyond / t.estimable : 0.0,
                    100.0 * t.chance, t.total_a, t.total_b,
                    t.total_b > 0.0 ? 100.0 * t.abs_diff / t.total_b : 0.0);
        std::printf("           beyond +3 SE (cells above the cell-free count): %d, "
                    "beyond -3 SE: %d\n",
                    t.above, t.below);
        std::printf("           relative standard error (median / worst): cells "
                    "%.3f %% / %.3f %%, cell-free %.3f %% / %.3f %%\n",
                    100.0 * med(rel_a), 100.0 * top(rel_a), 100.0 * med(rel_b),
                    100.0 * top(rel_b));
        std::sort(worst.rbegin(), worst.rend());
        for (std::size_t k = 0; k < std::min<std::size_t>(worst.size(), show); ++k) {
            const int i = worst[k].second;
            const std::size_t u = static_cast<std::size_t>(i);
            const Real den =
                std::sqrt(a.error[u] * a.error[u] + b.error[u] * b.error[u]);
            std::printf("      %-52s cells %.5g +- %.2g  cell-free %.5g +- %.2g  "
                        "z %+.2f\n",
                        name(i).c_str(), a.mean[u], a.error[u], b.mean[u], b.error[u],
                        (a.mean[u] - b.mean[u]) / den);
        }
        return t;
    }

}  // namespace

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
    const std::string name = positional[0];
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const bool arrangement = name.rfind("arr:", 0) == 0;
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)), q = static_cast<int>(key("q", 4)),
              s = static_cast<int>(key("s", 8));
    const int lp = static_cast<int>(key("lp", 3)), ld = static_cast<int>(key("ld", 6));
    const int calls = static_cast<int>(key("calls", 16));
    const long per_call = key("per_call", 200000);
    const int cf_batches = static_cast<int>(key("cf_batches", 16));
    const long cf_first = key("cf_first", 0);
    const long cf_per_batch = key("cf_per_batch", 400000);
    const int stream = static_cast<int>(key("stream", 11));
    const int show = static_cast<int>(key("show", 6));

    auto t0 = std::chrono::steady_clock::now();
    // The scene the cell-free particles are traced on, and the cells.
    std::shared_ptr<const Scene> scene;
    std::vector<UnifiedCell> own_cells;
    AssembledScene assembled;
    BoundArrangement bound;
    std::vector<UnifiedCell>* cells = &own_cells;
    int walk_events = 0;
    FieldBuildCounts build;
    if (arrangement) {
        const std::string arr = name.substr(4);
        scene = std::make_shared<const Scene>(twin_scene(arr));
        walk_events = walk_cut(largest_albedo(*scene));
        ArrangementCounts counts;
        counts.n = 6;
        counts.K = 4;
        counts.passage = {lp, ld, walk_events, static_cast<std::uint64_t>(stream)};
        counts.handover_m = hm;
        counts.table_q = q;
        counts.table_s = s;
        bound = bind(make_arrangement(arr, 16, 9, counts), counts);
        cells = &bound.cells;
    } else {
        scene = std::make_shared<const Scene>(load_scene(name));
        walk_events = walk_cut(largest_albedo(*scene));
        UnifiedScene unified = unified_scene(scene, n, K);
        own_cells = std::move(unified.cells);
        assembled = assemble(own_cells, hm, q, s);
        build.l_p = lp;
        build.l_d = ld;
        build.max_events = walk_events;
        build.stream = static_cast<std::uint64_t>(stream);
        prepare_operators(own_cells, assembled, build);
    }
    const AssembledScene& asm_scene = arrangement ? bound.scene : assembled;
    const int events = static_cast<int>(key("events", 0)) > 0
                           ? static_cast<int>(key("events", 0))
                           : walk_events;
    const int steps = static_cast<int>(key("steps", 0)) > 0
                          ? static_cast<int>(key("steps", 0))
                          : 4 * events;
    std::vector<const UnifiedCell*> pointers;
    for (const UnifiedCell& c : *cells) {
        pointers.push_back(&c);
    }
    const Carrier carrier(pointers);
    std::printf("scene %s: %zu regions, %zu cells, %d entries, walk cut %d events (%d "
                "steps); built in %.1f s\n",
                name.c_str(), scene->regions.size(), cells->size(),
                asm_scene.numbering.entry_count, events, steps, seconds_since(t0));
    std::printf("counts: cells' tally %d calls x 2 batches x %ld particles = %ld "
                "particles; cell-free %d batches x %ld = %ld particles\n",
                calls, per_call, 2L * calls * per_call, cf_batches, cf_per_batch,
                cf_batches * cf_per_batch);

    // ---- the faces ----
    const FaceMap faces = match_faces(*scene, *cells);
    const int nf = static_cast<int>(faces.faces.size());
    int unmatched_scene = 0, unmatched_cell = 0;
    {
        std::vector<char> hit(static_cast<std::size_t>(nf), 0);
        for (const auto& v : faces.of_cell_face) {
            for (const int i : v) {
                if (i >= 0) {
                    hit[static_cast<std::size_t>(i)] = 1;
                } else {
                    unmatched_cell += 1;
                }
            }
        }
        for (const char h : hit) {
            unmatched_scene += h ? 0 : 1;
        }
    }
    std::printf("faces: %d scene faces; %d scene faces hold no cell face, %d cell "
                "faces lie in no scene face (interior faces of split regions)\n",
                nf, unmatched_scene, unmatched_cell);
    const std::size_t E = static_cast<std::size_t>(asm_scene.numbering.entry_count);
    // By entry: the comparison face and side (2 face + side, SIDE_IN 0, SIDE_OUT 1),
    // -1 for none.
    std::vector<int> entry_item(E, -1);
    for (std::size_t e = 0; e < E; ++e) {
        const int c = asm_scene.numbering.cell_of[e];
        const int l = asm_scene.numbering.local_of[e];
        const bool in = asm_scene.numbering.side_of[e] == SIDE_IN;
        const CellEntries& ce = asm_scene.cell_entries[static_cast<std::size_t>(c)];
        const EntryRef ref = in ? ce.in_ref[static_cast<std::size_t>(l)]
                                : ce.out_ref[static_cast<std::size_t>(l)];
        const int g = ce.pieces[static_cast<std::size_t>(ref.piece)].face;
        const int f = faces.of_cell_face[static_cast<std::size_t>(c)]
                                       [static_cast<std::size_t>(g)];
        entry_item[e] = f < 0 ? -1 : 2 * f + (in ? 0 : 1);
    }

    // ---- (1) the cells' tally: `calls` independent calls of two batches ----
    t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<Real>> cells_face(static_cast<std::size_t>(calls)),
        cells_entry(static_cast<std::size_t>(calls));
    LampLedger tally_ledger;
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < calls; ++j) {
        TallyCounts tc;
        tc.batches = 2;
        tc.particles = per_call;
        tc.max_events = events;
        tc.max_steps = steps;
        tc.stream = mix64(static_cast<std::uint64_t>(stream) * 0x9e3779b97f4a7c15ULL +
                          static_cast<std::uint64_t>(j + 1));
        const ParticleTally t = particle_tally(carrier, asm_scene, tc);
        std::vector<Real> face(static_cast<std::size_t>(2 * nf), 0.0), entry(E, 0.0);
        for (std::size_t e = 0; e < E; ++e) {
            const Real v = sum3(t.before.mean[e]) + sum3(t.after.mean[e]);
            entry[e] = v;
            if (entry_item[e] >= 0) {
                face[static_cast<std::size_t>(entry_item[e])] += v;
            }
        }
        cells_face[static_cast<std::size_t>(j)] = std::move(face);
        cells_entry[static_cast<std::size_t>(j)] = std::move(entry);
#pragma omp critical(tally_ledger)
        tally_ledger.add(t.ledger);
    }
    std::printf("cells' tally: %.1f s\n", seconds_since(t0));

    // ---- (2) the cell-free particles: `cf_batches` batches ----
    t0 = std::chrono::steady_clock::now();
    bool lamps = false;
    for (const Triangle& t : scene->triangles) {
        const Material& m = scene->materials[static_cast<std::size_t>(t.material)];
        lamps = lamps || sum3(m.emitted) > 0.0;
    }
    const bool environment = sum3(scene->environment) > 0.0;
    const bool by_entry = !arrangement;
    const int threads = omp_get_max_threads();
    std::vector<std::vector<Real>> free_face, free_entry;
    ParticleLedger free_ledger;
    long unbinned_entries = 0;
    for (int b = 0; b < cf_batches; ++b) {
        const std::size_t items = static_cast<std::size_t>(2 * nf);
        std::vector<std::vector<Real>> tf(static_cast<std::size_t>(threads),
                                          std::vector<Real>(items, 0.0));
        std::vector<std::vector<Real>> te(static_cast<std::size_t>(threads),
                                          std::vector<Real>(by_entry ? E : 0, 0.0));
        std::vector<long> lost(static_cast<std::size_t>(threads), 0);
        const auto tally = [&](int th, const Crossing& c) {
            const std::size_t t = static_cast<std::size_t>(th);
            const int f = faces.of_scene[static_cast<std::size_t>(c.region)]
                                        [static_cast<std::size_t>(c.face)];
            const Real v = sum3(c.flux);
            tf[t][static_cast<std::size_t>(2 * f + (c.into ? 0 : 1))] += v;
            if (by_entry) {
                const int cell =
                    asm_scene.face_cell_of[static_cast<std::size_t>(c.region)];
                const int e =
                    find_entry(asm_scene.faces, cell, c.face, c.st, c.direction);
                if (e < 0) {
                    lost[t] += 1;
                } else {
                    te[t][static_cast<std::size_t>(e)] += v;
                }
            }
        };
        const long first = (cf_first + b) * cf_per_batch;
        const auto book = [&](const ParticleLedger& led) {
            free_ledger.emitted = free_ledger.emitted + led.emitted;
            free_ledger.entered = free_ledger.entered + led.entered;
            free_ledger.absorbed = free_ledger.absorbed + led.absorbed;
            free_ledger.sink = free_ledger.sink + led.sink;
            free_ledger.cut = free_ledger.cut + led.cut;
        };
        if (lamps) {
            book(trace_particles(*scene, cf_per_batch, first, tally));
        }
        if (environment) {
            book(trace_environment_particles(*scene, cf_per_batch, first, tally));
        }
        std::vector<Real> face(static_cast<std::size_t>(2 * nf), 0.0),
            entry(by_entry ? E : 0, 0.0);
        for (int th = 0; th < threads; ++th) {
            for (std::size_t i = 0; i < face.size(); ++i) {
                face[i] += tf[static_cast<std::size_t>(th)][i];
            }
            for (std::size_t i = 0; i < entry.size(); ++i) {
                entry[i] += te[static_cast<std::size_t>(th)][i];
            }
            unbinned_entries += lost[static_cast<std::size_t>(th)];
        }
        free_face.push_back(std::move(face));
        free_entry.push_back(std::move(entry));
    }
    std::printf("cell-free particles: %.1f s (%s%s%s); crossings binned on no entry: "
                "%ld\n",
                seconds_since(t0), lamps ? "lamps" : "",
                lamps && environment ? " + " : "", environment ? "environment" : "",
                unbinned_entries);

    // ---- the totals ----
    {
        const LampLedger& l = tally_ledger;
        const Real batches_total = 2.0 * calls;
        std::printf("totals, per unit of emitted power, cells' tally: emitted %.6g = "
                    "sink %.5g + absorbed %.5g + cut %.3g + lost %.3g + laid_in %.3g\n",
                    sum3(l.emitted) / batches_total, sum3(l.sink) / batches_total,
                    sum3(l.absorbed) / batches_total, sum3(l.cut) / batches_total,
                    sum3(l.lost) / batches_total, sum3(l.laid_in) / batches_total);
        const Real B = cf_batches;
        std::printf("                                  cell-free: emitted %.6g + "
                    "entered %.5g = sink %.5g + absorbed %.5g + cut %.3g\n",
                    sum3(free_ledger.emitted) / B, sum3(free_ledger.entered) / B,
                    sum3(free_ledger.sink) / B, sum3(free_ledger.absorbed) / B,
                    sum3(free_ledger.cut) / B);
    }

    // ---- the comparison ----
    const Estimate a_face = estimate(cells_face), b_face = estimate(free_face);
    const auto face_name = [&](int item) {
        const SceneFace& sf = faces.faces[static_cast<std::size_t>(item / 2)];
        char buf[160];
        std::snprintf(buf, sizeof buf, "region %d (%s) face %d %s", sf.region,
                      scene->regions[static_cast<std::size_t>(sf.region)].name.c_str(),
                      sf.face, item % 2 == 0 ? "in" : "out");
        return std::string(buf);
    };
    std::printf("BY FACE AND DIRECTION (flux entering and leaving each region by each "
                "face):\n");
    const Table face_table =
        compare("faces", a_face, b_face, calls, cf_batches, show, face_name);
    {
        int above = 0;
        Real share = 0.0, all = 0.0;
        for (std::size_t i = 0; i < a_face.mean.size(); ++i) {
            all += b_face.mean[i];
            if ((a_face.mean[i] > 0.0 && a_face.error[i] > 0.01 * a_face.mean[i]) ||
                (b_face.mean[i] > 0.0 && b_face.error[i] > 0.01 * b_face.mean[i])) {
                above += 1;
                share += b_face.mean[i];
            }
        }
        std::printf("           faces whose relative standard error is above 1 %%: %d "
                    "(%.3f %% of the flux)\n",
                    above, all > 0.0 ? 100.0 * share / all : 0.0);
    }
    if (by_entry) {
        const Interface& itf = asm_scene.faces;
        const std::size_t P = itf.pieces.size();
        const int cell_total = static_cast<int>(itf.face_start.size()) - 1;
        // The pieces: the entries of a piece's squares, side apart, summed in each
        // call/batch.
        const auto to_piece = [&](const std::vector<std::vector<Real>>& per_entry) {
            std::vector<std::vector<Real>> out(per_entry.size(),
                                               std::vector<Real>(2 * P, 0.0));
            for (std::size_t j = 0; j < per_entry.size(); ++j) {
                for (std::size_t e = 0; e < E; ++e) {
                    const int id = static_cast<int>(e);
                    const std::size_t p = static_cast<std::size_t>(itf.entry_piece(id));
                    const std::size_t side =
                        static_cast<std::size_t>(itf.entry_side(id));
                    out[j][2 * p + side] += per_entry[j][e];
                }
            }
            return out;
        };
        const auto piece_name = [&](int item) {
            const int p = item / 2;
            char buf[160];
            std::snprintf(buf, sizeof buf, "cell %d face %d piece %d %s",
                          itf.pieces[p].cell, itf.pieces[p].face, p,
                          item % 2 == SIDE_IN ? "in" : "out");
            return std::string(buf);
        };
        const auto entry_name = [&](int e) {
            char buf[160];
            const int p = itf.entry_piece(e);
            std::snprintf(buf, sizeof buf, "cell %d face %d piece %d %s square %d",
                          itf.pieces[p].cell, itf.pieces[p].face, p,
                          itf.entry_side(e) == SIDE_IN ? "in" : "out",
                          itf.entry_square(e));
            return std::string(buf);
        };
        // The rows of a count that fall on one parity: the even rows choose the items
        // (those both counts measure to 20 % or better), the odd rows test them, so
        // that choosing by the noise cannot bias the test (a count of rare heavy
        // contributions chosen by its own small error reads low).
        const auto parity = [](const std::vector<std::vector<Real>>& rows, int p) {
            std::vector<std::vector<Real>> out;
            for (std::size_t j = static_cast<std::size_t>(p); j < rows.size(); j += 2) {
                out.push_back(rows[j]);
            }
            return out;
        };
        // One level (pieces or entries) with its table by cell.
        const auto level = [&](const char* what,
                               const std::vector<std::vector<Real>>& rows_a,
                               const std::vector<std::vector<Real>>& rows_b,
                               const std::function<std::string(int)>& name,
                               const std::function<int(std::size_t)>& cell_of) {
            const Estimate sa = estimate(parity(rows_a, 0)),
                           sb = estimate(parity(rows_b, 0));
            const Estimate ta = estimate(parity(rows_a, 1)),
                           tb = estimate(parity(rows_b, 1));
            std::printf("BY %s (items chosen on the even calls and batches, those both "
                        "counts measure to a relative standard error of 20 %% or "
                        "better, tested on the odd ones):\n",
                        what);
            compare(what, ta, tb, calls / 2, cf_batches / 2, show, name, 0.2, &sa, &sb);
            std::printf("  by cell: cell, items, rms z, beyond +3 SE, beyond -3 SE, "
                        "flux cells, flux cell-free\n");
            for (int cell = 0; cell < cell_total; ++cell) {
                int items = 0, up = 0, down = 0;
                Real sq = 0.0, fa = 0.0, fb = 0.0;
                for (std::size_t i = 0; i < ta.mean.size(); ++i) {
                    if (cell_of(i) != cell || !(sa.mean[i] > 0.0) ||
                        !(sb.mean[i] > 0.0) || sa.error[i] > 0.2 * sa.mean[i] ||
                        sb.error[i] > 0.2 * sb.mean[i]) {
                        continue;
                    }
                    const Real den = std::sqrt(ta.error[i] * ta.error[i] +
                                               tb.error[i] * tb.error[i]);
                    if (!(den > 0.0)) {
                        continue;
                    }
                    const Real z = (ta.mean[i] - tb.mean[i]) / den;
                    items += 1;
                    sq += z * z;
                    up += z > 3.0 ? 1 : 0;
                    down += z < -3.0 ? 1 : 0;
                    fa += ta.mean[i];
                    fb += tb.mean[i];
                }
                if (items > 0) {
                    std::printf("    cell %2d  %6d items  rms z %5.2f  +3 SE %5d  "
                                "-3 SE %4d  flux %10.5g %10.5g\n",
                                cell, items, std::sqrt(sq / items), up, down, fa, fb);
                }
            }
        };
        const std::vector<std::vector<Real>> piece_a = to_piece(cells_entry),
                                             piece_b = to_piece(free_entry);
        level("PIECES (side apart)", piece_a, piece_b, piece_name, [&](std::size_t i) {
            return itf.pieces[i / 2].cell;
        });
        level("ENTRIES (piece, direction square, in or out)", cells_entry, free_entry,
              entry_name, [&](std::size_t e) {
                  return itf.pieces[static_cast<std::size_t>(
                                        itf.entry_piece(static_cast<int>(e)))]
                      .cell;
              });
        // Entries' values in every call and batch (probe=PIECE:SIDE:SQUARE,...; side 0
        // in, 1 out), to read the shape of a count's noise.
        if (keys.count("probe")) {
            std::string list = keys["probe"] + ",";
            for (std::size_t at = 0; at < list.size();) {
                const std::size_t end = list.find(',', at);
                int piece = 0, side = 0, square = 0;
                const std::string item = list.substr(at, end - at);
                std::sscanf(item.c_str(), "%d:%d:%d", &piece, &side, &square);
                at = end + 1;
                const int e = itf.entry(piece, side, square);
                std::printf("PROBE entry %d (%s): the cells' calls, then the cell-free "
                            "batches\n  cells:",
                            e, entry_name(e).c_str());
                for (const auto& row : cells_entry) {
                    std::printf(" %.4g", row[static_cast<std::size_t>(e)]);
                }
                std::printf("\n  cell-free:");
                for (const auto& row : free_entry) {
                    std::printf(" %.4g", row[static_cast<std::size_t>(e)]);
                }
                std::printf("\n");
            }
        }
        // By direction square, side apart, summed over every entry (no choice of
        // items): the flux of each count with the standard error of the sum.
        const std::size_t squares = static_cast<std::size_t>(K * K);
        const auto to_square = [&](const std::vector<std::vector<Real>>& per_entry) {
            std::vector<std::vector<Real>> out(per_entry.size(),
                                               std::vector<Real>(2 * squares, 0.0));
            for (std::size_t j = 0; j < per_entry.size(); ++j) {
                for (std::size_t e = 0; e < E; ++e) {
                    const int id = static_cast<int>(e);
                    out[j][2 * static_cast<std::size_t>(itf.entry_square(id)) +
                           static_cast<std::size_t>(itf.entry_side(id))] +=
                        per_entry[j][e];
                }
            }
            return out;
        };
        const Estimate a_square = estimate(to_square(cells_entry)),
                       b_square = estimate(to_square(free_entry));
        std::printf("BY DIRECTION SQUARE (all entries, no choice), square (the face's "
                    "own K x K), in / out: flux cells, flux cell-free, z\n");
        for (std::size_t i = 0; i < a_square.mean.size(); ++i) {
            const Real den = std::sqrt(a_square.error[i] * a_square.error[i] +
                                       b_square.error[i] * b_square.error[i]);
            std::printf("    square %2zu %-3s  %10.5g +- %.2g  %10.5g +- %.2g  "
                        "z %+.2f\n",
                        i / 2, i % 2 == SIDE_IN ? "in" : "out", a_square.mean[i],
                        a_square.error[i], b_square.mean[i], b_square.error[i],
                        den > 0.0 ? (a_square.mean[i] - b_square.mean[i]) / den : 0.0);
        }
    }
    (void)face_table;
    return 0;
}
