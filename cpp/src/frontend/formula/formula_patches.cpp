#include "formula_patches.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstring>
#include <map>
#include <numeric>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/base_colour.hpp"

namespace bolt {

    namespace detail {

        namespace {
            // A direction of the neighbours' spread whose eigenvalue is below this share of the
            // largest carries no slope (the neighbours lie along one line).
            constexpr Real SLOPE_EIGENVALUE_FLOOR = 1e-3;
            // The points a side of a fan triangle of a fragment is cut into where the area a
            // nodal function stands for is integrated.
            constexpr int EFFECT_POINTS = 6;

            std::string key_of(int piece, const std::vector<char>& signs) {
                std::string s(reinterpret_cast<const char*>(&piece), sizeof(int));
                s.append(signs.begin(), signs.end());
                return s;
            }

            std::string entry_key(int piece, int entry) {
                std::string s(reinterpret_cast<const char*>(&piece), sizeof(int));
                s.append(reinterpret_cast<const char*>(&entry), sizeof(int));
                return s;
            }

            struct UnionFind {
                std::vector<int> parent;
                explicit UnionFind(std::size_t n) : parent(n) {
                    std::iota(parent.begin(), parent.end(), 0);
                }
                int find(int a) {
                    while (parent[static_cast<std::size_t>(a)] != a) {
                        parent[static_cast<std::size_t>(a)] =
                            parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
                        a = parent[static_cast<std::size_t>(a)];
                    }
                    return a;
                }
                void join(int a, int b) {
                    a = find(a);
                    b = find(b);
                    if (a != b) {
                        parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
                    }
                }
            };

        }  // namespace

        PatchSet::PatchSet(const Scene& scene, const std::vector<Piece>& pieces,
                           Vec3 world_origin, const CellGeometry& geometry,
                           const CellEntries& entries, const Medium* medium, bool linear)
            : pieces_(&pieces) {
            spread_ = linear;
            geometry_ = &geometry;
            const int K = geometry.K;
            Real scale = 0.0;
            for (const FaceGeometry& f : geometry.faces) {
                scale = std::max({scale, length(f.eu), length(f.ev)});
            }
            const Real tol = numerics().plane_group_distance * scale;

            // The lattice: the planes of the faces' position grids.
            const auto add_plane = [&](Vec3 n, Vec3 through) {
                n = normalize(n);
                const Real d = dot(n, through);
                for (const Plane3& q : planes_) {
                    const Real c = dot(n, q.n);
                    if (std::abs(c) >= 1.0 - numerics().plane_group_normal &&
                        std::abs(d - (c > 0.0 ? q.d : -q.d)) <= tol) {
                        return;
                    }
                }
                planes_.push_back({n, d});
            };
            for (const FaceGeometry& f : geometry.faces) {
                Vec2 lo, hi;
                bounds(f.polygon, lo, hi);
                const Vec3 n = f.normal();
                for (int j = 1; j < f.grid.nu; ++j) {
                    const Real s = lo.x + (hi.x - lo.x) * static_cast<Real>(j) / f.grid.nu;
                    add_plane(cross(f.ev, n), f.point({s, lo.y}));
                }
                for (int j = 1; j < f.grid.nv; ++j) {
                    const Real t = lo.y + (hi.y - lo.y) * static_cast<Real>(j) / f.grid.nv;
                    add_plane(cross(f.eu, n), f.point({lo.x, t}));
                }
            }

            // The fragments. A surface in no face: clipped by the lattice planes that cross it.
            crossing_.assign(pieces.size(), {});
            std::vector<std::vector<char>> box_signs;
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                const Piece& pc = pieces[j];
                if (pc.face >= 0) {
                    continue;
                }
                std::vector<int>& cross_list = crossing_[j];
                for (std::size_t k = 0; k < planes_.size(); ++k) {
                    Real lo = planes_[k].value(pc.p[0]), hi = lo;
                    for (int c = 1; c < 3; ++c) {
                        const Real v = planes_[k].value(pc.p[static_cast<std::size_t>(c)]);
                        lo = std::min(lo, v);
                        hi = std::max(hi, v);
                    }
                    if (lo < -tol && hi > tol) {
                        cross_list.push_back(static_cast<int>(k));
                    }
                }
                std::vector<std::pair<Poly3, std::vector<char>>> parts;
                parts.push_back({Poly3{pc.p[0], pc.p[1], pc.p[2]}, {}});
                for (const int k : cross_list) {
                    std::vector<std::pair<Poly3, std::vector<char>>> next;
                    for (const auto& [poly, signs] : parts) {
                        for (const bool above : {true, false}) {
                            Poly3 half = clip_poly(poly, planes_[static_cast<std::size_t>(k)], above);
                            if (half.empty()) {
                                continue;
                            }
                            std::vector<char> s = signs;
                            s.push_back(above ? 1 : -1);
                            next.push_back({std::move(half), std::move(s)});
                        }
                    }
                    parts = std::move(next);
                }
                for (auto& [poly, signs] : parts) {
                    Fragment f;
                    f.piece = static_cast<int>(j);
                    f.poly = std::move(poly);
                    f.area = poly_area(f.poly);
                    if (!(f.area > 0.0)) {
                        continue;
                    }
                    f.centroid = poly_centroid(f.poly);
                    f.normal = pc.frame.m;
                    by_signs_[key_of(static_cast<int>(j), signs)] =
                        static_cast<int>(fragments_.size());
                    std::vector<char> box;
                    for (const Plane3& pl : planes_) {
                        box.push_back(pl.value(f.centroid) >= -tol ? 1 : -1);
                    }
                    box_signs.push_back(std::move(box));
                    fragments_.push_back(std::move(f));
                }
            }
            // A surface lying in a face: cut by the face's entry pieces.
            std::vector<std::vector<int>> entry_pieces(geometry.faces.size());
            for (std::size_t e = 0; e < entries.pieces.size(); ++e) {
                entry_pieces[static_cast<std::size_t>(entries.pieces[e].face)].push_back(
                    static_cast<int>(e));
            }
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                const Piece& pc = pieces[j];
                if (pc.face < 0) {
                    continue;
                }
                const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
                const Polygon tri = counter_clockwise({pc.st[0], pc.st[1], pc.st[2]});
                for (const int e : entry_pieces[static_cast<std::size_t>(pc.face)]) {
                    for (const Polygon& cell : entries.pieces[static_cast<std::size_t>(e)].polygons) {
                        const Polygon part = intersect_convex(tri, cell);
                        const Real a2 = part.size() >= 3 ? area(part) : 0.0;
                        if (!(a2 > 0.0)) {
                            continue;
                        }
                        Fragment f;
                        f.piece = static_cast<int>(j);
                        f.entry_piece = e;
                        f.st = part;
                        for (const Vec2& s : part) {
                            f.poly.push_back(face.point(s));
                        }
                        f.area = a2 * face.scale();
                        f.centroid = poly_centroid(f.poly);
                        f.normal = pc.frame.m;
                        by_entry_[entry_key(static_cast<int>(j), e)].push_back(
                            static_cast<int>(fragments_.size()));
                        by_piece_[e].push_back(static_cast<int>(fragments_.size()));
                        box_signs.push_back({});
                        fragments_.push_back(std::move(f));
                    }
                }
            }

            // The patches: fragments of one box (entry piece), side and material that share an
            // edge and whose normals lie within the crease angle.
            const Real crease_cosine = std::sqrt(1.0 - 1.0 / (static_cast<Real>(K) * K));
            std::map<std::vector<int>, std::vector<int>> groups;
            for (std::size_t i = 0; i < fragments_.size(); ++i) {
                const Fragment& f = fragments_[i];
                const Piece& pc = pieces[static_cast<std::size_t>(f.piece)];
                for (const int side : {1, -1}) {
                    if (side < 0 && (pc.face >= 0 || !pc.two_sided)) {
                        continue;
                    }
                    std::vector<int> key = {pc.face >= 0 ? 1 : 0, pc.material, side,
                                            pc.face >= 0 ? f.entry_piece : 0};
                    for (const char s : box_signs[i]) {
                        key.push_back(s);
                    }
                    groups[key].push_back(static_cast<int>(i));
                }
            }
            for (const auto& [key, members] : groups) {
                const int side = key[2];
                const std::size_t n = members.size();
                // Bounding boxes, and the sweep along x for the pairs that can touch.
                std::vector<Vec3> lo(n), hi(n);
                for (std::size_t m = 0; m < n; ++m) {
                    const Poly3& poly = fragments_[static_cast<std::size_t>(members[m])].poly;
                    lo[m] = hi[m] = poly[0];
                    for (const Vec3& v : poly) {
                        lo[m] = {std::min(lo[m].x, v.x), std::min(lo[m].y, v.y),
                                 std::min(lo[m].z, v.z)};
                        hi[m] = {std::max(hi[m].x, v.x), std::max(hi[m].y, v.y),
                                 std::max(hi[m].z, v.z)};
                    }
                }
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(),
                          [&](std::size_t a, std::size_t b) { return lo[a].x < lo[b].x; });
                UnionFind uf(n);
                for (std::size_t a = 0; a < n; ++a) {
                    const std::size_t ia = order[a];
                    const Fragment& fa = fragments_[static_cast<std::size_t>(members[ia])];
                    for (std::size_t b = a + 1; b < n; ++b) {
                        const std::size_t ib = order[b];
                        const Real reach = numerics().component_edge *
                                           std::max(poly_extent(fa.poly),
                                                    poly_extent(fragments_[static_cast<std::size_t>(members[ib])].poly));
                        if (lo[ib].x > hi[ia].x + reach) {
                            break;
                        }
                        if (lo[ib].y > hi[ia].y + reach || hi[ib].y < lo[ia].y - reach ||
                            lo[ib].z > hi[ia].z + reach || hi[ib].z < lo[ia].z - reach) {
                            continue;
                        }
                        const Fragment& fb = fragments_[static_cast<std::size_t>(members[ib])];
                        if (dot(fa.normal, fb.normal) < crease_cosine) {
                            continue;
                        }
                        if (polys_share_edge(fa.poly, fb.poly, reach, reach)) {
                            uf.join(static_cast<int>(ia), static_cast<int>(ib));
                        }
                    }
                }
                std::map<int, int> patch_of_root;
                for (std::size_t m = 0; m < n; ++m) {
                    const int root = uf.find(static_cast<int>(m));
                    auto it = patch_of_root.find(root);
                    if (it == patch_of_root.end()) {
                        it = patch_of_root.emplace(root, static_cast<int>(patches_.size())).first;
                        Patch p;
                        p.side = side;
                        p.material = key[1];
                        patches_.push_back(std::move(p));
                    }
                    Patch& p = patches_[static_cast<std::size_t>(it->second)];
                    const int fi = members[m];
                    p.fragments.push_back(fi);
                    fragments_[static_cast<std::size_t>(fi)].patch[side > 0 ? 0 : 1] = it->second;
                }
            }

            // The patches' own numbers: area, frame, albedo, emission.
            for (Patch& p : patches_) {
                std::sort(p.fragments.begin(), p.fragments.end());
                Vec3 mean{};
                Colour rho{};
                for (const int fi : p.fragments) {
                    const Fragment& f = fragments_[static_cast<std::size_t>(fi)];
                    const Piece& pc = pieces[static_cast<std::size_t>(f.piece)];
                    p.area += f.area;
                    mean = mean + (f.area * static_cast<Real>(p.side)) * f.normal;
                    const Vec3 w = barycentric(scene.triangles[static_cast<std::size_t>(pc.triangle)].p,
                                               f.centroid + world_origin);
                    rho = rho + f.area * base_colour(scene, pc.triangle, w);
                    if (p.face < 0 && pc.face >= 0) {
                        p.face = pc.face;
                    }
                }
                const Fragment& first = fragments_[static_cast<std::size_t>(p.fragments.front())];
                p.normal = length(mean) > 0.0 ? normalize(mean)
                                              : static_cast<Real>(p.side) * first.normal;
                const Piece& first_piece = pieces[static_cast<std::size_t>(first.piece)];
                Vec3 t1 = first_piece.frame.t1 - dot(first_piece.frame.t1, p.normal) * p.normal;
                if (!(length(t1) > 0.0)) {
                    t1 = first_piece.frame.t2 - dot(first_piece.frame.t2, p.normal) * p.normal;
                }
                t1 = normalize(t1);
                p.frame = {t1, cross(p.normal, t1), p.normal};
                p.uniform = true;
                for (const int fi : p.fragments) {
                    const Piece& pc = pieces[static_cast<std::size_t>(fragments_[static_cast<std::size_t>(fi)].piece)];
                    const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                    p.uniform = p.uniform &&
                                uniform_surface(scene, m, scene.triangles[static_cast<std::size_t>(pc.triangle)]);
                }
                p.rho = (1.0 / p.area) * rho;
                const Material& mat = scene.materials[static_cast<std::size_t>(p.material)];
                p.emitted = p.side > 0 ? mat.emitted : Colour{};
            }

            // The connected surfaces: every fragment of one material and one side (of one
            // face for a surface lying in a face) against its neighbours by an edge, over the
            // whole cell; two patches of one surface are the neighbours of the reconstruction.
            UnionFind surfaces(patches_.size());
            // The graph of the patches that share an edge of their fragments (one side, one
            // material, the crease rule): what the supports follow, never nearness.
            adjacent_.assign(patches_.size(), {});
            std::map<std::vector<int>, std::vector<std::pair<int, int>>> classes;  // key -> (fragment, side)
            for (std::size_t i = 0; i < fragments_.size(); ++i) {
                const Piece& pc = pieces[static_cast<std::size_t>(fragments_[i].piece)];
                for (const int side : {1, -1}) {
                    if (fragments_[i].patch[side > 0 ? 0 : 1] >= 0) {
                        classes[{pc.face, pc.material, side}].push_back({static_cast<int>(i), side});
                    }
                }
            }
            for (const auto& [key, members] : classes) {
                const std::size_t n = members.size();
                std::vector<Vec3> lo(n), hi(n);
                for (std::size_t m = 0; m < n; ++m) {
                    const Poly3& poly = fragments_[static_cast<std::size_t>(members[m].first)].poly;
                    lo[m] = hi[m] = poly[0];
                    for (const Vec3& v : poly) {
                        lo[m] = {std::min(lo[m].x, v.x), std::min(lo[m].y, v.y), std::min(lo[m].z, v.z)};
                        hi[m] = {std::max(hi[m].x, v.x), std::max(hi[m].y, v.y), std::max(hi[m].z, v.z)};
                    }
                }
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(),
                          [&](std::size_t a, std::size_t b) { return lo[a].x < lo[b].x; });
                for (std::size_t a = 0; a < n; ++a) {
                    const std::size_t ia = order[a];
                    const Fragment& fa = fragments_[static_cast<std::size_t>(members[ia].first)];
                    for (std::size_t b = a + 1; b < n; ++b) {
                        const std::size_t ib = order[b];
                        const Fragment& fb = fragments_[static_cast<std::size_t>(members[ib].first)];
                        const Real reach = numerics().component_edge *
                                           std::max(poly_extent(fa.poly), poly_extent(fb.poly));
                        if (lo[ib].x > hi[ia].x + reach) {
                            break;
                        }
                        if (lo[ib].y > hi[ia].y + reach || hi[ib].y < lo[ia].y - reach ||
                            lo[ib].z > hi[ia].z + reach || hi[ib].z < lo[ia].z - reach) {
                            continue;
                        }
                        if (dot(fa.normal, fb.normal) < crease_cosine) {
                            continue;
                        }
                        if (polys_share_edge(fa.poly, fb.poly, reach, reach)) {
                            const int side = members[ia].second;
                            const int pa = fa.patch[side > 0 ? 0 : 1], pb = fb.patch[side > 0 ? 0 : 1];
                            surfaces.join(pa, pb);
                            if (pa != pb) {
                                adjacent_[static_cast<std::size_t>(pa)].push_back(pb);
                                adjacent_[static_cast<std::size_t>(pb)].push_back(pa);
                            }
                        }
                    }
                }
            }
            for (std::size_t q = 0; q < patches_.size(); ++q) {
                Patch& p = patches_[q];
                p.surface = surfaces.find(static_cast<int>(q));
                Vec3 c{};
                for (const int fi : p.fragments) {
                    const Fragment& f = fragments_[static_cast<std::size_t>(fi)];
                    c = c + f.area * f.centroid;
                }
                p.centroid = (1.0 / p.area) * c;
                Real far = 0.0;
                for (const int fi : p.fragments) {
                    for (const Vec3& v : fragments_[static_cast<std::size_t>(fi)].poly) {
                        far = std::max(far, length(v - p.centroid));
                    }
                }
                p.radius = 1.5 * far;
            }
            for (std::vector<int>& a : adjacent_) {
                std::sort(a.begin(), a.end());
                a.erase(std::unique(a.begin(), a.end()), a.end());
            }
            build_support(nullptr);
            // The support of the light rows: by the same edges, but only within one part of the faces'
            // entry pieces (pieces that share an edge within one part are the assembly's neighbours).
            {
                UnionFind entry_parts(entries.pieces.size());
                for (std::size_t e = 0; e < entries.neighbours.size(); ++e) {
                    for (const EntryNeighbour& nb : entries.neighbours[e]) {
                        entry_parts.join(static_cast<int>(e), nb.piece);
                    }
                }
                std::vector<int> part(patches_.size(), -1);
                for (std::size_t q = 0; q < patches_.size(); ++q) {
                    for (const int fi : patches_[q].fragments) {
                        const int piece = fragments_[static_cast<std::size_t>(fi)].entry_piece;
                        if (piece >= 0) {
                            part[q] = entry_parts.find(piece);
                            break;
                        }
                    }
                }
                const auto same_part = [&](std::size_t a, std::size_t b) {
                    return part[a] < 0 || part[b] < 0 || part[a] == part[b];
                };
                for (std::size_t q = 0; q < patches_.size(); ++q) {
                    Patch& p = patches_[q];
                    p.row_neighbours.assign(1, static_cast<int>(q));
                    std::vector<int> reach;
                    for (const int a : adjacent_[q]) {
                        if (!same_part(q, static_cast<std::size_t>(a))) {
                            continue;
                        }
                        reach.push_back(a);
                        for (const int b : adjacent_[static_cast<std::size_t>(a)]) {
                            if (same_part(q, static_cast<std::size_t>(b)) &&
                                same_part(static_cast<std::size_t>(a), static_cast<std::size_t>(b))) {
                                reach.push_back(b);
                            }
                        }
                    }
                    std::sort(reach.begin(), reach.end());
                    reach.erase(std::unique(reach.begin(), reach.end()), reach.end());
                    for (const int r : reach) {
                        if (r != static_cast<int>(q) &&
                            length(patches_[static_cast<std::size_t>(r)].centroid - p.centroid) <
                                patches_[static_cast<std::size_t>(r)].radius + p.radius) {
                            p.row_neighbours.push_back(r);
                        }
                    }
                }
            }

            // The medium's boxes: the cells of the lattice that hold free space, found by a regular
            // sample of the region (4 points a lattice cell along each axis), each with its volume,
            // centroid and the disc that holds its samples.
            K_ = K;
            if (medium != nullptr) {
                sigma_ = medium->extinction;
                medium_albedo_ = medium->albedo;
                medium_g_ = medium->g;
                Vec3 lo = geometry.faces[0].point(geometry.faces[0].polygon[0]), hi = lo;
                for (const FaceGeometry& f : geometry.faces) {
                    for (const Vec2& st : f.polygon) {
                        const Vec3 v = f.point(st);
                        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
                        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
                    }
                }
                int grid = 1;
                for (const FaceGeometry& f : geometry.faces) {
                    grid = std::max({grid, f.grid.nu, f.grid.nv});
                }
                const int N = std::min(64, std::max(8, 4 * grid));
                const Vec3 h{(hi.x - lo.x) / N, (hi.y - lo.y) / N, (hi.z - lo.z) / N};
                struct Acc {
                    long count = 0;
                    Vec3 sum{};
                    std::vector<Vec3> points;
                };
                std::map<std::string, Acc> cells;
                const auto key_at = [&](Vec3 x) {
                    std::string key;
                    key.reserve(planes_.size());
                    for (const Plane3& pl : planes_) {
                        key.push_back(pl.value(x) >= 0.0 ? 1 : 0);
                    }
                    return key;
                };
                for (int a = 0; a < N; ++a) {
                    for (int b = 0; b < N; ++b) {
                        for (int c = 0; c < N; ++c) {
                            const Vec3 x{Real(lo.x + (a + 0.5) * h.x), Real(lo.y + (b + 0.5) * h.y),
                                         Real(lo.z + (c + 0.5) * h.z)};
                            bool inside = true;
                            for (const FaceGeometry& f : geometry.faces) {
                                inside = inside && dot(f.normal(), x - f.origin) <= 0.0;
                            }
                            if (!inside) {
                                continue;
                            }
                            Acc& acc = cells[key_at(x)];
                            acc.count += 1;
                            acc.sum = acc.sum + x;
                            acc.points.push_back(x);
                        }
                    }
                }
                const std::size_t first_box = patches_.size();
                const Real cell_volume = h.x * h.y * h.z;
                const Real half_diagonal = 0.5 * length(h);
                for (const auto& [key, acc] : cells) {
                    Patch box;
                    box.box = true;
                    box.side = 0;
                    box.uniform = medium->g == 0.0;
                    box.volume = static_cast<Real>(acc.count) * cell_volume;
                    box.area = 4.0 * PI * sigma_ * box.volume;
                    box.rho = medium->albedo;
                    box.centroid = (1.0 / static_cast<Real>(acc.count)) * acc.sum;
                    Real far = 0.0;
                    for (const Vec3& x : acc.points) {
                        far = std::max(far, length(x - box.centroid));
                    }
                    box.radius = 1.5 * (far + half_diagonal);
                    box.surface = -2;
                    box_by_signs_[key] = static_cast<int>(patches_.size());
                    patches_.push_back(std::move(box));
                }
                for (std::size_t q = first_box; q < patches_.size(); ++q) {
                    Patch& p = patches_[q];
                    p.neighbours.push_back(static_cast<int>(q));
                    for (std::size_t r = first_box; r < patches_.size(); ++r) {
                        if (r != q && length(patches_[r].centroid - p.centroid) <
                                          patches_[r].radius + p.radius) {
                            p.neighbours.push_back(static_cast<int>(r));
                        }
                    }
                }
            }
            // The area each node's flux stands for: the integral of its nodal function over the
            // surface (each fragment's area at its centroid), so that they add to the surface's area.
            for (Patch& p : patches_) {
                p.flux_area = spread_ && !p.box ? 0.0 : p.area;
            }
            if (spread_) {
                // (a regular lattice of EFFECT_POINTS^2 points in each triangle of the fragment's
                // fan: the nodal functions vary on the patches' own scale, one point would not do)
                std::vector<std::pair<int, Real>> nodes;
                for (const Fragment& f : fragments_) {
                    for (std::size_t t = 1; t + 1 < f.poly.size(); ++t) {
                        const Vec3 a = f.poly[0], b = f.poly[t], c = f.poly[t + 1];
                        const Real part = 0.5 * length(cross(b - a, c - a)) /
                                          static_cast<Real>(EFFECT_POINTS * EFFECT_POINTS);
                        for (int j = 0; j < EFFECT_POINTS; ++j) {
                            for (int i = 0; i < EFFECT_POINTS; ++i) {
                                // The centres of the EFFECT_POINTS^2 congruent triangles of the
                                // triangle's edge subdivision: the upright ones then the inverted.
                                for (int kind = 0; kind < 2; ++kind) {
                                    if (kind == 1 && i + j + 1 >= EFFECT_POINTS) {
                                        break;
                                    }
                                    if (kind == 0 && i + j >= EFFECT_POINTS) {
                                        break;
                                    }
                                    const Real u = (i + (kind == 0 ? 1.0 / 3.0 : 2.0 / 3.0)) / EFFECT_POINTS;
                                    const Real v = (j + (kind == 0 ? 1.0 / 3.0 : 2.0 / 3.0)) / EFFECT_POINTS;
                                    const Vec3 x = a + u * (b - a) + v * (c - a);
                                    for (const int q : f.patch) {
                                        if (q < 0) {
                                            continue;
                                        }
                                        spread(q, x, &nodes);
                                        for (const auto& [r, w] : nodes) {
                                            patches_[static_cast<std::size_t>(r)].flux_area += part * w;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (const Patch& p : patches_) {
                leaving_first_.push_back(leaving_count_);
                arriving_first_.push_back(arriving_count_);
                const int states = p.uniform ? 1 : (p.box ? 2 * K * K : K * K);
                leaving_count_ += states;
                arriving_count_ += states;
            }
        }

        int PatchSet::state_of(int p, Vec3 away, const std::vector<int>& first) const {
            const Patch& patch = patches_[static_cast<std::size_t>(p)];
            if (patch.uniform) {
                return first[static_cast<std::size_t>(p)];
            }
            if (patch.box) {
                // The sphere: the two hemispheres about +z and -z of the cell's frame.
                static const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                static const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
                return first[static_cast<std::size_t>(p)] +
                       (away.z >= 0.0 ? face_square_of(up, away, K_)
                                      : K_ * K_ + face_square_of(down, away, K_));
            }
            if (!(dot(away, patch.frame.m) > 0.0)) {
                return -1;
            }
            return first[static_cast<std::size_t>(p)] + face_square_of(patch.frame, away, K_);
        }

        void PatchSet::tent(int p, Vec3 away, bool leaving, std::vector<std::pair<int, Real>>* out) const {
            out->clear();
            const Patch& patch = patches_[static_cast<std::size_t>(p)];
            const int first = leaving ? leaving_first_[static_cast<std::size_t>(p)]
                                      : arriving_first_[static_cast<std::size_t>(p)];
            if (patch.uniform) {
                out->push_back({first, 1.0});
                return;
            }
            if (patch.box) {
                const int s = state_of(p, away, leaving ? leaving_first_ : arriving_first_);
                if (s >= 0) {
                    out->push_back({s, 1.0});
                }
                return;
            }
            if (!(dot(away, patch.frame.m) > 0.0)) {
                return;
            }
            const Vec2 sq = disc_to_square({dot(away, patch.frame.t1), dot(away, patch.frame.t2)});
            const auto axis = [&](Real s, int* index, Real* weight) {
                const Real x = s * K_ - 0.5;
                const int i0 = static_cast<int>(std::floor(x));
                const Real f = x - i0;
                index[0] = std::clamp(i0, 0, K_ - 1);
                index[1] = std::clamp(i0 + 1, 0, K_ - 1);
                if (i0 < 0) {
                    weight[0] = 0.0;
                    weight[1] = 1.0;
                } else if (i0 + 1 > K_ - 1) {
                    weight[0] = 1.0;
                    weight[1] = 0.0;
                } else {
                    weight[0] = 1.0 - f;
                    weight[1] = f;
                }
            };
            int iu[2], iv[2];
            Real wu[2], wv[2];
            axis(sq.x, iu, wu);
            axis(sq.y, iv, wv);
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    const Real w = wu[a] * wv[b];
                    if (w > 0.0) {
                        out->push_back({first + iu[a] + K_ * iv[b], w});
                    }
                }
            }
        }

        namespace {
            int owner_of(const std::vector<int>& first, int index) {
                return static_cast<int>(std::upper_bound(first.begin(), first.end(), index) -
                                        first.begin()) - 1;
            }
        }  // namespace

        int PatchSet::patch_of_leaving(int l) const { return owner_of(leaving_first_, l); }
        int PatchSet::patch_of_arriving(int a) const { return owner_of(arriving_first_, a); }
        int PatchSet::arriving_of(int l) const {
            const int p = patch_of_leaving(l);
            return arriving_first_[static_cast<std::size_t>(p)] + (l - leaving_first_[static_cast<std::size_t>(p)]);
        }
        int PatchSet::leaving_of(int a) const {
            const int p = patch_of_arriving(a);
            return leaving_first_[static_cast<std::size_t>(p)] + (a - arriving_first_[static_cast<std::size_t>(p)]);
        }

        int PatchSet::box_at(Vec3 point) const {
            std::string key;
            key.reserve(planes_.size());
            for (const Plane3& pl : planes_) {
                key.push_back(pl.value(point) >= 0.0 ? 1 : 0);
            }
            const auto it = box_by_signs_.find(key);
            return it == box_by_signs_.end() ? -1 : it->second;
        }

        void PatchSet::segment_boxes(Vec3 o, Vec3 d, Real length, std::vector<BoxPiece>* out) const {
            out->clear();
            std::vector<Real> cuts = {0.0, length};
            for (const Plane3& pl : planes_) {
                const Real denom = dot(pl.n, d);
                if (denom != 0.0) {
                    const Real t = (pl.d - dot(pl.n, o)) / denom;
                    if (t > 0.0 && t < length) {
                        cuts.push_back(t);
                    }
                }
            }
            std::sort(cuts.begin(), cuts.end());
            for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
                if (!(cuts[k + 1] > cuts[k])) {
                    continue;
                }
                out->push_back({box_at(o + (0.5 * (cuts[k] + cuts[k + 1])) * d), cuts[k], cuts[k + 1]});
            }
        }

        int PatchSet::in_face_patch(int entry_piece, Vec2 st) const {
            const auto it = by_piece_.find(entry_piece);
            if (it == by_piece_.end()) {
                return -1;
            }
            for (const int f : it->second) {
                if (holds_half_open(fragments_[static_cast<std::size_t>(f)].st, st)) {
                    return fragments_[static_cast<std::size_t>(f)].patch[0];
                }
            }
            return -1;
        }

        bool PatchSet::uniform_surface(const Scene&, const Material& m, const Triangle& triangle) {
            return !m.mirror && !m.gltf && !(m.transmission > 0.0) && !m.opacity.partial() &&
                   !m.coat.present() && !m.normal.present() && !triangle.smooth();
        }

        void PatchSet::in_face_polygons(int entry_piece, std::vector<Polygon>* out) const {
            out->clear();
            const auto it = by_piece_.find(entry_piece);
            if (it == by_piece_.end()) {
                return;
            }
            for (const int f : it->second) {
                out->push_back(fragments_[static_cast<std::size_t>(f)].st);
            }
        }

        int PatchSet::in_face_piece(int entry_piece, Vec2 st) const {
            const auto it = by_piece_.find(entry_piece);
            if (it == by_piece_.end()) {
                return -1;
            }
            for (const int f : it->second) {
                if (holds_half_open(fragments_[static_cast<std::size_t>(f)].st, st)) {
                    return fragments_[static_cast<std::size_t>(f)].piece;
                }
            }
            return -1;
        }

        void PatchSet::neighbour_table(std::vector<Colour>* out) const {
            out->assign(static_cast<std::size_t>(2 * AXES * leaving_count_), Colour{});
            for (std::size_t k = 0; k < out->size(); k += 2) {
                (*out)[k] = {-1.0, -1.0, 0.0};
            }
            const auto put = [&](int l, int axis, int side, int unknown, Real spacing) {
                const std::size_t at = static_cast<std::size_t>(2 * (AXES * l + axis));
                Colour& u = (*out)[at];
                Colour& h = (*out)[at + 1];
                (side < 0 ? u.x : u.y) = static_cast<Real>(unknown);
                (side < 0 ? h.x : h.y) = spacing;
            };
            const Real inv = 1.0 / static_cast<Real>(K_);
            for (int p = 0; p < count(); ++p) {
                const Patch& P = patches_[static_cast<std::size_t>(p)];
                // The spatial axes: a box's are the cell frame's, a patch's are its own tangents.
                std::vector<Vec3> axis;
                if (P.box) {
                    axis = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                } else {
                    axis = {P.frame.t1, P.frame.t2};
                }
                // By axis and side: the nearest neighbour whose centroid lies on that side along
                // the axis, the axis being the one its offset is largest along; its spacing.
                std::vector<std::array<int, 2>> best(axis.size(), {-1, -1});
                std::vector<std::array<Real, 2>> spacing(axis.size(), {0.0, 0.0});
                std::vector<std::array<Real, 2>> nearest(axis.size(), {0.0, 0.0});
                for (const int r : P.neighbours) {
                    if (r == p) {
                        continue;
                    }
                    const Vec3 d = patches_[static_cast<std::size_t>(r)].centroid - P.centroid;
                    std::size_t a = 0;
                    for (std::size_t b = 1; b < axis.size(); ++b) {
                        if (std::abs(dot(d, axis[b])) > std::abs(dot(d, axis[a]))) {
                            a = b;
                        }
                    }
                    const Real along = dot(d, axis[a]);
                    if (along == 0.0) {
                        continue;
                    }
                    const int side = along < 0.0 ? 0 : 1;
                    const Real dist = length(d);
                    if (best[a][static_cast<std::size_t>(side)] < 0 ||
                        dist < nearest[a][static_cast<std::size_t>(side)]) {
                        best[a][static_cast<std::size_t>(side)] = r;
                        nearest[a][static_cast<std::size_t>(side)] = dist;
                        spacing[a][static_cast<std::size_t>(side)] = std::abs(along);
                    }
                }
                const int states = P.uniform ? 1 : (P.box ? 2 * K_ * K_ : K_ * K_);
                for (int s = 0; s < states; ++s) {
                    const int l = leaving_first_[static_cast<std::size_t>(p)] + s;
                    // The direction this unknown is of (a uniform side: the normal).
                    Vec3 toward = P.box ? Vec3{0.0, 0.0, 1.0} : P.frame.m;
                    if (!P.uniform) {
                        const int local = s % (K_ * K_);
                        const Vec2 centre{Real((static_cast<Real>(local % K_) + 0.5) * inv),
                                          Real((static_cast<Real>(local / K_) + 0.5) * inv)};
                        const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                        const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
                        toward = square_direction(P.box ? (s < K_ * K_ ? up : down) : P.frame, centre);
                    }
                    for (std::size_t a = 0; a < axis.size(); ++a) {
                        for (int side = 0; side < 2; ++side) {
                            const int r = best[a][static_cast<std::size_t>(side)];
                            if (r < 0) {
                                continue;
                            }
                            const int q = patches_[static_cast<std::size_t>(r)].uniform
                                              ? leaving_first_[static_cast<std::size_t>(r)]
                                              : leaving_state(r, toward);
                            if (q >= 0) {
                                put(l, static_cast<int>(a), side == 0 ? -1 : 1, q,
                                    spacing[a][static_cast<std::size_t>(side)]);
                            }
                        }
                    }
                    if (!P.uniform) {
                        const int local = s % (K_ * K_), iu = local % K_, iv = local / K_;
                        const int base = s - local;
                        const int first = leaving_first_[static_cast<std::size_t>(p)] + base;
                        if (iu > 0) {
                            put(l, 3, -1, first + local - 1, inv);
                        }
                        if (iu + 1 < K_) {
                            put(l, 3, 1, first + local + 1, inv);
                        }
                        if (iv > 0) {
                            put(l, 4, -1, first + local - K_, inv);
                        }
                        if (iv + 1 < K_) {
                            put(l, 4, 1, first + local + K_, inv);
                        }
                    }
                }
            }
        }

        // The support of the reconstruction of every surface patch (9.3): the patch itself, the patches
        // that share an edge with it and those one more shared edge away, whose discs meet its disc
        // (the diagonal ones). Never a patch that is merely near: two patches on the two sides of a
        // thin wall or of a contact line are near and are not neighbours. With `dark` (by patch: 1
        // where no light can ever arrive, see fix_support) a support holds only patches of its own
        // kind, and never reaches through a patch of the other kind: light is discontinuous at the
        // border of what can be lit and what cannot.
        void PatchSet::build_support(const std::vector<char>* dark) {
            const auto kind = [&](int q) { return dark != nullptr && (*dark)[static_cast<std::size_t>(q)] != 0; };
            for (std::size_t q = 0; q < patches_.size(); ++q) {
                Patch& p = patches_[q];
                if (p.box) {
                    continue;
                }
                p.neighbours.assign(1, static_cast<int>(q));
                const bool mine = kind(static_cast<int>(q));
                std::vector<int> reach;
                for (const int a : adjacent_[q]) {
                    if (kind(a) != mine) {
                        continue;
                    }
                    reach.push_back(a);
                    for (const int b : adjacent_[static_cast<std::size_t>(a)]) {
                        if (kind(b) == mine) {
                            reach.push_back(b);
                        }
                    }
                }
                std::sort(reach.begin(), reach.end());
                reach.erase(std::unique(reach.begin(), reach.end()), reach.end());
                for (const int r : reach) {
                    if (r != static_cast<int>(q) &&
                        length(patches_[static_cast<std::size_t>(r)].centroid - p.centroid) <
                            patches_[static_cast<std::size_t>(r)].radius + p.radius) {
                        p.neighbours.push_back(r);
                    }
                }
            }
        }

        void PatchSet::fix_support(const std::vector<char>& dark_leaving) {
            std::vector<char> dark(patches_.size(), 0);
            for (std::size_t q = 0; q < patches_.size(); ++q) {
                const Patch& p = patches_[q];
                if (p.box) {
                    continue;
                }
                const int states = p.uniform ? 1 : K_ * K_;
                bool all = true;
                for (int s = 0; s < states && all; ++s) {
                    all = dark_leaving[static_cast<std::size_t>(leaving_first_[q] + s)] != 0;
                }
                dark[q] = all ? 1 : 0;
            }
            build_support(&dark);
            dark_ = std::move(dark);
        }

        void PatchSet::row_reconstruction(int p, Vec3 point,
                                          std::vector<std::pair<int, Real>>* out) const {
            out->clear();
            Real total = 0.0;
            const std::vector<int>& support = patches_[static_cast<std::size_t>(p)].row_neighbours;
            for (const int r : support.empty() ? patches_[static_cast<std::size_t>(p)].neighbours : support) {
                const Patch& q = patches_[static_cast<std::size_t>(r)];
                const Vec3 d = point - q.centroid;
                const Real x = dot(d, d) / (q.radius * q.radius);
                if (x < 1.0) {
                    const Real w = (1.0 - x) * (1.0 - x);
                    out->push_back({r, w});
                    total += w;
                }
            }
            if (!(total > 0.0)) {
                out->assign(1, {p, 1.0});
                return;
            }
            for (auto& [r, w] : *out) {
                w /= total;
            }
        }

        void PatchSet::reconstruction(int p, Vec3 point,
                                      std::vector<std::pair<int, Real>>* out) const {
            out->clear();
            Real total = 0.0;
            for (const int r : patches_[static_cast<std::size_t>(p)].neighbours) {
                const Patch& q = patches_[static_cast<std::size_t>(r)];
                const Vec3 d = point - q.centroid;
                const Real x = dot(d, d) / (q.radius * q.radius);
                if (x < 1.0) {
                    const Real w = (1.0 - x) * (1.0 - x);
                    out->push_back({r, w});
                    total += w;
                }
            }
            if (!(total > 0.0)) {
                out->assign(1, {p, 1.0});
                return;
            }
            for (auto& [r, w] : *out) {
                w /= total;
            }
        }

        void PatchSet::spread(int p, Vec3 point, std::vector<std::pair<int, Real>>* out) const {
            const Patch& P = patches_[static_cast<std::size_t>(p)];
            if (!spread_ || P.box || !P.uniform) {
                out->assign(1, {p, 1.0});
                return;
            }
            reconstruction(p, point, out);
            for (const auto& [r, w] : *out) {
                const Patch& Q = patches_[static_cast<std::size_t>(r)];
                if (Q.box || !Q.uniform) {
                    out->assign(1, {p, 1.0});
                    return;
                }
            }
        }

        void PatchSet::reconstruction_nodes(int p, Vec3 point, std::vector<Node>* out) const {
            std::vector<std::pair<int, Real>> weights;
            reconstruction(p, point, &weights);
            out->clear();
            for (const auto& [r, w] : weights) {
                const Patch& q = patches_[static_cast<std::size_t>(r)];
                Node n;
                n.patch = r;
                n.phi = w;
                if (!q.box) {
                    const Vec3 d = point - q.centroid;
                    n.dx = dot(d, q.frame.t1);
                    n.dy = dot(d, q.frame.t2);
                }
                out->push_back(n);
            }
        }

        void PatchSet::arrival_slopes(const std::vector<Colour>& arrival, std::vector<Colour>* slopes) const {
            slopes->assign(2 * arrival.size(), Colour{});
            for (std::size_t p = 0; p < patches_.size(); ++p) {
                const Patch& P = patches_[p];
                if (P.box || !P.uniform) {
                    continue;
                }
                const Colour own = arrival[static_cast<std::size_t>(arriving_first_[p])];
                // The normal equations of the least squares over the neighbours: A g = b.
                Real a00 = 0.0, a01 = 0.0, a11 = 0.0;
                Colour b0{}, b1{};
                for (const int r : P.neighbours) {
                    const Patch& Q = patches_[static_cast<std::size_t>(r)];
                    if (r == static_cast<int>(p) || Q.box || !Q.uniform) {
                        continue;
                    }
                    const Vec3 d = Q.centroid - P.centroid;
                    const Real x = dot(d, P.frame.t1), y = dot(d, P.frame.t2);
                    const Colour de = arrival[static_cast<std::size_t>(arriving_first_[static_cast<std::size_t>(r)])] - own;
                    a00 += x * x;
                    a01 += x * y;
                    a11 += y * y;
                    b0 = b0 + x * de;
                    b1 = b1 + y * de;
                }
                // The symmetric 2 x 2 by its eigenvectors: a direction whose eigenvalue is below
                // `floor` of the largest has no neighbours along it (its slope is 0).
                const Real tr = a00 + a11, det = a00 * a11 - a01 * a01;
                const Real disc = std::sqrt(std::max<Real>(0.0, 0.25 * tr * tr - det));
                const Real l1 = 0.5 * tr + disc, l2 = 0.5 * tr - disc;
                if (!(l1 > 0.0)) {
                    continue;
                }
                Vec2 e1 = std::abs(a01) > 0.0 ? Vec2{l1 - a11, a01} : (a00 >= a11 ? Vec2{1.0, 0.0} : Vec2{0.0, 1.0});
                const Real n1 = std::sqrt(e1.x * e1.x + e1.y * e1.y);
                e1 = {e1.x / n1, e1.y / n1};
                const Vec2 e2{-e1.y, e1.x};
                Colour g0{}, g1{};
                const auto along = [&](const Vec2& e, Real lambda) {
                    // g += e (e . b) / lambda
                    const Colour eb = e.x * b0 + e.y * b1;
                    g0 = g0 + (e.x / lambda) * eb;
                    g1 = g1 + (e.y / lambda) * eb;
                };
                along(e1, l1);
                if (l2 > SLOPE_EIGENVALUE_FLOOR * l1) {
                    along(e2, l2);
                }
                Colour g[2] = {g0, g1};
                // The limiter: the nodal function u_r + g . (x - c_r) is non-negative on the PATCH
                // itself: the sum over the axes of |g_a| times the half width of the patch along
                // the axis (the disc of the weights reaches farther, to 1.5 times the farthest
                // vertex: a limiter by the disc cuts a slope across a step to nothing and leaves
                // the scallops of the corner).
                Real half[2] = {0.0, 0.0};
                {
                    Real lo[2] = {std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max()};
                    Real hi[2] = {-lo[0], -lo[1]};
                    for (const int fi : P.fragments) {
                        for (const Vec3& v : fragments_[static_cast<std::size_t>(fi)].poly) {
                            const Real t[2] = {dot(v, P.frame.t1), dot(v, P.frame.t2)};
                            for (int k = 0; k < 2; ++k) {
                                lo[k] = std::min(lo[k], t[k]);
                                hi[k] = std::max(hi[k], t[k]);
                            }
                        }
                    }
                    for (int k = 0; k < 2; ++k) {
                        half[k] = hi[k] > lo[k] ? 0.5 * (hi[k] - lo[k]) : Real(0.0);
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    const auto at = [&](Colour& v) -> Real& { return c == 0 ? v.x : c == 1 ? v.y : v.z; };
                    const Real have = std::max<Real>(c == 0 ? own.x : c == 1 ? own.y : own.z, 0.0);
                    Real reach = 0.0;
                    for (int k = 0; k < 2; ++k) {
                        reach += std::abs(at(g[k])) * half[k];
                    }
                    if (reach > have) {
                        const Real f = have / reach;
                        for (int k = 0; k < 2; ++k) {
                            at(g[k]) *= f;
                        }
                    }
                }
                (*slopes)[static_cast<std::size_t>(2 * arriving_first_[p])] = g[0];
                (*slopes)[static_cast<std::size_t>(2 * arriving_first_[p] + 1)] = g[1];
            }
        }

        int PatchSet::find(int piece, int side, Vec3 point, int entry_piece) const {
            const Piece& pc = (*pieces_)[static_cast<std::size_t>(piece)];
            int fragment = -1;
            if (pc.face >= 0) {
                const auto it = by_entry_.find(entry_key(piece, entry_piece));
                if (it == by_entry_.end() || it->second.empty()) {
                    return -1;
                }
                const Vec2 st = geometry_->faces[static_cast<std::size_t>(pc.face)].coords(point);
                fragment = it->second.front();
                for (const int f : it->second) {
                    if (holds_half_open(fragments_[static_cast<std::size_t>(f)].st, st)) {
                        fragment = f;
                        break;
                    }
                }
            } else {
                std::vector<char> signs;
                for (const int k : crossing_[static_cast<std::size_t>(piece)]) {
                    signs.push_back(planes_[static_cast<std::size_t>(k)].value(point) >= 0.0 ? 1 : -1);
                }
                const auto it = by_signs_.find(key_of(piece, signs));
                if (it == by_signs_.end()) {
                    return -1;
                }
                fragment = it->second;
            }
            return fragments_[static_cast<std::size_t>(fragment)].patch[side > 0 ? 0 : 1];
        }

    }  // namespace detail

}  // namespace bolt
