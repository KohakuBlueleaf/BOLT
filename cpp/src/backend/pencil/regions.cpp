// Region raster for the camera. A tile is covered by an entry face if the last incoming
// plane is that face throughout the tile and lies before every outgoing plane. Project the
// plane inequalities onto the actual samples, including both roundings of the direction
// (pencil and reader). A tile with no such proof splits; singletons use ordinary clipping.
#include "realisations.hpp"

#include <algorithm>
#include <limits>

#include "bolt/core/query_counts.hpp"

namespace bolt {
    namespace {
        constexpr Real INF = std::numeric_limits<Real>::infinity();

        struct Box {
            Vec3 lo{INF, INF, INF}, hi{-INF, -INF, -INF};

            void include(Vec3 d) {
                lo = {std::min(lo.x, d.x), std::min(lo.y, d.y), std::min(lo.z, d.z)};
                hi = {std::max(hi.x, d.x), std::max(hi.y, d.y), std::max(hi.z, d.z)};
            }

            // Extremise each product, keeping the operation order of the scalar dot.
            Real extreme(Vec3 n, bool upper) const {
                return dot({(n.x < 0) == upper ? lo.x : hi.x, (n.y < 0) == upper ? lo.y : hi.y,
                            (n.z < 0) == upper ? lo.z : hi.z},
                           n);
            }

            Box local(const Placement& p) const {
                const auto project = [&](bool upper) {
                    return Vec3{extreme(p.axis[0], upper), extreme(p.axis[1], upper), extreme(p.axis[2], upper)};
                };
                return {project(false), project(true)};
            }
        };

        struct Plane {
            Vec3 normal;
            Real num;
        };

        struct Region {
            int cell;
            bool map, field;
            std::vector<Plane> planes;
        };

        constexpr int SPLIT = -3, MISS = -2, INSIDE = -1;

        // Only a plane with num < 0 can give a positive entry. An exit from the
        // opposite half-space likewise bounds the positive part only for num >= 0.
        int coverage(const Region& r, const Box& local, QueryCounts* q) {
            Real in_lo = 0, in_hi = 0, other = 0, out_lo = INF, out_hi = INF;
            int face = INSIDE;
            for (std::size_t f = 0; f < r.planes.size(); ++f) {
                if (q) {
                    ++q->region_bounds;
                }
                const auto& [m, num] = r.planes[f];
                const Real lo = local.extreme(m, false), hi = local.extreme(m, true);
                if (num < 0) {
                    if (lo >= 0) {
                        return MISS;
                    }
                    const Real lower = num / lo, upper = hi < 0 ? num / hi : INF;
                    if (lower > in_lo) {
                        other = std::max(other, in_hi);
                        in_lo = lower;
                        in_hi = upper;
                        face = static_cast<int>(f);
                    } else {
                        other = std::max(other, upper);
                    }
                } else {
                    if (hi > 0) {
                        out_lo = std::min(out_lo, num / hi);
                    }
                    if (lo > 0) {
                        out_hi = std::min(out_hi, num / lo);
                    }
                }
                if (in_lo >= out_hi) {
                    return MISS;
                }
            }
            if (in_hi < out_lo && (face == INSIDE ? other == 0 : in_lo > other)) {
                return face;
            }
            return SPLIT;
        }

        struct Sample {
            Vec3 map, read;
            RegionEntry field;
            bool merged = false;
        };

        struct Tile {
            int i0, i1, j0, j1;
            Box box{};
            int left = -1, right = -1;
        };

        // One tree of direction bounds per band, reused for all the regions. The
        // regions write in carrier order, so equal depths keep the original owner.
        struct Band {
            const Carrier& carrier;
            const PencilView& view;
            CameraRegions& camera;
            std::vector<PencilHit>& hits;
            int first;
            std::vector<Sample> samples;
            std::vector<Tile> tiles;
            QueryCounts* q = query_counts();
            long lines = 0, answers = 0;

            int build(int i0, int i1, int j0, int j1) {
                Tile tile{i0, i1, j0, j1};
                if (i1 - i0 == 1 && j1 - j0 == 1) {
                    Sample& s = samples[j0 * view.width + i0 - first];
                    s.map = view.direction(i0, j0);
                    s.read = camera.camera.direction(i0, j0);
                    tile.box.include(s.map);
                    tile.box.include(s.read);
                } else {
                    if (i1 - i0 >= j1 - j0) {
                        const int mid = i0 + (i1 - i0) / 2;
                        tile.left = build(i0, mid, j0, j1);
                        tile.right = build(mid, i1, j0, j1);
                    } else {
                        const int mid = j0 + (j1 - j0) / 2;
                        tile.left = build(i0, i1, j0, mid);
                        tile.right = build(i0, i1, mid, j1);
                    }
                    tile.box = tiles[tile.left].box;
                    tile.box.include(tiles[tile.right].box.lo);
                    tile.box.include(tiles[tile.right].box.hi);
                }
                tiles.push_back(tile);
                return static_cast<int>(tiles.size()) - 1;
            }

            RegionEntry entry(const Region& r, int face, Vec3 d) const {
                if (face == SPLIT) {
                    if (q) {
                        ++q->region_fallback;
                    }
                    return region_entry(carrier, r.cell, view.origin, d);
                }
                if (face == INSIDE) {
                    return {r.cell, -1, 0};
                }
                const Plane& plane = r.planes[face];
                const Vec3 dl = carrier.cell(r.cell).placement.to_local_direction(d);
                if (q) {
                    ++q->region_reconstructed;
                    ++q->entry_plane.tests;
                }
                return {r.cell, face, plane.num / dot(dl, plane.normal)};
            }

            void merge(const Region& r, int face, int p) {
                Sample& s = samples[p - first];
                PencilHit& hit = hits[p];
                if (r.map) {
                    const RegionEntry x = entry(r, face, s.map);
                    if (face == SPLIT) {
                        if (!s.merged) {
                            ++lines;
                            s.merged = true;
                        }
                        answers += x.cell >= 0;
                    }
                    if (x.distance < hit.distance) {
                        hit = {};
                        hit.cell = r.cell;
                        hit.kind =
                            carrier.cell(r.cell).rays.present() ? PencilHit::Kind::TURNED : PencilHit::Kind::ABSORBED;
                        hit.distance = x.distance;
                    }
                }
                // A table entry competes with the finished map, not with the
                // candidate of its own cell. Keep the two reductions separate.
                if (hit.cell == r.cell || r.field) {
                    const RegionEntry x = entry(r, face, s.read);
                    if (hit.cell == r.cell) {
                        camera.entries[p] = x;
                    }
                    if (r.field && x.distance > 0 && x.distance < s.field.distance) {
                        s.field = x;
                    }
                }
            }

            void raster(const Region& r, int node) {
                const Tile& t = tiles[node];
                int face = SPLIT;
                if (t.left >= 0) {
                    if (q) {
                        ++q->region_tiles;
                    }
                    face = coverage(r, t.box.local(carrier.cell(r.cell).placement), q);
                    if (face == MISS) {
                        return;
                    }
                    if (face == SPLIT) {
                        raster(r, t.left);
                        raster(r, t.right);
                        return;
                    }
                    if (q) {
                        q->region_covered += (t.i1 - t.i0) * (t.j1 - t.j0);
                    }
                }
                for (int j = t.j0; j < t.j1; ++j) {
                    for (int i = t.i0; i < t.i1; ++i) {
                        merge(r, face, j * view.width + i);
                    }
                }
            }
        };
    }  // namespace

    void raster_regions(const Carrier& carrier, const PencilView& view, CameraRegions& regions,
                        std::vector<PencilHit>& hits, PencilCounts& counts) {
        regions.entries.clear();
        std::vector<Region> cells;
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            const bool map = meets_at_face(cell);
            const bool field = cell.rays.present() && cell.declaration.gives == Gives::FIELD_ONLY;
            if (!map && !field && cell.rays.present()) {
                continue;
            }
            if (!cell.geometry.has_region()) {
                continue;
            }
            Region r{c, map, field, {}};
            const Vec3 o = cell.placement.to_local(view.origin);
            for (const auto& f : cell.geometry.faces) {
                const Vec3 n = f.normal();
                r.planes.push_back({n, dot(f.origin - o, n)});
            }
            cells.push_back(std::move(r));
        }
        if (cells.empty()) {
            return;
        }
        regions.entries.resize(hits.size());
        long lines = 0, answers = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : lines, answers)
        for (int j = 0; j < view.height; j += PENCIL_BAND_ROWS) {
            const int end = std::min(j + PENCIL_BAND_ROWS, view.height);
            const int n = (end - j) * view.width;
            Band band{carrier, view, regions, hits, j * view.width, {}, {}};
            band.samples.resize(n);
            band.tiles.reserve(2 * n);
            const int root = band.build(0, view.width, j, end);
            for (const Region& r : cells) {
                band.raster(r, root);
            }
            for (int k = 0; k < n; ++k) {
                const int p = band.first + k;
                const RegionEntry& field = band.samples[k].field;
                if (field.distance < hits[p].distance) {
                    regions.entries[p] = field;
                }
            }
            lines += band.lines;
            answers += band.answers;
        }
        counts.merged_lines += lines;
        counts.merged_answers += answers;
    }
}  // namespace bolt
