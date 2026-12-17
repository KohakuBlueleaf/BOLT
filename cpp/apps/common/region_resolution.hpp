// Geometric position/direction balance for the optional finer scene cut.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"

namespace bolt::setup {
    namespace resolution {
        // First receiving plane of another convex region. A touching face has
        // zero distance; the probes are for sizing only, not visibility tests.
        struct Hit {
            Real distance = std::numeric_limits<Real>::infinity();
            Vec3 normal{};
        };

        inline Hit first_plane(const std::vector<Region>& regions, size_t from, Vec3 p, Vec3 w) {
            Hit best;
            for (size_t j = 0; j < regions.size(); ++j) {
                if (from == j) {
                    continue;
                }
                const Region& r = regions[j];
                Real lo = -std::numeric_limits<Real>::infinity(), hi = best.distance;
                Vec3 normal{};
                for (int f = 0; f < r.face_count(); ++f) {
                    const auto plane = r.plane(f);
                    const Real b = dot(plane.normal, plane.point - p), a = dot(plane.normal, w);
                    if (a < 0) {
                        const Real t = b / a;
                        if (t > lo) {
                            lo = t;
                            normal = plane.normal;
                        }
                    } else if (a > 0) {
                        hi = std::min(hi, b / a);
                    } else if (b < 0) {
                        hi = -1;
                    }
                    if (hi < 0 || hi < lo) {
                        break;
                    }
                }
                if (hi > 0 && hi >= lo && lo < best.distance && std::isfinite(lo)) {
                    best = {std::max(Real(0), lo), normal};
                }
            }
            return best;
        }

        struct Drift {
            Real position = 0, direction = 0;
            int hits = 0;
        };

        // Linearized landing: dy = J(dx + t dw), J = I - w m^T / (m.w).
        // A face's area and equal projected solid angle give the probe weights.
        inline Drift drift(const std::vector<Region>& regions, size_t i) {
            const Region& r = regions[i];
            const Real L = 2 * std::max({r.half.x, r.half.y, r.half.z});
            Drift sum;
            constexpr int side = 4;  // base angular grid, independent of requested ceilings
            for (int f = 0; f < r.face_count(); ++f) {
                const auto face = r.face(f);
                const auto frame = r.frame(f);
                const Vec3 p = face.origin + Real(0.5) * (face.eu + face.ev);
                const Real area = face.area();
                for (int k = 0; k < side * side; ++k) {
                    const Vec2 u{Real((k % side + 0.5) / side), Real((k / side + 0.5) / side)};
                    const auto direction = [&](Vec2 v) { return face_square_direction(frame, v, true); };
                    const Vec3 w = direction(u);
                    const auto h = first_plane(regions, i, p, w);
                    if (!std::isfinite(h.distance)) {
                        continue;
                    }
                    const auto squared = [&](Vec3 v) {
                        const Vec3 y = v - (dot(h.normal, v) / dot(h.normal, w)) * w;
                        return dot(y, y);
                    };
                    const auto derivative = [&](Vec2 du) {
                        return Real(2 * side) * (direction(u + du) - direction(u - du));
                    };
                    constexpr Real step = Real(0.25) / side;
                    const Vec3 du = derivative({step, 0}), dv = derivative({0, step});
                    sum.position += area * L * L * (squared(frame.t1) + squared(frame.t2));
                    sum.direction += area * h.distance * h.distance * (squared(du) + squared(dv));
                    ++sum.hits;
                }
            }
            return sum;
        }
    }  // namespace resolution

    // Minimize the number of bins under the larger of the two original
    // squared drift contributions. Halve the nominal count only, keeping
    // the default floor and the longest box's requested spatial pitch.
    // Short-axis grid counts round independently; grids need not be nested.
    inline std::vector<CellCounts> balanced_counts(const Scene& scene, int n, int K) {
        std::vector<CellCounts> result;
        // A single-axis refinement is an explicit choice, not a joint budget.
        if (n <= 8 || K <= 4) {
            return result;
        }
        Real longest = 0;
        for (const auto& r : scene.regions) {
            if (r.is_box()) {
                longest = std::max({longest, r.half.x, r.half.y, r.half.z});
            }
        }
        result.resize(scene.regions.size());
        for (size_t i = 0; i < result.size(); ++i) {
            const auto& r = scene.regions[i];
            if (r.n > 0 || r.K > 0 || !r.is_box()) {
                continue;
            }
            const auto d = resolution::drift(scene.regions, i);
            // No positive gap: the probes cannot predict what the next cell
            // does to directions across a shared interface. Keep both counts.
            if (!(d.position > 0 && d.direction > 0 && std::isfinite(d.position + d.direction))) {
                continue;
            }
            const Real bound = std::max(d.position / (n * n), d.direction / (K * K));
            const auto reduce = [bound](int v, int floor, Real weight) {
                while (v % 2 == 0 && v / 2 >= floor && weight / ((v / 2) * (v / 2)) <= bound) {
                    v /= 2;
                }
                return v;
            };
            const Real size = std::max({r.half.x, r.half.y, r.half.z});
            const int spatial = std::max(8, int(std::ceil(n * (size / longest))));
            result[i] = {reduce(n, spatial, d.position), reduce(K, 4, d.direction)};
            std::printf("resolution cell=%zu hits=%d ratio=%g n=%d K=%d\n", i, d.hits,
                        std::sqrt(d.position / d.direction), result[i].n, result[i].K);
        }
        return result;
    }
}  // namespace bolt::setup
