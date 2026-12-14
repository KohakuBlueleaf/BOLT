#pragma once

#include "bolt/backend/interface/interface.hpp"
#include "bolt/backend/read/observation_cost.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bolt::observation {
    // Integrate a visible planar quadrilateral wholly above the receiving horizon.
    // Call only after proving visibility of the entire pair of supports.
    inline Real projected(const std::array<Vec3, 4>& vertices, Vec3 point, Vec3 normal, ObservationBuild& cost) {
        Vec3 previous = normalize(vertices.back() - point);
        Real sum = 0;
        for (Vec3 vertex : vertices) {
            ++cost.projected_edges;
            const Vec3 d = normalize(vertex - point), axis = cross(previous, d);
            if (dot(normal, d) < 0) throw std::domain_error("requires horizon clipping");
            const Real s = length(axis);
            if (!(s > 0)) throw std::domain_error("degenerate angular edge");
            sum += dot(normal, axis) * std::atan2(s, dot(previous, d)) / s;
            previous = d;
        }
        return Real(0.5) * std::abs(sum);
    }

    // A strict separating half-space must exist for every third region,
    // including pass-through ones. An inconclusive test is not visibility.
    class Sight {
        const Interface& f;
        struct Face { Vec3 normal, point; };
        struct Support { std::vector<Vec3> points; Face face; };
        std::vector<Support> support;
        std::vector<std::vector<Face>> boundaries;

        ObservationBuild& cost;
        bool outside(const Face& plane, const Support& patch) const {
            if (patch.points.empty()) return false;
            for (const auto v : patch.points) {
                ++cost.half_space_tests;
                const auto distance = dot(v - plane.point, plane.normal);
                const auto margin = 128 * std::numeric_limits<Real>::epsilon() * (1 + length(v) + length(plane.point));
                if (!(distance > margin)) return false;
            }
            return true;
        }

    public:
        Sight(const Interface& input, ObservationBuild& counts) : f(input), cost(counts) {
            for (const auto& region : f.regions) {
                auto& planes = boundaries.emplace_back();
                for (int k = 0; k < region.face_count(); ++k) {
                    const auto plane = region.plane(k);
                    planes.push_back({plane.normal, plane.point});
                }
            }
            for (const auto& piece : f.pieces) {
                auto& patch = support.emplace_back();
                patch.face = boundaries.at(piece.cell).at(piece.face);
                const auto map = f.plane(piece.cell, piece.face);
                for (const auto& polygon : piece.polygons)
                    for (const auto v : polygon) patch.points.push_back(map.point(v));
            }
        }

        const std::vector<Vec3>& vertices(int i) const { return support.at(i).points; }
        Vec3 normal(int i) const { return support.at(i).face.normal; }

        bool clear(int i, int j) const {
            const auto& p = f.pieces.at(i);
            const auto& q = f.pieces.at(j);
            if (p.cell == q.cell || f.parts.at(p.part).shared || f.parts.at(q.part).shared) return false;
            const auto& a = support.at(i);
            const auto& b = support.at(j);
            if (!outside(a.face, b) || !outside(b.face, a)) return false;
            for (int c = 0; c < int(boundaries.size()); ++c) {
                if (c == p.cell || c == q.cell) continue;
                bool separated = false;
                for (const auto& face : boundaries[c]) {
                    if (outside(face, a) && outside(face, b)) {
                        separated = true;
                        break;
                    }
                }
                if (!separated) return false;
            }
            return true;
        }
    };
}  // namespace bolt::observation
