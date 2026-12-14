#pragma once
#include "bolt/backend/empty/hat.hpp"
#include <map>

namespace bolt::receiver_cover {
    using Row = std::map<int, std::array<Real, 5>>;

    // This is integration on support already accepted by land(), not a new
    // geometry decision. In particular, polygon::tidy may merge an entire
    // positive-area strip. Keep local displacements and the paired donor
    // positions through clipping, without snapping or merging any vertices.
    struct Vertex {
        Vec2 position, delta;
        std::array<Real, 3> phi;
    };

    inline void restrict_to_hat(std::vector<Vertex>& v, std::vector<Vertex>& scratch, int k) {
        if (v.size() < 3) return;
        // A closed half-space can contain a vertex or a whole edge but no
        // interior. Such a contact has exactly zero area; do not construct
        // rounded intersections from it. Positive one-ulp strips still pass.
        if (std::none_of(v.begin(), v.end(), [k](const Vertex& z) { return z.phi[k] > 0; })) {
            v.clear();
            return;
        }
        scratch.clear();
        auto a = v.back();
        for (const auto& b : v) {
            const Real x = a.phi[k], y = b.phi[k];
            if ((x < 0 && y > 0) || (x > 0 && y < 0)) {
                const Real u = y / (y - x), w = x / (x - y);
                Vertex edge{u * a.position + w * b.position, u * a.delta + w * b.delta, {}};
                for (int j = 0; j < 3; ++j) {
                    if (j != k) edge.phi[j] = u * a.phi[j] + w * b.phi[j];
                }
                scratch.push_back(edge);
            }
            if (y >= 0) scratch.push_back(b);
            a = b;
        }
        v.swap(scratch);
    }

    // Both the receiver mass matrix and incoming loads must integrate the
    // same restricted hats. A second clip with a vertex merge is not equivalent.
    template<class Visit>
    inline bool fans(const HatSpace& space, const Polygon& recv, const Polygon& donor, Vec2 centre,
                     EmptyTable::Cover& cv, Real& mass, Visit visit) {
        ++cv.patches;
        if (recv.size() < 3 || recv.size() != donor.size()) return false;
        constexpr int n = HatSpace::n;
        auto bin = [](Real v) { return int(std::clamp(v * n, Real(0), Real(n - 1))); };
        auto det = [](Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; };
        Vec2 lo{}, hi{};
        bounds(recv, lo, hi);
        const auto origin = recv.front();
        Real original = 0;
        mass = 0;
        for (size_t j = 2; j < recv.size(); ++j)
            original += det(recv[j-1] - origin, recv[j] - origin);
        original = std::abs(original);
        if (!(original > 0 && std::isfinite(original))) return false;
        std::vector<Vertex> v, scratch;
        std::size_t operations = 0;
        for (int y = bin(lo.y); y <= bin(hi.y); ++y) for (int x = bin(lo.x); x <= bin(hi.x); ++x) for (int upper : {0, 1}) {
            if (hi.x <= Real(x)/n || lo.x >= Real(x+1)/n ||
                hi.y <= Real(y)/n || lo.y >= Real(y+1)/n) continue;
            ++cv.clips;
            const int s = upper ? -1 : 1, base = x + upper + (n + 1) * (y + upper);
            const int ids[] = {base, base + s, base + s * (n + 1)};
            const Vec2 a{Real(x + upper) / n, Real(y + upper) / n};
            v.clear();
            for (size_t i = 0; i < recv.size(); ++i) {
                const auto u = (s * n) * (recv[i] - a);
                // Use the same diagonal for the upper and lower triangles.
                // FastTwoSum: retain the low part when the coordinates round
                // onto a diagonal. The grid diagonal is an exact dyadic.
                Real large = recv[i].x, small = recv[i].y;
                if (std::abs(large) < std::abs(small)) std::swap(large, small);
                const Real high = large + small;
                const Real low = small - (high - large);
                const Real diagonal = (Real(x + y + 1) / n - high) - low;
                v.push_back({recv[i] - origin, donor[i] - centre, {s * n * diagonal, u.x, u.y}});
            }
            for (int k : {1, 2, 0}) restrict_to_hat(v, scratch, k);
            if (v.size() < 3) continue;
            // Anchor inside the convex overlap, not on a nearly collinear
            // boundary where a rounded vertex can reverse a fan triangle.
            Vertex b{};
            const Real w = Real(1) / Real(v.size());
            for (const auto& vertex : v) {
                b.position = b.position + w * vertex.position;
                b.delta = b.delta + w * vertex.delta;
                for (int j = 0; j < 3; ++j) b.phi[j] += w * vertex.phi[j];
            }
            // The intersection of the convex patch with one hat triangle
            // is connected. All its positive fan cells share a single owner.
            // Do not classify a rounded point on each fan's boundary.
            // Follow the landing routine's signed polygon area. A nearly
            // collinear rounded edge can reverse a fan triangle; taking an
            // absolute determinant per fan then double-counts that area.
            // Determine winding separately for each clipped intersection.
            // Measure areas in the clipped polygon's local chart. Subtracting
            // the original polygon origin from a thin cut far from that origin
            // can lose the cut's entire width. Along each axis the first vertex
            // and the triangle corner are two exact origins. Use the coordinates
            // from the nearer origin to minimize cancellation at the fan hub.
            const bool use_x = b.phi[1] < n*std::abs(b.position.x);
            const bool use_y = b.phi[2] < n*std::abs(b.position.y);
            // The diagonal is a third possible axis: replacing x or y
            // with -(x+y) also has unit absolute Jacobian. Choose the two
            // smallest offsets so corner slivers retain both distances.
            const Real sx = std::min(b.phi[1], n*std::abs(b.position.x));
            const Real sy = std::min(b.phi[2], n*std::abs(b.position.y));
            const bool diag = b.phi[0] < std::max(sx,sy);
            auto delta = [&](const Vertex& a) -> Vec2 {
                Vec2 d = a.position - b.position;
                if (use_x) d.x = s*(a.phi[1]-b.phi[1])/n;
                if (use_y) d.y = s*(a.phi[2]-b.phi[2])/n;
                if (diag) (sx > sy ? d.x : d.y) = s*(a.phi[0]-b.phi[0])/n;
                return d;
            };
            Real winding = 0;
            for (size_t k = 0; k < v.size(); ++k)
                winding += det(delta(v[k]), delta(v[(k+1)%v.size()]));
            if (winding == 0) continue;
            std::array<int,3> indices{};
            for (int j = 0; j < 3; ++j) {
                indices[j] = space.locate_overlap(ids[j], a, Real(s)/n, b.phi, cv.polygon_tests);
                if (indices[j] < 0) return false;
            }
            for (size_t k = 0; k < v.size(); ++k) {
                const auto &c = v[k], &d = v[(k+1) % v.size()];
                const Real twice = std::copysign(Real(1), winding) * det(delta(c), delta(d));
                if (twice == 0) continue;
                ++cv.fan_triangles;
                mass += twice;
                operations += 6 + 3 * 2 * 3; // determinant, accumulation and three paired cuts
                visit(indices, b, c, d, twice);
            }
        }
        if (!(mass > 0 && std::isfinite(mass))) return false;
        // Compare to the area of the *original* polygon. Cross products in
        // local coordinates have an absolute scale of the bounding box area.
        const Real eps = std::numeric_limits<Real>::epsilon();
        const Real scale = (hi.x - lo.x) * (hi.y - lo.y);
        // Raw face coordinates can straddle the last representable point
        // of the unit chart. Account for the actual exterior bands only,
        // not an arbitrary relative allowance on the area of a thin strip.
        const Real outside_x = std::max(Real(0), -lo.x) + std::max(Real(0), hi.x - 1);
        const Real outside_y = std::max(Real(0), -lo.y) + std::max(Real(0), hi.y - 1);
        // Check each independent face boundary, not the sum of the two
        // opposite excursions. One rounded endpoint cannot consume the
        // other endpoint's coordinate error budget.
        if (lo.x < -eps || lo.y < -eps || hi.x > 1 + eps || hi.y > 1 + eps) return false;
        const Real exterior = 2 * (outside_x * (hi.y-lo.y) + outside_y * (hi.x-lo.x));
        const Real error = eps * (operations + 6 * recv.size()) * scale;
        return mass - original <= error && original - mass <= exterior + error;
    }

    inline bool moments(const HatSpace& space, const Landing::Overlap& patch, Vec2 centre,
                        Row& result, EmptyTable::Cover& cv) {
        result.clear();
        Real mass = 0;
        auto integrate = [&](const auto& indices, const Vertex& b, const Vertex& c, const Vertex& d, Real twice) {
            for (int j = 0; j < 3; ++j) {
                const Real sum = b.phi[j] + c.phi[j] + d.phi[j];
                if (sum == 0) continue;
                // Mean of the product of two affine functions on a triangle.
                const Vec2 m = sum * (b.delta + c.delta + d.delta) +
                               b.phi[j] * b.delta + c.phi[j] * c.delta + d.phi[j] * d.delta;
                auto& t = result[-1-indices[j]];
                t[0] += twice * sum / 3;
                t[1] += twice * m.x / 12;
                t[2] += twice * m.y / 12;
            }
        };
        if (!fans(space, patch.receiver, patch.donor, centre, cv, mass, integrate)) return false;
        for (auto& [id, t] : result) {
            for (auto& a : t) a /= mass;
            if (!(t[0] >= 0)) return false;
        }
        return true;
    }

    inline void emit(const Row& nodes, const std::array<Real,5>& v, EmptyTable::Cover& cv) {
        if (nodes.empty() || !(v[0] > 0)) { cv.invalid = true; return; }
        std::array<Real,5> sum{};
        for (const auto& [id, t] : nodes) {
            cv.node.push_back(id);
            for (int k = 0; k < 5; ++k) {
                sum[k] += t[k];
                // The edge flux already contains its mean moment. Store only the
                // conditional covariance in the remaining four slots.
                const Real fraction = k == 0 ? t[0] / v[0] : (t[k] - t[0] * (v[k] / v[0])) / v[0];
                if (!std::isfinite(fraction)) cv.invalid = true;
                cv.fraction.push_back(fraction);
            }
        }
        for (int k = 0; k < 5; ++k) cv.max_error = std::max(cv.max_error, std::abs(sum[k] - v[k]));
        cv.end.push_back(int(cv.node.size()));
    }
}
