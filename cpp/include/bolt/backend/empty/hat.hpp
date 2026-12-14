#pragma once
#include "bolt/backend/empty/table.hpp"
#include "bolt/geometry/polygon.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace bolt {
    // A hat can have disjoint visible components. Each gets its own coefficient.
    struct HatSpace {
        static constexpr int n = 16;
        struct Split { int base, first; std::vector<ConvexSet> regions; };
        std::vector<Split> splits;
        Real support_area = 0;
        int count = (n + 1) * (n + 1);
        int locate(int i, Vec2 q, long long* tests = nullptr) const {
            for (const auto& s : splits) if (s.base == i) {
                int hit = -1;
                for (int j = 0; j < int(s.regions.size()); ++j) for (const auto& poly : s.regions[j]) {
                    if (tests) ++*tests;
                    const int index = j ? s.first + j - 1 : i;
                    if (holds_half_open(poly, q)) return index;
                    if (inside_margin(poly, q) >= 0) hit = index;
                }
                return hit;
            }
            return i;
        }
        // Evaluate the half-planes on the barycentric witness directly.
        // Rounding x and y separately can cross the triangle's diagonal.
        int locate_overlap(int i, Vec2 a, Real h, const std::array<Real,3>& phi, long long& tests) const {
            const Vec2 corners[] = {a, a + Vec2{h,0}, a + Vec2{0,h}};
            for (const auto& split : splits) if (split.base == i) {
                int hit = -1;
                for (int j = 0; j < int(split.regions.size()); ++j) for (const auto& poly : split.regions[j]) {
                    ++tests;
                    bool inside = poly.size() >= 3;
                    for (size_t k = 0; inside && k < poly.size(); ++k) {
                        const Vec2 u = poly[k], v = poly[(k+1)%poly.size()];
                        Real side = 0;
                        for (int l = 0; l < 3; ++l) {
                            const Vec2 d = corners[l] - u, edge = v - u;
                            side += phi[l] * (edge.x*d.y - edge.y*d.x);
                        }
                        inside = side >= 0;
                    }
                    if (inside) {
                        const int node = j ? split.first + j - 1 : i;
                        if (hit >= 0 && hit != node) return -1;
                        hit = node;
                    }
                }
                return hit;
            }
            return i;
        }
        void restrict_basis(const ConvexSet& support, long long* tests = nullptr) {
            support_area = area(support);
            if (support.size() == 1) return;
            const Real h = Real(1) / n;
            for (int i = 0; i < (n + 1) * (n + 1); ++i) {
                Real x = h * (i % (n + 1)), y = h * (i / (n + 1));
                Polygon star{{x+h,y},{x,y+h},{x-h,y+h},{x-h,y},{x,y-h},{x+h,y-h}};
                if (tests) *tests += support.size();
                ConvexSet clipped;
                std::vector<size_t> source;
                for (size_t j=0; j<support.size(); ++j) {
                    auto cut = intersect(ConvexSet{support[j]}, ConvexSet{star});
                    if (cut.empty()) continue;
                    clipped.push_back(std::move(cut.front()));
                    source.push_back(j);
                }
                auto regions = components(clipped);
                if (regions.size() < 2) continue;
                // The cut determines connectivity only. Queries already carry
                // a nonzero hat, so their membership in the star is known.
                // Classify against the original convex support: a second test
                // of the rounded star boundary can lose a genuine thin cut.
                for (auto& region : regions) for (auto& poly : region) {
                    auto it = std::find_if(clipped.begin(), clipped.end(), [&](const Polygon& cut) {
                        return std::equal(cut.begin(),cut.end(),poly.begin(),poly.end(),
                                          [](Vec2 a, Vec2 b){ return a.x==b.x && a.y==b.y; });
                    });
                    poly = support.at(source.at(size_t(it-clipped.begin())));
                    // components() copies each nonempty cut once. Consume the
                    // occurrence even if two distinct inputs round identically.
                    it->clear();
                }
                const int first = count;
                count += int(regions.size()) - 1;
                splits.push_back({i, first, std::move(regions)});
            }
        }
        static std::vector<HatSpace> build_spaces(const Interface& itf, std::vector<int>& owner,
                                                  long long* tests = nullptr) {
            std::vector<HatSpace> spaces;
            for (std::size_t j = 0; j < itf.parts.size(); ++j) {
                const auto& part = itf.parts[j];
                if (part.shared) continue;
                auto add = [&](const ConvexSet& s) {
                    for (const auto& comp : components(s)) {
                        int id = int(spaces.size());
                        spaces.emplace_back();
                        spaces.back().restrict_basis(comp, tests);
                        for (std::size_t p = 0; p < itf.pieces.size(); ++p) if (itf.pieces[p].part == int(j)) {
                            const auto& polys = itf.pieces[p].polygons;
                            Real a = area(polys);
                            if (tests && a > 0) *tests += polys.size() * comp.size();
                            if (a > 0 && std::abs(area(intersect(polys, comp)) - a) <= (sizeof(Real)==8 ? Real(1e-8) : Real(1e-4))*a)
                                owner[p] = owner[p] == -1 ? id : -2;
                        }
                    }
                };
                if (part.classes.empty()) add(part.open);
                else for (const auto& s : part.classes) if (!s.empty()) add(s);
            }
            return spaces;
        }
    };
}
