#include "bolt/geometry/region_index.hpp"

#include "bolt/core/numerics.hpp"

#include <algorithm>
#include <limits>

namespace bolt {

    namespace {

        constexpr int LEAF = 4;

        // The corners of a region.
        std::vector<Vec3> corners(const Region& r) {
            std::vector<Vec3> out;
            for (int f = 0; f < r.face_count(); ++f) {
                for (const Vec3& p : r.polygon(f)) {
                    out.push_back(p);
                }
            }
            return out;
        }

        bool holds(Vec3 lo, Vec3 hi, Vec3 p) {
            return p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y &&
                   p.z >= lo.z && p.z <= hi.z;
        }

        // The entry distance of the ray into the box (inclusive), or infinity if it
        // misses.
        Real box_entry(Vec3 o, Vec3 d, Vec3 lo, Vec3 hi) {
            Real t0 = -std::numeric_limits<Real>::infinity();
            Real t1 = std::numeric_limits<Real>::infinity();
            for (int a = 0; a < 3; ++a) {
                if (d[a] == 0.0) {
                    if (o[a] < lo[a] || o[a] > hi[a]) {
                        return std::numeric_limits<Real>::infinity();
                    }
                    continue;
                }
                Real ta = (lo[a] - o[a]) / d[a], tb = (hi[a] - o[a]) / d[a];
                if (ta > tb) {
                    std::swap(ta, tb);
                }
                t0 = std::max(t0, ta);
                t1 = std::min(t1, tb);
            }
            return (t0 <= t1 && t1 >= 0.0) ? t0 : std::numeric_limits<Real>::infinity();
        }

    }  // namespace

    RegionIndex::RegionIndex(const std::vector<Region>& regions) : regions_(regions) {
        for (const Region& r : regions) {
            Vec3 lo{std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max()},
                hi{-std::numeric_limits<Real>::max(), -std::numeric_limits<Real>::max(),
                   -std::numeric_limits<Real>::max()};
            for (const Vec3& p : corners(r)) {
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
            }
            const Real pad = numerics().region_tree_pad * length(hi - lo);
            lo_.push_back(lo - Vec3{pad, pad, pad});
            hi_.push_back(hi + Vec3{pad, pad, pad});
            members_.push_back(static_cast<int>(lo_.size()) - 1);
        }
        if (!members_.empty()) {
            nodes_.reserve(2 * members_.size());
            build(0, static_cast<int>(members_.size()));
        }
    }

    int RegionIndex::build(int begin, int end) {
        const int index = static_cast<int>(nodes_.size());
        nodes_.push_back({});
        Node node;
        node.lo =
            lo_[static_cast<std::size_t>(members_[static_cast<std::size_t>(begin)])];
        node.hi =
            hi_[static_cast<std::size_t>(members_[static_cast<std::size_t>(begin)])];
        for (int k = begin; k < end; ++k) {
            const std::size_t m =
                static_cast<std::size_t>(members_[static_cast<std::size_t>(k)]);
            node.lo = {std::min(node.lo.x, lo_[m].x), std::min(node.lo.y, lo_[m].y),
                       std::min(node.lo.z, lo_[m].z)};
            node.hi = {std::max(node.hi.x, hi_[m].x), std::max(node.hi.y, hi_[m].y),
                       std::max(node.hi.z, hi_[m].z)};
        }
        if (end - begin <= LEAF) {
            node.first = begin;
            node.count = end - begin;
            nodes_[static_cast<std::size_t>(index)] = node;
            return index;
        }
        const Vec3 span = node.hi - node.lo;
        const int axis =
            span.x >= span.y && span.x >= span.z ? 0 : (span.y >= span.z ? 1 : 2);
        auto centre = [&](int m) {
            return lo_[static_cast<std::size_t>(m)][axis] +
                   hi_[static_cast<std::size_t>(m)][axis];
        };
        const int mid = (begin + end) / 2;
        std::nth_element(members_.begin() + begin, members_.begin() + mid,
                         members_.begin() + end, [&](int a, int b) {
                             const Real ca = centre(a), cb = centre(b);
                             return ca < cb || (ca == cb && a < b);
                         });
        const int left = build(begin, mid);
        const int right = build(mid, end);
        node.first = left;
        node.second = right;
        node.count = 0;
        nodes_[static_cast<std::size_t>(index)] = node;
        return index;
    }

    int RegionIndex::first_entry(Vec3 o, Vec3 d, RegionExit* entry) const {
        Real best = std::numeric_limits<Real>::infinity();
        int hit = -1;
        if (nodes_.empty()) {
            return -1;
        }
        int stack[128];
        int top = 0;
        stack[top++] = 0;
        RegionExit e;
        while (top > 0) {
            const Node& n = nodes_[static_cast<std::size_t>(stack[--top])];
            // A box the ray misses is skipped outright (its entry is infinite, which a
            // best still infinite would not prune); one entered beyond the best so far
            // too.
            const Real t = box_entry(o, d, n.lo, n.hi);
            if (t == std::numeric_limits<Real>::infinity() || t > best) {
                continue;
            }
            if (n.count == 0) {
                stack[top++] = n.first;
                stack[top++] = n.second;
                continue;
            }
            for (int k = n.first; k < n.first + n.count; ++k) {
                const int r = members_[static_cast<std::size_t>(k)];
                if (region_entry(regions_[static_cast<std::size_t>(r)], o, d, e) &&
                    (e.t < best || (e.t == best && r < hit))) {
                    best = e.t;
                    hit = r;
                    *entry = e;
                }
            }
        }
        return hit;
    }

    void RegionIndex::near(Vec3 p, std::vector<int>* out) const {
        out->clear();
        if (nodes_.empty()) {
            return;
        }
        int stack[128];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const Node& n = nodes_[static_cast<std::size_t>(stack[--top])];
            if (!holds(n.lo, n.hi, p)) {
                continue;
            }
            if (n.count == 0) {
                stack[top++] = n.first;
                stack[top++] = n.second;
                continue;
            }
            for (int k = n.first; k < n.first + n.count; ++k) {
                const int r = members_[static_cast<std::size_t>(k)];
                if (holds(lo_[static_cast<std::size_t>(r)],
                          hi_[static_cast<std::size_t>(r)], p)) {
                    out->push_back(r);
                }
            }
        }
        std::sort(out->begin(), out->end());
    }

    int region_across(const std::vector<Region>& regions, const FacesAcross& across,
                      const RegionIndex& index, int r, int f, Vec3 q, int* face,
                      Vec2* st, int* held) {
        const auto& list =
            across[static_cast<std::size_t>(r)][static_cast<std::size_t>(f)];
        // Few candidates: the plain loop.
        if (list.size() <= 8) {
            return region_across(regions, across, r, f, q, face, st, held);
        }
        thread_local std::vector<int> near;
        index.near(q, &near);
        int next = -1;
        *held = 0;
        // The list is ordered by region, then face: walk it along the near regions.
        auto it = list.begin();
        for (int b : near) {
            it = std::lower_bound(it, list.end(), std::pair<int, int>{b, -1});
            for (; it != list.end() && it->first == b; ++it) {
                const int g = it->second;
                const Region& rb = regions[static_cast<std::size_t>(b)];
                const Vec2 c = face_coords(rb, g, region_local(rb, q));
                if (face_holds(rb, g, c)) {
                    if ((*held)++ == 0) {
                        next = b;
                        *face = g;
                        *st = c;
                    }
                }
            }
        }
        return next;
    }

}  // namespace bolt
