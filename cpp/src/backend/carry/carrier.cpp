#include "bolt/backend/carry/carrier.hpp"
#include "bolt/core/query_counts.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    namespace {

        constexpr Real INF = std::numeric_limits<Real>::infinity();

        Vec3 lower(Vec3 a, Vec3 b) {
            return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
        }
        Vec3 upper(Vec3 a, Vec3 b) {
            return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
        }
        Real largest_extent(Vec3 lo, Vec3 hi) {
            return std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
        }
        bool boxes_meet(Vec3 alo, Vec3 ahi, Vec3 blo, Vec3 bhi) {
            return alo.x <= bhi.x && blo.x <= ahi.x && alo.y <= bhi.y && blo.y <= ahi.y && alo.z <= bhi.z &&
                   blo.z <= ahi.z;
        }

        // Whether the line from o along d meets the box within [0, limit].
        bool ray_meets_box(Vec3 o, Vec3 d, Vec3 lo, Vec3 hi, Real limit) {
            Real t0 = 0.0, t1 = limit;
            for (int a = 0; a < 3; ++a) {
                if (d[a] == 0.0) {
                    if (o[a] < lo[a] || o[a] > hi[a]) {
                        return false;
                    }
                    continue;
                }
                Real a0 = (lo[a] - o[a]) / d[a], a1 = (hi[a] - o[a]) / d[a];
                if (a0 > a1) {
                    std::swap(a0, a1);
                }
                t0 = std::max(t0, a0);
                t1 = std::min(t1, a1);
                if (t0 > t1) {
                    return false;
                }
            }
            return true;
        }

        // The keyed rank of a cell among those that hold one point of a line: lower
        // wins.
        std::uint64_t keyed_rank(std::uint64_t key, int cell) {
            return mix64(key ^ mix64(static_cast<std::uint64_t>(cell) + 1));
        }

    }  // namespace

    Carrier::Carrier(std::vector<const UnifiedCell*> cells) : cells_(std::move(cells)) {
        world_.resize(cells_.size());
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            const UnifiedCell& cell = *cells_[c];
            WorldCell& w = world_[c];
            w.lo = {INF, INF, INF};
            w.hi = {-INF, -INF, -INF};
            for (const FaceGeometry& f : cell.geometry.faces) {
                WorldFace wf;
                wf.point = cell.placement.to_world(f.origin);
                wf.normal = cell.placement.to_world_direction(f.normal());
                wf.lo = {INF, INF, INF};
                wf.hi = {-INF, -INF, -INF};
                for (const Vec2& v : f.polygon) {
                    const Vec3 p = cell.placement.to_world(f.point(v));
                    wf.lo = lower(wf.lo, p);
                    wf.hi = upper(wf.hi, p);
                }
                w.lo = lower(w.lo, wf.lo);
                w.hi = upper(w.hi, wf.hi);
                w.faces.push_back(wf);
            }
            w.scale = 0.5 * largest_extent(w.lo, w.hi);
        }
        // The tree holds the cells that have a region: the empty space has none.
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            if (cells_[c]->geometry.has_region()) {
                order_.push_back(static_cast<int>(c));
            }
        }
        if (!order_.empty()) {
            build(0, static_cast<int>(order_.size()));
        }
        // The faces that lie across each other: one plane, opposite normals, boxes that
        // meet.
        std::vector<int> near;
        for (std::size_t a = 0; a < cells_.size(); ++a) {
            for (std::size_t fa = 0; fa < world_[a].faces.size(); ++fa) {
                WorldFace& wa = world_[a].faces[fa];
                near.clear();
                overlapping(wa.lo, wa.hi, &near);
                for (const int b : near) {
                    if (b == static_cast<int>(a)) {
                        continue;
                    }
                    const WorldCell& wb_cell = world_[static_cast<std::size_t>(b)];
                    const Real scale = std::max(world_[a].scale, wb_cell.scale);
                    const auto& bfaces = wb_cell.faces;
                    for (std::size_t fb = 0; fb < bfaces.size(); ++fb) {
                        const WorldFace& wb = bfaces[fb];
                        if (1.0 + dot(wa.normal, wb.normal) > numerics().face_across_normal ||
                            std::fabs(dot(wa.normal, wb.point - wa.point)) > numerics().face_across_distance * scale ||
                            !boxes_meet(wa.lo, wa.hi, wb.lo, wb.hi)) {
                            continue;
                        }
                        wa.across.push_back({b, static_cast<int>(fb)});
                    }
                }
            }
        }
    }

    int Carrier::build(int begin, int end) {
        Node n;
        n.lo = {INF, INF, INF};
        n.hi = {-INF, -INF, -INF};
        for (int i = begin; i < end; ++i) {
            const int c = order_[static_cast<std::size_t>(i)];
            const WorldCell& w = world_[static_cast<std::size_t>(c)];
            n.lo = lower(n.lo, w.lo);
            n.hi = upper(n.hi, w.hi);
        }
        // A box only culls, never decides: it is widened by region_tree_pad of its
        // size.
        const Real pad = numerics().region_tree_pad * largest_extent(n.lo, n.hi);
        n.lo = n.lo - Vec3{pad, pad, pad};
        n.hi = n.hi + Vec3{pad, pad, pad};
        const int id = static_cast<int>(nodes_.size());
        nodes_.push_back(n);
        constexpr int LEAF = 2;
        if (end - begin <= LEAF) {
            nodes_[static_cast<std::size_t>(id)].first = begin;
            nodes_[static_cast<std::size_t>(id)].count = end - begin;
            return id;
        }
        // Split at the median of the centres along the longest axis.
        int axis = 0;
        const Vec3 ext = n.hi - n.lo;
        if (ext.y > ext[axis]) {
            axis = 1;
        }
        if (ext.z > ext[axis]) {
            axis = 2;
        }
        const auto centre = [&](int c) {
            const WorldCell& w = world_[static_cast<std::size_t>(c)];
            return w.lo[axis] + w.hi[axis];
        };
        const int mid = (begin + end) / 2;
        std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end, [&](int a, int b) {
            const Real ca = centre(a), cb = centre(b);
            return ca != cb ? ca < cb : a < b;
        });
        const int l = build(begin, mid);
        const int r = build(mid, end);
        nodes_[static_cast<std::size_t>(id)].left = l;
        nodes_[static_cast<std::size_t>(id)].right = r;
        return id;
    }

    void Carrier::overlapping(Vec3 lo, Vec3 hi, std::vector<int>* out) const {
        if (nodes_.empty()) {
            return;
        }
        std::vector<int> stack{0};
        while (!stack.empty()) {
            const Node& n = nodes_[static_cast<std::size_t>(stack.back())];
            stack.pop_back();
            if (!boxes_meet(lo, hi, n.lo, n.hi)) {
                continue;
            }
            if (n.left < 0) {
                for (int i = n.first; i < n.first + n.count; ++i) {
                    out->push_back(order_[static_cast<std::size_t>(i)]);
                }
            } else {
                stack.push_back(n.left);
                stack.push_back(n.right);
            }
        }
    }

    bool Carrier::enter_candidate(int cell, Vec3 o, Vec3 d, Real limit, Real* t, int* face) const {
        const auto& w = world_[static_cast<std::size_t>(cell)];
        const Real pad = numerics().region_tree_pad * largest_extent(w.lo, w.hi);
        const Vec3 margin{pad, pad, pad};
        return ray_meets_box(o, d, w.lo - margin, w.hi + margin, limit) && enter(cell, o, d, t, face);
    }

    bool Carrier::enter(int c, Vec3 o, Vec3 d, Real* t, int* face) const {
        const WorldCell& w = world_[static_cast<std::size_t>(c)];
        Real t_in = -INF, t_out = INF;
        int f_in = -1;
        auto* q = query_counts();
        for (std::size_t f = 0; f < w.faces.size(); ++f) {
            if (q) {
                ++q->region.tests;
            }
            const WorldFace& wf = w.faces[f];
            const Real dn = dot(d, wf.normal);
            // The plane's signed distance ahead of o along its normal's opposite: > 0
            // when o is inside it.
            const Real ahead = dot(wf.point - o, wf.normal);
            if (dn == 0.0) {
                if (ahead < 0.0) {
                    return false;
                }
                continue;
            }
            const Real s = ahead / dn;
            if (dn < 0.0) {
                if (s > t_in) {
                    t_in = s;
                    f_in = static_cast<int>(f);
                }
            } else {
                t_out = std::min(t_out, s);
            }
        }
        if (f_in < 0 || !(t_out > std::max<Real>(t_in, 0.0))) {
            return false;
        }
        *t = std::max<Real>(t_in, 0.0);
        *face = f_in;
        return true;
    }

    void Carrier::raster_directions(Vec3 origin, int skip, std::vector<DirectionSample>& samples) const {
        struct Coverage {
            Real near = -INF, far = INF;
            int face = -1;
            bool active = false;
        };
        auto* counts = query_counts();
        if (counts) {
            ++counts->direction_views;
            counts->direction_points += static_cast<long long>(samples.size());
        }
        std::vector<Coverage> coverage(samples.size());
        for (auto& sample : samples) {
            sample.hit = {};
            sample.hit.distance = INF;
        }
        // Reversed construction order visits leaves right first, like first_region.
        // The leaf mask is taken once before processing either member of a pair.
        for (auto leaf = nodes_.rbegin(); leaf != nodes_.rend(); ++leaf) {
            if (!leaf->count) {
                continue;
            }
            bool any = false;
            for (std::size_t j = 0; j < samples.size(); ++j) {
                const auto& s = samples[j];
                coverage[j].active = ray_meets_box(origin, s.direction, leaf->lo, leaf->hi, s.hit.distance);
                any |= coverage[j].active;
            }
            if (counts) {
                counts->direction_boxes += static_cast<long long>(samples.size());
            }
            if (!any) {
                continue;
            }
            for (int i = 0; i < leaf->count; ++i) {
                const int c = order_[leaf->first + i];
                if (c == skip) {
                    continue;
                }
                for (auto& span : coverage) {
                    span = {-INF, INF, -1, span.active};
                }
                const auto& faces = world_[c].faces;
                for (std::size_t f = 0; f < faces.size(); ++f) {
                    const auto& face = faces[f];
                    const Real ahead = dot(face.point - origin, face.normal);
                    if (counts) {
                        ++counts->direction_planes;
                    }
                    for (std::size_t j = 0; j < samples.size(); ++j) {
                        auto& span = coverage[j];
                        if (!span.active || !(span.far > std::max<Real>(0, span.near))) {
                            continue;
                        }
                        if (counts) {
                            ++counts->direction_tests;
                        }
                        const Real dn = dot(samples[j].direction, face.normal);
                        if (dn == 0) {
                            if (ahead < 0) {
                                span.far = -INF;
                            }
                        } else if (dn < 0) {
                            const Real t = ahead / dn;
                            if (t > span.near) {
                                span.near = t;
                                span.face = static_cast<int>(f);
                            }
                        } else {
                            span.far = std::min(span.far, ahead / dn);
                        }
                    }
                }
                for (std::size_t j = 0; j < samples.size(); ++j) {
                    const auto& span = coverage[j];
                    const Real t = std::max<Real>(span.near, 0);
                    if (span.face < 0 || !(span.far > t)) {
                        continue;
                    }
                    auto& s = samples[j];
                    if (t < s.hit.distance ||
                        (t == s.hit.distance && keyed_rank(s.key, c) < keyed_rank(s.key, s.hit.cell))) {
                        s.hit.cell = c;
                        s.hit.face = span.face;
                        // Keep the first distance bit pattern on a keyed tie (including signed zero).
                        s.hit.distance = std::min(s.hit.distance, t);
                    }
                }
            }
        }
        for (auto& s : samples) {
            auto& h = s.hit;
            if (h.cell >= 0) {
                const auto& target = cell(h.cell);
                h.point = origin + h.distance * s.direction;
                h.st = target.geometry.faces[h.face].coords(target.placement.to_local(h.point));
            }
        }
    }

    bool Carrier::first_region(Vec3 o, Vec3 d, int skip, std::uint64_t key, CarrierHit* hit, long* faces_tested) const {
        auto* q = query_counts();
        if (q) {
            ++(nodes_.empty() ? q->region.empty : q->region.traces);
        }
        if (nodes_.empty()) {
            return false;
        }
        Real best = INF;
        int best_cell = -1, best_face = -1;
        std::uint64_t best_rank = 0;
        thread_local std::vector<int> stack;
        stack.assign(1, 0);
        while (!stack.empty()) {
            const Node& n = nodes_[static_cast<std::size_t>(stack.back())];
            stack.pop_back();
            if (q) {
                ++q->region.nodes;
            }
            if (!ray_meets_box(o, d, n.lo, n.hi, best)) {
                continue;
            }
            if (n.left >= 0) {
                stack.push_back(n.left);
                stack.push_back(n.right);
                continue;
            }
            for (int i = n.first; i < n.first + n.count; ++i) {
                const int c = order_[static_cast<std::size_t>(i)];
                Real t = 0.0;
                int f = -1;
                if (c == skip) {
                    continue;
                }
                if (faces_tested) {
                    *faces_tested += static_cast<long>(face_count(c));
                }
                if (!enter(c, o, d, &t, &f)) {
                    continue;
                }
                if (t < best) {
                    best = t;
                    best_cell = c;
                    best_face = f;
                    best_rank = keyed_rank(key, c);
                } else if (t == best && keyed_rank(key, c) < best_rank) {
                    best_cell = c;
                    best_face = f;
                    best_rank = keyed_rank(key, c);
                }
            }
        }
        if (best_cell < 0) {
            return false;
        }
        const UnifiedCell& cell = *cells_[static_cast<std::size_t>(best_cell)];
        hit->cell = best_cell;
        hit->face = best_face;
        hit->distance = best;
        hit->point = o + best * d;
        hit->st = cell.geometry.faces[static_cast<std::size_t>(best_face)].coords(cell.placement.to_local(hit->point));
        return true;
    }

    Across Carrier::across(int c, int face, Vec3 p, std::uint64_t key, long* faces_tested) const {
        const WorldFace& wf = world_[static_cast<std::size_t>(c)].faces[static_cast<std::size_t>(face)];
        thread_local std::vector<Across> holders;
        holders.clear();
        if (faces_tested) {
            *faces_tested += static_cast<long>(wf.across.size());
        }
        for (const auto& [b, fb] : wf.across) {
            const UnifiedCell& cell = *cells_[static_cast<std::size_t>(b)];
            const FaceGeometry& g = cell.geometry.faces[static_cast<std::size_t>(fb)];
            const Vec2 st = g.coords(cell.placement.to_local(p));
            if (inside_margin(g.polygon, st) >= 0.0) {
                holders.push_back({b, fb, st});
            }
        }
        if (holders.empty()) {
            return {};
        }
        // One cell holds the point, or several (an edge between parts: a null set), of
        // which the keyed rank picks one.
        std::size_t pick = 0;
        for (std::size_t i = 1; i < holders.size(); ++i) {
            if (keyed_rank(key, holders[i].cell) < keyed_rank(key, holders[pick].cell)) {
                pick = i;
            }
        }
        return holders[pick];
    }

    int Carrier::inside(Vec3 p) const {
        std::vector<int> near;
        overlapping(p, p, &near);
        std::sort(near.begin(), near.end());
        for (const int c : near) {
            const WorldCell& w = world_[static_cast<std::size_t>(c)];
            bool in = true;
            for (const WorldFace& wf : w.faces) {
                if (!(dot(p - wf.point, wf.normal) < -numerics().camera_inside * w.scale)) {
                    in = false;
                    break;
                }
            }
            if (in) {
                return c;
            }
        }
        return -1;
    }

}  // namespace bolt
