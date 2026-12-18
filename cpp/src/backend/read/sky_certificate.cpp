#include "bolt/backend/read/sky_certificate.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/core/numerics.hpp"

// The proofs are those of docs/implementation.md 7.3. Every bound below is a statement about the numbers
// the look-up and the ramp compute, in the order of their operations (lights.cpp, lookup.cpp); the build
// does not fuse a product into a sum for single precision, and rounding is monotone, so the computed dot
// product of a vector of fixed signs is monotone in each coordinate of the other.

namespace bolt {

    namespace {

        // The axis-aligned box of a set of points, and the bounds of the computed dot product with a fixed
        // vector over it: the corner that the signs of the vector choose (the same dot, in the same order
        // of operations, as the query's).
        struct Box {
            Vec3 low{}, high{};
            bool empty = true;

            void add(Vec3 v) {
                if (empty) {
                    low = high = v;
                    empty = false;
                    return;
                }
                low = {std::min(low.x, v.x), std::min(low.y, v.y), std::min(low.z, v.z)};
                high = {std::max(high.x, v.x), std::max(high.y, v.y), std::max(high.z, v.z)};
            }
            Real bound(Vec3 n, bool upper) const {
                return dot(n, Vec3{(n.x >= 0) == upper ? high.x : low.x, (n.y >= 0) == upper ? high.y : low.y,
                                   (n.z >= 0) == upper ? high.z : low.z});
            }
        };

        // The events of a group whose points fall in one lattice cell: the boxes of the points and of their
        // feet on the lattice's plane, the least and the greatest of |x| + |y| over them (the scale of the
        // look-up), the largest scale of `opaque_crossing`, and whether every end lies inside the cell.
        struct Bucket {
            Box points, feet;
            Real norm_min = std::numeric_limits<Real>::infinity(), norm_max = 0, opaque_scale = 0;
            bool interior = true;

            void add(Vec3 x, Vec3 y, const PencilView& v, int i, int j) {
                points.add(x);
                feet.add(y);
                const Real u = length(x), t = length(y);
                norm_min = std::min(norm_min, u + t);
                norm_max = std::max(norm_max, u + t);
                opaque_scale = std::max(opaque_scale, u + t + std::max(u, t));
                for (const Vec3 r : {x - v.origin, y - v.origin}) {
                    interior =
                        interior &&
                        std::abs(dot(r, v.ax) / dot(v.ax, v.ax) - v.coord_a(static_cast<Real>(i))) < v.half_a() &&
                        std::abs(dot(r, v.ay) / dot(v.ay, v.ay) - v.coord_b(static_cast<Real>(j))) < v.half_b();
                }
            }

            // +1: the look-up answers SEEN with factor 1 for every event of the bucket; -1: it answers HIDDEN,
            // or UNSURE with `opaque_crossing`; 0: not proven.
            int centre(const PencilCell& c, const PencilView& v, const SkyBeam& beam, long long* planes) const {
                const Real eps = numerics().pencil_distance_round;
                if (c.overflow) {
                    // The record is incomplete. Only where the look-up is UNSURE for certain (a partly covered
                    // plane or more surfaces than it keeps) and opaque_crossing is proven.
                    if (!interior || !(c.partial || c.group_overflow) || !(beam.radius > 0)) {
                        return 0;
                    }
                    const Real bound = beam.radius + std::max(length(beam.centre), length(beam.centre - v.origin));
                    for (int k = 0; k < c.count; ++k) {
                        const auto& p = c.plane[k];
                        ++*planes;
                        if (!p.covered || p.varies || p.cover != 1) {
                            continue;
                        }
                        const Real margin = eps * ((opaque_scale + bound) + std::abs(p.offset));
                        if ((points.bound(p.normal, false) - p.offset > margin &&
                             feet.bound(p.normal, true) - p.offset < -margin) ||
                            (feet.bound(p.normal, false) - p.offset > margin &&
                             points.bound(p.normal, true) - p.offset < -margin)) {
                            return -1;
                        }
                    }
                    return 0;
                }
                bool clear = true;
                for (int k = 0; k < c.count; ++k) {
                    const auto& p = c.plane[k];
                    ++*planes;
                    const Real s_max = eps * norm_max + eps * std::abs(p.offset);
                    const Real s_min = eps * norm_min + eps * std::abs(p.offset);
                    // The side of the foot is the same for every event, and no plane is UNSURE.
                    const bool positive = feet.bound(p.normal, false) - p.offset > s_max;
                    if (!positive && !(feet.bound(p.normal, true) - p.offset < -s_max)) {
                        return 0;
                    }
                    const Real from_low = points.bound(p.normal, false) - p.offset;
                    const Real from_high = points.bound(p.normal, true) - p.offset;
                    // `in_front` of the look-up: the point's distance on the foot's side.
                    const Real front_low = positive ? from_low : -from_high;
                    const Real front_high = positive ? from_high : -from_low;
                    if (front_low >= -s_min) {
                        continue;  // not crossed by any event
                    }
                    if (p.covered && !(p.varies || p.cover < 1) && front_high < -s_max) {
                        return -1;  // crossed by every event: the look-up returns HIDDEN here
                    }
                    clear = false;
                }
                return clear ? 1 : 0;
            }
        };

        // What a lattice cell can be for the points of a group: bit 1 lit, bit 2 dark, and the largest half
        // width (cells) of an edge whose dark side it is.
        struct Texel {
            Real half = 0;
            int possible = 0;
        };

        // The members of a group, as the look-up and the ramp see them.
        struct Member {
            int id;    // the lattice cell, y * width + x
            int slot;  // the place in the group's list
        };

        // One group: the events of one beam that stand on one cell's surfaces of one axis and sign. Returns
        // the verdict of each, in the order of `members`.
        void prove_group(const SkyBeam& beam, const std::vector<SkyEventIn>& events, const std::vector<int>& members,
                         SkyCounts& n, std::vector<std::pair<int, bool>>& verdict) {
            verdict.assign(members.size(), {0, false});
            const PencilMap& map = *beam.map;
            if (map.cells.empty() || map.pencil.views.size() != 1 || !map.unlent_cells.empty() ||
                map.pencil.views[0].kind != PencilKind::PARALLEL) {
                ++n.groups_refused;
                return;
            }
            const PencilView& v = map.pencil.views[0];
            const int w = v.width, h = v.height;
            // A group smaller than the lattice's shorter side would not pay for the scan below. A work choice,
            // it changes no answer.
            if (members.size() < static_cast<std::size_t>(std::min(w, h))) {
                ++n.groups_small;
                return;
            }
            const Vec3 normal = events[static_cast<std::size_t>(members.front())].normal;
            const int axis = normal.x != 0 ? 0 : (normal.y != 0 ? 1 : 2);
            const Real den = dot(v.forward, normal), cell_size = v.step_a() * length(v.ax);
            if (!(cell_size > 0 && std::abs(den) > numerics().edge_normal_usable)) {
                ++n.groups_refused;
                return;
            }
            const Real eps = numerics().pencil_distance_round;
            const Real inf = std::numeric_limits<Real>::infinity();
            std::vector<Member> records;
            records.reserve(members.size());
            std::vector<Vec3> targets(members.size());
            int xmin = w, xmax = 0, ymin = h, ymax = 0, radius = 0;
            Real zlo = inf, zhi = -inf, tlo = inf, thi = 0;
            for (std::size_t m = 0; m < members.size(); ++m) {
                const Vec3 pos = events[static_cast<std::size_t>(members[m])].point, rel = pos - v.origin;
                const Real depth = dot(rel, v.forward);
                const Real a = dot(rel, v.ax) / dot(v.ax, v.ax), b = dot(rel, v.ay) / dot(v.ay, v.ay);
                // The look-up locates the point by (a, b), the ramp by the foot's: accepted only where both
                // name the same cell and the point is ahead of the lattice and in its face.
                if (!(depth > 0 && v.in_face(a, b))) {
                    ++n.pairs_left_out;
                    continue;
                }
                const Vec3 target = pencil_target(v, pos), foot = target - v.origin;
                const Real u = v.index_i(dot(foot, v.ax) / dot(v.ax, v.ax));
                const Real j = v.index_j(dot(foot, v.ay) / dot(v.ay, v.ay));
                const int x = static_cast<int>(std::floor(u + Real(.5))),
                          y = static_cast<int>(std::floor(j + Real(.5)));
                if (x < 0 || x >= w || y < 0 || y >= h || std::abs(u - x) > Real(.5) || std::abs(j - y) > Real(.5) ||
                    std::lround(v.index_i(a)) != x || std::lround(v.index_j(b)) != y) {
                    ++n.pairs_left_out;
                    continue;
                }
                const Real tol = numerics().edge_depth_tolerance * std::max(Real(1), std::abs(depth));
                zlo = std::min(zlo, pos[axis]);
                zhi = std::max(zhi, pos[axis]);
                tlo = std::min(tlo, tol);
                thi = std::max(thi, tol);
                // The ring search's own bound (the ramp takes the least of it and the lattice's side).
                radius = std::max(radius, static_cast<int>(std::ceil(Real(.5) * depth * beam.width / cell_size)) + 2);
                xmin = std::min(xmin, x);
                xmax = std::max(xmax, x);
                ymin = std::min(ymin, y);
                ymax = std::max(ymax, y);
                targets[m] = target;
                records.push_back({y * w + x, static_cast<int>(m)});
            }
            if (records.empty()) {
                return;
            }
            ++n.groups;
            // The lattice cells with a possible change: the scan domain is the buckets' rectangle widened by
            // the rings, and one cell right and down (the ramp looks at the right and the lower neighbour).
            const int x0 = std::max(0, xmin - radius), x1 = std::min(w - 1, xmax + radius + 1);
            const int y0 = std::max(0, ymin - radius), y1 = std::min(h - 1, ymax + radius + 1);
            const int stride = x1 - x0 + 1;
            std::vector<Texel> texel(static_cast<std::size_t>(stride) * (y1 - y0 + 1));
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    // The plane's depth for the cell at the lowest and the highest height, in the order of
                    // the ramp's (an axis normal: the other terms of the dot product are exact zeros).
                    const Real z = v.start(x, y)[axis];
                    const Real pa = (zlo - z) * normal[axis] / den, pb = (zhi - z) * normal[axis] / den;
                    const Real distance = map.at(0, x, y).distance;
                    const Real near = std::min(pa, pb), far = std::max(pa, pb);
                    const int possible = (distance >= near - thi ? 1 : 0) | (distance < far - tlo ? 2 : 0);
                    texel[static_cast<std::size_t>(y - y0) * stride + (x - x0)] = {
                        Real(.5) * (far - distance) * beam.width / cell_size, possible};
                    ++n.depth_reads;
                }
            }
            // The votes: a possible change votes for the cells whose points it can be the nearest change of.
            const int pitch = xmax - xmin + 2;
            std::vector<int> votes(static_cast<std::size_t>(pitch) * (ymax - ymin + 2), 0);
            const auto edge = [&](int x, int y, int dx, int dy, Texel p, Texel q) {
                Real half = 0;
                if ((p.possible & 2) && (q.possible & 1)) {
                    half = std::max(half, p.half);
                }
                if ((p.possible & 1) && (q.possible & 2)) {
                    half = std::max(half, q.half);
                }
                if (!(half > 0)) {
                    return;
                }
                ++n.edges;
                // The distance of a point of cell (i, j) to the edge is at least max(0, |i - x - 1/2| - 1/2,
                // |j - y| - 1) cells, less the rounding of the index (eps of a cell): the cells that can have
                // this edge within `half` are the rectangle of r cells either way.
                const int r = static_cast<int>(std::ceil(std::min(half, Real(std::max(w, h))) + eps));
                const int left = std::max(xmin, x + dx - r), right = std::min(xmax, x + r);
                const int top = std::max(ymin, y + dy - r), bottom = std::min(ymax, y + r);
                if (left > right || top > bottom) {
                    return;
                }
                ++n.rectangles;
                const int above = (top - ymin) * pitch - xmin, below = (bottom + 1 - ymin) * pitch - xmin;
                ++votes[static_cast<std::size_t>(above + left)];
                --votes[static_cast<std::size_t>(above + right + 1)];
                --votes[static_cast<std::size_t>(below + left)];
                ++votes[static_cast<std::size_t>(below + right + 1)];
            };
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    const std::size_t k = static_cast<std::size_t>(y - y0) * stride + (x - x0);
                    if (x < x1) {
                        edge(x, y, 1, 0, texel[k], texel[k + 1]);
                    }
                    if (y < y1) {
                        edge(x, y, 0, 1, texel[k], texel[k + static_cast<std::size_t>(stride)]);
                    }
                }
            }
            for (int y = ymin; y <= ymax; ++y) {
                int sum = 0;
                for (int x = xmin; x <= xmax; ++x) {
                    const std::size_t k = static_cast<std::size_t>(y - ymin) * pitch + (x - xmin);
                    sum += votes[k];
                    votes[k] = sum + (y == ymin ? 0 : votes[k - static_cast<std::size_t>(pitch)]);
                    ++n.prefix_cells;
                }
            }
            // The centre: one proof for the events of a lattice cell.
            std::sort(records.begin(), records.end(), [](const Member& a, const Member& b) { return a.id < b.id; });
            for (std::size_t first = 0; first < records.size();) {
                std::size_t last = first;
                Bucket bucket;
                while (last < records.size() && records[last].id == records[first].id) {
                    const int m = records[last].slot;
                    bucket.add(events[static_cast<std::size_t>(members[static_cast<std::size_t>(m)])].point,
                               targets[static_cast<std::size_t>(m)], v, records[first].id % w, records[first].id / w);
                    ++last;
                }
                ++n.buckets;
                const int id = records[first].id;
                const int state = bucket.centre(map.cells[0].at(id % w, id / w), v, beam, &n.planes);
                const bool clear = votes[static_cast<std::size_t>(id / w - ymin) * pitch + (id % w - xmin)] == 0;
                for (std::size_t k = first; k < last; ++k) {
                    verdict[static_cast<std::size_t>(records[k].slot)] = {state, clear};
                }
                first = last;
            }
        }

        // The key of a group within a beam: the receiver cell, the axis and the sign of the normal; -1 for an
        // event that is not on an axis.
        std::int64_t group_key(const SkyEventIn& e) {
            if (!sky_on_axis(e.normal)) {
                return -1;
            }
            const Vec3 n = e.normal;
            const int axis = n.x != 0 ? 0 : (n.y != 0 ? 1 : 2);
            return (static_cast<std::int64_t>(e.cell) << 3) | (2 * axis + (n[axis] > 0 ? 1 : 0));
        }

    }  // namespace

    SkyCertificates certify_sky(const std::vector<SkyBeam>& beams, const std::vector<SkyEventIn>& events,
                                const std::vector<std::uint64_t>& entered, SkyCounts* counts) {
        SkyCertificates out;
        out.words = static_cast<int>((beams.size() + 63) / 64);
        const std::size_t words = static_cast<std::size_t>(out.words);
        out.lit.assign(events.size() * words, 0);
        out.dark.assign(events.size() * words, 0);
        out.clear.assign(events.size() * words, 0);
        SkyCounts total;
        total.events = static_cast<long long>(events.size());
        // The events by group, once for all the beams: the events of a group stand together.
        std::vector<std::pair<std::int64_t, int>> order;
        order.reserve(events.size());
        for (std::size_t i = 0; i < events.size(); ++i) {
            const std::int64_t key = group_key(events[i]);
            if (key >= 0) {
                order.emplace_back(key, static_cast<int>(i));
            }
        }
        std::sort(order.begin(), order.end());
#pragma omp parallel
        {
            SkyCounts local;
            std::vector<int> members;
            std::vector<std::pair<int, bool>> verdict;
#pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < static_cast<int>(beams.size()); ++b) {
                const std::size_t word = static_cast<std::size_t>(b / 64);
                const std::uint64_t bit = std::uint64_t(1) << (b % 64);
                const auto is_entered = [&](int event) {
                    return (entered[static_cast<std::size_t>(event) * words + word] & bit) != 0;
                };
                for (std::size_t first = 0; first < order.size();) {
                    std::size_t last = first;
                    members.clear();
                    while (last < order.size() && order[last].first == order[first].first) {
                        if (is_entered(order[last].second)) {
                            members.push_back(order[last].second);
                        }
                        ++last;
                    }
                    first = last;
                    if (members.empty()) {
                        continue;
                    }
                    prove_group(beams[static_cast<std::size_t>(b)], events, members, local, verdict);
                    for (std::size_t m = 0; m < members.size(); ++m) {
                        const std::size_t at = static_cast<std::size_t>(members[m]) * words + word;
                        if (verdict[m].first > 0) {
#pragma omp atomic update
                            out.lit[at] |= bit;
                        } else if (verdict[m].first < 0) {
#pragma omp atomic update
                            out.dark[at] |= bit;
                        }
                        if (verdict[m].second) {
#pragma omp atomic update
                            out.clear[at] |= bit;
                        }
                    }
                }
            }
#pragma omp critical
            total.add(local);
        }
        for (std::size_t i = 0; i < events.size() * words; ++i) {
            const std::uint64_t centre = out.lit[i] | out.dark[i];
            total.entered += std::popcount(entered[i]);
            total.centre += std::popcount(centre);
            total.clear += std::popcount(out.clear[i]);
            total.both += std::popcount(centre & out.clear[i]);
            total.centre_only += std::popcount(centre & ~out.clear[i]);
            total.clear_only += std::popcount(~centre & out.clear[i]);
        }
        if (counts != nullptr) {
            counts->add(total);
        }
        return out;
    }

}  // namespace bolt
