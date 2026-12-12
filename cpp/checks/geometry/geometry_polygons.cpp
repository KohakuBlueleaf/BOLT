// Check: polygon intersection and difference areas add up (to 1e-12 of the polygon's size,
// the square of its bounding box's longer side)
// on random convex and star-shaped polygons and on degenerate pairs; the half-open rule puts
// every point of a tiling in exactly one tile; the slice of closed meshes has the right
// area, and a surface lying in the plane blocks nothing.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "bolt/core/numerics.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/geometry/slice.hpp"

using namespace bolt;

namespace {

    std::mt19937_64 rng(12345);
    Real uni(Real a, Real b) { return std::uniform_real_distribution<Real>(a, b)(rng); }

    Polygon random_convex(Vec2 c, Real r, int n) {
        std::vector<Real> ang(n);
        for (Real& a : ang) {
            a = uni(0.0, 6.283185307179586);
        }
        std::sort(ang.begin(), ang.end());
        Polygon p;
        for (const Real a : ang) {
            p.push_back({c.x + r * std::cos(a), c.y + r * std::sin(a)});
        }
        return p;
    }

    Polygon random_star(Vec2 c, Real r, int n) {
        Polygon p;
        for (int i = 0; i < n; ++i) {
            const Real a = 6.283185307179586 * (i + uni(0.1, 0.9)) / n;
            const Real rr = r * uni(0.2, 1.0);
            p.push_back({c.x + rr * std::cos(a), c.y + rr * std::sin(a)});
        }
        return p;
    }

    Polygon rect(Real x0, Real y0, Real x1, Real y1) {
        return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
    }

    Real worst = 0.0;
    int failures = 0;
    void expect(const char* what, Real got, Real want, Real scale) {
        const Real e = std::fabs(got - want) / scale;
        worst = std::max<Real>(worst, e);
        if (!(e <= numerics().check_polygon_area)) {
            failures += 1;
            std::printf("  FAIL %s: %.17g against %.17g (relative %.3e)\n", what, got, want, e);
        }
    }

    // a = (a and b) + (a minus b), for convex a and b.
    void convex_pair(const Polygon& a, const Polygon& b, const char* what) {
        const Real aa = area(a), size = extent(a) * extent(a);
        const Real i = area(intersect_convex(a, b));
        const Real d = area(minus_convex(a, b));
        expect(what, i + d, aa, size);
        const Real j = area(intersect_convex(b, a));
        expect(what, j, i, size);
    }

    Triangle tri(Vec3 a, Vec3 b, Vec3 c, int mesh) {
        Triangle t;
        t.p = {a, b, c};
        t.mesh = mesh;
        return t;
    }

    // A closed box mesh with outward normals.
    void box_mesh(std::vector<Triangle>& out, Vec3 lo, Vec3 hi, int mesh) {
        const Vec3 v[8] = {{lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z},
                           {lo.x, hi.y, lo.z}, {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z},
                           {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
        const int f[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                             {2, 3, 7, 6}, {0, 4, 7, 3}, {1, 2, 6, 5}};
        for (const auto& q : f) {
            out.push_back(tri(v[q[0]], v[q[1]], v[q[2]], mesh));
            out.push_back(tri(v[q[0]], v[q[2]], v[q[3]], mesh));
        }
    }

    // A closed octahedron mesh about c with radius r.
    void octahedron(std::vector<Triangle>& out, Vec3 c, Real r, int mesh) {
        const Vec3 px = c + Vec3{r, 0, 0}, nx = c + Vec3{-r, 0, 0};
        const Vec3 py = c + Vec3{0, r, 0}, ny = c + Vec3{0, -r, 0};
        const Vec3 pz = c + Vec3{0, 0, r}, nz = c + Vec3{0, 0, -r};
        out.push_back(tri(px, py, pz, mesh));
        out.push_back(tri(py, nx, pz, mesh));
        out.push_back(tri(nx, ny, pz, mesh));
        out.push_back(tri(ny, px, pz, mesh));
        out.push_back(tri(py, px, nz, mesh));
        out.push_back(tri(nx, py, nz, mesh));
        out.push_back(tri(ny, nx, nz, mesh));
        out.push_back(tri(px, ny, nz, mesh));
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    // Random convex pairs at several scales and offsets (no absolute length).
    int pairs = 0;
    for (int trial = 0; trial < 4000; ++trial) {
        const Real s = std::pow(10.0, uni(-6.0, 6.0));
        const Vec2 o{uni(-100, 100) * s, uni(-100, 100) * s};
        const Polygon a = random_convex(o, s, 3 + trial % 9);
        const Polygon b = random_convex(o + Vec2{uni(-1.5, 1.5) * s, uni(-1.5, 1.5) * s},
                                        s * uni(0.2, 2.0), 3 + (trial / 9) % 9);
        convex_pair(a, b, "random convex");
        pairs += 1;
    }
    // Star-shaped polygons clipped by a convex one, and a convex one minus a star.
    for (int trial = 0; trial < 2000; ++trial) {
        const Real s = std::pow(10.0, uni(-6.0, 6.0));
        const Vec2 o{uni(-10, 10) * s, uni(-10, 10) * s};
        const Polygon star = random_star(o, s, 5 + trial % 20);
        const Polygon conv = random_convex(o + Vec2{uni(-1, 1) * s, uni(-1, 1) * s},
                                           s * uni(0.3, 1.5), 3 + trial % 7);
        const Real sa = area(star), ss = extent(star) * extent(star);
        expect("star pieces", area(convex_pieces(star)), sa, ss);
        const Real inside = area(clip_by_convex(star, conv));
        const Real inside2 = area(intersect(convex_pieces(star), ConvexSet{conv}));
        expect("star clip", inside, inside2, ss);
        const Real ca = area(conv), cs = extent(conv) * extent(conv);
        const Real rest = area(minus_polygons(conv, {star}));
        expect("convex minus star", rest + inside2, ca, cs);
        pairs += 1;
    }
    // Degenerate pairs: shared edge, shared vertex, one inside the other, no overlap,
    // identical, collinear overlapping edges.
    {
        const Polygon u = rect(0, 0, 1, 1);
        convex_pair(u, rect(1, 0, 2, 1), "shared edge");
        convex_pair(u, rect(1, 1, 2, 2), "shared vertex");
        convex_pair(u, rect(0.25, 0.25, 0.5, 0.75), "inside");
        convex_pair(rect(0.25, 0.25, 0.5, 0.75), u, "contains");
        convex_pair(u, rect(3, 3, 4, 4), "apart");
        convex_pair(u, u, "identical");
        convex_pair(u, rect(0.5, 0, 1.5, 1), "collinear edges");
        convex_pair(u, rect(0, 0, 1, 0.5), "three shared edges");
        convex_pair(u, {{1, 0.5}, {2, 0}, {2, 1}}, "vertex on edge");
        convex_pair(u, {{0.5, 0.5}, {1, 0}, {1, 1}}, "inside touching");
        expect("no overlap area", area(intersect_convex(u, rect(1, 0, 2, 1))), 0.0, 1.0);
        expect("identical minus", area(minus_convex(u, u)), 0.0, 1.0);
        // A footprint much smaller than the support must still be removed
        // from its complement. Scale the error by the contact, not the face.
        const Real side = 0.5 * std::sqrt(numerics().convex_touch_overlap);
        const Polygon contact = rect(0.25, 0.25, 0.25 + side, 0.25 + side);
        const ConvexSet complement = minus_convex(u, contact);
        expect("small contact disjoint from complement", area(intersect(complement, {contact})),
               0.0, area(contact));
        expect("small contact and complement cover face", area(complement) + area(contact),
               area(u), area(u));
        pairs += 14;
    }
    std::printf("areas: %d cases, worst relative %.3e\n", pairs, worst);

    // Half-open rule: a square tiled by the trapezoids of a star and of its complement;
    // points at random, on the tiles' vertices and on their edges, each in exactly one tile.
    int not_one = 0, points = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const Polygon sq = rect(-2, -2, 2, 2);
        const Polygon star = random_star({uni(-0.3, 0.3), uni(-0.3, 0.3)}, 1.5, 7 + trial % 9);
        ConvexSet tiles = convex_pieces(star);
        // The complement by the same slabs: the square's and the star's segments together.
        std::vector<Segment> segs;
        const Polygon s2 = counter_clockwise(star);
        for (size_t i = 0; i < sq.size(); ++i) {
            segs.push_back({sq[i], sq[(i + 1) % sq.size()]});
        }
        for (size_t i = 0; i < s2.size(); ++i) {
            segs.push_back({s2[(i + 1) % s2.size()], s2[i]});
        }
        ConvexSet rest = trapezoids(segs);
        for (Polygon& p : rest) {
            tiles.push_back(p);
        }
        expect("tiling area", area(tiles), 16.0, 16.0);
        std::vector<Vec2> probe;
        for (int i = 0; i < 200; ++i) {
            probe.push_back({uni(-1.99, 1.99), uni(-1.99, 1.99)});
        }
        for (const Polygon& t : tiles) {
            for (size_t i = 0; i < t.size(); ++i) {
                const Vec2 a = t[i], b = t[(i + 1) % t.size()];
                if (std::fabs(a.x) < 2 && std::fabs(a.y) < 2) {
                    probe.push_back(a);
                }
                const Vec2 m = 0.5 * (a + b);
                if (std::fabs(m.x) < 2 && std::fabs(m.y) < 2) {
                    probe.push_back(m);
                }
            }
        }
        for (const Vec2 p : probe) {
            int k = 0;
            for (const Polygon& t : tiles) {
                k += holds_half_open(t, p) ? 1 : 0;
            }
            points += 1;
            not_one += k == 1 ? 0 : 1;
        }
    }
    std::printf("half-open rule: %d of %d points not in exactly one tile\n", not_one, points);

    // Slices: a box mesh cut through its middle; a box with a face in the plane; an
    // octahedron through its centre (a square of half-diagonal r); a box turned and moved.
    std::vector<Triangle> tris;
    box_mesh(tris, {0.2, -0.3, 0.1}, {0.7, 0.4, 0.5}, 0);   // crosses y = 0: 0.5 x 0.4
    box_mesh(tris, {1.0, 0.0, 1.0}, {1.5, 0.6, 1.25}, 1);   // rests on y = 0: blocks nothing
    octahedron(tris, {2.5, 0.0, 2.5}, 0.5, 2);              // square of area 2 r^2 = 0.5
    const PlaneCoords plane{{0, 0, 0}, {0, 0, 4}, {4, 0, 0}};  // y = 0, s along z, t along x
    const ConvexSet blocked = blocked_set(tris, plane);
    const Real got = area(blocked) * 16.0;
    expect("slice area", got, 0.5 * 0.4 + 0.5, 1.0);
    // The same plane seen from the other side.
    const PlaneCoords flip{{0, 0, 0}, {4, 0, 0}, {0, 0, 4}};
    expect("slice area flipped", area(blocked_set(tris, flip)) * 16.0, 0.7, 1.0);
    // A plane holding the top face of mesh 1 (y = 0.6) blocks nothing of it.
    const PlaneCoords top{{0, 0.6, 0}, {0, 0, 4}, {4, 0, 0}};
    const ConvexSet top_blocked = blocked_set(tris, top);
    Real top_area = area(top_blocked) * 16.0;
    expect("face in plane", top_area, 0.0, 1.0);
    std::printf("slices: blocked %.15f (want 0.7), face in plane %.3e\n", got, top_area);

    std::printf("worst relative %.3e, failures %d\n", worst, failures);
    return (failures == 0 && not_one == 0) ? 0 : 1;
}
