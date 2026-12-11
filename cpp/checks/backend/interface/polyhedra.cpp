// Check: regions as convex polyhedra (docs/implementation.md 1.1).
// (1) A box cut by no plane is the box: the same faces in the same order, the same
//     planes and first axes, the same corners and bounding rectangles, to 1e-12 of its
//     size, on boxes plain, turned and moved; corner by corner on faces 1, 3, 5, in the
//     other turn on faces 0, 2, 4, where a box's second axis is reversed against v =
//     normal x u.
// (2) The refusals at load, each saying which: a plane that leaves no polygon of
//     positive area, planes that enclose no volume, a u not in its plane.
// (3) The ramp's slanted face (a face on no axis): the surface lying in it is owned by
//     the wedge's cell as lying in that face, its front looking out of it, every
//     sampled point of it with exactly that one owner.
// (4) The ball of sphere_tight inside its fourteen planes, touching each of the eight
//     cuts.
// (5) The seam with the interface: for the scenes prism, sphere_tight and ramp, plain
//     and moved, the interface is built and reads every region as Region gives it: the
//     number of faces, each face's plane, and the true area of the parts on each face
//     equal to its polygon's, to 1e-12.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/scene/regions.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    Real gap(Vec3 a, Vec3 b) {
        return length(a - b);
    }

    // The largest difference between the box's faces and the same box cut by no plane,
    // over the size of the box. The planes, the first axes u, the corners and the
    // bounding rectangles agree on every face; the second axis and the order of the
    // corners agree on the faces of normal +axis[a] (1, 3, 5). On the faces of normal
    // -axis[a] (0, 2, 4) a box's own axes have eu x ev = -normal, where a region of
    // planes has v = normal x u (section 1.1): there v is the box's ev reversed and the
    // corners run the other way.
    Real box_against_planes(const Region& box) {
        const Region r = cut_box_region(box, {});
        if (r.face_count() != box.face_count()) {
            return std::numeric_limits<Real>::max();
        }
        Real worst = 0.0;
        const Real size = region_scale(box);
        for (int f = 0; f < box.face_count(); ++f) {
            const bool positive = f % 2 == 1;
            auto pa = box.polygon(f);
            const auto pb = r.polygon(f);
            if (pa.size() != pb.size()) {
                return std::numeric_limits<Real>::max();
            }
            if (!positive) {
                // The box's corners in the region's order: reversed, from the same
                // corner.
                std::reverse(pa.begin(), pa.end());
                std::size_t at = 0;
                for (std::size_t k = 0; k < pa.size(); ++k) {
                    if (gap(pa[k], pb[0]) < gap(pa[at], pb[0])) {
                        at = k;
                    }
                }
                std::rotate(pa.begin(), pa.begin() + static_cast<long>(at), pa.end());
            }
            for (std::size_t k = 0; k < pa.size(); ++k) {
                worst = std::max(worst, gap(pa[k], pb[k]));
            }
            const Region::Plane qa = box.plane(f), qb = r.plane(f);
            worst = std::max(
                {worst, gap(qa.point, qb.point), gap(qa.normal, qb.normal) * size});
            const RegionFace fa = box.face(f), fb = r.face(f);
            // The rectangle as a set of four corners.
            const Vec3 ca[4] = {fa.origin, fa.origin + fa.eu, fa.origin + fa.ev,
                                fa.origin + fa.eu + fa.ev};
            const Vec3 cb[4] = {fb.origin, fb.origin + fb.eu, fb.origin + fb.ev,
                                fb.origin + fb.eu + fb.ev};
            for (const Vec3& x : ca) {
                Real nearest = std::numeric_limits<Real>::max();
                for (const Vec3& y : cb) {
                    nearest = std::min(nearest, gap(x, y));
                }
                worst = std::max(worst, nearest);
            }
            const Frame a = box.frame(f), b = r.frame(f);
            const Real sign = positive ? 1.0 : -1.0;
            worst = std::max({worst, gap(a.t1, b.t1) * size,
                              gap(sign * a.t2, b.t2) * size, gap(a.m, b.m) * size});
        }
        return worst / size;
    }

    // True if f() throws std::invalid_argument; prints its message.
    template <class F>
    bool refused(const char* what, F f) {
        try {
            f();
        } catch (const std::invalid_argument& e) {
            std::printf("  %-34s refused: %s\n", what, e.what());
            return true;
        }
        std::printf("  %-34s ACCEPTED\n", what);
        return false;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    (void)argv;
    bool ok = true;

    // (1) A box cut by no plane.
    {
        Real worst = 0.0;
        int boxes = 0;
        for (const char* name : {"box", "wall_box", "sphere"}) {
            for (int moved = 0; moved < 2; ++moved) {
                Scene s = scene_by_name(name, 16, 9);
                if (moved) {
                    s = transform_scene(s, 10.0, {1.0, 2.0, 3.0}, 37.0,
                                        {3.0, -2.0, 5.0});
                }
                for (const Region& r : s.regions) {
                    worst = std::max(worst, box_against_planes(r));
                    ++boxes;
                }
            }
        }
        const bool good = worst <= numerics().check_polyhedra_plane;
        std::printf(
            "a box cut by no plane, %d boxes (plain, turned and moved): largest "
            "difference %.2e of the box's size  %s\n",
            boxes, worst, good ? "ok" : "FAIL");
        ok = ok && good;
    }

    // (2) The refusals.
    {
        const Region box{"cube",
                         {0.0, 0.0, 0.0},
                         {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}},
                         {1.0, 1.0, 1.0}};
        std::vector<RegionPlane> beyond = box_planes(box);
        beyond.push_back({{1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0}});
        const std::vector<RegionPlane> six = box_planes(box);
        std::vector<RegionPlane> three(six.begin(), six.begin() + 3);
        std::vector<RegionPlane> slanted_u = box_planes(box);
        slanted_u[0].u = normalize(Vec3{0.0, 1.0, 1.0} + Vec3{0.3, 0.0, 0.0});
        const bool a =
            refused("a plane beyond the box", [&] { make_region("beyond", beyond); });
        const bool b = refused("three planes", [&] { make_region("three", three); });
        const bool c = refused("a u not in its plane",
                               [&] { make_region("slanted_u", slanted_u); });
        const bool good = a && b && c;
        std::printf("refusals: %s\n", good ? "ok" : "FAIL");
        ok = ok && good;
    }

    // (3) The ramp's slanted face.
    {
        const Scene s = scene_ramp(16, 9);
        const Ownership own = own_scene(s);
        const int wedge = static_cast<int>(s.regions.size()) - 1;
        const Region& r = s.regions.back();
        const int slant = 3;
        const Vec3 n = r.plane(slant).normal;
        long pieces = 0, in_face = 0, points = 0, owned = 0;
        Real area = 0.0, triangles_area = 0.0;
        for (const Piece& pc : own.cells[static_cast<std::size_t>(wedge)]) {
            if (std::abs(dot(pc.frame.m, n) - 1.0) <=
                numerics().check_polyhedra_plane) {
                ++pieces;
                in_face += pc.face == slant;
                area += pc.area;
            }
        }
        for (std::size_t i = 0; i < s.triangles.size(); ++i) {
            const Triangle& t = s.triangles[i];
            if (std::abs(dot(triangle_frame(t.p).m, n) - 1.0) >
                numerics().check_polyhedra_plane) {
                continue;
            }
            triangles_area += triangle_area(t.p);
            for (int k = 0; k < 64; ++k) {
                const Vec3 p = triangle_point(t.p, keyed_uniform(i, k, 0, 7),
                                              keyed_uniform(i, k, 0, 8));
                int owner = -1;
                ++points;
                owned += point_owner_count(s, static_cast<int>(i), p, &owner) == 1 &&
                         owner == wedge;
            }
        }
        const bool good = pieces > 0 && in_face == pieces && points == owned &&
                          std::abs(area - triangles_area) <=
                              numerics().check_polyhedra_area * triangles_area;
        std::printf(
            "the ramp's slanted face (normal %.3f %.3f %.3f): pieces %ld, lying in "
            "that face %ld, area %.12f of %.12f; sampled points %ld, owned by the "
            "wedge alone %ld  %s\n",
            n.x, n.y, n.z, pieces, in_face, area, triangles_area, points, owned,
            good ? "ok" : "FAIL");
        ok = ok && good;
    }

    // (4) The ball of sphere_tight inside its planes, touching every cut.
    {
        const Scene s = scene_sphere_tight(16, 9);
        const Region& r = s.regions.back();
        const Real tol = numerics().check_polyhedra_plane * region_scale(r);
        Real outside = 0.0;
        std::vector<Real> nearest(static_cast<std::size_t>(r.face_count()),
                                  std::numeric_limits<Real>::max());
        for (const Triangle& t : s.triangles) {
            if (t.mesh != 0) {
                continue;
            }
            for (const Vec3& p : t.p) {
                for (int f = 0; f < r.face_count(); ++f) {
                    const Region::Plane q = r.plane(f);
                    const Real d = dot(q.normal, p - q.point);
                    outside = std::max(outside, d);
                    nearest[static_cast<std::size_t>(f)] =
                        std::min(nearest[static_cast<std::size_t>(f)], -d);
                }
            }
        }
        int touching = 0;
        for (int f = 6; f < r.face_count(); ++f) {
            touching += nearest[static_cast<std::size_t>(f)] <= tol;
        }
        const bool good = r.face_count() == 14 && outside <= tol && touching == 8;
        std::printf(
            "sphere_tight: faces %d, the ball's farthest corner beyond a plane "
            "%.2e (tolerance %.2e), cuts the ball touches %d of 8  %s\n",
            r.face_count(), outside, tol, touching, good ? "ok" : "FAIL");
        ok = ok && good;
    }
    // (5) The seam with the interface.
    {
        Real worst_plane = 0.0, worst_area = 0.0;
        long faces = 0, counts_differ = 0;
        for (const char* name : {"prism", "sphere_tight", "ramp"}) {
            for (int moved = 0; moved < 2; ++moved) {
                Scene s = scene_by_name(name, 16, 9);
                if (moved) {
                    s = transform_scene(s, 10.0, {1.0, 2.0, 3.0}, 37.0,
                                        {3.0, -2.0, 5.0});
                }
                const Interface itf = build_interface(s, 2, 1);
                for (std::size_t c = 0; c < s.regions.size(); ++c) {
                    const Region& r = s.regions[c];
                    const int cell = static_cast<int>(c);
                    if (itf.face_count(cell) != r.face_count()) {
                        ++counts_differ;
                        continue;
                    }
                    const Real size = region_scale(r);
                    for (int f = 0; f < r.face_count(); ++f) {
                        ++faces;
                        const Region::Plane q = r.plane(f);
                        const PlaneCoords pc = itf.plane(cell, f);
                        // The normal parallel either way: nothing depends on a frame's
                        // hand.
                        worst_plane = std::max(
                            {worst_plane,
                             1.0 - std::abs(dot(pc.unit_normal(), q.normal)),
                             std::abs(dot(q.normal, pc.origin - q.point)) / size});
                        const std::vector<Vec3> poly = r.polygon(f);
                        Vec3 twice{};
                        for (std::size_t k = 0; k < poly.size(); ++k) {
                            twice = twice + cross(poly[k], poly[(k + 1) % poly.size()]);
                        }
                        const Real area = 0.5 * std::abs(dot(twice, q.normal));
                        // The parts on the face (a part's area is its true area).
                        Real parts = 0.0;
                        for (int pi : itf.face_parts[static_cast<std::size_t>(
                                 itf.face_index(cell, f))]) {
                            parts += itf.parts[static_cast<std::size_t>(pi)].area;
                        }
                        worst_area =
                            std::max(worst_area, std::abs(parts - area) / area);
                    }
                }
            }
        }
        const bool good = counts_differ == 0 &&
                          worst_plane <= numerics().check_polyhedra_plane &&
                          worst_area <= numerics().check_polyhedra_area;
        std::printf(
            "the interface of prism, sphere_tight and ramp, plain and moved: built; "
            "faces %ld, face counts differ %ld, planes %.2e, parts' area against the "
            "polygon %.2e  %s\n",
            faces, counts_differ, worst_plane, worst_area, good ? "ok" : "FAIL");
        ok = ok && good;
    }
    return ok ? 0 : 1;
}
