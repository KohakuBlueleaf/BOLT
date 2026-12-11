#include "bolt/frontend/triangles/triangle_cell.hpp"

#include <algorithm>

#include <limits>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/frontend/triangles/surface_law.hpp"
#include "bolt/geometry/region.hpp"

namespace bolt {

    namespace {

        // The indices of the pieces that do not lie in a face.
        std::vector<int> inner_pieces(const std::vector<Piece>& pieces) {
            std::vector<int> inner;
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                if (pieces[i].face < 0) {
                    inner.push_back(static_cast<int>(i));
                }
            }
            return inner;
        }

    }  // namespace

    TriangleCell::TriangleCell(const Region& region, std::vector<Piece> pieces,
                               std::vector<Material> materials, int cut)
        : cut_(cut),
          region_(region),
          pieces_(std::move(pieces)),
          materials_(std::move(materials)),
          tree_(pieces_, inner_pieces(pieces_)) {
        guard::CellScope scope;
        in_face_.resize(static_cast<std::size_t>(region_.face_count()));
        for (std::size_t i = 0; i < pieces_.size(); ++i) {
            const Piece& pc = pieces_[i];
            if (pc.face >= 0) {
                in_face_[static_cast<std::size_t>(pc.face)].push_back(
                    static_cast<int>(i));
            }
            guard::touch();
            // The emitters next-event estimation draws: smoothing ones (a sharp
            // surface's emission is met by lines only, docs/implementation.md 11).
            const Material& mat = materials_[static_cast<std::size_t>(pc.material)];
            const Colour e = mat.emitted;
            if ((e.x > 0.0 || e.y > 0.0 || e.z > 0.0) && !is_sharp(mat)) {
                emitters_.push_back(static_cast<int>(i));
            }
        }
    }

    CellEvent TriangleCell::surface(int i, Vec3 p, bool back, Vec2 st) const {
        const Piece& pc = pieces_[static_cast<std::size_t>(i)];
        CellEvent e;
        if (back && !pc.two_sided) {
            e.kind = CellEvent::ABSORBED;
            return e;
        }
        guard::touch();
        const Material& m = materials_[static_cast<std::size_t>(pc.material)];
        e.kind = CellEvent::SURFACE;
        e.surface.point = p;
        e.surface.normal = back ? -pc.frame.m : pc.frame.m;
        e.surface.rho = m.rho;
        e.surface.emitted = m.emitted;
        e.surface.piece = i;
        e.surface.back = back;
        e.surface.st = st;
        return e;
    }

    CellEvent TriangleCell::march(Vec3 o, Vec3 d, const Local& lo,
                                  int skip_plane) const {
        const RegionExit ex =
            region_exit(region_, lo, region_local_direction(region_, d));
        Real best = ex.t;
        const int hit = tree_.nearest(pieces_, o, d, skip_plane, &best);
        if (hit >= 0) {
            const Piece& pc = pieces_[static_cast<std::size_t>(hit)];
            return surface(hit, o + best * d, dot(d, pc.frame.m) > 0.0, {});
        }
        // At the exit, a surface lying in that face is met from behind.
        for (int i : in_face_[static_cast<std::size_t>(ex.face)]) {
            if (point_in_triangle_2d(ex.st, pieces_[static_cast<std::size_t>(i)].st)) {
                return surface(i, region_world(region_, ex.point), true, ex.st);
            }
        }
        CellEvent e;
        e.kind = CellEvent::EXIT;
        e.exit = {ex.face, ex.st, region_world(region_, ex.point), d};
        return e;
    }

    CellEvent TriangleCell::follow(CellEvent e, Vec3 d) const {
        Passage pass;
        while (e.kind == CellEvent::SURFACE) {
            guard::touch();
            const Piece& pc = pieces_[static_cast<std::size_t>(e.surface.piece)];
            const Material& m = materials_[static_cast<std::size_t>(pc.material)];
            if (!is_sharp(m)) {
                break;
            }
            if (pass.sharp >= cut_) {
                // The (N + 1)-th sharp event of a passage: the line is cut (absorbed).
                e = CellEvent{};
                break;
            }
            pass.emitted = pass.emitted + pass.weight * m.emitted;
            pass.weight = pass.weight * m.rho;
            pass.sharp += 1;
            d = sharp_branch(e.surface.normal, d);
            const SurfaceEvent from = e.surface;
            e = leave_raw(from, d);
        }
        e.passage = pass;
        if (e.kind == CellEvent::EXIT) {
            e.exit.direction = d;
        }
        return e;
    }

    CellEvent TriangleCell::enter(int face, Vec2 st, Vec3 q, Vec3 d) const {
        guard::CellScope scope;
        for (int i : in_face_[static_cast<std::size_t>(face)]) {
            if (point_in_triangle_2d(st, pieces_[static_cast<std::size_t>(i)].st)) {
                return follow(surface(i, q, false, st), d);
            }
        }
        return follow(march(q, d, face_local(region_, face, st), -1), d);
    }

    CellEvent TriangleCell::leave(const SurfaceEvent& from, Vec3 d) const {
        guard::CellScope scope;
        return follow(leave_raw(from, d), d);
    }

    CellEvent TriangleCell::leave_raw(const SurfaceEvent& from, Vec3 d) const {
        const Piece& pc = pieces_[static_cast<std::size_t>(from.piece)];
        if (pc.face >= 0) {
            CellEvent e;
            if (dot(d, region_.face(pc.face).normal) > 0.0) {
                e.kind = CellEvent::EXIT;
                e.exit = {pc.face, from.st, from.point, d};
            }
            return e;  // into the region from a surface that looks out of it: absorbed
        }
        return march(from.point, d, region_local(region_, from.point), pc.plane);
    }

    CellEvent TriangleCell::start(Vec3 o, Vec3 d) const {
        guard::CellScope scope;
        return follow(march(o, d, region_local(region_, o), -1), d);
    }

    bool TriangleCell::has_sharp_surface() const {
        guard::CellScope scope;
        for (const Piece& pc : pieces_) {
            guard::touch();
            if (is_sharp(materials_[static_cast<std::size_t>(pc.material)])) {
                return true;
            }
        }
        return false;
    }

    Vec3 TriangleCell::sample(const SurfaceEvent& at, Vec2 u) const {
        guard::CellScope scope;
        const Frame& f = pieces_[static_cast<std::size_t>(at.piece)].frame;
        return lambert_direction(f, at.back, u);
    }

    int TriangleCell::emitter_count() const {
        return static_cast<int>(emitters_.size());
    }

    Real TriangleCell::emitter_area(int i) const {
        return pieces_[static_cast<std::size_t>(emitters_[static_cast<std::size_t>(i)])]
            .area;
    }

    int TriangleCell::emitter_key(int i) const {
        return pieces_[static_cast<std::size_t>(emitters_[static_cast<std::size_t>(i)])]
            .triangle;
    }

    EmitterPoint TriangleCell::emitter_point(int i, Vec2 u) const {
        guard::CellScope scope;
        const int k = emitters_[static_cast<std::size_t>(i)];
        const Piece& pc = pieces_[static_cast<std::size_t>(k)];
        guard::touch();
        EmitterPoint e;
        e.piece = k;
        e.point = triangle_point(pc.p, u.x, u.y);
        e.normal = pc.frame.m;
        e.emitted = materials_[static_cast<std::size_t>(pc.material)].emitted;
        if (pc.face >= 0) {
            e.face = pc.face;
            // The same map in the face's coordinates: the point's own coordinates
            // there.
            const Real su = std::sqrt(u.x);
            e.st = (1.0 - su) * pc.st[0] + (su * (1.0 - u.y)) * pc.st[1] +
                   (su * u.y) * pc.st[2];
        }
        return e;
    }

    EmitterPolygon TriangleCell::emitter_polygon(int i) const {
        guard::CellScope scope;
        const Piece& pc =
            pieces_[static_cast<std::size_t>(emitters_[static_cast<std::size_t>(i)])];
        guard::touch();
        EmitterPolygon e;
        e.vertices.assign(pc.p.begin(), pc.p.end());
        e.normal = pc.frame.m;
        e.emitted = materials_[static_cast<std::size_t>(pc.material)].emitted;
        e.area = pc.area;
        e.face = pc.face;
        if (pc.face >= 0) {
            e.st.assign(pc.st.begin(), pc.st.end());
        }
        return e;
    }

    EmitterPoint TriangleCell::emitter_seen(int i, Vec3 x, Vec2 u) const {
        guard::CellScope scope;
        const int k = emitters_[static_cast<std::size_t>(i)];
        const Piece& pc = pieces_[static_cast<std::size_t>(k)];
        EmitterPoint e;
        e.piece = k;
        e.normal = pc.frame.m;
        if (!triangle_point_seen(pc.p, x, u, &e.point, &e.solid_angle, &e.direction)) {
            return e;
        }
        guard::touch();
        e.emitted = materials_[static_cast<std::size_t>(pc.material)].emitted;
        if (pc.face >= 0) {
            e.face = pc.face;
            e.st = face_coords(region_, pc.face, region_local(region_, e.point));
        }
        return e;
    }

    Real TriangleCell::largest_albedo() const {
        guard::CellScope scope;
        Real rho = 0.0;
        for (const Piece& pc : pieces_) {
            guard::touch();
            const Colour r = materials_[static_cast<std::size_t>(pc.material)].rho;
            rho = std::max({rho, r.x, r.y, r.z});
        }
        return rho;
    }

    bool TriangleCell::reaches_plane_of(const SurfaceEvent& e, int piece) const {
        return !e.back && e.piece >= 0 &&
               pieces_[static_cast<std::size_t>(e.piece)].plane ==
                   pieces_[static_cast<std::size_t>(piece)].plane;
    }

}  // namespace bolt
