// The first kind of cell: owned triangles with Lambert materials. Surfaces lying in a
// face are met by the exact rule in the face's two coordinates (the event at distance
// 0, from the front when entering, from behind when leaving); the others for t > 0
// strictly.
#pragma once

#include <array>
#include <vector>

#include "bolt/frontend/triangles/cell.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/piece_tree.hpp"

namespace bolt {

    class TriangleCell : public Cell {
    public:
        // cut: the chain's cut N (sharp_chain_cut of the scene's largest albedo); a
        // passage is cut at its (N + 1)-th sharp event.
        TriangleCell(const Region& region, std::vector<Piece> pieces,
                     std::vector<Material> materials, int cut);

        CellEvent enter(int face, Vec2 st, Vec3 q, Vec3 d) const override;
        CellEvent leave(const SurfaceEvent& from, Vec3 d) const override;
        CellEvent start(Vec3 o, Vec3 d) const override;
        Vec3 sample(const SurfaceEvent& at, Vec2 u) const override;

        int emitter_count() const override;
        Real emitter_area(int i) const override;
        int emitter_key(int i) const override;
        EmitterPoint emitter_point(int i, Vec2 u) const override;
        EmitterPolygon emitter_polygon(int i) const override;
        EmitterPoint emitter_seen(int i, Vec3 x, Vec2 u) const override;
        Real largest_albedo() const override;
        bool has_sharp_surface() const override;
        bool reaches_plane_of(const SurfaceEvent& e, int piece) const override;

    private:
        // The sharp chain from a first event: while it is a sharp surface, its branch
        // is followed (its emission booked, the weight multiplied, the event counted)
        // by the same rule as a leave; the answer carries the passage.
        CellEvent follow(CellEvent first, Vec3 d) const;
        // The first event of a line leaving the surface point of `from` along d.
        CellEvent leave_raw(const SurfaceEvent& from, Vec3 d) const;
        int cut_ = 1;
        // The first event of the ray from the local point lo (world o) along d, meeting
        // the pieces not in a face for t > 0 strictly, skipping the plane `skip_plane`.
        CellEvent march(Vec3 o, Vec3 d, const std::array<Real, 3>& lo,
                        int skip_plane) const;
        // The event of meeting piece i at point p, from the front or from behind.
        CellEvent surface(int i, Vec3 p, bool back, Vec2 st) const;

        Region region_;
        std::vector<Piece> pieces_;
        std::vector<Material> materials_;
        std::vector<std::vector<int>> in_face_;  // the pieces lying in each face
        std::vector<int> emitters_;
        // The pieces not in a face, in a tree: the cell's private acceleration.
        PieceTree tree_;
    };

}  // namespace bolt
