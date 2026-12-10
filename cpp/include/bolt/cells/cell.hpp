// The cell contract, ray form (docs/implementation.md 5): a ray that enters the cell's
// region at a face point, leaves one of its surface points or starts inside it is
// followed to its first event; the cell also gives its emitters. This is all the rest
// of the program may ask.
#pragma once

#include <stdexcept>
#include <vector>

#include "bolt/core/frame.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // An owned surface point met by a ray: what the contract answers, and the cell's
    // own handle to it (piece and the private fields), to be given back to the same
    // cell.
    struct SurfaceEvent {
        Vec3 point;
        // The normal on the side the ray met (shading normal = geometric normal).
        Vec3 normal;
        Colour rho, emitted;
        // The cell's handle: its piece, the side met, and the face coordinates when the
        // piece lies in a face.
        int piece = -1;
        bool back = false;
        Vec2 st;
    };

    // What a line met between its start and the cell's answer (docs/implementation.md
    // 11): sharp surfaces the cell followed by their branch. Its weight (the product of
    // their weights), their number, and the radiance they emit, each weighted by the
    // line's weight on arrival (a sharp surface's emission is never drawn by next-event
    // estimation, so it counts whenever a line meets it).
    struct Passage {
        Colour weight{1.0, 1.0, 1.0};
        int sharp = 0;
        Colour emitted{};
        // This passage followed by `next` (its weights relative to this one's end).
        void then(const Passage& next) {
            emitted = emitted + weight * next.emitted;
            weight = weight * next.weight;
            sharp += next.sharp;
        }
    };

    // Where a ray leaves the region: the face, its two coordinates, the point.
    struct ExitEvent {
        int face = -1;
        Vec2 st;
        Vec3 point;
        // The direction it leaves along (after a sharp branch, not the one it came in
        // by).
        Vec3 direction;
    };

    // The cell's answer. A sharp surface is the cell's own matter: the cell follows its
    // branch and goes on, so a SURFACE is always a smoothing vertex; `passage` says
    // what the line met on the way (for any kind of answer).
    struct CellEvent {
        enum Kind { EXIT, SURFACE, ABSORBED };
        Kind kind = ABSORBED;
        ExitEvent exit;
        SurfaceEvent surface;
        Passage passage;
    };

    // A point on one of the cell's emitters.
    // A point on one of the cell's emitters; when the emitter lies in a face of the
    // region and looks out of it, the face and the point's coordinates there (else -1).
    struct EmitterPoint {
        int piece = -1;
        Vec3 point, normal;
        Colour emitted;
        int face = -1;
        Vec2 st;
        // For a point seen from x (emitter_seen): the solid angle the emitter subtends
        // at x, the point's density being its inverse; 0 when x sees none of its front.
        double solid_angle = 0.0;
        // And the unit direction from x to the point, as the map made it.
        Vec3 direction;
    };

    // An emitter described (docs/implementation.md 5, the source): a flat polygon of
    // uniform radiance, its vertices counter-clockwise about its normal, its area; when
    // it lies in a face of the region and looks out of it, the face and the vertices in
    // that face's coordinates (else face -1 and no st).
    struct EmitterPolygon {
        std::vector<Vec3> vertices;
        Vec3 normal;
        Colour emitted;
        double area = 0.0;
        int face = -1;
        std::vector<Vec2> st;
    };

    class Cell {
    public:
        virtual ~Cell() = default;

        // The ray entering through face f at the face coordinates st (the point q)
        // along d.
        virtual CellEvent enter(int face, Vec2 st, Vec3 q, Vec3 d) const = 0;

        // The ray leaving the surface point of `from` (an event of this cell) along d.
        virtual CellEvent leave(const SurfaceEvent& from, Vec3 d) const = 0;

        // The ray starting at the point o strictly inside the region along d.
        virtual CellEvent start(Vec3 o, Vec3 d) const = 0;

        // The direction about the event's normal of the square point u, with density
        // cos / pi (the concentric map); the walk's weight is the event's rho.
        virtual Vec3 sample(const SurfaceEvent& at, Vec2 u) const = 0;

        // The emitters: their number, each one's area and key (the scene's triangle it
        // is a piece of), the point of emitter i at the square point u, uniform in
        // area, and its description as a polygon.
        virtual int emitter_count() const = 0;
        virtual double emitter_area(int i) const = 0;
        virtual int emitter_key(int i) const = 0;
        virtual EmitterPoint emitter_point(int i, Vec2 u) const = 0;
        virtual EmitterPolygon emitter_polygon(int i) const = 0;

        // A point of emitter i as seen from x, for next-event estimation
        // (docs/implementation.md 7): uniform in the solid angle the emitter subtends
        // at x, with that solid angle (0, and no point, when x is not in front of it).
        virtual EmitterPoint emitter_seen(int i, Vec3 x, Vec2 u) const = 0;

        // The largest albedo of the cell's surfaces, a channel's (0 for none): what the
        // walk's cut is taken from (docs/implementation.md 5).
        virtual double largest_albedo() const = 0;

        // True if the cell holds a sharp surface (one it follows by a branch).
        virtual bool has_sharp_surface() const = 0;

        // True if the surface event of this cell is met from the front on a surface
        // lying in the plane of the piece `piece` (an emitter's): the line has reached
        // that emitter's plane before anything else, which is what a shadow ray asks;
        // which triangle of the plane it lands on at the rounding of an edge does not
        // decide it.
        virtual bool reaches_plane_of(const SurfaceEvent& e, int piece) const = 0;
    };

    // Throws std::invalid_argument(message) if a cell holds a sharp surface: what a
    // stage built for smoothing surfaces only says before it starts.
    template <class Cells>
    void require_smooth_cells(const Cells& cells, const char* message) {
        for (const auto& c : cells) {
            if (c->has_sharp_surface()) {
                throw std::invalid_argument(message);
            }
        }
    }

}  // namespace bolt
