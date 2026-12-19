// The control (docs/implementation.md 7, picture 1): path tracing over one list of all
// surfaces, no cell. A ray's first event is the nearest triangle met for t > 0
// strictly. A ray that LEAVES a plane on the side it came from meets nothing of that plane
// again; a ray that CROSSES a plane at a point meets, at that point, the surfaces of the
// plane that stand after the one it met in the plane's order (docs/implementation.md 2).
#pragma once

#include <array>
#include <atomic>
#include <string>
#include <vector>

#include "bolt/pathtracer/estimator.hpp"
#include "bolt/pathtracer/lamp_light.hpp"
#include "bolt/material/shading.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // The roulette's N when a program is not given one: the best of N = 3, 4, 5 by the time for 1 % a pixel in the
    // measured table (docs/implementation.md 7). The one place the number is written.
    inline constexpr int ROULETTE_FROM_DEFAULT = 3;
    // The most events a path has by default (0: no cap). With a cap of N, the camera's hit is event 1, the last event
    // still takes its direct light and nothing goes on from it. The option of the path tracers, --events.
    inline constexpr int EVENTS_DEFAULT = 0;


    // "" when the control reads everything the scene has; else the sentence the control (and
    // reference_store, before it makes a file) refuses with. It reads the lamps with no
    // geometry and the sky map (1.3), opacity (13.5), the clear coat over a Lambert or a
    // metallic-roughness surface (13.6) and the shading normals of vertex normals and normal
    // maps (13.4, 13.7); what is still unread: a clear coat over a mirror or a dielectric, a
    // normal map on a transmitting surface.
    std::string unread_by_control(const Scene& scene);

    // Where a line starts relative to the plane of the surface of its last event
    // (docs/implementation.md 2). `plane` is that plane (-1: none). The surfaces of a plane lie at two
    // depths about it, each just behind its own plane: those that face one way at one depth, those that
    // face the other way at the other. `past` -1: nothing of the plane is met again. `past` >= 0: the line
    // goes on from triangle `past` toward the side `past` faces, so the surfaces of the plane that face
    // the other way and hold the origin lie ahead of it: they are still to be met, at the origin.
    struct Resume {
        int plane = -1;
        int past = -1;
        Resume() = default;
        Resume(int plane_) : plane(plane_) {}
        Resume(int plane_, int past_) : plane(plane_), past(past_) {}
    };

    // Work for one request kind, accumulated by a single worker. The control visits mesh and
    // triangle-run boxes; a primitive test includes a coplanar containment test after exclusions.
    struct ControlCounts {
        long long requests = 0, traces = 0, nodes = 0, tests = 0;
    };

    class ControlTracer {
    public:
        explicit ControlTracer(const Scene& scene);

        // The line from o along d (skipping the plane skip, -1 none) to its first
        // smoothing vertex, absorption or the sink, following sharp surfaces by their
        // branch (11): the passage says what it met; cut at the (N + 1)-th sharp event.
        // A line with an optical depth may scatter in a medium on the way; one with
        // TRANSMITTANCE passes the media with their transmittance (13).
        // `branch` is the keyed number in [0, 1) that draws the branch at a smooth
        // dielectric on the way (13.2; the next ones of the passage derive from it).
        // A partly covered surface (13.5) is met with the probability of its coverage a (a
        // keyed number derived from `branch`) and passed otherwise; a shadow line (one drawn
        // to an emitter, whose plane is `target`; -1: no shadow line) passes it with the
        // weight 1 - a, but for the front of a surface in the plane `target`, which ends it.
        // `carried` (> 0): the largest channel of the weight the path carries where the line
        // starts; at each sharp event the line then survives by the unbiased roulette on that
        // weight times its own (survives with probability min(1, w), continues with weight / q).
        PathEvent trace_ray(Vec3 o, Vec3 d, const Resume& from, Real depth = TRANSMITTANCE, Real branch = 0.0,
                            int target = -1, Real carried = 0.0, int target_piece = -1, Roulette* roulette = nullptr,
                            ControlCounts* counts = nullptr) const;
        // True if triangle i is a sharp surface: a mirror (cells/surface_law) or a smooth
        // dielectric.
        bool sharp(int i) const;
        // True if triangle i is a smooth dielectric (13.2).
        bool glass(int i) const;
        // True if triangle i is a transmitting surface of the glTF law, smooth or
        // frosted (13.2, 13.3): its body has a volume.
        bool transmitting(int i) const;
        // What a line arriving along d at triangle i (from behind if back) does at a
        // smooth dielectric, the branch drawn by u in [0, 1): the new direction, the
        // weight it carries (radiance form with the factor of the index, else flux) and
        // whether it is inside the body after.
        // `dropped`: the branch leaves on the wrong side of the geometric surface (13.4).
        struct GlassBranch {
            Vec3 direction;
            Colour weight;
            bool inside = false;
            bool dropped = false;
        };
        GlassBranch glass_branch(int i, bool back, Vec3 d, Real u, bool radiance, Vec3 point) const;
        // True if triangle i may have a shading normal: vertex normals or a normal map (13.4,
        // 13.7).
        bool shaded(int i) const;
        // The mirror's branch of a line arriving along d at triangle i (met at `point`, the
        // geometric normal `facing` the line): the reflected direction, about the glossy shading
        // normal where the point has one (13.4); `*dropped` set where it leaves on the other side
        // of the geometric surface.
        Vec3 mirror_branch(int i, Vec3 point, Vec3 facing, Vec3 d, bool* dropped) const;
        // The coverage (13.5) at the point p of triangle i: 1 for an opaque material.
        Real coverage(int i, Vec3 p) const;
        // The body's volume factor over a segment of length l inside triangle i's glass.
        Colour glass_volume(int i, Real length) const;
        PathEvent trace_camera(Vec3 o, Vec3 d, Real depth = TRANSMITTANCE, Real branch = 0.0,
                               Roulette* roulette = nullptr, ControlCounts* counts = nullptr) const;
        PathEvent trace_from(const PathEvent& from, Vec3 d, Real depth = TRANSMITTANCE, Real branch = 0.0,
                             Real carried = 0.0, Roulette* roulette = nullptr, ControlCounts* counts = nullptr) const;
        // The roulette's N (docs/implementation.md 7): the first N events of a path never end by it. A count a program
        // takes (--roulette-from): the value here is the one in force, set before a picture is made.
        int roulette_from() const { return roulette_from_; }
        void set_roulette_from(int n) { roulette_from_ = n; }
        // Where a line leaving the event `from` along d starts relative to its plane.
        Resume resume_from(const PathEvent& from, Vec3 d) const;
        // The same for a line that goes on along d_out from its event at triangle i: it meets the surfaces
        // of the plane that face the other way than i when d_out points to the side i faces.
        Resume resume_after(int i, Vec3 d_out) const;
        // The shadow line from an event along d toward the emitter's point `to`: it passes the
        // partly covered surfaces on its way with their 1 - a and ends at the emitter's plane.
        PathEvent shadow_from(const PathEvent& from, Vec3 d, const LightPoint& to,
                              ControlCounts* counts = nullptr) const;
        // The lamps with no geometry and the sky map (1.3).
        const LampLight& lamps() const { return lamps_; }
        // What a connection from the event along d over the distance t_max keeps: 0 where a
        // surface stands in the way (a sharp one too: a shadow line passes none), else the
        // media's transmittance times 1 - a of every partly covered surface crossed (13.5).
        Colour unoccluded(const PathEvent& from, Vec3 d, Real t_max, ControlCounts* counts = nullptr) const;
        Vec3 sample(const PathEvent& at, Vec2 u) const;
        // pi times the density of sample toward a direction (cells/cell.hpp).
        Real response(const PathEvent& at, Vec3 toward) const;
        // The media along o + t d, 0 <= t <= t_max, in order (docs/implementation.md
        // 13): the medium where a flight of optical depth *depth scatters and its
        // distance *t; -1 when it passes them all, *depth then less what they consumed.
        int flight(Vec3 o, Vec3 d, Real t_max, Real* depth, Real* t) const;
        // The transmittance of the media along o + t d, 0 <= t <= t_max.
        Real transmittance(Vec3 o, Vec3 d, Real t_max) const;
        // The event of a scattering in medium m at p, the line arriving along d.
        PathEvent scattering(int m, Vec3 p, Vec3 d) const;
        // A glTF surface's answers by its law (docs/implementation.md 13): a direction
        // drawn from wo (unit, toward where the line came from) with its weight and
        // density, and the response to a pair of directions (wo toward the viewer, wi
        // toward the light).
        // `radiance`: the form that carries radiance (the frosted dielectric's
        // transmission takes the factor of the index in its weight, 13.3), else flux.
        Scatter scatter(const PathEvent& at, Vec3 wo, ScatterKey key, bool radiance = true) const;
        Response respond(const PathEvent& at, Vec3 wo, Vec3 wi, bool radiance = true) const;
        // The density with which next-event estimation from x draws a point of the
        // emitter the event `hit` lies on (P(emitter) / its solid angle at x), 0 if it
        // is on none.
        Real light_pdf(const PathEvent& hit, Vec3 x) const;
        // A point of an emitter chosen by area (u) seen from x, uniform in its solid
        // angle there (uv): next-event estimation's point (docs/implementation.md 7).
        LightPoint light(Real u, Vec2 uv, Vec3 x) const;
        // A point of an emitter chosen in proportion to its power (area times the
        // channels' sum of its emission), uniform in area on it: the particles' start.
        // The point and spot lamps (1.3) are drawn with the emitters by their power (the
        // lamps' inner_power): for one of them `piece` is -1, `cell` its index among the
        // lamps' inner ones, `point` its place and `emitted` its intensity.
        LightPoint light_by_power(Real u, Vec2 uv) const;
        // The flux a particle born at `lp` carries when `count` particles are born over
        // all the emitters: pi P / count in the channels' sum, in the colour of its
        // emitter, P = total_source_power(). The sum is one constant for every
        // particle: the quantum.
        Colour source_flux(const LightPoint& lp, long count) const;
        // True if the scene has a surface whose law answers its events (the glTF law, a clear
        // coat, a shading normal): its paths also end by the weight they carry
        // (docs/implementation.md 7).
        bool cuts_by_weight() const { return cuts_by_weight_; }
        // The data a second realisation of this tracer reads: the emitters the connection draws (their triangles, their
        // cumulative areas, and per triangle its index among them or -1) and the count of sharp events a passage may
        // hold.
        const std::vector<int>& light_triangles() const { return lights_; }
        const std::vector<Real>& light_cdf() const { return cdf_; }
        const std::vector<int>& light_index() const { return light_of_; }
        int sharp_cut() const { return sharp_cut_; }
        // The walk's cut: walk_cut of the scene's largest albedo.
        int cut() const { return cut_; }
        // The ties decided so far: two events in one plane facing opposite ways.
        long plane_ties() const { return plane_ties_.load(); }
        // The branches dropped so far because they leave on the wrong side of the geometric surface (13.4) and
        // the weight (the largest channel of what the path carried, camera lines only) they took with them.
        long dropped() const { return dropped_.load(); }
        Real dropped_weight() const { return dropped_weight_.load(); }
        // The area of the emitters next-event estimation draws (the smoothing ones).
        Real total_light_area() const { return cdf_.empty() ? 0.0 : cdf_.back(); }
        // The sum over every emitter of its area times the channels' sum of its
        // emission, and over the point and spot lamps of their power in the same unit
        // (light_by_power draws from them all).
        Real total_source_power() const { return source_cdf_.empty() ? 0.0 : source_cdf_.back(); }
        // True if the shadow ray's first event is on the light's emitter's plane,
        // front.
        bool is(const PathEvent& e, const LightPoint& l) const;
        // The environment's radiance, brought back by a line that goes to the sink.
        Colour environment() const { return scene_.environment; }

        // Of two events in one plane, the one met from behind comes first (section 2).
        // True if triangles a and b lie in one plane.
        bool coplanar(int a, int b) const {
            return a >= 0 && b >= 0 && plane_[static_cast<std::size_t>(a)] == plane_[static_cast<std::size_t>(b)];
        }
        // The nearest triangle met by o + t d, t > 0, and the surfaces a crossing still owes at
        // o (t = 0), none of a plane the line leaves: its index (or -1), t and whether it was met
        // from behind.
        int nearest(Vec3 o, Vec3 d, const Resume& from, Real& t, bool& back, ControlCounts* counts = nullptr) const;
        // The event of meeting triangle i at p.
        PathEvent event(int i, Vec3 p, bool back) const;

        const Scene& scene() const { return scene_; }
        const std::vector<int>& planes() const { return plane_; }
        const std::vector<Frame>& frames() const { return frame_; }

    private:
        // The lobes' normals (13.4) of triangle i at the point p hit along the viewer's wo.
        ShadingNormals normals_at(int i, Vec3 facing, Vec3 p, Vec3 wo) const;
        // The law at a non-transmitting event that the albedo alone does not answer (a glTF
        // surface, a clear coat, a shading normal): the base at the point, its coat, the
        // geometric normal facing the line and the frame the base law is taken in (the shading
        // normal's, 13.4; the side's own where the point has none).
        struct PointLaw;
        PointLaw law_at(const PathEvent& at, Vec3 wo) const;

        const Scene& scene_;
        LampLight lamps_;
        std::vector<Frame> frame_;
        std::vector<int> plane_;
        // The triangles of each closed mesh in runs of consecutive indices, and the box
        // around each run and around each mesh (a cull only: the same triangles are
        // tested in the same order).
        struct Group {
            Vec3 lo, hi;
            std::vector<int> triangles;
            int mesh = 0;  // the index of its mesh in mesh_lo_, mesh_hi_; -1: a run of triangles of no closed mesh
        };
        std::vector<Group> groups_;
        std::vector<Vec3> mesh_lo_, mesh_hi_;
        std::vector<int> loose_;
        std::vector<int> lights_;
        // Per triangle, its index in lights_, or -1.
        std::vector<int> light_of_;
        std::vector<Real> cdf_;
        std::vector<int> sources_;
        std::vector<Real> source_cdf_;
        int cut_ = 1, sharp_cut_ = 1;
        bool cuts_by_weight_ = false;
        int roulette_from_ = ROULETTE_FROM_DEFAULT;
        mutable std::atomic<long> plane_ties_{0};
        mutable std::atomic<long> dropped_{0};
        mutable std::atomic<Real> dropped_weight_{0.0};
    };

}  // namespace bolt
