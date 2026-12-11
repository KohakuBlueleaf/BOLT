// The control (docs/implementation.md 7, picture 1): path tracing over one list of all
// surfaces, no cell. A ray's first event is the nearest triangle met for t > 0
// strictly, skipping the plane the ray leaves (a ray leaving a plane meets nothing of
// it again).
#pragma once

#include <array>
#include <atomic>
#include <string>
#include <vector>

#include "bolt/earlier/read/estimator.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // "" when the control reads everything the scene has; else the sentence the control (and
    // reference_store, before it makes a file) refuses with: it reads none of the opacity, the
    // clear coat and the normal map of a material, none of the lamps with no geometry and not
    // the sky map (scene/material_rules.hpp, scene/lamp_rules.hpp); the shading normals it reads.
    std::string unread_by_control(const Scene& scene);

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
        PathEvent trace_ray(Vec3 o, Vec3 d, int skip, Real depth = TRANSMITTANCE,
                            Real branch = 0.0) const;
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
        GlassBranch glass_branch(int i, bool back, Vec3 d, Real u, bool radiance,
                                 Vec3 point) const;
        // True if triangle i has vertex normals (13.4).
        bool shaded(int i) const;
        // The mirror's branch of a line arriving along d at triangle i (met from the front
        // at `point`, geometric normal `facing`): the reflected direction about the glossy
        // normal, `*dropped` set where it leaves below the geometric surface (13.4).
        Vec3 mirror_branch(int i, Vec3 point, Vec3 facing, Vec3 d, bool* dropped) const;
        // The body's volume factor over a segment of length l inside triangle i's glass.
        Colour glass_volume(int i, Real length) const;
        PathEvent trace_camera(Vec3 o, Vec3 d, Real depth = TRANSMITTANCE,
                               Real branch = 0.0) const;
        PathEvent trace_from(const PathEvent& from, Vec3 d, Real depth = TRANSMITTANCE,
                             Real branch = 0.0) const;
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
        Scatter scatter(const PathEvent& at, Vec3 wo, ScatterKey key,
                        bool radiance = true) const;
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
        LightPoint light_by_power(Real u, Vec2 uv) const;
        // The flux a particle born at `lp` carries when `count` particles are born over
        // all the emitters: pi P / count in the channels' sum, in the colour of its
        // emitter, P = total_source_power(). The sum is one constant for every
        // particle: the quantum.
        Colour source_flux(const LightPoint& lp, long count) const;
        // True if the scene has a surface of the glTF law: its paths also end by the
        // weight they carry (docs/implementation.md 7).
        bool cuts_by_weight() const { return cuts_by_weight_; }
        // The walk's cut: walk_cut of the scene's largest albedo.
        int cut() const { return cut_; }
        // The ties decided so far: two events in one plane facing opposite ways.
        long plane_ties() const { return plane_ties_.load(); }
        // The area of the emitters next-event estimation draws (the smoothing ones).
        Real total_light_area() const { return cdf_.empty() ? 0.0 : cdf_.back(); }
        // The sum over every emitter of its area times the channels' sum of its
        // emission (light_by_power draws from them all).
        Real total_source_power() const {
            return source_cdf_.empty() ? 0.0 : source_cdf_.back();
        }
        // True if the shadow ray's first event is on the light's emitter's plane,
        // front.
        bool is(const PathEvent& e, const LightPoint& l) const;
        // The environment's radiance, brought back by a line that goes to the sink.
        Colour environment() const { return scene_.environment; }

        // Of two events in one plane, the one met from behind comes first (section 2).
        // The nearest triangle met by o + t d, t > 0, not of plane skip: its index (or
        // -1), t and whether it was met from behind.
        int nearest(Vec3 o, Vec3 d, int skip, Real& t, bool& back) const;
        // The event of meeting triangle i at p.
        PathEvent event(int i, Vec3 p, bool back) const;

        const Scene& scene() const { return scene_; }
        const std::vector<int>& planes() const { return plane_; }
        const std::vector<Frame>& frames() const { return frame_; }

    private:
        const Scene& scene_;
        std::vector<Frame> frame_;
        std::vector<int> plane_;
        // The triangles of each closed mesh in runs of consecutive indices, and the box
        // around each run and around each mesh (a cull only: the same triangles are
        // tested in the same order).
        struct Group {
            Vec3 lo, hi;
            std::vector<int> triangles;
            int mesh = 0;  // the index of its mesh in mesh_lo_, mesh_hi_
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
        mutable std::atomic<long> plane_ties_{0};
    };

}  // namespace bolt
