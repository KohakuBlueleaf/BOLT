// The law of a shaded surface (docs/implementation.md 13.4): the surface at a point is a
// microsurface of two facets, the MAPPED one (normal n_s, the material) and the COMPLEMENTARY
// one (a mirror wall perpendicular to n_g, opposite the tilt); the law is the sum over the paths
// of one reflection by the mapped facet, with a mirror reflection by the wall before it and after
// it where the geometry gives one. Pure functions of the base material, the two normals and the
// directions: no cell, no scene, no tracer.
//
// n_g is the geometric normal facing the line (unit); the shading normal n_s is turned to its
// side (n_s . n_g >= 0), unit, the same for every direction at the point; `shading` is a frame
// whose m is n_s. For a direction w above n_g, q(w) = (n_s . w) / (n_g . w).
#pragma once

#include <functional>

#include "bolt/core/frame.hpp"
#include "bolt/material/gltf.hpp"

namespace bolt {

    // The unit normal n turned to the side of n_g.
    Vec3 turned_to(Vec3 n_g, Vec3 n);

    // A frame whose normal is n (unit).
    Frame frame_about_normal(Vec3 n);

    // The two facets of a point: the profile is a sawtooth along the unit tilt direction `t` (the
    // part of n_s across n_g): the mapped facet of horizontal extent 1 sloping down toward t, a
    // vertical wall of height H = tan(tau) at its end facing -t, tau the angle of n_s from n_g.
    // `flat` where n_s is n_g (no wall); `closed` where n_s lies at 90 degrees or more from n_g
    // (the mapped facet has no extent: the law is 0).
    struct SurfaceFacets {
        Vec3 n_g, n_s, t;
        Real c = 1.0, height = 0.0;  // cos tau and tan tau
        bool flat = true, closed = false;
    };
    SurfaceFacets surface_facets(Vec3 n_g, Vec3 n_s);

    // A base law as the law's functions call it: f_b(a, b) of two directions above the shading
    // surface (0 where either is below it), and the density with which its draw from `a` gives b.
    using BaseF = std::function<Colour(Vec3 a, Vec3 b)>;
    using BasePdf = std::function<Real(Vec3 a, Vec3 b)>;

    // The visible shares of the mapped and of the complementary facet from a direction above n_g
    // (they sum to 1 for every direction: the projected areas of the visible parts over the
    // projected area of the surface).
    struct FacetShares {
        Real mapped = 1.0, wall = 0.0;
    };
    FacetShares facet_shares(const SurfaceFacets& facets, Vec3 w);

    // F(wo, wi): the sum over the paths of one reflection by the mapped facet (13.4), the base's
    // f_b at the two directions the mapped facet sees, times the shares; and the density with which
    // the draw below gives wi. 0 for a direction at or below n_g.
    Colour facets_response(const SurfaceFacets& facets, Vec3 wo, Vec3 wi, const BaseF& base);
    Real facets_density(const SurfaceFacets& facets, Vec3 wo, Vec3 wi, const BasePdf& base);

    // The draw, in two steps around the base law's own draw. facet_start chooses the first facet
    // the viewer sees by its visible share and a point of it (`u` in [0, 1)): the direction the
    // base law is drawn from (`view`: wo, or wo mirrored by the wall) and the point (`x` along the
    // mapped facet). facet_exit follows the base draw's direction `drawn` from that point: false
    // where the path is not one of the law's (it reflects a second time by the mapped facet, or
    // would come from below the surface); else `*wi` the direction of the light (the drawn one, or
    // mirrored by the wall). The weight of a valid path is the base draw's weight, unchanged.
    struct FacetStart {
        Vec3 view;
        Real x = 0.0;
    };
    FacetStart facet_start(const SurfaceFacets& facets, Vec3 wo, Real u);
    bool facet_exit(const SurfaceFacets& facets, const FacetStart& start, Vec3 drawn, Vec3* wi);

    // A DIELECTRIC base (13.4, "Dielectrics"): its lobes are discrete or too wide for the closed
    // sum, so the law is the PHOTON WALK in the sawtooth cut off after one event of the base at
    // the mapped facet: a ray from a viewer direction crosses the profile at a uniform point and
    // walks the facets, a mirror reflection at every wall met (on either side), at most one event of
    // the base law at the mapped facet, the path dropped (weight 0) at a second. Glass is below the
    // profile, air above. `law` is the base's event at the mapped facet: the ray travelling along
    // `travel` (unit) meets it with the unit normal `normal` (the mapped facet's, toward the air),
    // from the glass when `from_glass`; it returns the direction the ray leaves along and the weight
    // of that branch (0 if the branch is lost).
    struct FacetEvent {
        Vec3 direction;
        Colour weight;
    };
    using FacetLaw = std::function<FacetEvent(Vec3 travel, Vec3 normal, bool from_glass)>;

    // The walk's end: the direction the ray leaves the surface along, the weight (the base event's, 0
    // for a dropped path), whether it left into the glass, and the profile coordinates of its last
    // event (so a walk can be reversed: the ray leaves from (x, z) along `direction`).
    struct FacetWalk {
        Vec3 direction;
        Colour weight;
        bool glass = false;
        Real x = 0.0, z = 0.0;
    };

    // The walk of a ray arriving along `travel` (unit, toward the surface) from the air (travel
    // downward, n_g . travel < 0) or from the glass (upward), at the point `u` in [0, 1) of the
    // period (uniform: the rays of one direction cross the period's plane uniformly).
    // `facets` must not be flat or closed. The expectation over u of the weight, with the leaving
    // direction, is the law's flux for the branch `law` draws (13.4).
    FacetWalk facet_walk(const SurfaceFacets& facets, Vec3 travel, bool in_glass, Real u,
                         const FacetLaw& law);

    // The law of a Lambert surface (`base.gltf` false, albedo base.rho) or of the metallic-
    // roughness surface (`base.gltf`) shaded: response and density by the two functions above
    // with the base's f and density in the shading frame; the draw below.
    LawResponse shaded_response(const Material& base, const Frame& shading, Vec3 n_g, Vec3 wo,
                                Vec3 wi);

    // The draw: `u_lobe` and `u` the base draw's numbers, `u_path` the facet's. Its weight is
    // the base draw's or 0, so at most the base draw's bound (rho for a Lambert surface,
    // rough_weight_bound at the cosine of the direction the base is drawn from).
    LawSample shaded_sample(const Material& base, const Frame& shading, Vec3 n_g, Vec3 wo,
                            Real u_lobe, Vec2 u, Real u_path);

}  // namespace bolt
