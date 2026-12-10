// The numerical thresholds (docs/implementation.md 0.1): every number that exists
// because of rounding or truncation is a named member here, says what it guards and
// relative to what, and is used by name. A member's default is its value at the 64-bit
// type times the ratio of Real's machine epsilon to the 64-bit type's, so at the
// default type nothing moves. A program sets any of them by --numerics=FILE; a
// product's header records the values that made it (numerics_text). Statistical bounds
// and counts are not of this list.
#pragma once

#include <string>

#include "bolt/core/real.hpp"

namespace bolt {

    struct Numerics {
        // A walk is cut at the least N with rho_max^N at most this (the weight lost,
        // relative to 1).
        Real walk_cut_weight;
        // A chain of sharp events is cut at the least N with k_max^N at most this (the
        // weight lost, relative to 1).
        Real sharp_chain_cut_weight;
        // A region plane's normal and u count as unit vectors (|length - 1| at most
        // this).
        Real region_unit_length;
        // A region plane's u counts as lying in its plane (|u . normal| at most this).
        Real region_axes_orthogonal;
        // Three unit plane normals meet in no single corner (|det| at most this).
        Real region_corner_determinant;
        // A corner lies on a plane (its distance, relative to the region's scale).
        Real region_corner_distance;
        // The smallest scale the corner tolerance is taken against (an absolute floor,
        // so it is never 0).
        Real region_scale_floor;
        // A region's face has a polygon of positive area (its area, relative to the
        // scale squared).
        Real region_face_area;
        // A region's faces close (the area-weighted normals' sum, relative to the total
        // area).
        Real region_closure;
        // Two faces of two regions lie in one plane (the planes' distance, relative to
        // the larger region's scale).
        Real face_across_distance;
        // Two faces of two regions face each other (1 + n_a . n_b at most this).
        Real face_across_normal;
        // The camera's point is strictly inside a region (its margin from the faces,
        // relative to the region's scale).
        Real camera_inside;
        // The region tree's boxes are widened by this of their size, so a cull never
        // decides an entry.
        Real region_tree_pad;
        // A cell's piece tree boxes are widened by this of their size, so a cull never
        // decides a hit.
        Real piece_tree_pad;
        // The control's mesh boxes are widened by this of their size, so a cull never
        // decides a hit.
        Real control_cull_pad;
        // A triangle lies in a region face's plane (its distance, relative to the
        // larger of the region's scale and the triangle's extent).
        Real owner_face_plane;
        // Two triangles lie in one plane (their distance, relative to the scene's
        // extent).
        Real plane_group_distance;
        // Two triangles' normals are parallel (1 - |m_i . m_j| at most this).
        Real plane_group_normal;
        // The grid over unit normals that finds the parallel candidates (its cell; must
        // exceed sqrt(2 plane_group_normal)).
        Real plane_group_grid;
        // Two triangles of one plane facing one way overlap: one surface given twice
        // (their overlap, relative to the smaller's area).
        Real surface_twice_overlap;
        // A clipped part of a triangle is dropped as a sliver (its area, relative to
        // the triangle's).
        Real owned_sliver;
        // Check core_squares: square -> disc -> square returns the point (absolute, in
        // the unit square).
        Real check_squares_round;
        // Check core_squares: the finite-difference step of the map's Jacobian (in the
        // unit square).
        Real check_squares_step;
        // Check core_squares: a square's measure against pi / K^2 by finite differences
        // (relative).
        Real check_squares_measure;
        // Checks traced_control, environment: traced = control path by path (a channel,
        // relative to the picture's mean).
        Real check_traced_control;
        // Check invariance: moved and turned = plain (a channel, relative to the
        // picture's mean).
        Real check_invariance;
        // Check plane_ties: the two tracers agree at plane ties (a channel, relative to
        // the mean).
        Real check_plane_ties;
        // Checks furnace, environment: a pixel of the walk's own form against its
        // closed form (relative).
        Real check_exact_walk;
        // Checks particles_ledger, environment: emitted = absorbed + sink + cut,
        // globally and by region (relative to emitted).
        Real check_ledger;
        // Check particle_visits: out flux = born + untouched + touched (relative to the
        // out flux).
        Real check_visits;
        // Check particle_visits: a line passes an empty region untouched (its
        // direction's turn, absolute).
        Real check_visits_empty;
        // Check emitters: the emitter polygons' areas against the owned triangles'
        // (relative to the scene's emitting area).
        Real check_emitters;
        // Check ownership: the owned area of every triangle equals its area (relative).
        Real check_ownership_area;
        // Check polyhedra: a corner on its plane and a normal unit (relative to the
        // region's scale, absolute for a normal).
        Real check_polyhedra_plane;
        // Check polyhedra: a face's polygon area against its triangles' and a region's
        // sums (relative).
        Real check_polyhedra_area;
        // Check solid_angle: a point drawn on the emitter lies in its plane and polygon
        // (relative to its extent).
        Real check_solid_angle_outside;
        // Check of scene mirror_wall's flush sharp surface: a camera line meets it
        // inside its bounds (relative to its size).
        Real check_mirror_bounds;
        // Check of scene mirror_wall's flush sharp surface: A = k B with the same keys
        // (a channel, relative to the mean).
        Real check_mirror_same_keys;
    };

    // The defaults for Real.
    Numerics default_numerics();

    // The values in force: the defaults until a program sets others.
    const Numerics& numerics();
    void set_numerics(const Numerics& n);

    // Reads a file of lines `name = value` (blank lines and lines beginning with # are
    // skipped); members it does not name keep base's values. An unknown name, a line
    // with no '=' or a value that is not a number is refused (std::invalid_argument, in
    // words).
    Numerics read_numerics(const std::string& path,
                           const Numerics& base = default_numerics());

    // The values as lines `name = value` (the loader's own format), for a product's
    // header.
    std::string numerics_text(const Numerics& n = numerics());

    // If argv[1] is --numerics=FILE: reads FILE, puts its values in force and removes
    // the argument (argc decreases by one). Every program calls it first.
    void numerics_from_args(int& argc, char** argv);

}  // namespace bolt
