// The numerical thresholds (docs/implementation.md 0.1): every number that exists
// because of rounding or truncation is a named member here, says what it guards and
// relative to what, and is used by name. A member is of one of three kinds, said first
// in its line, and its default follows its kind from its value at the 64-bit type, with
// c = eps(Real) / eps(64-bit):
// - Rounding (what rounding may add: a sliver, a tie, a pad, an identity held path by
//   path): value x c, but not above max(value, sqrt(eps(Real))).
// - Step, power p (a finite difference's step, p = 1/3 for a central difference; or a
//   width that must stay above the square root of a rounding tolerance, p = 1/2):
//   value x c^p.
// - Truncation (a bound on what is left out, not on rounding: the cut of a walk or of a
//   chain of sharp events): the value, whatever the type.
// At the default type every default is its documented value: nothing moves. A program
// sets any of them by --numerics=FILE; a product's header records the values that made
// it (numerics_text). Statistical bounds and counts are not of this list.
#pragma once

#include <string>

#include "bolt/core/real.hpp"

namespace bolt {

    enum class NumericKind { ROUNDING, STEP, TRUNCATION };

    // The default of a member of the given kind (and, for a step, power) whose value at
    // the 64-bit type is value_64 (the formulas above).
    Real default_for(Real value_64, NumericKind kind, Real power);

    struct Numerics {
        // Truncation: a walk is cut at the least N with rho_max^N at most this (the
        // weight lost, relative to 1).
        Real walk_cut_weight;
        // Truncation: a chain of sharp events is cut at the least N with k_max^N at
        // most this (the weight lost, relative to 1).
        Real sharp_chain_cut_weight;
        // Rounding: a region plane's normal and u count as unit vectors (|length - 1|
        // at most this).
        Real region_unit_length;
        // Rounding: a region plane's u counts as lying in its plane (|u . normal| at
        // most this).
        Real region_axes_orthogonal;
        // Rounding: three unit plane normals meet in no single corner (|det| at most
        // this).
        Real region_corner_determinant;
        // Rounding: a corner lies on a plane (its distance, relative to the region's
        // scale).
        Real region_corner_distance;
        // Rounding: the smallest scale the corner tolerance is taken against (an
        // absolute floor, so it is never 0).
        Real region_scale_floor;
        // Rounding: a region's face has a polygon of positive area (its area, relative
        // to the scale squared).
        Real region_face_area;
        // Rounding: a region's faces close (the area-weighted normals' sum, relative to
        // the total area).
        Real region_closure;
        // Rounding: two faces of two regions lie in one plane (the planes' distance,
        // relative to the larger region's scale).
        Real face_across_distance;
        // Rounding: two faces of two regions face each other (1 + n_a . n_b at most
        // this).
        Real face_across_normal;
        // Rounding: the camera's point is strictly inside a region (its margin from the
        // faces, relative to the region's scale).
        Real camera_inside;
        // Rounding: a connection from the pinhole reaches a light-traced point (the
        // hit's distance from it, relative to its distance from the eye).
        Real caustic_connect;
        // Rounding: the region tree's boxes are widened by this of their size, so a
        // cull never decides an entry.
        Real region_tree_pad;
        // Rounding: a cell's piece tree boxes are widened by this of their size, so a
        // cull never decides a hit.
        Real piece_tree_pad;
        // Rounding: the control's mesh boxes are widened by this of their size, so a
        // cull never decides a hit.
        Real control_cull_pad;
        // Rounding: a triangle lies in a region face's plane (its distance, relative to
        // the larger of the region's scale and the triangle's extent).
        Real owner_face_plane;
        // Rounding: two triangles lie in one plane (their distance, relative to the
        // scene's extent).
        Real plane_group_distance;
        // Rounding: two triangles' normals are parallel (1 - |m_i . m_j| at most this).
        Real plane_group_normal;
        // Step, power 1/2: the grid over unit normals that finds the parallel
        // candidates (its cell; must exceed sqrt(2 plane_group_normal)).
        Real plane_group_grid;
        // Rounding: two triangles of one plane facing one way overlap: one surface
        // given twice (their overlap, relative to the smaller's area).
        Real surface_twice_overlap;
        // Rounding: a clipped part of a triangle is dropped as a sliver (its area,
        // relative to the triangle's).
        Real owned_sliver;
        // Rounding: Check core_squares: square -> disc -> square returns the point
        // (absolute, in the unit square).
        Real check_squares_round;
        // Step, power 1/3: Check core_squares: the finite-difference step of the map's
        // Jacobian (in the unit square).
        Real check_squares_step;
        // Rounding: Check core_squares: a square's measure against pi / K^2 by finite
        // differences (relative).
        Real check_squares_measure;
        // Rounding: Checks traced_control, environment: traced = control path by path
        // (a channel, relative to the picture's mean).
        Real check_traced_control;
        // Rounding: Check invariance: moved and turned = plain (a channel, relative to
        // the picture's mean).
        Real check_invariance;
        // Rounding: Check plane_ties: the two tracers agree at plane ties (a channel,
        // relative to the mean).
        Real check_plane_ties;
        // Rounding: Checks furnace, environment: a pixel of the walk's own form against
        // its closed form (relative).
        Real check_exact_walk;
        // Rounding: Checks particles_ledger, environment: emitted = absorbed + sink +
        // cut, globally and by region (relative to emitted).
        Real check_ledger;
        // Rounding: Check particle_visits: out flux = born + untouched + touched
        // (relative to the out flux).
        Real check_visits;
        // Rounding: Check particle_visits: a line passes an empty region untouched (its
        // direction's turn, absolute).
        Real check_visits_empty;
        // Rounding: Check emitters: the emitter polygons' areas against the owned
        // triangles' (relative to the scene's emitting area).
        Real check_emitters;
        // Rounding: Check ownership: the owned area of every triangle equals its area
        // (relative).
        Real check_ownership_area;
        // Rounding: Check gltf_scene: a vertex a glTF file's quaternion rotation gives
        // equals the hand-built one (relative to the scene's extent).
        Real check_gltf_vertices;
        // Rounding: Check polyhedra: a corner on its plane and a normal unit (relative
        // to the region's scale, absolute for a normal).
        Real check_polyhedra_plane;
        // Rounding: Check polyhedra: a face's polygon area against its triangles' and a
        // region's sums (relative).
        Real check_polyhedra_area;
        // Rounding: Check solid_angle: a point drawn on the emitter lies in its plane
        // and polygon (relative to its extent).
        Real check_solid_angle_outside;
        // Rounding: Check of scene mirror_wall's flush sharp surface: a camera line
        // meets it inside its bounds (relative to its size).
        Real check_mirror_bounds;
        // Rounding: Check of scene mirror_wall's flush sharp surface: A = k B with the
        // same keys (a channel, relative to the mean).
        Real check_mirror_same_keys;
        // Rounding: after a clip, vertices closer than this (relative to the polygon's
        // extent) are one.
        Real polygon_vertex_merge;
        // Rounding: a convex polygon minus one it overlaps by less than this of its
        // area is not cut (they touch).
        Real convex_touch_overlap;
        // Rounding: in a piece's canonical form, vertices closer than this (relative to
        // the polygon's extent) are one.
        Real canonical_vertex_merge;
        // Rounding: a vertex whose two edges make a sine at most this lies on a line
        // and is left out.
        Real canonical_collinear;
        // Rounding: two polygons share an edge (on one line and overlapping by more
        // than this, relative to the set's extent).
        Real component_edge;
        // Rounding: a mesh vertex lies on a face's plane (its distance, relative to the
        // face's longer side).
        Real slice_on_plane;
        // Rounding: the mesh index's boxes are widened by this of their size, so a skip
        // never decides a slice.
        Real mesh_box_pad;
        // Rounding: the window of the shared-part search by plane offset (relative to
        // the scene's size; a superset of the exact test).
        Real shared_plane_window;
        // Rounding: two faces face each other (1 + n_a . n_b at most this).
        Real shared_normal_opposite;
        // Rounding: two faces lie in one plane (their distance, relative to the larger
        // face's side).
        Real shared_plane_gap;
        // Rounding: two faces' polygons share a part (its area in face a's (s, t),
        // relative to the unit square).
        Real shared_part_area;
        // Rounding: a face keeps an exposed part (its area in the face's (s, t),
        // relative to the unit square).
        Real exposed_part_area;
        // Rounding: a cut stretch runs through a leaf over a positive length (relative
        // to the leaf's longer side).
        Real cut_meets_leaf;
        // Rounding: a touching cell's plane is parallel to the face (its normal's part
        // in the face, absolute).
        Real cut_plane_parallel;
        // Rounding: a contact's vertex lies on a cut line (its distance in the face's
        // (s, t)).
        Real cut_on_contact;
        // Rounding: a contact runs along a cut line over a positive length (in the
        // face's (s, t)).
        Real cut_stretch_length;
        // Rounding: two cut lines are one (their normals and offsets, in the face's (s,
        // t)).
        Real cut_same_line;
        // Rounding: a leaf's share of a part is too small to be a piece (its area,
        // relative to the leaf's).
        Real piece_sliver;
        // Rounding: a polygon of a piece is left out of its canonical form (its area,
        // relative to the piece's).
        Real piece_polygon_sliver;
        // Rounding: find_entry takes the nearest piece when rounding left a point on
        // none (its margin, relative to the base cell's side).
        Real entry_settle;
        // Rounding: a direction lies on a square's interior boundary (its square
        // coordinate, relative to the square's side).
        Real square_boundary;
        // Rounding: two pieces across a shared part only touch (their overlap, relative
        // to the smaller's area).
        Real handover_touch_overlap;
        // Rounding: two pieces share an edge (on one line and overlapping by more than
        // this, relative to the pair's extent).
        Real neighbour_edge;
        // Rounding: the table's tree boxes over the regions are widened by this of
        // their size, so a cull never decides a receiver.
        Real receiver_tree_pad;
        // Rounding: a landing fragment is too small to place (its share of the out-
        // piece) and is booked as lost.
        Real landing_fragment_sliver;
        // Rounding: a fragment only touches a receiving piece (their overlap, relative
        // to the smaller) and is booked as lost.
        Real landing_touch_overlap;
        // Rounding: checks empty_table, the program empty_table: sum G + sink = 1 (in
        // units of the out-entry's leaf).
        Real check_table_sum;
        // Rounding: check geometry_polygons: intersection and difference areas add up
        // (relative to the polygon's size).
        Real check_polygon_area;
        // Rounding: check interface_parts: the parts of a face sum to its area
        // (relative).
        Real check_parts_area;
        // Rounding: check interface_parts: the pieces of a part sum to its open support
        // (relative to the part's area).
        Real check_pieces_area;
        // Rounding: check interface_parts: a piece's polygons' area against the piece's
        // area (relative).
        Real check_piece_area;
        // Rounding: check interface_parts: hand-over and direction columns sum to 1
        // (absolute).
        Real check_handover_columns;
        // Rounding: check interface_parts: the hand-over of two faces cut alike is 1
        // (absolute).
        Real check_handover_identity;
        // Rounding: checks interface_parts, empty_table: two builds of one thing
        // (moved, a box by planes, twice the count) agree (relative or absolute as
        // printed).
        Real check_same_values;
        // Rounding: check interface_parts: a point within this of a face's edge is on
        // the part's boundary (in (s, t)) and not compared.
        Real check_face_edge_skip;
        // Rounding: check interface_parts: a floor point is beside the partition, not
        // under it (its distance, in the scene's units).
        Real check_partition_side;
        // Rounding: check interface_parts: a piece has area on both sides of a cut line
        // (relative to the polygon's area).
        Real check_cut_side_area;
        // Rounding: check interface_parts: two builds' pieces are one (their centres'
        // distance, relative to the piece's side).
        Real check_piece_match;
        // Rounding: check interface_parts: A lists B with the length B lists A with
        // (relative).
        Real check_neighbour_symmetric;
        // Rounding: check interface_parts: shared lengths sum to the inner perimeter
        // (relative to the perimeter).
        Real check_neighbour_perimeter;
        // Rounding: check interface_parts: two canonical start keys tie (their gap,
        // relative to the base cell's side).
        Real check_start_key_tie;
        // Truncation: check empty_table: at K 4, q 16, s 8 the mean of R - 1 over the
        // in-entries of one receiving square class (the q x q rule's order).
        Real check_rows_class_mean;
        // Rounding: check empty_table: a table at s 8 against s 1 where the two rules give the
        // same squares (K 2; the flux between opposite faces), relative or absolute as printed.
        Real check_rows_same_rule;
        // Rounding: the solve's two-level iteration stops when the change of a plain
        // round is at most this (relative to the solution's sum, every channel).
        Real solve_stop;
        // Rounding: check field_form: a column of the field form (F0 + F1 + absorbed + cut +
        // lost) sums to 1 (absolute, a column's share).
        Real check_field_columns;
        // Rounding: checks field_form, lamp_end: a scene moved and turned as a whole gives the
        // same field form and S (absolute, in units of a column's share).
        Real check_field_moved;
        // Rounding: check field_solve: the two-level iteration at every block size equals the
        // plain one (summed difference, relative to the solution's sum).
        Real check_two_level;
        // Rounding: checks field_solve, lamp_end: the field's and the lamp end's ledgers close
        // (relative to the emitted light).
        Real check_field_ledger;
        // Rounding: check field_solve: the furnace's mean radiance against Le rho / (1 - rho)
        // (relative).
        Real check_field_furnace;
        // Rounding: check field_read: the read's walk on the traced numbers equals the traced
        // estimator (a pixel's channel, relative to the mean pixel).
        Real check_field_read_same;
        // Rounding: check refine_field: on a light linear in position, D_pos over the
        // piece's own width times the gradient is 1 (relative).
        Real check_dpos_linear;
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
