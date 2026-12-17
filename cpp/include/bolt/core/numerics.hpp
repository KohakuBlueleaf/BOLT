// The numerical thresholds (docs/implementation.md 0.1): every number that exists
// because of rounding or truncation is a named member here, says what it guards and
// relative to what, and is used by name. A member has a written default under each type:
// under double precision a literal; under single precision (the type of use) the literal
// itself when the member is no rounding threshold, otherwise a stated formula of the
// type's epsilon (the table in numerics.cpp gives each member's rule): nothing is
// rescaled at run time, and no program changes a value on its own. A program sets any of
// them by --numerics=FILE (cpp/configs/numerics_fp32.txt is the single-precision defaults as
// such a file); a product's header records the type and the values that made it
// (numerics_text). Statistical bounds and counts are not of this list.
#pragma once

#include <string>

#include "bolt/core/real.hpp"

namespace bolt {

    // The name of Real as the user gives it: "fp64" or "fp32".
    const char* real_type_name();

    struct Numerics {
        // A walk is cut at the least N with rho_max^N at most this (the
        // weight lost, relative to 1).
        Real walk_cut_weight;
        // The builder's walk inside a cell is cut at a line whose largest channel is at
        // most this of the weight it started with (the weight cut is booked, in the
        // cell's ledger: no light is created). It is a quality knob like the builder's
        // counts: the light it takes is at most this share of an in-entry's light a
        // chain, far inside the noise of the lines the column is made of.
        Real builder_cut_weight;
        // A chain of sharp events is cut at the least N with k_max^N at
        // most this (the weight lost, relative to 1).
        Real sharp_chain_cut_weight;
        // The glTF model's GGX alpha is at least this (a narrower lobe is not
        // represented; a mirror is the sharp law).
        Real rough_alpha_min;
        // A WORK BUDGET, not a physical bound: a line inside a transmitting body is ended by
        // its cell after this many consecutive events of the body's surfaces (a whole number).
        // Total internal reflection carries weight exactly 1, so no albedo bound ends a line
        // trapped between flat faces and none is invented (no absorption is added); what the
        // line still carries is booked as `unresolved` and the line is counted (13.2).
        Real glass_chain_budget;
        // Shading normals (13.4): a viewer below the shading normal's horizon is put this
        // cosine above it by the bend (the viewer's cosine with the bent normal).
        Real shading_bend_cosine;
        // Shading normals (13.4): the mirror reflection of the viewer about the glossy normal
        // lies at least min(shading_raise_fraction x the viewer's cosine with the geometric
        // normal, shading_raise_height) above the geometric surface (the cosine of its
        // direction with the geometric normal; the normal is raised to it where it lies lower).
        Real shading_raise_height;
        // The share of the viewer's cosine with the geometric normal that bounds the height
        // above (in (0, 1): a reflection of a viewer at the horizon is not asked higher
        // than the viewer).
        Real shading_raise_fraction;
        // Two regions overlap (ownership refuses the scene): the volume of their
        // intersection, relative to the cube of the smaller region's scale, is above this
        // (a touching face has none).
        Real region_overlap_volume;
        // A region plane's normal and u count as unit vectors (|length - 1|
        // at most this).
        Real region_unit_length;
        // A region plane's u counts as lying in its plane (|u . normal| at
        // most this).
        Real region_axes_orthogonal;
        // Three unit plane normals meet in no single corner (|det| at most
        // this).
        Real region_corner_determinant;
        // A corner lies on a plane (its distance, relative to the region's
        // scale).
        Real region_corner_distance;
        // The smallest scale the corner tolerance is taken against (an
        // absolute floor, so it is never 0).
        Real region_scale_floor;
        // A region's face has a polygon of positive area (its area, relative
        // to the scale squared).
        Real region_face_area;
        // A region's faces close (the area-weighted normals' sum, relative to
        // the total area).
        Real region_closure;
        // Two faces of two regions lie in one plane (the planes' distance,
        // relative to the larger region's scale).
        Real face_across_distance;
        // Two faces of two regions face each other (1 + n_a . n_b at most
        // this).
        Real face_across_normal;
        // The camera's point is strictly inside a region (its margin from the
        // faces, relative to the region's scale).
        Real camera_inside;
        // A connection from the pinhole reaches a light-traced point (the
        // hit's distance from it, relative to its distance from the eye).
        Real caustic_connect;
        // The region tree's boxes are widened by this of their size, so a
        // cull never decides an entry.
        Real region_tree_pad;
        // A cell's piece tree boxes are widened by this of their size, so a
        // cull never decides a hit.
        Real piece_tree_pad;
        // The control's mesh boxes are widened by this of their size, so a
        // cull never decides a hit.
        Real control_cull_pad;
        // A triangle lies in a region face's plane (its distance, relative to
        // the larger of the region's scale and the triangle's extent).
        Real owner_face_plane;
        // Two triangles lie in one plane (their distance, relative to the
        // scene's extent).
        Real plane_group_distance;
        // Two triangles' normals are parallel (1 - |m_i . m_j| at most this).
        Real plane_group_normal;
        // The grid over unit normals that finds the parallel
        // candidates (its cell; must exceed sqrt(2 plane_group_normal)).
        Real plane_group_grid;
        // Two triangles of one plane facing one way overlap: one surface
        // given twice (their overlap, relative to the smaller's area).
        Real surface_twice_overlap;
        // A clipped part of a triangle is dropped as a sliver (its area,
        // relative to the triangle's).
        Real owned_sliver;
        // Check core_squares: square -> disc -> square returns the point
        // (absolute, in the unit square).
        Real check_squares_round;
        // Check core_squares: the finite-difference step of the map's
        // Jacobian (in the unit square).
        Real check_squares_step;
        // Check core_squares: a square's measure against pi / K^2 by finite
        // differences (relative).
        Real check_squares_measure;
        // Checks traced_control, environment: traced = control path by path
        // (a channel, relative to the picture's mean).
        Real check_traced_control;
        // Check invariance: moved and turned = plain (a channel, relative to
        // the picture's mean).
        Real check_invariance;
        // Check plane_ties: the two tracers agree at plane ties (a channel,
        // relative to the mean).
        Real check_plane_ties;
        // Checks furnace, environment: a pixel of the walk's own form against
        // its closed form (relative).
        Real check_exact_walk;
        // Checks particles_ledger, environment: emitted = absorbed + sink +
        // cut, globally and by region (relative to emitted).
        Real check_ledger;
        // Check particle_visits: out flux = born + untouched + touched
        // (relative to the out flux).
        Real check_visits;
        // Check particle_visits: a line passes an empty region untouched (its
        // direction's turn, absolute).
        Real check_visits_empty;
        // Check emitters: the emitter polygons' areas against the owned
        // triangles' (relative to the scene's emitting area).
        Real check_emitters;
        // Check ownership: the owned area of every triangle equals its area
        // (relative).
        Real check_ownership_area;
        // Check gltf_scene: a vertex a glTF file's quaternion rotation gives
        // equals the hand-built one (relative to the scene's extent).
        Real check_gltf_vertices;
        // Check image_decode: a texture look-up equals the colour the formula gives
        // (absolute, in linear colour).
        Real check_texture_lookup;
        // Check polyhedra: a corner on its plane and a normal unit (relative
        // to the region's scale, absolute for a normal).
        Real check_polyhedra_plane;
        // Check polyhedra: a face's polygon area against its triangles' and a
        // region's sums (relative).
        Real check_polyhedra_area;
        // Check solid_angle: a point drawn on the emitter lies in its plane
        // and polygon (relative to its extent).
        Real check_solid_angle_outside;
        // Check of scene mirror_wall's flush sharp surface: a camera line
        // meets it inside its bounds (relative to its size).
        Real check_mirror_bounds;
        // Check of scene mirror_wall's flush sharp surface: A = k B with the
        // same keys (a channel, relative to the mean).
        Real check_mirror_same_keys;
        // Check medium_law: the quadrature and the stratified sample that hold the
        // phase function, its sampler and the free flight against their densities
        // (relative to the total, or to the exact mean).
        Real check_medium_law;
        // Check rough_law: f(wo, wi) = f(wi, wo) (relative to the larger).
        Real check_rough_reciprocity;
        // Check rough_law: the layer tables' quadrature and interpolation (the law's
        // albedo above 1, the closed form against the quadrature, in absolute albedo).
        Real check_rough_tables;
        // Check glass_law: the Fresnel term, Snell's law and the directions of the smooth
        // dielectric (relative to 1).
        Real check_glass_law;
        // Check shading_law: the lobes' normals at a hit with vertex normals (relative to 1).
        Real check_shading_law;
        // After a clip, vertices closer than this (relative to the polygon's
        // extent) are one.
        Real polygon_vertex_merge;
        // A convex polygon minus one it overlaps by less than this of its
        // area is not cut (they touch).
        Real convex_touch_overlap;
        // In a piece's canonical form, vertices closer than this (relative to
        // the polygon's extent) are one.
        Real canonical_vertex_merge;
        // A vertex whose distance from the line through its two neighbours is at
        // most this (a fraction of the polygon's extent) lies on that line and is
        // left out (the distance, not the angle: a short edge's angle is rounding).
        Real canonical_collinear;
        // Two polygons share an edge (on one line and overlapping by more
        // than this, relative to the set's extent).
        Real component_edge;
        // A mesh vertex lies on a face's plane (its distance, relative to the
        // face's longer side).
        Real slice_on_plane;
        // The mesh index's boxes are widened by this of their size, so a skip
        // never decides a slice.
        Real mesh_box_pad;
        // The window of the shared-part search by plane offset (relative to
        // the scene's size; a superset of the exact test).
        Real shared_plane_window;
        // Two faces face each other (1 + n_a . n_b at most this).
        Real shared_normal_opposite;
        // Two faces lie in one plane (their distance, relative to the larger
        // face's side).
        Real shared_plane_gap;
        // Upper bound on discarded shared area as a fraction of the larger
        // face frame. Smaller contacts survive if wider than vertex rounding.
        Real shared_part_area;
        // Corresponding cap for exposed area in the face's unit square.
        Real exposed_part_area;
        // A cut stretch runs through a leaf over a positive length (relative
        // to the leaf's longer side).
        Real cut_meets_leaf;
        // A touching cell's plane is parallel to the face (its normal's part
        // in the face, absolute).
        Real cut_plane_parallel;
        // A contact's vertex lies on a cut line (its distance in the face's
        // (s, t)).
        Real cut_on_contact;
        // A contact runs along a cut line over a positive length (in the
        // face's (s, t)).
        Real cut_stretch_length;
        // Two cut lines are one (their normals and offsets, in the face's (s,
        // t)).
        Real cut_same_line;
        // A leaf's share of a part is too small to be a piece (its area,
        // relative to the leaf's).
        Real piece_sliver;
        // A polygon of a piece is left out of its canonical form (its area,
        // relative to the piece's).
        Real piece_polygon_sliver;
        // Find_entry takes the nearest piece when rounding left a point on
        // none (its margin, relative to the base cell's side).
        Real entry_settle;
        // A direction lies on a square's interior boundary (its square
        // coordinate, relative to the square's side).
        Real square_boundary;
        // Two pieces share an edge (on one line and overlapping by more than
        // this, relative to the pair's extent).
        Real neighbour_edge;
        // The table's boxes over the regions (the test of a line against a region before
        // its planes) are widened by this of their size, so a cull never decides a receiver.
        Real receiver_tree_pad;
        // A landing fragment is too small to place (its share of the out-
        // piece) and is booked as lost.
        Real landing_fragment_sliver;
        // A fragment only touches a receiving piece (their overlap, relative
        // to the smaller) and is booked as lost.
        Real landing_touch_overlap;
        // Checks empty_table, the program empty_table: sum G + sink = 1 (in
        // units of the out-entry's leaf).
        Real check_table_sum;
        // Check geometry_polygons: intersection and difference areas add up
        // (relative to the polygon's size).
        Real check_polygon_area;
        // Check interface_bookkeeping: the parts of a face sum to its area
        // (relative).
        Real check_parts_area;
        // Check interface_bookkeeping: the pieces of a part sum to its open support
        // (relative to the part's area).
        Real check_pieces_area;
        // Check interface_rigid_motion: a piece's polygons' area against the piece's
        // area (relative).
        Real check_piece_area;
        // Check interface_bookkeeping: hand-over and direction columns sum to 1
        // (absolute).
        Real check_handover_columns;
        // Check interface_bookkeeping: the hand-over of two faces cut alike is 1
        // (absolute).
        Real check_handover_identity;
        // Checks interface_rigid_motion, interface_box_by_planes, interface_leaves, empty_table: two builds of one
        // thing (moved, a box by planes, twice the count) agree (relative or absolute as printed).
        Real check_same_values;
        // Check interface_bookkeeping: a point within this of a face's edge is on
        // the part's boundary (in (s, t)) and not compared.
        Real check_face_edge_skip;
        // Check interface_cut_lines: a floor point is beside the partition, not
        // under it (its distance, in the scene's units).
        Real check_partition_side;
        // Check interface_cut_lines: a piece has area on both sides of a cut line
        // (relative to the polygon's area).
        Real check_cut_side_area;
        // Check interface_box_by_planes: two builds' pieces are one (their centres'
        // distance, relative to the piece's side).
        Real check_piece_match;
        // Check interface_leaves: A lists B with the length B lists A with
        // (relative).
        Real check_neighbour_symmetric;
        // Check interface_leaves: shared lengths sum to the inner perimeter
        // (relative to the perimeter).
        Real check_neighbour_perimeter;
        // Check interface_rigid_motion: two canonical start keys tie (their gap,
        // relative to the base cell's side).
        Real check_start_key_tie;
        // Check empty_table: at K 4, q 16, s 8 the mean of R - 1 over the
        // in-entries of one receiving square class (the q x q rule's order).
        Real check_rows_class_mean;
        // Check empty_table: a table at s 8 against s 1 where the two rules give the
        // same squares (K 2; the flux between opposite faces), relative or absolute as printed.
        Real check_rows_same_rule;
        // Check empty_table: at K 4, q 16, with the strata across the rim, the mean of
        // R - 1 over the pieces of one row from a face's edge (the rule's order).
        Real check_rows_position;
        // The empty table's nodes: a ratio m / c within this (relative) above an integer
        // counts as that integer, so that rounding decides no count of parts.
        Real strata_count_tie;
        // The empty table's nodes: a direction whose cosine with a receiving plane's
        // normal is within this of 0 does not reach that plane (absolute).
        Real strata_plane_reach;
        // The solve's two-level iteration stops when the change of a plain
        // round is at most this (relative to the solution's sum, every channel).
        Real solve_stop;
        // Check field_form: a column of the field form (F0 + F1 + absorbed + cut +
        // lost) sums to 1 (absolute, a column's share).
        Real check_field_columns;
        // Checks field_form, lamp_end: a scene moved and turned as a whole gives the
        // same field form and S (absolute, in units of a column's share).
        Real check_field_moved;
        // Check field_solve: the two-level iteration at every block size equals the
        // plain one (summed difference, relative to the solution's sum).
        Real check_two_level;
        // Checks field_solve, lamp_end: the field's and the lamp end's ledgers close
        // (relative to the emitted light).
        Real check_field_ledger;
        // Check field_solve: the furnace's mean radiance against Le rho / (1 - rho)
        // (relative).
        Real check_field_furnace;
        // Check field_read: the read's walk on the traced numbers equals the traced
        // estimator (a pixel's channel, relative to the mean pixel).
        Real check_field_read_same;
        // Check refine_field: on a light linear in position, D_pos over the
        // piece's own width times the gradient is 1 (relative).
        Real check_dpos_linear;
        // Check unified_legal and the legality check of a unified cell: a value is
        // non-negative, a column sums to at most 1, a closed form is reciprocal, the ray
        // part is linear (relative to the quantity compared).
        Real check_legal_round;
        // The low-rank conversion's one-sided Jacobi SVD skips the rotation of two columns
        // whose inner product is at most this of the product of their lengths, or whose
        // lengths' product is at most this of the matrix's squared norm.
        Real svd_orthogonal;
        // The builder's cache takes two cells for one operator when their own-frame
        // numbers (lengths relative to the cell's scale, polygon coordinates relative to
        // their face's extent, areas to the scale squared) differ by at most this.
        Real field_key_same;
        // Rounding: the carried walk takes a pass for one that keeps the line's direction
        // (the length of the difference of the two unit directions, absolute).
        Real carry_pass_straight;
        // Rounding: the reach of a bundle (the channels' and the empty table's): its bounds of directions, the box of
        // the vectors from the piece to a face and the distance of a face from a blocker's
        // plane are widened by this (relative to their size), so a face a line reaches
        // by rounding is listed and a face is blocked only if it is by more than rounding.
        Real channel_pad;
        // Rounding: check carry: the ledger of the walk's weights closes (relative to the
        // weight in).
        Real check_carry_ledger;
        // Check fieldsolve_operators: the operators' columns sum to what the
        // builder's losses leave of them (a weighted sum over a cell's in-entries,
        // relative to the weighted input).
        Real check_operator_columns;
        // make_differences counts an out-entry whose KEPT lights fill more than its
        // measure by more than this (relative to the measure, a channel).
        Real kept_overfill;
        // Rounding: check lamp_side: the lamp side's ledger of the emitted power closes
        // (relative to the emitted power).
        Real check_lamp_ledger;
        // Check readout and the program render_unified: a pixel of the exact room (a
        // closed room of diffuse slabs with a constant in-field) against rho L0, and a
        // block with no noise (a channel, relative to the quantity compared).
        Real check_read_exact;
        // READ2: smallest usable absolute incidence cosine in the camera area Jacobian.
        Real spatial_min_cosine;
        // Accum covariance in squared grid units: Jacobi off-diagonal resolution,
        // then absolute and largest-eigenvalue-relative floors of the resolved space.
        Real spatial_jacobi_round;
        Real spatial_variance_floor;
        Real spatial_relative_floor;
        // Relative safety margin when a node slope must be reduced for nonnegativity.
        Real spatial_slope_round;
        // Rounding: pencil: two distances of one line met by two realisations of the
        // visibility map, and the point that lies on the surface the map met, are equal
        // (relative to the distance).
        Real pencil_distance_round;
        // legal(), the row kept_block: lines are drawn over the in-entries that hold
        // KEPT light until the number of passes or ray lines they are EXPECTED to
        // give (the sum over the lines of the entry's KEPT value, a lower bound of the
        // chance of a pass) is at least this; none seen then fails the row (the chance of
        // that, for a legal cell, is below exp(-this)).
        Real kept_witness_expected;
        // A pencil's lattice holds at least this side squared lattice points (the first meetings
        // of a few lines are not a map) and at most this side squared (the map's size is bounded
        // however many lines the source is given); a side is a whole number.
        Real pencil_lattice_side_min;
        Real pencil_lattice_side_max;
        // A pencil's lattice side is doubled (up to the maximum) while the share of BOUNDARY cells
        // among its lit cells (a lit cell with an unlit or other-surface neighbour) is above this.
        // Scale free: the share is a ratio of cell counts, of the order of (perimeter of the
        // edges) x (cell side) / (lit area), so 3 % bounds the cells an edge can have aliased to
        // a few in a hundred lit cells, each wrong by at most one cell and, the lattice being
        // offset by a key, by zero on average.
        Real pencil_boundary_share;
        // A lattice cell whose lines turn (a mirror branch, a refraction) lays its light over the
        // QUAD of its four corner lines' landing points (docs/implementation.md 7.2): a cell whose
        // corners do not land together is split in four, down to this many splits (a whole
        // number), and below that its centre line is laid as a point.
        Real quad_split_depth;
        // The quad is laid by a k x k lattice of bilinear points, k = the quad's extent over the
        // landing piece's side over this many points a piece side, at least 1 and at most
        // `quad_k_max`: a cell that spreads lands spread, a cell that focuses lands as one.
        Real quad_points_per_piece;
        Real quad_k_max;
        // The lamp end's rule doubles its pilot at most this many times (a whole number): a pilot
        // whose S is never resolved is the result then, not an unbounded loop.
        Real lamp_rule_doublings;
        // The map's lit/shadow test: a lattice cell is lit for a point when what its line first
        // meets is not nearer than the point's own plane by more than this (relative to the
        // distance).
        Real edge_depth_tolerance;
        // The penumbra's first-order ramp of a point's pencil holds while the nearest blocker is
        // at least this many spacings of the emitter's lattice of points away (a nearer blocker
        // moves its edge by more than the linear law covers and the map's hard edge is kept).
        Real edge_first_order;
        // A patch of the formula kind whose area is below this share of its largest neighbour's
        // in the same connected part (the neighbours that share an edge with it, on one side of
        // one material, within one part of a face's entry pieces) is no state of its own: it is
        // merged into that neighbour (a sliver the cell's lattice and entry pieces cut off has a
        // full patch's reach over a small part of its area).
        Real patch_sliver_share;
        // The gather's fragments (read): a fragment lying inside its cell is asked from a point this far
        // before it along its node's direction (relative to the scene's radius); a fragment lying in a
        // face of its cell is asked as a line that enters through that face (no offset).
        Real gather_start_back;
        // A surface lies in a face's plane (the point's distance from the plane, relative to the scene's
        // radius).
        Real gather_in_face;
        // The next fragment beyond a point along a node lies further than this many raster cells' fraction
        // (relative to a raster cell's size) of depth.
        Real gather_beyond_depth;
        // Two raster cells' fragments are one surface when their depths differ by at most this many raster
        // cells (the slope of a surface seen at up to about 72 degrees); beyond it they are not blended.
        Real gather_blend_cells;
        // The area lamp's direct term by the edge's position (read): a lattice line counts as usable
        // against the receiver's plane when the cosine of its angle to the plane's normal is above this
        // (a nearer-parallel line has no depth to the plane: the point's own distance is used).
        Real edge_normal_usable;
        // The straight line fitted through the boundary between lit and shadow lattice cells takes the
        // boundary's pieces within this many lattice cells of the nearest piece.
        Real edge_fit_radius;
        // The fitted line is used when the pieces' variance along it is at least this (lattice cells
        // squared: a line of three unit pieces has 2/3); else the nearest piece's own axis is the edge.
        Real edge_fit_spread;
        // The fitted line's normal must agree with the axis of the nearest pair of lit and shadow cells
        // to at least this cosine, else the fit is not trusted and the axis is used.
        Real edge_fit_agree;
        // The neighbouring bins' linear-field fit (the march form) takes its normal equations as singular
        // when the determinant is below this share of the trace squared (the fit then keeps the
        // least-norm slope).
        Real march_singular;
        // The receiver's own shadows of a parallel beam (read, 7.2): a triangle lies on or below the plane
        // of the event's point when the dot product of its vertex's offset with the normal is below minus
        // this share of the sum of the absolute products (the computed dot product is within 2 eps of the
        // exact one, relative to that sum; this is four times it).
        Real support_round;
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
    Numerics read_numerics(const std::string& path, const Numerics& base = default_numerics());

    // The values as lines `name = value` (the loader's own format), for a product's
    // header.
    std::string numerics_text(const Numerics& n = numerics());

    // If argv[1] is --numerics=FILE: reads FILE, puts its values in force and removes
    // the argument (argc decreases by one). Every program calls it first.
    void numerics_from_args(int& argc, char** argv);

}  // namespace bolt
