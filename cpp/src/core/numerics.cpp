#include "bolt/core/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace bolt {

    namespace {

        // How a member's default is made under single precision. Under double precision it is the
        // written literal of its row: the two types are defined by different rules, and the single
        // rules are conventions unless marked DERIVED. eps is the epsilon of float, eps64 that of
        // double.
        //   same:            the literal itself: a weight, a share, a count, a model limit or a
        //                    truncation error; for a few rounding thresholds a literal below the
        //                    resolution of float (below eps: no tolerance), kept unchanged.
        //   root:            RULE sqrt(eps), about 3.45e-4: half the type's digits, a convention
        //                    supported only by the scenes that run with it.
        //   multiple:        RULE the literal times eps / eps64: the same count of units of the
        //                    last place as in double.
        //   cube_root:       RULE the literal times (eps / eps64)^(1/3): a finite-difference step
        //                    at the balance of truncation and rounding errors.
        //   smallest_normal: DERIVED the smallest normal number of the type: it keeps a divisor
        //                    off 0.
        //   plane_distance:  DERIVED the rounding bound of the distance of a point from a triangle's
        //                    plane, relative to the scene's largest coordinate (plane_distance_bound).
        //   face_distance:   DERIVED the rounding bound of the distance of a point from a region's face
        //                    plane, relative to S, the size of the coordinates the distance is computed
        //                    from (the scene's largest |coordinate|; the tolerance is owner_face_plane x S
        //                    where the triangle kind says so: face_distance_bound).
        //   parallel_normals: DERIVED the rounding bound of 1 - |m . m'| of two normals of one plane
        //                    (parallel_normals_bound).
        //   polygon_merge, polygon_collinear: DERIVED the rounding bounds of the position of a vertex of a
        //                    polygon in a face's (s, t) coordinates, as a share of the polygon's extent
        //                    (vertex_position_bound).
        //   grid:            DERIVED 2 sqrt(2 t), t the value of parallel_normals: twice the least
        //                    width its own comment demands (see plane_group_grid).
        enum class Single {
            same,
            root,
            multiple,
            cube_root,
            smallest_normal,
            plane_distance,
            face_distance,
            parallel_normals,
            polygon_merge,
            polygon_collinear,
            grid
        };

        // gamma_m = m u / (1 - m u), u = eps / 2 the unit roundoff of the type: a quantity made of m
        // operations, each rounded to nearest, has a relative error of at most gamma_m (Higham,
        // Accuracy and Stability of Numerical Algorithms, 2nd ed., 3.1).
        Real gamma(Real m, Real eps) {
            const Real mu = m * eps / 2;
            return mu / (1 - mu);
        }

        // The conditioning allowed to a triangle's normal: the normal is c / |c|, c = e1 x e2 of two
        // edges, and the error of c (of the size of gamma |e1| |e2|) is divided by |c| = |e1| |e2| sin(t):
        // it is amplified by 1 / sin(t), t the angle between the edges. 8 is 1 / sin(7.2 degrees): a
        // triangle whose smallest angle is above 7.2 degrees has its plane to within the bound; a
        // thinner one may have a distance above it and then is a plane of its own (never merged).
        constexpr Real NORMAL_CONDITIONING = 8;

        // The error of a triangle's unit normal, in norm, for conditioning k: the cross product (each
        // component two products and one subtraction, gamma_3, three components: sqrt(3) gamma_3), the
        // squared length (three products, two sums), its root and the division (gamma_7 in all):
        // k (sqrt(3) gamma_3 + gamma_7) <= k gamma_13.
        Real normal_error(Real eps) {
            return NORMAL_CONDITIONING * gamma(13, eps);
        }

        // plane_group_distance, relative to the scene's largest |coordinate| (size): a vertex p of a
        // triangle against the plane through the first vertex o of another, d = (p - o) . m. The
        // computed d differs from the exact one by at most |p - o| (normal_error + gamma_3 for the dot
        // product + gamma_1 for p - o) <= |p - o| NORMAL_CONDITIONING gamma_17, and |p - o| is at most
        // the diagonal of the cube of side 2 size, 2 sqrt(3) size. (The vertices are also rounded to
        // the type when they were given: sqrt(3) u size each, 1 % of this bound.)
        Real plane_distance_bound(Real eps) {
            return NORMAL_CONDITIONING * gamma(17, eps) * 2 * std::sqrt(Real(3));
        }

        // owner_face_plane: a vertex p against the plane of face f of a region, the signed distance
        // d = beyond(region_local(p)), relative to S the size of the coordinates (the scene's largest
        // |coordinate|; the regions lie in the cube of side 2 S, so |p - centre| <= 2 sqrt(3) S).
        //   The frame: q = p - c (gamma_1), the coordinate along a unit axis a, l = q . a (three
        //   products, two sums: gamma_3), the axis itself a normalised vector (gamma_7: three squares,
        //   two sums, the root, the division); a general region's plane gives d = n . (p - o) the same
        //   way (a unit normal, gamma_7; the dot, gamma_3; the difference, gamma_1). The last step,
        //   l - half, is a difference of two numbers whose result is the small quantity tested: exact
        //   to rounding of the result, which is below the tolerance by the size of the result, so no
        //   term. So |d_computed - d| <= |q| (gamma_1 + gamma_3 + gamma_7) <= gamma_11 |q|.
        //   The data: p, the region's centre (or a plane's point) and its half side are numbers of the
        //   type, each coordinate rounded by at most u S, so a vertex and a centre are each off by
        //   sqrt(3) u S, the half side by u S: (2 sqrt(3) + 1) u S between a triangle drawn in the
        //   face and the face as the file gives it.
        //   The bound is the sum of these worst cases, with no safety factor: each is a bound and they
        //   are added, not combined in quadrature, and the test is made against each vertex alone.
        Real face_distance_bound(Real eps) {
            const Real u = eps / 2, root3 = std::sqrt(Real(3));
            return gamma(11, eps) * 2 * root3 + (2 * root3 + 1) * u;
        }

        // The polygons of the cut (geometry/polygon.cpp: tidy, canonical) lie in a face's (s, t) coordinates,
        // each at most 1 in magnitude (S = 1). A vertex of a piece's polygon is made by clipping: a + t (b - a),
        // t = f(a) / (f(a) - f(b)), f a half-plane's value (a difference of two points, two products, a sum, the
        // quotient): at most gamma_5 S for one clip. A piece is the grid cell and the other cell's leaf cut by
        // their four sides each and by the footprint's lines: CLIPS_PER_POLYGON = 16 (4 + 4 + 8) clips at most
        // lie between a vertex and the data, and the errors of a chain add: V = 16 gamma_5 S, the absolute
        // error of a vertex position (4.8e-6 in single precision). The assumption stated: each clip line meets
        // the edge it cuts at an angle that does not amplify the quotient (not nearly parallel to it), and
        // the polygon's coordinates are a face's (s, t); a polygon in a frame of its own origin (S about E)
        // has the same bound relative to its extent.
        // The tests multiply their entry by the polygon's EXTENT E, not by S: the value below is the bound
        // at E = REFERENCE_EXTENT, the face's own side (1): a polygon smaller than the face has a tolerance
        // below its vertices' rounding, which leaves a vertex that rounding made unequal where it is
        // (an extra, harmless vertex), never removes one that is real: the failure of a tolerance too large is
        // the loss of a part (a sliver of 3.4e-4 of its own length was dropped at sqrt(eps)).
        constexpr Real CLIPS_PER_POLYGON = 16;
        constexpr Real REFERENCE_EXTENT = 1;
        Real vertex_position_bound(Real eps) {
            return CLIPS_PER_POLYGON * gamma(5, eps);
        }
        // polygon_vertex_merge and canonical_vertex_merge: two vertices that are one point differ by at most
        // 2 V in each coordinate.
        Real polygon_merge_bound(Real eps) {
            return 2 * vertex_position_bound(eps) / REFERENCE_EXTENT;
        }
        // canonical_collinear: the distance of a vertex v from the line through its neighbours a and b, of
        // three vertices that are collinear: v is off by V, the line at v by at most 2 V (the neighbours are
        // not nearer to each other than to v: the line's displacement at v is at most the sum of the
        // endpoints' errors times (1 + 2 |va| / |ab|) <= V + 2 V), and the computation of the distance
        // (a difference, two products, a sum, the division by |ab|: gamma_5 of |v - a| <= E).
        Real polygon_collinear_bound(Real eps) {
            return (3 * vertex_position_bound(eps) + gamma(5, eps)) / REFERENCE_EXTENT;
        }

        // plane_group_normal: 1 - |m . m'| for the unit normals of two triangles of one plane. The dot
        // product of two unit vectors has an error of at most gamma_3; each normal is off its exact
        // direction by an angle of at most a = normal_error, so the angle between the two is at most 2 a
        // and 1 - cos is at most (2 a)^2 / 2 = 2 a^2: 3 u at the leading term, 4e-4 of it more.
        Real parallel_normals_bound(Real eps) {
            const Real a = normal_error(eps);
            return gamma(3, eps) + 2 * a * a;
        }

        struct Entry {
            const char* name;
            Real Numerics::* member;
            // The written default under double precision.
            Real value;
            // How the default under single precision is made from it.
            Single single;
        };

        Real default_value(const Entry& e) {
            if (sizeof(Real) > sizeof(float)) {
                return e.value;
            }
            // The two epsilons are powers of two: their ratio is exact in single precision.
            const Real eps = std::numeric_limits<float>::epsilon();
            const Real eps64 = Real(1) / Real(1ULL << 52);
            switch (e.single) {
                case Single::root:
                    return std::sqrt(eps);
                case Single::multiple:
                    return e.value * (eps / eps64);
                case Single::cube_root:
                    return e.value * std::cbrt(eps / eps64);
                case Single::smallest_normal:
                    return std::numeric_limits<float>::min();
                case Single::plane_distance:
                    return plane_distance_bound(eps);
                case Single::face_distance:
                    return face_distance_bound(eps);
                case Single::parallel_normals:
                    return parallel_normals_bound(eps);
                case Single::polygon_merge:
                    return polygon_merge_bound(eps);
                case Single::polygon_collinear:
                    return polygon_collinear_bound(eps);
                case Single::grid:
                    return 2 * std::sqrt(2 * parallel_normals_bound(eps));
                case Single::same:
                    break;
            }
            return e.value;
        }

        // Every member, its written default under double precision and how the default under
        // single precision is made (what each guards: numerics.hpp).
        const Entry ENTRIES[] = {
            {"walk_cut_weight", &Numerics::walk_cut_weight, 1e-9, Single::same},
            {"builder_cut_weight", &Numerics::builder_cut_weight, 1e-4, Single::same},
            {"sharp_chain_cut_weight", &Numerics::sharp_chain_cut_weight, 1e-9, Single::same},
            {"rough_alpha_min", &Numerics::rough_alpha_min, 1e-4, Single::same},
            {"glass_chain_budget", &Numerics::glass_chain_budget, 256.0, Single::same},
            {"shading_bend_cosine", &Numerics::shading_bend_cosine, 1e-2, Single::same},
            {"shading_raise_height", &Numerics::shading_raise_height, 1e-2, Single::same},
            {"shading_raise_fraction", &Numerics::shading_raise_fraction, 0.9, Single::same},
            {"region_overlap_volume", &Numerics::region_overlap_volume, 1e-12, Single::same},
            {"region_unit_length", &Numerics::region_unit_length, 1e-12, Single::root},
            {"region_axes_orthogonal", &Numerics::region_axes_orthogonal, 1e-12, Single::root},
            {"region_corner_determinant", &Numerics::region_corner_determinant, 1e-12, Single::root},
            {"region_corner_distance", &Numerics::region_corner_distance, 1e-12, Single::root},
            // 1e-300 under double precision (out of range under single, where the smallest normal number stands).
            {"region_scale_floor", &Numerics::region_scale_floor, std::pow(Real(10), Real(-300)),
             Single::smallest_normal},
            {"region_face_area", &Numerics::region_face_area, 1e-12, Single::root},
            {"region_closure", &Numerics::region_closure, 1e-9, Single::root},
            {"face_across_distance", &Numerics::face_across_distance, 1e-12, Single::root},
            {"face_across_normal", &Numerics::face_across_normal, 1e-12, Single::root},
            {"camera_inside", &Numerics::camera_inside, 1e-12, Single::root},
            {"caustic_connect", &Numerics::caustic_connect, 1e-9, Single::root},
            {"region_tree_pad", &Numerics::region_tree_pad, 1e-9, Single::root},
            {"piece_tree_pad", &Numerics::piece_tree_pad, 1e-9, Single::root},
            {"control_cull_pad", &Numerics::control_cull_pad, 1e-9, Single::root},
            {"owner_face_plane", &Numerics::owner_face_plane, 1e-12, Single::face_distance},
            {"plane_group_distance", &Numerics::plane_group_distance, 1e-12, Single::plane_distance},
            {"plane_group_normal", &Numerics::plane_group_normal, 1e-12, Single::parallel_normals},
            {"plane_group_grid", &Numerics::plane_group_grid, 1e-4, Single::grid},
            {"surface_twice_overlap", &Numerics::surface_twice_overlap, 1e-12, Single::root},
            {"owned_sliver", &Numerics::owned_sliver, 1e-14, Single::multiple},
            {"check_squares_round", &Numerics::check_squares_round, 1e-12, Single::root},
            {"check_squares_step", &Numerics::check_squares_step, 1e-5, Single::cube_root},
            {"check_squares_measure", &Numerics::check_squares_measure, 1e-6, Single::root},
            {"check_traced_control", &Numerics::check_traced_control, 1e-9, Single::root},
            {"check_invariance", &Numerics::check_invariance, 1e-9, Single::root},
            {"check_plane_ties", &Numerics::check_plane_ties, 1e-9, Single::root},
            {"check_exact_walk", &Numerics::check_exact_walk, 1e-12, Single::root},
            {"check_ledger", &Numerics::check_ledger, 1e-12, Single::root},
            {"check_visits", &Numerics::check_visits, 1e-12, Single::root},
            {"check_visits_empty", &Numerics::check_visits_empty, 1e-12, Single::root},
            {"check_emitters", &Numerics::check_emitters, 1e-12, Single::root},
            {"check_ownership_area", &Numerics::check_ownership_area, 1e-12, Single::root},
            {"check_gltf_vertices", &Numerics::check_gltf_vertices, 1e-12, Single::root},
            {"check_texture_lookup", &Numerics::check_texture_lookup, 1e-12, Single::root},
            {"check_polyhedra_plane", &Numerics::check_polyhedra_plane, 1e-12, Single::root},
            {"check_polyhedra_area", &Numerics::check_polyhedra_area, 1e-12, Single::root},
            {"check_solid_angle_outside", &Numerics::check_solid_angle_outside, 1e-12, Single::root},
            {"check_mirror_bounds", &Numerics::check_mirror_bounds, 1e-9, Single::root},
            {"check_mirror_same_keys", &Numerics::check_mirror_same_keys, 1e-12, Single::root},
            {"check_medium_law", &Numerics::check_medium_law, 1e-5, Single::same},
            {"check_rough_reciprocity", &Numerics::check_rough_reciprocity, 1e-12, Single::root},
            {"check_rough_tables", &Numerics::check_rough_tables, 2e-3, Single::same},
            {"check_glass_law", &Numerics::check_glass_law, 1e-12, Single::root},
            {"check_shading_law", &Numerics::check_shading_law, 1e-9, Single::root},
            {"polygon_vertex_merge", &Numerics::polygon_vertex_merge, 1e-14, Single::polygon_merge},
            {"convex_touch_overlap", &Numerics::convex_touch_overlap, 1e-12, Single::root},
            {"canonical_vertex_merge", &Numerics::canonical_vertex_merge, 1e-12, Single::polygon_merge},
            {"canonical_collinear", &Numerics::canonical_collinear, 1e-12, Single::polygon_collinear},
            {"component_edge", &Numerics::component_edge, 1e-12, Single::root},
            {"slice_on_plane", &Numerics::slice_on_plane, 1e-12, Single::root},
            {"mesh_box_pad", &Numerics::mesh_box_pad, 1e-9, Single::root},
            {"shared_plane_window", &Numerics::shared_plane_window, 1e-5, Single::root},
            {"shared_normal_opposite", &Numerics::shared_normal_opposite, 1e-12, Single::root},
            {"shared_plane_gap", &Numerics::shared_plane_gap, 1e-12, Single::root},
            {"shared_part_area", &Numerics::shared_part_area, 1e-12, Single::root},
            {"exposed_part_area", &Numerics::exposed_part_area, 1e-12, Single::root},
            {"cut_meets_leaf", &Numerics::cut_meets_leaf, 1e-12, Single::root},
            {"cut_plane_parallel", &Numerics::cut_plane_parallel, 1e-9, Single::root},
            {"cut_on_contact", &Numerics::cut_on_contact, 1e-9, Single::root},
            {"cut_stretch_length", &Numerics::cut_stretch_length, 1e-9, Single::root},
            {"cut_same_line", &Numerics::cut_same_line, 1e-9, Single::root},
            {"piece_sliver", &Numerics::piece_sliver, 1e-12, Single::root},
            {"piece_polygon_sliver", &Numerics::piece_polygon_sliver, 1e-12, Single::root},
            {"entry_settle", &Numerics::entry_settle, 1e-12, Single::root},
            {"square_boundary", &Numerics::square_boundary, 1e-12, Single::root},
            {"neighbour_edge", &Numerics::neighbour_edge, 1e-12, Single::root},
            {"receiver_tree_pad", &Numerics::receiver_tree_pad, 1e-9, Single::root},
            {"landing_fragment_sliver", &Numerics::landing_fragment_sliver, 1e-12, Single::root},
            {"landing_touch_overlap", &Numerics::landing_touch_overlap, 1e-12, Single::root},
            {"check_table_sum", &Numerics::check_table_sum, 1e-12, Single::root},
            {"check_polygon_area", &Numerics::check_polygon_area, 1e-12, Single::root},
            {"check_parts_area", &Numerics::check_parts_area, 1e-12, Single::root},
            {"check_pieces_area", &Numerics::check_pieces_area, 1e-12, Single::root},
            {"check_piece_area", &Numerics::check_piece_area, 1e-12, Single::root},
            {"check_handover_columns", &Numerics::check_handover_columns, 1e-12, Single::root},
            {"check_handover_identity", &Numerics::check_handover_identity, 1e-12, Single::root},
            {"check_same_values", &Numerics::check_same_values, 1e-12, Single::root},
            {"check_face_edge_skip", &Numerics::check_face_edge_skip, 1e-9, Single::root},
            {"check_partition_side", &Numerics::check_partition_side, 1e-9, Single::root},
            {"check_cut_side_area", &Numerics::check_cut_side_area, 1e-12, Single::root},
            {"check_piece_match", &Numerics::check_piece_match, 1e-9, Single::root},
            {"check_neighbour_symmetric", &Numerics::check_neighbour_symmetric, 1e-12, Single::root},
            {"check_neighbour_perimeter", &Numerics::check_neighbour_perimeter, 1e-12, Single::root},
            {"check_start_key_tie", &Numerics::check_start_key_tie, 1e-12, Single::root},
            {"check_rows_class_mean", &Numerics::check_rows_class_mean, 3e-3, Single::same},
            {"check_rows_same_rule", &Numerics::check_rows_same_rule, 1e-12, Single::root},
            {"check_rows_position", &Numerics::check_rows_position, 1.5e-3, Single::same},
            {"strata_count_tie", &Numerics::strata_count_tie, 1e-9, Single::root},
            {"strata_plane_reach", &Numerics::strata_plane_reach, 1e-12, Single::root},
            {"solve_stop", &Numerics::solve_stop, 1e-7, Single::root},
            {"check_field_columns", &Numerics::check_field_columns, 1e-12, Single::root},
            {"check_field_moved", &Numerics::check_field_moved, 1e-12, Single::root},
            {"check_two_level", &Numerics::check_two_level, 1e-10, Single::root},
            {"check_field_ledger", &Numerics::check_field_ledger, 1e-10, Single::root},
            {"check_field_furnace", &Numerics::check_field_furnace, 1e-10, Single::root},
            {"check_field_read_same", &Numerics::check_field_read_same, 1e-12, Single::root},
            {"check_dpos_linear", &Numerics::check_dpos_linear, 1e-12, Single::root},
            {"check_legal_round", &Numerics::check_legal_round, 1e-12, Single::root},
            {"svd_orthogonal", &Numerics::svd_orthogonal, 1e-14, Single::multiple},
            {"field_key_same", &Numerics::field_key_same, 1e-12, Single::root},
            {"carry_pass_straight", &Numerics::carry_pass_straight, 1e-12, Single::root},
            {"channel_pad", &Numerics::channel_pad, 1e-9, Single::same},
            {"check_carry_ledger", &Numerics::check_carry_ledger, 1e-9, Single::root},
            {"check_operator_columns", &Numerics::check_operator_columns, 1e-12, Single::root},
            {"kept_overfill", &Numerics::kept_overfill, 1e-12, Single::root},
            {"check_lamp_ledger", &Numerics::check_lamp_ledger, 1e-9, Single::root},
            {"check_read_exact", &Numerics::check_read_exact, 1e-9, Single::root},
            {"spatial_min_cosine", &Numerics::spatial_min_cosine, 1e-7, Single::same},
            // The moment solve and the slope limiter run in the type of the build.
            {"spatial_jacobi_round", &Numerics::spatial_jacobi_round, 1e-15, Single::multiple},
            {"spatial_variance_floor", &Numerics::spatial_variance_floor, 1e-13, Single::multiple},
            {"spatial_relative_floor", &Numerics::spatial_relative_floor, 1e-10, Single::root},
            {"spatial_slope_round", &Numerics::spatial_slope_round, 1e-12, Single::multiple},
            {"pencil_distance_round", &Numerics::pencil_distance_round, 1e-9, Single::root},
            {"kept_witness_expected", &Numerics::kept_witness_expected, 20.0, Single::same},
            {"pencil_lattice_side_min", &Numerics::pencil_lattice_side_min, 8.0, Single::same},
            {"pencil_lattice_side_max", &Numerics::pencil_lattice_side_max, 192.0, Single::same},
            {"pencil_boundary_share", &Numerics::pencil_boundary_share, 0.03, Single::same},
            {"quad_split_depth", &Numerics::quad_split_depth, 2.0, Single::same},
            {"quad_points_per_piece", &Numerics::quad_points_per_piece, 4.0, Single::same},
            {"quad_k_max", &Numerics::quad_k_max, 16.0, Single::same},
            {"lamp_rule_doublings", &Numerics::lamp_rule_doublings, 30.0, Single::same},
            {"edge_depth_tolerance", &Numerics::edge_depth_tolerance, 1e-6, Single::same},
            {"edge_first_order", &Numerics::edge_first_order, 2.0, Single::same},
            {"patch_sliver_share", &Numerics::patch_sliver_share, 0.1, Single::same},
            {"gather_start_back", &Numerics::gather_start_back, 1e-4, Single::same},
            {"gather_in_face", &Numerics::gather_in_face, 1e-6, Single::same},
            {"gather_beyond_depth", &Numerics::gather_beyond_depth, 1e-3, Single::same},
            {"gather_blend_cells", &Numerics::gather_blend_cells, 3.0, Single::same},
            {"edge_normal_usable", &Numerics::edge_normal_usable, 1e-3, Single::same},
            {"edge_fit_radius", &Numerics::edge_fit_radius, 2.5, Single::same},
            {"edge_fit_spread", &Numerics::edge_fit_spread, 0.5, Single::same},
            {"edge_fit_agree", &Numerics::edge_fit_agree, 0.3, Single::same},
            {"march_singular", &Numerics::march_singular, 1e-9, Single::same},
            // 8 eps, four times the 2 eps of a dot product's rounding: 2^-49 under double precision (multiple).
            {"support_round", &Numerics::support_round, 0x1p-49, Single::multiple},
        };

        Numerics& in_force() {
            static Numerics n = default_numerics();
            return n;
        }

        std::string trimmed(const std::string& s) {
            const std::size_t a = s.find_first_not_of(" \t\r");
            if (a == std::string::npos) {
                return "";
            }
            const std::size_t b = s.find_last_not_of(" \t\r");
            return s.substr(a, b - a + 1);
        }

    }  // namespace

    const char* real_type_name() {
        return sizeof(Real) == 8 ? "fp64" : "fp32";
    }

    Numerics default_numerics() {
        Numerics n;
        for (const Entry& e : ENTRIES) {
            n.*e.member = default_value(e);
        }
        return n;
    }

    const Numerics& numerics() {
        return in_force();
    }

    void set_numerics(const Numerics& n) {
        in_force() = n;
    }

    Numerics read_numerics(const std::string& path, const Numerics& base) {
        std::ifstream in(path);
        if (!in) {
            throw std::invalid_argument("numerics: cannot read the file " + path);
        }
        Numerics n = base;
        std::string line;
        int number = 0;
        while (std::getline(in, line)) {
            ++number;
            const std::string t = trimmed(line);
            if (t.empty() || t[0] == '#') {
                continue;
            }
            const std::string where = path + " line " + std::to_string(number);
            const std::size_t eq = t.find('=');
            if (eq == std::string::npos) {
                throw std::invalid_argument("numerics: " + where + " is not of the form `name = value`");
            }
            const std::string name = trimmed(t.substr(0, eq));
            const std::string text = trimmed(t.substr(eq + 1));
            const Entry* found = nullptr;
            for (const Entry& e : ENTRIES) {
                if (name == e.name) {
                    found = &e;
                }
            }
            if (found == nullptr) {
                throw std::invalid_argument("numerics: " + where + " names `" + name +
                                            "`, which is not a numerical threshold");
            }
            std::size_t used = 0;
            Real value = 0;
            try {
                if constexpr (sizeof(Real) > sizeof(float)) {
                    value = std::stod(text, &used);
                } else {
                    value = std::stof(text, &used);
                }
            } catch (const std::exception&) {
                used = 0;
            }
            if (used == 0 || used != text.size()) {
                throw std::invalid_argument("numerics: " + where + " gives `" + name + "` the value `" + text +
                                            "`, which is not a number");
            }
            n.*found->member = value;
        }
        return n;
    }

    std::string numerics_text(const Numerics& n) {
        std::ostringstream out;
        out.precision(std::numeric_limits<Real>::max_digits10);
        for (const Entry& e : ENTRIES) {
            out << e.name << " = " << n.*e.member << "\n";
        }
        return out.str();
    }

    void numerics_from_args(int& argc, char** argv) {
        const std::string flag = "--numerics=";
        if (argc < 2 || std::string(argv[1]).rfind(flag, 0) != 0) {
            return;
        }
        set_numerics(read_numerics(std::string(argv[1]).substr(flag.size())));
        for (int k = 1; k + 1 < argc; ++k) {
            argv[k] = argv[k + 1];
        }
        argv[argc - 1] = nullptr;
        --argc;
    }

}  // namespace bolt
