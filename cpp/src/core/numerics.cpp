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

        struct Entry {
            const char* name;
            Real Numerics::* member;
            // The written default, under every type.
            Real value;
        };

        // Every member and its written default (what each guards: numerics.hpp).
        const Entry ENTRIES[] = {
            {"walk_cut_weight", &Numerics::walk_cut_weight, 1e-9},
            {"builder_cut_weight", &Numerics::builder_cut_weight, 1e-4},
            {"sharp_chain_cut_weight", &Numerics::sharp_chain_cut_weight, 1e-9},
            {"rough_alpha_min", &Numerics::rough_alpha_min, 1e-4},
            {"glass_chain_budget", &Numerics::glass_chain_budget, 256.0},
            {"shading_bend_cosine", &Numerics::shading_bend_cosine, 1e-2},
            {"shading_raise_height", &Numerics::shading_raise_height, 1e-2},
            {"shading_raise_fraction", &Numerics::shading_raise_fraction, 0.9},
            {"region_overlap_volume", &Numerics::region_overlap_volume, 1e-12},
            {"region_unit_length", &Numerics::region_unit_length, 1e-12},
            {"region_axes_orthogonal", &Numerics::region_axes_orthogonal, 1e-12},
            {"region_corner_determinant", &Numerics::region_corner_determinant, 1e-12},
            {"region_corner_distance", &Numerics::region_corner_distance, 1e-12},
            {"region_scale_floor", &Numerics::region_scale_floor, 1e-300},
            {"region_face_area", &Numerics::region_face_area, 1e-12},
            {"region_closure", &Numerics::region_closure, 1e-9},
            {"face_across_distance", &Numerics::face_across_distance, 1e-12},
            {"face_across_normal", &Numerics::face_across_normal, 1e-12},
            {"camera_inside", &Numerics::camera_inside, 1e-12},
            {"caustic_connect", &Numerics::caustic_connect, 1e-9},
            {"region_tree_pad", &Numerics::region_tree_pad, 1e-9},
            {"piece_tree_pad", &Numerics::piece_tree_pad, 1e-9},
            {"control_cull_pad", &Numerics::control_cull_pad, 1e-9},
            {"owner_face_plane", &Numerics::owner_face_plane, 1e-12},
            {"plane_group_distance", &Numerics::plane_group_distance, 1e-12},
            {"plane_group_normal", &Numerics::plane_group_normal, 1e-12},
            {"plane_group_grid", &Numerics::plane_group_grid, 1e-4},
            {"surface_twice_overlap", &Numerics::surface_twice_overlap, 1e-12},
            {"owned_sliver", &Numerics::owned_sliver, 1e-14},
            {"check_squares_round", &Numerics::check_squares_round, 1e-12},
            {"check_squares_step", &Numerics::check_squares_step, 1e-5},
            {"check_squares_measure", &Numerics::check_squares_measure, 1e-6},
            {"check_traced_control", &Numerics::check_traced_control, 1e-9},
            {"check_invariance", &Numerics::check_invariance, 1e-9},
            {"check_plane_ties", &Numerics::check_plane_ties, 1e-9},
            {"check_exact_walk", &Numerics::check_exact_walk, 1e-12},
            {"check_ledger", &Numerics::check_ledger, 1e-12},
            {"check_visits", &Numerics::check_visits, 1e-12},
            {"check_visits_empty", &Numerics::check_visits_empty, 1e-12},
            {"check_emitters", &Numerics::check_emitters, 1e-12},
            {"check_ownership_area", &Numerics::check_ownership_area, 1e-12},
            {"check_gltf_vertices", &Numerics::check_gltf_vertices, 1e-12},
            {"check_texture_lookup", &Numerics::check_texture_lookup, 1e-12},
            {"check_polyhedra_plane", &Numerics::check_polyhedra_plane, 1e-12},
            {"check_polyhedra_area", &Numerics::check_polyhedra_area, 1e-12},
            {"check_solid_angle_outside", &Numerics::check_solid_angle_outside, 1e-12},
            {"check_mirror_bounds", &Numerics::check_mirror_bounds, 1e-9},
            {"check_mirror_same_keys", &Numerics::check_mirror_same_keys, 1e-12},
            {"check_medium_law", &Numerics::check_medium_law, 1e-5},
            {"check_rough_reciprocity", &Numerics::check_rough_reciprocity, 1e-12},
            {"check_rough_tables", &Numerics::check_rough_tables, 2e-3},
            {"check_glass_law", &Numerics::check_glass_law, 1e-12},
            {"check_shading_law", &Numerics::check_shading_law, 1e-9},
            {"polygon_vertex_merge", &Numerics::polygon_vertex_merge, 1e-14},
            {"convex_touch_overlap", &Numerics::convex_touch_overlap, 1e-12},
            {"canonical_vertex_merge", &Numerics::canonical_vertex_merge, 1e-12},
            {"canonical_collinear", &Numerics::canonical_collinear, 1e-12},
            {"component_edge", &Numerics::component_edge, 1e-12},
            {"slice_on_plane", &Numerics::slice_on_plane, 1e-12},
            {"mesh_box_pad", &Numerics::mesh_box_pad, 1e-9},
            {"shared_plane_window", &Numerics::shared_plane_window, 1e-5},
            {"shared_normal_opposite", &Numerics::shared_normal_opposite, 1e-12},
            {"shared_plane_gap", &Numerics::shared_plane_gap, 1e-12},
            {"shared_part_area", &Numerics::shared_part_area, 1e-12},
            {"exposed_part_area", &Numerics::exposed_part_area, 1e-12},
            {"cut_meets_leaf", &Numerics::cut_meets_leaf, 1e-12},
            {"cut_plane_parallel", &Numerics::cut_plane_parallel, 1e-9},
            {"cut_on_contact", &Numerics::cut_on_contact, 1e-9},
            {"cut_stretch_length", &Numerics::cut_stretch_length, 1e-9},
            {"cut_same_line", &Numerics::cut_same_line, 1e-9},
            {"piece_sliver", &Numerics::piece_sliver, 1e-12},
            {"piece_polygon_sliver", &Numerics::piece_polygon_sliver, 1e-12},
            {"entry_settle", &Numerics::entry_settle, 1e-12},
            {"square_boundary", &Numerics::square_boundary, 1e-12},
            {"neighbour_edge", &Numerics::neighbour_edge, 1e-12},
            {"receiver_tree_pad", &Numerics::receiver_tree_pad, 1e-9},
            {"landing_fragment_sliver", &Numerics::landing_fragment_sliver, 1e-12},
            {"landing_touch_overlap", &Numerics::landing_touch_overlap, 1e-12},
            {"check_table_sum", &Numerics::check_table_sum, 1e-12},
            {"check_polygon_area", &Numerics::check_polygon_area, 1e-12},
            {"check_parts_area", &Numerics::check_parts_area, 1e-12},
            {"check_pieces_area", &Numerics::check_pieces_area, 1e-12},
            {"check_piece_area", &Numerics::check_piece_area, 1e-12},
            {"check_handover_columns", &Numerics::check_handover_columns, 1e-12},
            {"check_handover_identity", &Numerics::check_handover_identity, 1e-12},
            {"check_same_values", &Numerics::check_same_values, 1e-12},
            {"check_face_edge_skip", &Numerics::check_face_edge_skip, 1e-9},
            {"check_partition_side", &Numerics::check_partition_side, 1e-9},
            {"check_cut_side_area", &Numerics::check_cut_side_area, 1e-12},
            {"check_piece_match", &Numerics::check_piece_match, 1e-9},
            {"check_neighbour_symmetric", &Numerics::check_neighbour_symmetric, 1e-12},
            {"check_neighbour_perimeter", &Numerics::check_neighbour_perimeter, 1e-12},
            {"check_start_key_tie", &Numerics::check_start_key_tie, 1e-12},
            {"check_rows_class_mean", &Numerics::check_rows_class_mean, 3e-3},
            {"check_rows_same_rule", &Numerics::check_rows_same_rule, 1e-12},
            {"check_rows_position", &Numerics::check_rows_position, 1.5e-3},
            {"strata_count_tie", &Numerics::strata_count_tie, 1e-9},
            {"strata_plane_reach", &Numerics::strata_plane_reach, 1e-12},
            {"solve_stop", &Numerics::solve_stop, 1e-7},
            {"check_field_columns", &Numerics::check_field_columns, 1e-12},
            {"check_field_moved", &Numerics::check_field_moved, 1e-12},
            {"check_two_level", &Numerics::check_two_level, 1e-10},
            {"check_field_ledger", &Numerics::check_field_ledger, 1e-10},
            {"check_field_furnace", &Numerics::check_field_furnace, 1e-10},
            {"check_field_read_same", &Numerics::check_field_read_same, 1e-12},
            {"check_dpos_linear", &Numerics::check_dpos_linear, 1e-12},
            {"check_legal_round", &Numerics::check_legal_round, 1e-12},
            {"svd_orthogonal", &Numerics::svd_orthogonal, 1e-14},
            {"field_key_same", &Numerics::field_key_same, 1e-12},
            {"carry_pass_straight", &Numerics::carry_pass_straight, 1e-12},
            {"channel_pad", &Numerics::channel_pad, 1e-9},
            {"check_carry_ledger", &Numerics::check_carry_ledger, 1e-9},
            {"check_operator_columns", &Numerics::check_operator_columns, 1e-12},
            {"kept_overfill", &Numerics::kept_overfill, 1e-12},
            {"check_lamp_ledger", &Numerics::check_lamp_ledger, 1e-9},
            {"check_read_exact", &Numerics::check_read_exact, 1e-9},
            {"pencil_distance_round", &Numerics::pencil_distance_round, 1e-9},
            {"kept_witness_expected", &Numerics::kept_witness_expected, 20.0},
            {"pencil_lattice_side_min", &Numerics::pencil_lattice_side_min, 8.0},
            {"pencil_lattice_side_max", &Numerics::pencil_lattice_side_max, 192.0},
            {"pencil_boundary_share", &Numerics::pencil_boundary_share, 0.03},
            {"quad_split_depth", &Numerics::quad_split_depth, 2.0},
            {"quad_points_per_piece", &Numerics::quad_points_per_piece, 4.0},
            {"quad_k_max", &Numerics::quad_k_max, 16.0},
            {"lamp_rule_doublings", &Numerics::lamp_rule_doublings, 30.0},
            {"edge_depth_tolerance", &Numerics::edge_depth_tolerance, 1e-6},
            {"edge_first_order", &Numerics::edge_first_order, 2.0},
            {"patch_sliver_share", &Numerics::patch_sliver_share, 0.1},
            {"gather_start_back", &Numerics::gather_start_back, 1e-4},
            {"gather_in_face", &Numerics::gather_in_face, 1e-6},
            {"gather_beyond_depth", &Numerics::gather_beyond_depth, 1e-3},
            {"gather_blend_cells", &Numerics::gather_blend_cells, 3.0},
            {"edge_normal_usable", &Numerics::edge_normal_usable, 1e-3},
            {"edge_fit_radius", &Numerics::edge_fit_radius, 2.5},
            {"edge_fit_spread", &Numerics::edge_fit_spread, 0.5},
            {"edge_fit_agree", &Numerics::edge_fit_agree, 0.3},
            {"march_singular", &Numerics::march_singular, 1e-9},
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
            n.*e.member = e.value;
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
                throw std::invalid_argument("numerics: " + where +
                                            " is not of the form `name = value`");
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
                value = static_cast<Real>(std::stold(text, &used));
            } catch (const std::exception&) {
                used = 0;
            }
            if (used == 0 || used != text.size()) {
                throw std::invalid_argument("numerics: " + where + " gives `" + name +
                                            "` the value `" + text +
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
