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

        // The machine epsilon of the 64-bit IEEE type, which the values below are given
        // for: a default is its value times eps(Real) / this.
        constexpr Real EPSILON_64 = 0x1p-52;

        struct Entry {
            const char* name;
            Real Numerics::* member;
            // The value at the 64-bit type.
            Real value_64;
            NumericKind kind;
            // A step's power p of c (1 for the other kinds, unused).
            Real power;
        };

        // Every member and its value at the 64-bit type (what each guards:
        // numerics.hpp).
        const Entry ENTRIES[] = {
            {"walk_cut_weight", &Numerics::walk_cut_weight, 1e-9,
             NumericKind::TRUNCATION, 1.0},
            {"sharp_chain_cut_weight", &Numerics::sharp_chain_cut_weight, 1e-9,
             NumericKind::TRUNCATION, 1.0},
            {"region_unit_length", &Numerics::region_unit_length, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"region_axes_orthogonal", &Numerics::region_axes_orthogonal, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"region_corner_determinant", &Numerics::region_corner_determinant, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"region_corner_distance", &Numerics::region_corner_distance, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"region_scale_floor", &Numerics::region_scale_floor, 1e-300,
             NumericKind::ROUNDING, 1.0},
            {"region_face_area", &Numerics::region_face_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"region_closure", &Numerics::region_closure, 1e-9, NumericKind::ROUNDING,
             1.0},
            {"face_across_distance", &Numerics::face_across_distance, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"face_across_normal", &Numerics::face_across_normal, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"camera_inside", &Numerics::camera_inside, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"caustic_connect", &Numerics::caustic_connect, 1e-9, NumericKind::ROUNDING,
             1.0},
            {"region_tree_pad", &Numerics::region_tree_pad, 1e-9, NumericKind::ROUNDING,
             1.0},
            {"piece_tree_pad", &Numerics::piece_tree_pad, 1e-9, NumericKind::ROUNDING,
             1.0},
            {"control_cull_pad", &Numerics::control_cull_pad, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"owner_face_plane", &Numerics::owner_face_plane, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"plane_group_distance", &Numerics::plane_group_distance, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"plane_group_normal", &Numerics::plane_group_normal, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"plane_group_grid", &Numerics::plane_group_grid, 1e-4, NumericKind::STEP,
             0.5},
            {"surface_twice_overlap", &Numerics::surface_twice_overlap, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"owned_sliver", &Numerics::owned_sliver, 1e-14, NumericKind::ROUNDING,
             1.0},
            {"check_squares_round", &Numerics::check_squares_round, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_squares_step", &Numerics::check_squares_step, 1e-5,
             NumericKind::STEP, 1.0 / 3.0},
            {"check_squares_measure", &Numerics::check_squares_measure, 1e-6,
             NumericKind::ROUNDING, 1.0},
            {"check_traced_control", &Numerics::check_traced_control, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"check_invariance", &Numerics::check_invariance, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"check_plane_ties", &Numerics::check_plane_ties, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"check_exact_walk", &Numerics::check_exact_walk, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_ledger", &Numerics::check_ledger, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"check_visits", &Numerics::check_visits, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"check_visits_empty", &Numerics::check_visits_empty, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_emitters", &Numerics::check_emitters, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"check_ownership_area", &Numerics::check_ownership_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_gltf_vertices", &Numerics::check_gltf_vertices, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_polyhedra_plane", &Numerics::check_polyhedra_plane, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_polyhedra_area", &Numerics::check_polyhedra_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_solid_angle_outside", &Numerics::check_solid_angle_outside, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_mirror_bounds", &Numerics::check_mirror_bounds, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"check_mirror_same_keys", &Numerics::check_mirror_same_keys, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"polygon_vertex_merge", &Numerics::polygon_vertex_merge, 1e-14,
             NumericKind::ROUNDING, 1.0},
            {"convex_touch_overlap", &Numerics::convex_touch_overlap, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"canonical_vertex_merge", &Numerics::canonical_vertex_merge, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"canonical_collinear", &Numerics::canonical_collinear, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"component_edge", &Numerics::component_edge, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"slice_on_plane", &Numerics::slice_on_plane, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"mesh_box_pad", &Numerics::mesh_box_pad, 1e-9, NumericKind::ROUNDING, 1.0},
            {"shared_plane_window", &Numerics::shared_plane_window, 1e-5,
             NumericKind::ROUNDING, 1.0},
            {"shared_normal_opposite", &Numerics::shared_normal_opposite, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"shared_plane_gap", &Numerics::shared_plane_gap, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"shared_part_area", &Numerics::shared_part_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"exposed_part_area", &Numerics::exposed_part_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"cut_meets_leaf", &Numerics::cut_meets_leaf, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"cut_plane_parallel", &Numerics::cut_plane_parallel, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"cut_on_contact", &Numerics::cut_on_contact, 1e-9, NumericKind::ROUNDING,
             1.0},
            {"cut_stretch_length", &Numerics::cut_stretch_length, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"cut_same_line", &Numerics::cut_same_line, 1e-9, NumericKind::ROUNDING,
             1.0},
            {"piece_sliver", &Numerics::piece_sliver, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"piece_polygon_sliver", &Numerics::piece_polygon_sliver, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"entry_settle", &Numerics::entry_settle, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"square_boundary", &Numerics::square_boundary, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"handover_touch_overlap", &Numerics::handover_touch_overlap, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"neighbour_edge", &Numerics::neighbour_edge, 1e-12, NumericKind::ROUNDING,
             1.0},
            {"receiver_tree_pad", &Numerics::receiver_tree_pad, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"landing_fragment_sliver", &Numerics::landing_fragment_sliver, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"landing_touch_overlap", &Numerics::landing_touch_overlap, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_table_sum", &Numerics::check_table_sum, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_polygon_area", &Numerics::check_polygon_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_parts_area", &Numerics::check_parts_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_pieces_area", &Numerics::check_pieces_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_piece_area", &Numerics::check_piece_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_handover_columns", &Numerics::check_handover_columns, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_handover_identity", &Numerics::check_handover_identity, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_same_values", &Numerics::check_same_values, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_face_edge_skip", &Numerics::check_face_edge_skip, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"check_partition_side", &Numerics::check_partition_side, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"check_cut_side_area", &Numerics::check_cut_side_area, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_piece_match", &Numerics::check_piece_match, 1e-9,
             NumericKind::ROUNDING, 1.0},
            {"check_neighbour_symmetric", &Numerics::check_neighbour_symmetric, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_neighbour_perimeter", &Numerics::check_neighbour_perimeter, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_start_key_tie", &Numerics::check_start_key_tie, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"check_rows_class_mean", &Numerics::check_rows_class_mean, 3e-3,
             NumericKind::TRUNCATION, 1.0},
            {"check_rows_same_rule", &Numerics::check_rows_same_rule, 1e-12,
             NumericKind::ROUNDING, 1.0},
            {"solve_stop", &Numerics::solve_stop, 1e-12, NumericKind::ROUNDING, 1.0},
            {"check_field_columns", &Numerics::check_field_columns, 1e-12, NumericKind::ROUNDING, 1.0},
            {"check_field_moved", &Numerics::check_field_moved, 1e-12, NumericKind::ROUNDING, 1.0},
            {"check_two_level", &Numerics::check_two_level, 1e-10, NumericKind::ROUNDING, 1.0},
            {"check_field_ledger", &Numerics::check_field_ledger, 1e-10, NumericKind::ROUNDING, 1.0},
            {"check_field_furnace", &Numerics::check_field_furnace, 1e-10, NumericKind::ROUNDING, 1.0},
            {"check_field_read_same", &Numerics::check_field_read_same, 1e-12, NumericKind::ROUNDING, 1.0},
            {"check_dpos_linear", &Numerics::check_dpos_linear, 1e-12,
             NumericKind::ROUNDING, 1.0},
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

    Real default_for(Real value_64, NumericKind kind, Real power) {
        const Real eps = std::numeric_limits<Real>::epsilon();
        const Real c = eps / EPSILON_64;
        switch (kind) {
            case NumericKind::ROUNDING:
                return std::min(value_64 * c, std::max(value_64, std::sqrt(eps)));
            case NumericKind::STEP:
                return value_64 * std::pow(c, power);
            case NumericKind::TRUNCATION:
                break;
        }
        return value_64;
    }

    Numerics default_numerics() {
        Numerics n;
        for (const Entry& e : ENTRIES) {
            n.*e.member = default_for(e.value_64, e.kind, e.power);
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
