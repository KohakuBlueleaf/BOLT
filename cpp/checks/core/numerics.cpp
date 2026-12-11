// Check: the real type and the numerical thresholds are adjustable
// (docs/implementation.md 0.1).
// (1) Every member's default is its written value (the table below), under every type:
//     nothing is rescaled; every member is listed.
// (2) A file sets a member and the program reports it: read_numerics, --numerics=FILE
//     taken off argv, numerics_text; an unknown name and a value that is not a number
//     are refused in words.
// (3) A grep over the files of the scene, cells, ray-side read, core, io and region
//     modules, their programs and checks: no word naming a floating type outside
//     core/real.hpp, and no floating literal with an exponent of -5 or smaller outside
//     src/core/numerics.cpp (comments and strings are not code). The two exemptions:
//     real.hpp is where the type is named; numerics.cpp holds the one table of values.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"

using namespace bolt;

namespace {

    struct Documented {
        const char* name;
        const char* value;
    };

    // The written defaults (docs: numerics.hpp says what each
    // guards).
    const Documented DOCUMENTED[] = {
        {"walk_cut_weight", "1e-9"},
        {"sharp_chain_cut_weight", "1e-9"},
        {"rough_alpha_min", "1e-4"},
        {"region_unit_length", "1e-12"},
        {"region_axes_orthogonal", "1e-12"},
        {"region_corner_determinant", "1e-12"},
        {"region_corner_distance", "1e-12"},
        {"region_scale_floor", "1e-300"},
        {"region_face_area", "1e-12"},
        {"region_closure", "1e-9"},
        {"face_across_distance", "1e-12"},
        {"face_across_normal", "1e-12"},
        {"camera_inside", "1e-12"},
        {"caustic_connect", "1e-9"},
        {"region_tree_pad", "1e-9"},
        {"piece_tree_pad", "1e-9"},
        {"control_cull_pad", "1e-9"},
        {"owner_face_plane", "1e-12"},
        {"plane_group_distance", "1e-12"},
        {"plane_group_normal", "1e-12"},
        {"plane_group_grid", "1e-4"},
        {"surface_twice_overlap", "1e-12"},
        {"owned_sliver", "1e-14"},
        {"check_squares_round", "1e-12"},
        {"check_squares_step", "1e-5"},
        {"check_squares_measure", "1e-6"},
        {"check_traced_control", "1e-9"},
        {"check_invariance", "1e-9"},
        {"check_plane_ties", "1e-9"},
        {"check_exact_walk", "1e-12"},
        {"check_ledger", "1e-12"},
        {"check_visits", "1e-12"},
        {"check_visits_empty", "1e-12"},
        {"check_emitters", "1e-12"},
        {"check_ownership_area", "1e-12"},
        {"check_gltf_vertices", "1e-12"},
        {"check_texture_lookup", "1e-12"},
        {"check_polyhedra_plane", "1e-12"},
        {"check_polyhedra_area", "1e-12"},
        {"check_solid_angle_outside", "1e-12"},
        {"check_mirror_bounds", "1e-9"},
        {"check_mirror_same_keys", "1e-12"},
        {"check_medium_law", "1e-5"},
        {"check_rough_reciprocity", "1e-12"},
        {"check_rough_tables", "2e-3"},
        {"check_glass_law", "1e-12"},
        {"check_shading_law", "1e-9"},
        {"polygon_vertex_merge", "1e-14"},
        {"convex_touch_overlap", "1e-12"},
        {"canonical_vertex_merge", "1e-12"},
        {"canonical_collinear", "1e-12"},
        {"component_edge", "1e-12"},
        {"slice_on_plane", "1e-12"},
        {"mesh_box_pad", "1e-9"},
        {"shared_plane_window", "1e-5"},
        {"shared_normal_opposite", "1e-12"},
        {"shared_plane_gap", "1e-12"},
        {"shared_part_area", "1e-12"},
        {"exposed_part_area", "1e-12"},
        {"cut_meets_leaf", "1e-12"},
        {"cut_plane_parallel", "1e-9"},
        {"cut_on_contact", "1e-9"},
        {"cut_stretch_length", "1e-9"},
        {"cut_same_line", "1e-9"},
        {"piece_sliver", "1e-12"},
        {"piece_polygon_sliver", "1e-12"},
        {"entry_settle", "1e-12"},
        {"square_boundary", "1e-12"},
        {"handover_touch_overlap", "1e-12"},
        {"neighbour_edge", "1e-12"},
        {"receiver_tree_pad", "1e-9"},
        {"landing_fragment_sliver", "1e-12"},
        {"landing_touch_overlap", "1e-12"},
        {"check_table_sum", "1e-12"},
        {"check_polygon_area", "1e-12"},
        {"check_parts_area", "1e-12"},
        {"check_pieces_area", "1e-12"},
        {"check_piece_area", "1e-12"},
        {"check_handover_columns", "1e-12"},
        {"check_handover_identity", "1e-12"},
        {"check_same_values", "1e-12"},
        {"check_face_edge_skip", "1e-9"},
        {"check_partition_side", "1e-9"},
        {"check_cut_side_area", "1e-12"},
        {"check_piece_match", "1e-9"},
        {"check_neighbour_symmetric", "1e-12"},
        {"check_neighbour_perimeter", "1e-12"},
        {"check_start_key_tie", "1e-12"},
        {"check_rows_class_mean", "3e-3"},
        {"check_rows_same_rule", "1e-12"},
        {"check_rows_position", "1.5e-3"},
        {"strata_count_tie", "1e-9"},
        {"strata_plane_reach", "1e-12"},
        {"solve_stop", "1e-12"},
        {"check_field_columns", "1e-12"},
        {"check_field_moved", "1e-12"},
        {"check_two_level", "1e-10"},
        {"check_field_ledger", "1e-10"},
        {"check_field_furnace", "1e-10"},
        {"check_field_read_same", "1e-12"},
        {"check_dpos_linear", "1e-12"},
        {"check_legal_round", "1e-12"},
        {"svd_orthogonal", "1e-14"},
        {"field_key_same", "1e-12"},
        {"carry_pass_straight", "1e-12"},
        {"check_carry_ledger", "1e-9"},
        {"check_operator_columns", "1e-12"},
        {"kept_overfill", "1e-12"},
        {"check_lamp_ledger", "1e-9"},
        {"check_read_exact", "1e-9"},
        {"pencil_distance_round", "1e-9"},
        {"kept_witness_expected", "20"},
    };

    // The folders and files of this line's modules, programs and checks.
    const char* DIRS[] = {
        "src/core",      "include/bolt/core",      "src/io",    "include/bolt/io",
        "src/scene",     "include/bolt/scene",     "src/frontend/triangles", "include/bolt/frontend/triangles",
        "src/backend/interface", "include/bolt/backend/interface", "src/backend/empty", "include/bolt/backend/empty",
        "src/backend/read",   "include/bolt/backend/read",
        "src/earlier/field",     "include/bolt/earlier/field",
    };
    const char* FILES[] = {
        "src/geometry/region.cpp",
        "src/geometry/region_index.cpp",
        "include/bolt/geometry/region.hpp",
        "include/bolt/geometry/region_index.hpp",
        "src/geometry/polygon.cpp",
        "src/geometry/slice.cpp",
        "include/bolt/geometry/polygon.hpp",
        "include/bolt/geometry/slice.hpp",
        "src/earlier/read/control.cpp",
        "src/earlier/read/estimator.cpp",
        "src/earlier/read/particles.cpp",
        "src/earlier/read/world.cpp",
        "include/bolt/earlier/read/control.hpp",
        "include/bolt/earlier/read/estimator.hpp",
        "include/bolt/earlier/read/particles.hpp",
        "include/bolt/earlier/read/world.hpp",
        "include/bolt/earlier/read/sum.hpp",
        "apps/earlier/read/render_control.cpp",
        "apps/earlier/read/render_traced.cpp",
        "apps/earlier/read/render_reference.cpp",
        "apps/backend/interface/interface_dump.cpp",
        "apps/backend/empty/empty_table.cpp",
        "apps/backend/empty/scale_counts.cpp",
        "checks/common/configs.hpp",
        "checks/backend/empty/empty_table.cpp",
        "checks/geometry/geometry_polygons.cpp",
        "checks/backend/interface/interface_bookkeeping.cpp",
        "checks/backend/interface/interface_rigid_motion.cpp",
        "checks/backend/interface/interface_cut_lines.cpp",
        "checks/backend/interface/interface_box_by_planes.cpp",
        "checks/backend/interface/interface_leaves.cpp",
        "checks/backend/interface/interface_checks.hpp",
        "checks/core/core_squares.cpp",
        "checks/earlier/read/direct_forms.cpp",
        "checks/frontend/triangles/emitters.cpp",
        "checks/earlier/read/environment.cpp",
        "checks/earlier/read/furnace.cpp",
        "checks/earlier/read/invariance.cpp",
        "checks/earlier/read/mirrors.cpp",
        "checks/frontend/triangles/ownership.cpp",
        "checks/earlier/read/particles_ledger.cpp",
        "checks/earlier/read/particle_visits.cpp",
        "checks/earlier/read/plane_ties.cpp",
        "checks/backend/interface/polyhedra.cpp",
        "checks/geometry/region_index.cpp",
        "checks/scene/scene_build.cpp",
        "checks/frontend/triangles/solid_angle.cpp",
        "checks/earlier/read/traced_control.cpp",
        "checks/earlier/read/walk_cut.cpp",
        "checks/earlier/read/caustic.cpp",
        "apps/earlier/read/render_reference_caustic.cpp",
        "src/earlier/read/caustic.cpp",
        "include/bolt/earlier/read/caustic.hpp",
        "checks/core/numerics.cpp",
        "src/earlier/read/field_read.cpp",
        "include/bolt/earlier/read/field_read.hpp",
        "src/earlier/solve/coarse.cpp",
        "src/earlier/solve/truth.cpp",
        "include/bolt/earlier/solve/coarse.hpp",
        "include/bolt/earlier/solve/truth.hpp",
        "apps/earlier/field/field_build.cpp",
        "apps/earlier/solve/solve_field.cpp",
        "apps/earlier/solve/field_truth.cpp",
        "apps/earlier/solve/render_field.cpp",
        "checks/earlier/field/field_form.cpp",
        "checks/earlier/solve/field_solve.cpp",
        "checks/earlier/solve/field_read.cpp",
        "checks/earlier/solve/lamp_end.cpp",
        "apps/render_unified.cpp",
        "checks/readout.cpp",
    };

    // The text of a source file with its comments, strings and characters blanked.
    std::string code_only(const std::string& s) {
        std::string out = s;
        enum { CODE, LINE, BLOCK, STRING, CHAR } state = CODE;
        for (std::size_t i = 0; i < s.size(); ++i) {
            const char c = s[i], n = i + 1 < s.size() ? s[i + 1] : '\0';
            switch (state) {
                case CODE:
                    if (c == '/' && n == '/') {
                        state = LINE;
                    } else if (c == '/' && n == '*') {
                        state = BLOCK;
                    } else if (c == '"') {
                        state = STRING;
                    } else if (c == '\'' && !(i > 0 && std::isxdigit(s[i - 1]))) {
                        state = CHAR;
                    }
                    if (state != CODE) {
                        out[i] = ' ';
                    }
                    break;
                case LINE:
                    if (c == '\n') {
                        state = CODE;
                    } else {
                        out[i] = ' ';
                    }
                    break;
                case BLOCK:
                    out[i] = c == '\n' ? '\n' : ' ';
                    if (c == '*' && n == '/') {
                        out[i + 1] = ' ';
                        ++i;
                        state = CODE;
                    }
                    break;
                case STRING:
                case CHAR:
                    out[i] = ' ';
                    if (c == '\\') {
                        out[i + 1] = ' ';
                        ++i;
                    } else if ((state == STRING && c == '"') ||
                               (state == CHAR && c == '\'')) {
                        state = CODE;
                    }
                    break;
            }
        }
        return out;
    }

    bool defaults() {
        const Numerics n = default_numerics();
        const std::string text = numerics_text(n);
        long wrong = 0, listed = 0;
        for (const Documented& d : DOCUMENTED) {
            // The member's default is its written value, read back by its name from
            // numerics_text.
            const Real expected = static_cast<Real>(std::stod(d.value));
            const std::string line = std::string(d.name) + " = ";
            listed += text.find(line) != std::string::npos;
            std::istringstream lines(text);
            std::string l;
            while (std::getline(lines, l)) {
                if (l.rfind(line, 0) == 0) {
                    std::istringstream v(l.substr(line.size()));
                    std::string word;
                    v >> word;
                    const auto got = std::stod(word);
                    if (static_cast<Real>(got) != expected) {
                        ++wrong;
                        std::printf("  %s: default %.17g, written %s\n", d.name, got,
                                    d.value);
                    }
                }
            }
        }
        const long members =
            static_cast<long>(std::count(text.begin(), text.end(), '\n'));
        const long documented =
            static_cast<long>(sizeof(DOCUMENTED) / sizeof(DOCUMENTED[0]));
        const bool ok = wrong == 0 && listed == documented && members == documented;
        std::printf(
            "(1) %ld members, %ld documented, %ld listed in numerics_text, %ld defaults "
            "differ from their written value (the real type has %d mantissa bits)  %s\n",
            members, documented, listed, wrong, std::numeric_limits<Real>::digits,
            ok ? "ok" : "FAIL");
        return ok;
    }

    bool refused(const std::string& content, const char* what) {
        const std::string file = "refused.numerics";
        {
            std::ofstream out(file);
            out << content;
        }
        bool ok = false;
        try {
            read_numerics(file);
        } catch (const std::invalid_argument& e) {
            ok = true;
            std::printf("    %s refused: %s\n", what, e.what());
        }
        std::filesystem::remove(file);
        return ok;
    }

    bool loading() {
        const std::string file = "set.numerics";
        {
            std::ofstream out(file);
            out << "# a comment\n\nwalk_cut_weight = 0.001\n  check_ledger=0.25  \n";
        }
        const Numerics n = read_numerics(file);
        bool ok = n.walk_cut_weight == static_cast<Real>(std::stod("0.001")) &&
                  n.check_ledger == static_cast<Real>(std::stod("0.25")) &&
                  n.owned_sliver == default_numerics().owned_sliver;
        // The program's own argument: taken off argv and put in force.
        std::string a0 = "program", a1 = "--numerics=" + file, a2 = "next";
        char* argv[] = {a0.data(), a1.data(), a2.data(), nullptr};
        int argc = 3;
        const Numerics before = numerics();
        numerics_from_args(argc, argv);
        ok = ok && argc == 2 && std::string(argv[1]) == "next" &&
             numerics().walk_cut_weight == n.walk_cut_weight &&
             numerics_text().find("walk_cut_weight = 0.001") != std::string::npos;
        std::printf(
            "(2) a file sets walk_cut_weight = %.17g and check_ledger = %.17g; "
            "--numerics= taken off argv (argc %d); numerics_text reports it  %s\n",
            numerics().walk_cut_weight, numerics().check_ledger, argc,
            ok ? "ok" : "FAIL");
        set_numerics(before);
        std::filesystem::remove(file);
        const bool r1 = refused("walk_cut_wieght = 1\n", "an unknown name");
        const bool r2 =
            refused("walk_cut_weight = small\n", "a value that is not a number");
        const bool r3 = refused("walk_cut_weight 0.5\n", "a line with no '='");
        return ok && r1 && r2 && r3;
    }

    bool grep() {
        namespace fs = std::filesystem;
        const fs::path root = BOLT_SOURCE_DIR;
        std::vector<fs::path> files;
        for (const char* d : DIRS) {
            for (const auto& e : fs::recursive_directory_iterator(root / d)) {
                if (e.is_regular_file()) {
                    files.push_back(e.path());
                }
            }
        }
        for (const char* f : FILES) {
            files.push_back(root / f);
        }
        const std::regex type_word("\\b(double|float)\\b");
        // A decimal literal with an exponent of -5 or smaller, or a hexadecimal one
        // with a binary exponent (always a fraction written by its exponent).
        const std::regex small(
            "(\\b[0-9]+\\.?[0-9]*|\\.[0-9]+)[eE]-0*([5-9]|[1-9][0-9]+)\\b|"
            "\\b0[xX][0-9a-fA-F.]+[pP]-[0-9]+");
        long words = 0, literals = 0;
        for (const fs::path& p : files) {
            const std::string rel = fs::relative(p, root).generic_string();
            std::ifstream in(p);
            std::stringstream ss;
            ss << in.rdbuf();
            const std::string code = code_only(ss.str());
            std::istringstream lines(code);
            std::string line;
            int number = 0;
            while (std::getline(lines, line)) {
                ++number;
                if (rel != "include/bolt/core/real.hpp" &&
                    std::regex_search(line, type_word)) {
                    ++words;
                    std::printf("  %s:%d names a floating type\n", rel.c_str(), number);
                }
                if (rel != "src/core/numerics.cpp" && std::regex_search(line, small)) {
                    ++literals;
                    std::printf("  %s:%d holds a small floating literal\n", rel.c_str(),
                                number);
                }
            }
        }
        const bool ok = files.size() > 40 && words == 0 && literals == 0;
        std::printf(
            "(3) %zu files: words naming a floating type %ld, small literals %ld "
            "(exempt: core/real.hpp, src/core/numerics.cpp)  %s\n",
            files.size(), words, literals, ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const bool a = defaults();
    const bool b = loading();
    const bool c = grep();
    return a && b && c ? 0 : 1;
}
