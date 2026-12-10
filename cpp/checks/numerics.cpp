// Check: the real type and the numerical thresholds are adjustable
// (docs/implementation.md 0.1).
// (1) Every member's default follows its kind from its documented value v at the 64-bit
//     type (the table below, values and kinds as written; c = eps(Real) / eps(64-bit)):
//     rounding v c but not above max(v, sqrt(eps(Real))), step v c^p with its own
//     power p, truncation v; every member is listed. At the 64-bit type every default
//     is v.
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
        // rounding, truncation, or step with its power ("step 1/3").
        const char* kind;
    };

    // The documented values at the 64-bit type (docs: numerics.hpp says what each
    // guards).
    const Documented DOCUMENTED[] = {
        {"walk_cut_weight", "1e-9", "truncation"},
        {"sharp_chain_cut_weight", "1e-9", "truncation"},
        {"region_unit_length", "1e-12", "rounding"},
        {"region_axes_orthogonal", "1e-12", "rounding"},
        {"region_corner_determinant", "1e-12", "rounding"},
        {"region_corner_distance", "1e-12", "rounding"},
        {"region_scale_floor", "1e-300", "rounding"},
        {"region_face_area", "1e-12", "rounding"},
        {"region_closure", "1e-9", "rounding"},
        {"face_across_distance", "1e-12", "rounding"},
        {"face_across_normal", "1e-12", "rounding"},
        {"camera_inside", "1e-12", "rounding"},
        {"caustic_connect", "1e-9", "rounding"},
        {"region_tree_pad", "1e-9", "rounding"},
        {"piece_tree_pad", "1e-9", "rounding"},
        {"control_cull_pad", "1e-9", "rounding"},
        {"owner_face_plane", "1e-12", "rounding"},
        {"plane_group_distance", "1e-12", "rounding"},
        {"plane_group_normal", "1e-12", "rounding"},
        {"plane_group_grid", "1e-4", "step 1/2"},
        {"surface_twice_overlap", "1e-12", "rounding"},
        {"owned_sliver", "1e-14", "rounding"},
        {"check_squares_round", "1e-12", "rounding"},
        {"check_squares_step", "1e-5", "step 1/3"},
        {"check_squares_measure", "1e-6", "rounding"},
        {"check_traced_control", "1e-9", "rounding"},
        {"check_invariance", "1e-9", "rounding"},
        {"check_plane_ties", "1e-9", "rounding"},
        {"check_exact_walk", "1e-12", "rounding"},
        {"check_ledger", "1e-12", "rounding"},
        {"check_visits", "1e-12", "rounding"},
        {"check_visits_empty", "1e-12", "rounding"},
        {"check_emitters", "1e-12", "rounding"},
        {"check_ownership_area", "1e-12", "rounding"},
        {"check_gltf_vertices", "1e-12", "rounding"},
        {"check_polyhedra_plane", "1e-12", "rounding"},
        {"check_polyhedra_area", "1e-12", "rounding"},
        {"check_solid_angle_outside", "1e-12", "rounding"},
        {"check_mirror_bounds", "1e-9", "rounding"},
        {"check_mirror_same_keys", "1e-12", "rounding"},
        {"polygon_vertex_merge", "1e-14", "rounding"},
        {"convex_touch_overlap", "1e-12", "rounding"},
        {"canonical_vertex_merge", "1e-12", "rounding"},
        {"canonical_collinear", "1e-12", "rounding"},
        {"component_edge", "1e-12", "rounding"},
        {"slice_on_plane", "1e-12", "rounding"},
        {"mesh_box_pad", "1e-9", "rounding"},
        {"shared_plane_window", "1e-5", "rounding"},
        {"shared_normal_opposite", "1e-12", "rounding"},
        {"shared_plane_gap", "1e-12", "rounding"},
        {"shared_part_area", "1e-12", "rounding"},
        {"exposed_part_area", "1e-12", "rounding"},
        {"cut_meets_leaf", "1e-12", "rounding"},
        {"cut_plane_parallel", "1e-9", "rounding"},
        {"cut_on_contact", "1e-9", "rounding"},
        {"cut_stretch_length", "1e-9", "rounding"},
        {"cut_same_line", "1e-9", "rounding"},
        {"piece_sliver", "1e-12", "rounding"},
        {"piece_polygon_sliver", "1e-12", "rounding"},
        {"entry_settle", "1e-12", "rounding"},
        {"square_boundary", "1e-12", "rounding"},
        {"handover_touch_overlap", "1e-12", "rounding"},
        {"neighbour_edge", "1e-12", "rounding"},
        {"receiver_tree_pad", "1e-9", "rounding"},
        {"landing_fragment_sliver", "1e-12", "rounding"},
        {"landing_touch_overlap", "1e-12", "rounding"},
        {"check_table_sum", "1e-12", "rounding"},
        {"check_polygon_area", "1e-12", "rounding"},
        {"check_parts_area", "1e-12", "rounding"},
        {"check_pieces_area", "1e-12", "rounding"},
        {"check_piece_area", "1e-12", "rounding"},
        {"check_handover_columns", "1e-12", "rounding"},
        {"check_handover_identity", "1e-12", "rounding"},
        {"check_same_values", "1e-12", "rounding"},
        {"check_face_edge_skip", "1e-9", "rounding"},
        {"check_partition_side", "1e-9", "rounding"},
        {"check_cut_side_area", "1e-12", "rounding"},
        {"check_piece_match", "1e-9", "rounding"},
        {"check_neighbour_symmetric", "1e-12", "rounding"},
        {"check_neighbour_perimeter", "1e-12", "rounding"},
        {"check_start_key_tie", "1e-12", "rounding"},
        {"check_rows_class_mean", "3e-3", "truncation"},
        {"check_rows_same_rule", "1e-12", "rounding"},
        {"solve_stop", "1e-12", "rounding"},
        {"check_field_columns", "1e-12", "rounding"},
        {"check_field_moved", "1e-12", "rounding"},
        {"check_two_level", "1e-10", "rounding"},
        {"check_field_ledger", "1e-10", "rounding"},
        {"check_field_furnace", "1e-10", "rounding"},
        {"check_field_read_same", "1e-12", "rounding"},
        {"check_dpos_linear", "1e-12", "rounding"},
    };

    // The folders and files of this line's modules, programs and checks.
    const char* DIRS[] = {
        "src/core",      "include/bolt/core",      "src/io",    "include/bolt/io",
        "src/scene",     "include/bolt/scene",     "src/cells", "include/bolt/cells",
        "src/interface", "include/bolt/interface", "src/empty", "include/bolt/empty",
        "src/field",     "include/bolt/field",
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
        "src/read/control.cpp",
        "src/read/estimator.cpp",
        "src/read/particles.cpp",
        "src/read/world.cpp",
        "include/bolt/read/control.hpp",
        "include/bolt/read/estimator.hpp",
        "include/bolt/read/particles.hpp",
        "include/bolt/read/world.hpp",
        "include/bolt/read/sum.hpp",
        "apps/render_control.cpp",
        "apps/render_traced.cpp",
        "apps/render_reference.cpp",
        "apps/interface_dump.cpp",
        "apps/empty_table.cpp",
        "apps/scale_counts.cpp",
        "checks/configs.hpp",
        "checks/empty_table.cpp",
        "checks/geometry_polygons.cpp",
        "checks/interface_parts.cpp",
        "checks/core_squares.cpp",
        "checks/direct_forms.cpp",
        "checks/emitters.cpp",
        "checks/environment.cpp",
        "checks/furnace.cpp",
        "checks/invariance.cpp",
        "checks/mirrors.cpp",
        "checks/ownership.cpp",
        "checks/particles_ledger.cpp",
        "checks/particle_visits.cpp",
        "checks/plane_ties.cpp",
        "checks/polyhedra.cpp",
        "checks/region_index.cpp",
        "checks/scene_build.cpp",
        "checks/sharp_contained.cpp",
        "checks/solid_angle.cpp",
        "checks/traced_control.cpp",
        "checks/walk_cut.cpp",
        "checks/caustic.cpp",
        "apps/render_reference_caustic.cpp",
        "src/read/caustic.cpp",
        "include/bolt/read/caustic.hpp",
        "checks/numerics.cpp",
        "src/read/field_read.cpp",
        "include/bolt/read/field_read.hpp",
        "src/solve/coarse.cpp",
        "src/solve/truth.cpp",
        "include/bolt/solve/coarse.hpp",
        "include/bolt/solve/truth.hpp",
        "apps/field_build.cpp",
        "apps/solve_field.cpp",
        "apps/field_truth.cpp",
        "apps/render_field.cpp",
        "checks/field_form.cpp",
        "checks/field_solve.cpp",
        "checks/field_read.cpp",
        "checks/lamp_end.cpp",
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
        const Real eps = std::numeric_limits<Real>::epsilon();
        const Real c =
            eps / static_cast<Real>(std::stod("2.220446049250313080847e-16"));
        long wrong = 0, listed = 0, rounding = 0, step = 0, truncation = 0;
        for (const Documented& d : DOCUMENTED) {
            // The member's default by its kind (rule 0.1), read back by its name from
            // numerics_text.
            const Real v = static_cast<Real>(std::stod(d.value));
            const std::string kind = d.kind;
            Real expected = v;
            if (kind == "rounding") {
                ++rounding;
                expected = std::min(v * c, std::max(v, std::sqrt(eps)));
            } else if (kind.rfind("step ", 0) == 0) {
                ++step;
                const std::string pw = kind.substr(5);
                const std::size_t slash = pw.find('/');
                const Real power =
                    slash == std::string::npos
                        ? static_cast<Real>(std::stod(pw))
                        : static_cast<Real>(std::stod(pw.substr(0, slash))) /
                              static_cast<Real>(std::stod(pw.substr(slash + 1)));
                expected = v * std::pow(c, power);
            } else if (kind == "truncation") {
                ++truncation;
            } else {
                ++wrong;
                std::printf("  %s: unknown kind %s\n", d.name, d.kind);
            }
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
                        std::printf("  %s: default %.17g, documented %s, %s\n", d.name,
                                    got, d.value, d.kind);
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
            "(1) %ld members, %ld documented (rounding %ld, step %ld, truncation %ld), "
            "%ld listed in numerics_text, %ld defaults differ from their kind's "
            "formula "
            "(the real type has %d mantissa bits)  %s\n",
            members, documented, rounding, step, truncation, listed, wrong,
            std::numeric_limits<Real>::digits, ok ? "ok" : "FAIL");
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
