#include "bolt/core/numerics.hpp"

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
        };

        // Every member and its value at the 64-bit type (what each guards:
        // numerics.hpp).
        const Entry ENTRIES[] = {
            {"walk_cut_weight", &Numerics::walk_cut_weight, 1e-9},
            {"sharp_chain_cut_weight", &Numerics::sharp_chain_cut_weight, 1e-9},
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
            {"check_polyhedra_plane", &Numerics::check_polyhedra_plane, 1e-12},
            {"check_polyhedra_area", &Numerics::check_polyhedra_area, 1e-12},
            {"check_solid_angle_outside", &Numerics::check_solid_angle_outside, 1e-12},
            {"check_mirror_bounds", &Numerics::check_mirror_bounds, 1e-9},
            {"check_mirror_same_keys", &Numerics::check_mirror_same_keys, 1e-12},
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

    Numerics default_numerics() {
        const Real ratio = std::numeric_limits<Real>::epsilon() / EPSILON_64;
        Numerics n;
        for (const Entry& e : ENTRIES) {
            n.*e.member = e.value_64 * ratio;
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
