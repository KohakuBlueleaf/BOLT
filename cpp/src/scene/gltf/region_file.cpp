#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/scene/gltf.hpp"
#include "bolt/scene/regions.hpp"

namespace bolt {

    namespace {

        [[noreturn]] void fail(int line, const std::string& what) {
            throw std::invalid_argument("regions file, line " + std::to_string(line) +
                                        ": " + what);
        }

        Vec3 vec3(std::istringstream& in, int line, const char* what) {
            Vec3 v;
            if (!(in >> v.x >> v.y >> v.z)) {
                fail(line, std::string("expected three numbers for ") + what);
            }
            return v;
        }

    }  // namespace

    RegionFile read_region_file(const std::string& path) {
        std::ifstream in(path);
        if (!in) {
            throw std::invalid_argument("regions file: cannot open " + path);
        }
        RegionFile out;
        std::set<std::string> names;
        std::string text;
        int line = 0;
        std::string name;
        std::vector<RegionPlane> faces;
        std::size_t faces_expected = 0;
        while (std::getline(in, text)) {
            ++line;
            const std::size_t first = text.find_first_not_of(" \t\r");
            if (first == std::string::npos || text[first] == '#') {
                continue;
            }
            std::istringstream ls(text);
            std::string word;
            ls >> word;
            if (word == "face") {
                if (faces_expected == 0) {
                    fail(line, "a face outside a polyhedron");
                }
                RegionPlane p;
                p.normal = vec3(ls, line, "the normal");
                p.point = vec3(ls, line, "the point");
                p.u = vec3(ls, line, "u");
                faces.push_back(p);
                if (faces.size() == faces_expected) {
                    try {
                        out.regions.push_back(make_region(name, faces));
                    } catch (const std::invalid_argument& e) {
                        fail(line, std::string("polyhedron ") + name + ": " + e.what());
                    }
                    faces.clear();
                    faces_expected = 0;
                }
                continue;
            }
            if (faces_expected != 0) {
                fail(line, "the polyhedron " + name + " lacks faces");
            }
            if (word == "box" || word == "obox" || word == "polyhedron") {
                if (!(ls >> name)) {
                    fail(line, "a region needs a name");
                }
                if (!names.insert(name).second) {
                    fail(line, "the region name " + name + " is used twice");
                }
            }
            if (word == "box") {
                const Vec3 lo = vec3(ls, line, "the lower corner");
                const Vec3 hi = vec3(ls, line, "the upper corner");
                if (!(hi.x > lo.x && hi.y > lo.y && hi.z > lo.z)) {
                    fail(line, "box " + name + " has no volume");
                }
                out.regions.push_back({name, 0.5 * (lo + hi),
                                       {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0},
                                        Vec3{0.0, 0.0, 1.0}},
                                       0.5 * (hi - lo)});
            } else if (word == "obox") {
                const Vec3 c = vec3(ls, line, "the centre");
                std::array<Vec3, 3> axis;
                for (Vec3& a : axis) {
                    a = vec3(ls, line, "an axis");
                }
                const Vec3 h = vec3(ls, line, "the half-extents");
                const Real unit = numerics().region_unit_length;
                const Real orth = numerics().region_axes_orthogonal;
                for (int a = 0; a < 3; ++a) {
                    if (std::fabs(length(axis[a]) - 1.0) > unit ||
                        std::fabs(dot(axis[a], axis[(a + 1) % 3])) > orth) {
                        fail(line, "the axes of " + name + " are not orthonormal");
                    }
                }
                if (!(h.x > 0.0 && h.y > 0.0 && h.z > 0.0)) {
                    fail(line, "obox " + name + " has no volume");
                }
                out.regions.push_back({name, c, axis, h});
            } else if (word == "polyhedron") {
                long f = 0;
                if (!(ls >> f) || f < 4) {
                    fail(line, "a polyhedron needs a face count of at least 4");
                }
                faces_expected = static_cast<std::size_t>(f);
            } else if (word == "camera") {
                out.eye = vec3(ls, line, "the eye");
                out.target = vec3(ls, line, "the target");
                if (!(ls >> out.fov_y_degrees) || !(out.fov_y_degrees > 0.0) ||
                    !(out.fov_y_degrees < 180.0)) {
                    fail(line, "the camera's field of view must lie in (0, 180)");
                }
                out.has_camera = true;
            } else if (word == "point") {
                const Vec3 at = vec3(ls, line, "the place"), i = vec3(ls, line, "the intensity");
                out.points.push_back({at, i});
            } else if (word == "spot") {
                SpotLamp l;
                l.position = vec3(ls, line, "the place");
                l.axis = vec3(ls, line, "the axis");
                if (!(ls >> l.inner_angle >> l.outer_angle)) {
                    fail(line, "a spot needs its inner and outer angles");
                }
                l.intensity = vec3(ls, line, "the intensity");
                out.spots.push_back(l);
            } else if (word == "directional") {
                DirectionalLamp l;
                l.direction = vec3(ls, line, "the direction");
                l.irradiance = vec3(ls, line, "the irradiance");
                ls >> l.half_angle;
                out.directionals.push_back(l);
            } else if (word == "environment") {
                out.environment = vec3(ls, line, "the environment");
            } else if (word == "material") {
                MaterialOverride o;
                if (!(ls >> o.material >> o.key)) {
                    fail(line, "material needs a name and a key");
                }
                Real v;
                while (ls >> v) {
                    o.values.push_back(v);
                }
                const std::size_t want = (o.key == "base_colour" || o.key == "emissive")
                                             ? 3
                                             : (o.key == "metallic" || o.key == "roughness")
                                                   ? 1
                                                   : 0;
                if (want == 0 || o.values.size() != want) {
                    fail(line, "material key " + o.key +
                                   " is unknown or has the wrong number of values");
                }
                out.overrides.push_back(o);
            } else {
                fail(line, "unknown word " + word);
            }
        }
        if (faces_expected != 0) {
            fail(line, "the polyhedron " + name + " lacks faces");
        }
        return out;
    }

}  // namespace bolt
