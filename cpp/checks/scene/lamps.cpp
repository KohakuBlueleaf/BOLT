// Check: the lamps with no geometry and the sky (docs/implementation.md 1.3).
//  - the kit's scenes that carry them are valid (validate_lamps) and each says plainly what
//    it carries (unread_lamps), a scene with none says nothing;
//  - a lamp or a sky that is wrong is refused with the lamp named;
//  - a glTF file with KHR_lights_punctual (a point, a spot turned by a quaternion, a
//    directional) is read into the scene's lamps with the node's place and direction, and
//    the regions file's own lines give the same lamps.
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/scene/gltf.hpp"
#include "bolt/scene/lamp_rules.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    void verdict(const std::string& what, bool ok) {
        std::printf("%-70s %s\n", what.c_str(), ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }

    bool refused(const Scene& s, const std::string& part) {
        try {
            validate_lamps(s);
        } catch (const std::invalid_argument& e) {
            const bool ok = std::string(e.what()).find(part) != std::string::npos;
            if (!ok) {
                std::printf("  refusal lacks '%s': %s\n", part.c_str(), e.what());
            }
            return ok;
        }
        std::printf("  not refused: %s\n", part.c_str());
        return false;
    }

    // The bits of a Real that a binary32 holds exactly (dyadic values here).
    std::uint32_t binary32(Real v) {
        if (v == 0.0) {
            return 0;
        }
        int e = 0;
        const Real m = std::frexp(std::fabs(v), &e);
        return (v < 0.0 ? 0x80000000u : 0u) |
               (static_cast<std::uint32_t>(e + 126) << 23) |
               (static_cast<std::uint32_t>(std::ldexp(m, 24)) & 0x7FFFFF);
    }

    std::string base64(const std::string& s) {
        static const char* digits =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        for (std::size_t k = 0; k < s.size(); k += 3) {
            const std::size_t n = std::min<std::size_t>(3, s.size() - k);
            std::uint32_t v = 0;
            for (std::size_t j = 0; j < 3; ++j) {
                v = (v << 8) | (j < n ? static_cast<unsigned char>(s[k + j]) : 0u);
            }
            for (std::size_t j = 0; j < 4; ++j) {
                out += j <= n ? digits[(v >> (18 - 6 * j)) & 63] : '=';
            }
        }
        return out;
    }

    // A glTF of one floor quad, a camera and three lights on nodes.
    std::string write_scene(const std::string& dir) {
        std::string bin;
        for (const Real v : {-2.0, 0.0, -2.0, -2.0, 0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 0.0, -2.0}) {
            const std::uint32_t b = binary32(v);
            for (int k = 0; k < 4; ++k) {
                bin += static_cast<char>((b >> (8 * k)) & 0xFF);
            }
        }
        for (const int i : {0, 1, 2, 0, 2, 3}) {
            bin += static_cast<char>(i);
            bin += '\0';
        }
        const Real s = std::sqrt(0.5);
        std::ostringstream q;
        q.precision(17);
        q << "[" << -s << ",0,0," << s << "]";
        const std::string json =
            "{\"asset\":{\"version\":\"2.0\"},"
            "\"extensionsUsed\":[\"KHR_lights_punctual\"],"
            "\"extensions\":{\"KHR_lights_punctual\":{\"lights\":["
            "{\"type\":\"point\",\"color\":[1,0.5,0.25],\"intensity\":5},"
            "{\"type\":\"spot\",\"intensity\":2,\"range\":10,"
            "\"spot\":{\"innerConeAngle\":0.125,\"outerConeAngle\":0.375}},"
            "{\"type\":\"directional\",\"color\":[1,0.5,0.75],\"intensity\":3}]}},"
            "\"scene\":0,\"scenes\":[{\"nodes\":[0,1,2,3,4]}],"
            "\"nodes\":[{\"mesh\":0},{\"camera\":0,\"translation\":[0,1,4]},"
            "{\"translation\":[1,2,3],\"extensions\":{\"KHR_lights_punctual\":{\"light\":0}}},"
            "{\"translation\":[0,2,0],\"rotation\":" + q.str() +
            ",\"extensions\":{\"KHR_lights_punctual\":{\"light\":1}}},"
            "{\"extensions\":{\"KHR_lights_punctual\":{\"light\":2}}}],"
            "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.9}}],"
            "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1,"
            "\"material\":0}]}],"
            "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.5,0.5,0.5,1],"
            "\"metallicFactor\":0,\"roughnessFactor\":1}}],"
            "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":48},"
            "{\"buffer\":0,\"byteOffset\":48,\"byteLength\":12}],"
            "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":4,"
            "\"type\":\"VEC3\"},{\"bufferView\":1,\"componentType\":5123,\"count\":6,"
            "\"type\":\"SCALAR\"}],"
            "\"buffers\":[{\"byteLength\":60,\"uri\":\"data:application/octet-stream;base64," +
            base64(bin) + "\"}]}";
        const std::string path = dir + "/lamps.gltf";
        std::ofstream(path) << json;
        // The regions file: the floor's slab and, as its own lines, a second point light.
        std::ofstream(dir + "/lamps.regions")
            << "box floor -2 -0.2 -2 2 0 2\n"
               "point 0 1 0 1 1 1\n"
               "spot 0 2 0 0 -1 0 0.25 0.5 4 4 4\n"
               "directional 0 -1 0 2 2 2 0.015625\n";
        return path;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);

    // The kit's scenes.
    for (const char* name : {"point_room", "spot_room", "sun_room", "sky_room"}) {
        const Scene s = scene_by_name(name, 32, 18);
        bool ok = true;
        try {
            validate_lamps(s);
        } catch (const std::invalid_argument& e) {
            std::printf("  %s: %s\n", name, e.what());
            ok = false;
        }
        const std::string say = unread_lamps(s);
        std::printf("  %s\n", say.c_str());
        verdict(std::string(name) + ": valid and says what it carries",
                ok && say.find(std::string("scene ") + name + " carries") == 0);
    }
    verdict("a scene with no such lamp says nothing", unread_lamps(scene_by_name("room", 32, 18)).empty());
    const Scene sky = scene_by_name("sky_room", 32, 18);
    verdict("the sky map is 64 x 32 pixels of 3 values",
            sky.sky.width == 64 && sky.sky.height == 32 && sky.sky.rgb.size() == 64 * 32 * 3);

    // Wrong lamps are refused with the lamp named.
    Scene bad = scene_by_name("room", 32, 18);
    bad.points.push_back({{0, 1, 0}, {-1, 1, 1}});
    verdict("a negative intensity: the point light is named", refused(bad, "point light 0"));
    bad = scene_by_name("room", 32, 18);
    bad.spots.push_back({{0, 1, 0}, {0, -1, 0}, 0.5, 0.25, {1, 1, 1}});
    verdict("a cone with inner above outer: the spot is named", refused(bad, "spot light 0"));
    bad = scene_by_name("room", 32, 18);
    bad.directionals.push_back({{0, -2, 0}, {1, 1, 1}, 0.0});
    verdict("a direction that is not a unit vector", refused(bad, "directional light 0's direction"));
    bad = scene_by_name("room", 32, 18);
    bad.directionals.push_back({{0, -1, 0}, {1, 1, 1}, 2.0});
    verdict("an angular size beyond pi / 2", refused(bad, "angular size"));
    bad = sky;
    bad.sky.rgb.pop_back();
    verdict("a sky array of the wrong size", refused(bad, "3 x width x height"));
    bad = sky;
    bad.environment = {0.5, 0.5, 0.5};
    verdict("a sky map with a constant environment", refused(bad, "one or the other"));

    // The glTF reader and the regions file.
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("bolt_lamps_check_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const GltfScene g = load_gltf(write_scene(dir.string()), 32, 18);
    const Real tol = numerics().check_gltf_vertices;
    verdict("three lamps from the file and three from the regions file",
            g.scene.points.size() == 2 && g.scene.spots.size() == 2 && g.scene.directionals.size() == 2);
    // The regions file's lamps come first, then the file's, in node order.
    const PointLamp& p = g.scene.points[1];
    verdict("point light: the node's place, colour x intensity",
            p.position.x == 1.0 && p.position.y == 2.0 && p.position.z == 3.0 &&
                p.intensity.x == 5.0 && p.intensity.y == 2.5 && p.intensity.z == 1.25);
    const SpotLamp& sp = g.scene.spots[1];
    verdict("spot light: place, axis along the node's -Z turned by the quaternion, the cone",
            sp.position.y == 2.0 && std::fabs(sp.axis.x) <= tol && std::fabs(sp.axis.y + 1.0) <= tol &&
                std::fabs(sp.axis.z) <= tol && sp.inner_angle == 0.125 && sp.outer_angle == 0.375 &&
                sp.intensity.x == 2.0);
    const DirectionalLamp& d = g.scene.directionals[1];
    verdict("directional light: direction -Z, irradiance colour x intensity",
            d.direction.x == 0.0 && d.direction.y == 0.0 && d.direction.z == -1.0 &&
                d.irradiance.y == 1.5 && d.irradiance.z == 2.25 && d.half_angle == 0.0);
    verdict("the regions file's own lines",
            g.scene.points[0].position.y == 1.0 && g.scene.spots[0].outer_angle == 0.5 &&
                g.scene.directionals[0].half_angle == 0.015625 &&
                g.scene.directionals[0].irradiance.x == 2.0);
    verdict("the load report names the lamps and the range not used",
            g.report.find("spot light read") != std::string::npos &&
                g.report.find("range read, not used") != std::string::npos);

    std::filesystem::remove_all(dir);
    return failures == 0 ? 0 : 1;
}
