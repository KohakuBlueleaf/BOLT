// Check: the glTF reader fills the opacity and the clear coat of a Material (docs/implementation.md
// 13.5, 13.6) and refuses by name what it cannot hold.
//  - a file with a default material, a MASK material (cutoff, base alpha, a base colour texture
//    with an alpha channel), a BLEND material and two clear coats (factors, textures) is read
//    field by field; what the file leaves out is the default (opaque, factor 1, cutoff .5,
//    no coat);
//  - an unknown alphaMode, a clear coat's normal texture, a clear coat texture on TEXCOORD_1
//    and an alpha factor beyond 1 are refused with the fault named;
//  - validate_materials refuses the numbers out of range and a texture the scene lacks;
//    unread_materials names the materials a stage that does not read them would drop.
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
#include "bolt/scene/material_rules.hpp"
#include "bolt/scene/scenes.hpp"
#include "png_encoder.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    void verdict(const std::string& what, bool ok) {
        std::printf("%-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }

    std::uint32_t binary32(Real v) {
        if (v == 0.0) {
            return 0;
        }
        int e = 0;
        const Real m = std::frexp(std::fabs(v), &e);
        return (v < 0.0 ? 0x80000000u : 0u) | (static_cast<std::uint32_t>(e + 126) << 23) |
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

    // A glTF of one quad (with TEXCOORD_0), a 2 x 2 RGBA texture and one node a material
    // given by the JSON text of `materials` (a list of objects).
    std::string write(const std::string& dir, const std::string& name, const std::string& materials,
                      int count, Vec3 tangent = {1.0, 0.0, 0.0}, Real tangent_w = 1.0) {
        std::string bin;
        for (const Real v : {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0}) {
            const std::uint32_t b = binary32(v);
            for (int k = 0; k < 4; ++k) {
                bin += static_cast<char>((b >> (8 * k)) & 0xFF);
            }
        }
        for (const int i : {0, 1, 2, 0, 2, 3}) {
            bin += static_cast<char>(i);
            bin += '\0';
        }
        for (const Real v : {0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0}) {
            const std::uint32_t b = binary32(v);
            for (int k = 0; k < 4; ++k) {
                bin += static_cast<char>((b >> (8 * k)) & 0xFF);
            }
        }
        const std::vector<std::uint8_t> pix = {10,  20,  30,  0,   200, 100, 50,  64,
                                               90,  80,  70,  128, 255, 255, 255, 255};
        for (int k = 0; k < 4; ++k) {  // TANGENT (1, 0, 0, 1)
            for (const Real v : {tangent.x, tangent.y, tangent.z, tangent_w}) {
                const std::uint32_t b = binary32(v);
                for (int q = 0; q < 4; ++q) {
                    bin += static_cast<char>((b >> (8 * q)) & 0xFF);
                }
            }
        }
        for (int k = 0; k < 4; ++k) {  // NORMAL (0, 0, 1)
            for (const Real v : {0.0, 0.0, 1.0}) {
                const std::uint32_t b = binary32(v);
                for (int q = 0; q < 4; ++q) {
                    bin += static_cast<char>((b >> (8 * q)) & 0xFF);
                }
            }
        }
        std::string meshes, nodes, roots;
        for (int k = 0; k < count; ++k) {
            meshes += std::string(k > 0 ? "," : "") +
                      "{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"TEXCOORD_0\":2,\"TANGENT\":3,"
                      "\"NORMAL\":4},"
                      "\"indices\":1,\"material\":" + std::to_string(k) + "}]}";
            nodes += std::string(k > 0 ? "," : "") + "{\"mesh\":" + std::to_string(k) + "}";
            roots += std::string(k > 0 ? "," : "") + std::to_string(k);
        }
        const std::string json =
            "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[" + roots +
            "]}],\"nodes\":[" + nodes + "],\"meshes\":[" + meshes + "],\"materials\":[" + materials +
            "],\"textures\":[{\"source\":0}],\"images\":[{\"uri\":\"data:image/png;base64," +
            base64(bolt_check::png(2, 2, 6, 4, pix)) +
            "\"}],\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":48},"
            "{\"buffer\":0,\"byteOffset\":48,\"byteLength\":12},"
            "{\"buffer\":0,\"byteOffset\":60,\"byteLength\":32},"
            "{\"buffer\":0,\"byteOffset\":92,\"byteLength\":64},"
            "{\"buffer\":0,\"byteOffset\":156,\"byteLength\":48}],"
            "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},"
            "{\"bufferView\":1,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"},"
            "{\"bufferView\":2,\"componentType\":5126,\"count\":4,\"type\":\"VEC2\"},"
            "{\"bufferView\":3,\"componentType\":5126,\"count\":4,\"type\":\"VEC4\"},"
            "{\"bufferView\":4,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"}],"
            "\"buffers\":[{\"byteLength\":204,\"uri\":\"data:application/octet-stream;base64," +
            base64(bin) + "\"}]}";
        const std::string path = dir + "/" + name + ".gltf";
        std::ofstream(path) << json;
        std::ofstream(dir + "/" + name + ".regions")
            << "box all -1 -1 -1 2 2 2\ncamera 0 1 4 0 0 0 40\n";
        return path;
    }

    std::string base(const std::string& extra, const std::string& colour = "[0.5,0.5,0.5,1]") {
        return "\"pbrMetallicRoughness\":{\"baseColorFactor\":" + colour +
               ",\"metallicFactor\":0,\"roughnessFactor\":1}" + extra;
    }

    bool refused(const std::string& path, const std::string& part) {
        try {
            (void)load_gltf(path, 32, 18);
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

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("bolt_gltf_materials_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);

    // The round trip: five materials.
    const std::string coat_ext =
        ",\"extensions\":{\"KHR_materials_clearcoat\":{\"clearcoatFactor\":0.5,"
        "\"clearcoatRoughnessFactor\":0.25,\"clearcoatTexture\":{\"index\":0},"
        "\"clearcoatRoughnessTexture\":{\"index\":0}}}";
    const std::string materials =
        "{" + base("") + "}," +
        "{" + base(",\"alphaMode\":\"MASK\",\"alphaCutoff\":0.25", "[0.5,0.5,0.5,0.75]")
            .replace(base(",\"alphaMode\":\"MASK\",\"alphaCutoff\":0.25", "[0.5,0.5,0.5,0.75]").find("\"metallicFactor\""), 0, "\"baseColorTexture\":{\"index\":0},") +
        "}," +
        "{" + base(",\"alphaMode\":\"BLEND\"", "[0.5,0.5,0.5,0.5]") + "}," +
        "{" + base(coat_ext) + "}," +
        "{" + base(",\"extensions\":{\"KHR_materials_clearcoat\":{}}") + "}," +
        "{" + base(",\"normalTexture\":{\"index\":0,\"scale\":0.5}") + "}";
    const GltfScene g = load_gltf(write(dir.string(), "round", materials, 6), 32, 18);
    const auto& m = g.scene.materials;
    verdict("six materials", m.size() == 6);
    verdict("a default material: opaque, factor 1, cutoff .5, no coat",
            m[0].opacity.mode == AlphaMode::OPAQUE && m[0].opacity.factor == 1.0 &&
                m[0].opacity.cutoff == 0.5 && m[0].opacity.texture == -1 && !m[0].coat.present());
    verdict("MASK: mode, cutoff .25, base alpha .75, the base texture's alpha channel",
            m[1].opacity.mode == AlphaMode::MASK && m[1].opacity.cutoff == 0.25 &&
                m[1].opacity.factor == 0.75 && m[1].opacity.texture == m[1].base_texture &&
                m[1].base_texture >= 0 && g.scene.textures[0].image.channels == 4);
    verdict("BLEND: mode, factor .5, no texture",
            m[2].opacity.mode == AlphaMode::BLEND && m[2].opacity.factor == 0.5 &&
                m[2].opacity.texture == -1 && m[2].opacity.partial());
    verdict("a clear coat: factor .5, roughness .25, both textures",
            m[3].coat.present() && m[3].coat.factor == 0.5 && m[3].coat.roughness == 0.25 &&
                m[3].coat.factor_texture >= 0 && m[3].coat.roughness_texture >= 0);
    verdict("an empty clear coat extension is no coat",
            !m[4].coat.present() && m[4].coat.factor == 0.0 && m[4].coat.roughness == 0.0);

    verdict("a normal map: the texture and the scale .5",
            m[5].normal.present() && m[5].normal.scale == 0.5 && m[5].normal.texture >= 0 &&
                !m[0].normal.present() && m[0].normal.scale == 1.0);
    // The file's corner normals and tangents are in every triangle (NORMAL (0,0,1), TANGENT
    // (1,0,0) with w 1).
    bool corners_ok = !g.scene.triangles.empty();
    for (const Triangle& t : g.scene.triangles) {
        corners_ok = corners_ok && t.smooth() && t.has_tangent() && t.normal[1].z == 1.0 &&
                     t.tangent[0].x == 1.0 && t.tangent_w[2] == 1.0;
    }
    verdict("corner normals and tangents (xyz, w) in the triangles", corners_ok);

    // The refusals, by name.
    verdict("an unknown alphaMode",
            refused(write(dir.string(), "r1", "{" + base(",\"alphaMode\":\"FOO\"") + "}", 1),
                    "alphaMode FOO"));
    verdict("a clear coat's normal texture",
            refused(write(dir.string(), "r2",
                          "{" + base(",\"extensions\":{\"KHR_materials_clearcoat\":{\"clearcoatFactor\":1,"
                                     "\"clearcoatNormalTexture\":{\"index\":0}}}") + "}", 1),
                    "clearcoatNormalTexture"));
    verdict("a clear coat texture on TEXCOORD_1",
            refused(write(dir.string(), "r3",
                          "{" + base(",\"extensions\":{\"KHR_materials_clearcoat\":{\"clearcoatFactor\":1,"
                                     "\"clearcoatTexture\":{\"index\":0,\"texCoord\":1}}}") + "}", 1),
                    "clearcoatTexture with texCoord 1"));
    verdict("a base alpha factor beyond 1",
            refused(write(dir.string(), "r4", "{" + base(",\"alphaMode\":\"BLEND\"", "[0.5,0.5,0.5,1.5]") + "}", 1),
                    "alpha factor"));
    verdict("a clear coat roughness beyond 1",
            refused(write(dir.string(), "r5",
                          "{" + base(",\"extensions\":{\"KHR_materials_clearcoat\":{\"clearcoatFactor\":1,"
                                     "\"clearcoatRoughnessFactor\":2}}") + "}", 1),
                    "clear coat roughness"));

    verdict("a tangent that is not a unit vector",
            refused(write(dir.string(), "t1", "{" + base("") + "}", 1, {2.0, 0.0, 0.0}), "TANGENT"));
    verdict("a tangent with w 0.5",
            refused(write(dir.string(), "t2", "{" + base("") + "}", 1, {1.0, 0.0, 0.0}, 0.5), "TANGENT"));
    verdict("a tangent parallel to its normal",
            refused(write(dir.string(), "t3", "{" + base("") + "}", 1, {0.0, 0.0, 1.0}), "TANGENT"));
    verdict("a normal texture on TEXCOORD_1",
            refused(write(dir.string(), "r6", "{" + base(",\"normalTexture\":{\"index\":0,\"texCoord\":1}") + "}", 1),
                    "normalTexture with texCoord 1"));
    // The scene's rules.
    Scene s = scene_by_name("room", 32, 18);
    auto bad = [&](auto edit, const std::string& part) {
        Scene t = s;
        edit(t.materials[0]);
        try {
            validate_materials(t);
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).find(part) != std::string::npos;
        }
        return false;
    };
    verdict("validate: a cutoff of 2", bad([](Material& x) { x.opacity.cutoff = 2.0; }, "alpha cutoff"));
    verdict("validate: a coat factor of -1", bad([](Material& x) { x.coat.factor = -1.0; }, "clear coat factor"));
    verdict("validate: a normal scale that is not a number",
            bad([](Material& x) { x.normal.scale = std::nan(""); }, "normal scale"));
    verdict("validate: a normal texture the scene lacks",
            bad([](Material& x) { x.normal.texture = 4; }, "texture the scene does not have"));
    verdict("validate: a texture the scene lacks",
            bad([](Material& x) { x.coat.factor_texture = 3; }, "texture the scene does not have"));
    verdict("validate: the scenes of the kit pass", [] {
        for (const char* n : {"opacity_leaf", "opacity_pane", "coat_ball", "tex_base", "room"}) {
            validate_materials(scene_by_name(n, 32, 18));
        }
        return true;
    }());

    // The sentence for a stage that does not read them.
    const Scene leaf = scene_by_name("opacity_leaf", 32, 18), coat = scene_by_name("coat_ball", 32, 18);
    const std::string say_leaf = unread_materials(leaf, false, false, false);
    const std::string say_coat = unread_materials(coat, false, false, false);
    std::printf("  %s\n  %s\n", say_leaf.c_str(), say_coat.c_str());
    verdict("unread_materials names the alpha mode and the coat",
            say_leaf.find("alpha mode MASK or BLEND") != std::string::npos &&
                say_coat.find("a clear coat") != std::string::npos);
    verdict("a stage that reads them is not refused",
            unread_materials(leaf, true, true, true).empty() && unread_materials(coat, true, true, true).empty());
    verdict("a scene with neither says nothing", unread_materials(scene_by_name("room", 32, 18), false, false, false).empty());

    std::filesystem::remove_all(dir);
    (void)argc;
    (void)argv;
    return failures == 0 ? 0 : 1;
}
