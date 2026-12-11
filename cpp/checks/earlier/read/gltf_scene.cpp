// Check: a glTF scene the check writes itself (a floor quad, a closed box, a lamp quad,
// a camera; two materials of Lambert factors and an emissive one; a node tree with a
// rotation and translations; indices of unsigned byte and short) is read, as .gltf with
// a .bin, as .gltf with a data URI and as .glb, into the scene built by hand: the
// triangles, materials, regions and camera equal, and the picture of render_reference
// (the traced estimator, 4 samples) equal to the bit. A turn by a quaternion of a
// quarter gives the hand-built vertices to rounding. What the repository cannot hold is
// refused by name, and an applied override is reported.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/world.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/scene/gltf.hpp"
#include "bolt/scene/scenes.hpp"
#include "../../scene/png_encoder.hpp"

using namespace bolt;

namespace {

    constexpr int WIDTH = 32, HEIGHT = 18, SAMPLES = 4;
    constexpr Real YFOV = 0.9;

    // The bits of a Real that a binary32 holds exactly (the check's values are dyadic).
    std::uint32_t binary32(Real v) {
        if (v == 0.0) {
            return 0;
        }
        int e = 0;
        const Real m = std::frexp(std::fabs(v), &e);
        const std::uint32_t mantissa = static_cast<std::uint32_t>(std::ldexp(m, 24));
        return (v < 0.0 ? 0x80000000u : 0u) | (static_cast<std::uint32_t>(e + 126) << 23) |
               (mantissa & 0x7FFFFF);
    }

    void put(std::string& out, std::uint32_t v, int bytes) {
        for (int k = 0; k < bytes; ++k) {
            out += static_cast<char>((v >> (8 * k)) & 0xFF);
        }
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

    // A mesh in its own space: corner positions and indices.
    struct Mesh {
        std::vector<Vec3> p;
        std::vector<int> index;
    };

    // The quad p0 p1 p2 p3 as two triangles (p0 p1 p2), (p0 p2 p3).
    void add_quad(Mesh& m, Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3) {
        const int b = static_cast<int>(m.p.size());
        m.p.insert(m.p.end(), {p0, p1, p2, p3});
        m.index.insert(m.index.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
    }

    Mesh floor_mesh() {
        Mesh m;
        add_quad(m, {-2, 0, -2}, {-2, 0, 2}, {2, 0, 2}, {2, 0, -2});
        return m;
    }

    Mesh lamp_mesh() {
        Mesh m;
        add_quad(m, {-0.5, 0, -0.5}, {0.5, 0, -0.5}, {0.5, 0, 0.5}, {-0.5, 0, 0.5});
        return m;
    }

    // The closed box [-0.5, 0.5]^3, outward normals, four corners a face.
    Mesh box_mesh() {
        Mesh m;
        for (int a = 0; a < 3; ++a) {
            for (const Real s : {-1.0, 1.0}) {
                Vec3 e[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                const Vec3 n = s * e[a];
                Vec3 eu = e[(a + 1) % 3], ev = e[(a + 2) % 3];
                const Vec3 o = (0.5 * s) * e[a] - 0.5 * eu - 0.5 * ev;
                if (dot(cross(eu, ev), n) < 0.0) {
                    std::swap(eu, ev);
                }
                add_quad(m, o, o + eu, o + eu + ev, o + ev);
            }
        }
        return m;
    }

    struct Options {
        bool quarter_turn = false;   // the box turned by a quaternion of a quarter
        Real lamp_base = 0.5;        // the lamp's base colour (1: refused)
        Real box_metallic = 0.0;     // 0.5: refused
        // The floor's base colour a texture: "" none, "ok", "texcoord1", "transform" (an
        // extension on the texture), "white" (a texel of 255: rho would reach 1).
        std::string texture;
        std::string override_line;   // a line of the regions file
        std::string form = "bin";    // bin, uri, glb
    };

    std::string number(Real v) {
        std::ostringstream o;
        o.precision(17);
        o << v;
        return o.str();
    }

    // Writes the scene under dir/name.* and returns the path of the file to load.
    std::string write_scene(const std::string& dir, const std::string& name,
                            const Options& o) {
        std::string bin;
        std::string views, accessors;
        int accessor_count = 0, view_count = 0;
        auto add_accessors = [&](const Mesh& m, int index_bytes) {
            std::string pos, idx;
            Vec3 lo = m.p[0], hi = m.p[0];
            for (const Vec3& v : m.p) {
                put(pos, binary32(v.x), 4);
                put(pos, binary32(v.y), 4);
                put(pos, binary32(v.z), 4);
                lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
                hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
            }
            for (const int i : m.index) {
                put(idx, static_cast<std::uint32_t>(i), index_bytes);
            }
            auto add_view = [&](const std::string& data) {
                while (bin.size() % 4 != 0) {
                    bin += '\0';
                }
                if (view_count > 0) {
                    views += ",";
                }
                views += "{\"buffer\":0,\"byteOffset\":" + std::to_string(bin.size()) +
                         ",\"byteLength\":" + std::to_string(data.size()) + "}";
                bin += data;
                return view_count++;
            };
            const int pv = add_view(pos), iv = add_view(idx);
            if (accessor_count > 0) {
                accessors += ",";
            }
            accessors += "{\"bufferView\":" + std::to_string(pv) +
                         ",\"componentType\":5126,\"count\":" + std::to_string(m.p.size()) +
                         ",\"type\":\"VEC3\"},";
            accessors += "{\"bufferView\":" + std::to_string(iv) + ",\"componentType\":" +
                         (index_bytes == 1 ? "5121" : "5123") +
                         ",\"count\":" + std::to_string(m.index.size()) +
                         ",\"type\":\"SCALAR\"}";
            accessor_count += 2;
        };
        add_accessors(floor_mesh(), 1);  // accessors 0, 1
        add_accessors(box_mesh(), 2);    // accessors 2, 3
        add_accessors(lamp_mesh(), 1);   // accessors 4, 5
        if (!o.texture.empty()) {
            // accessor 6: the floor's UV, VEC2 float.
            std::string uvb;
            for (const Real v : {0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0}) {
                put(uvb, binary32(v), 4);
            }
            while (bin.size() % 4 != 0) {
                bin += '\0';
            }
            views += ",{\"buffer\":0,\"byteOffset\":" + std::to_string(bin.size()) +
                     ",\"byteLength\":" + std::to_string(uvb.size()) + "}";
            bin += uvb;
            accessors += ",{\"bufferView\":" + std::to_string(view_count++) +
                         ",\"componentType\":5126,\"count\":4,\"type\":\"VEC2\"}";
        }

        const Real s = std::sqrt(0.5);
        const std::string rot = o.quarter_turn ? "[0," + number(s) + ",0," + number(s) + "]"
                                               : "[0,1,0,0]";
        // The floor's texture: a 2 x 2 PNG (codes below 255 unless "white"), UV on the
        // floor's corners, a sampler clamping in u, repeating in v, magnified nearest.
        std::string floor_texture, texture_json;
        if (!o.texture.empty()) {
            std::vector<std::uint8_t> pix;
            for (int k = 0; k < 12; ++k) {
                pix.push_back(static_cast<std::uint8_t>(o.texture == "white" ? 255 : 30 + 17 * k));
            }
            texture_json = ",\"textures\":[{\"sampler\":0,\"source\":0}],"
                           "\"images\":[{\"uri\":\"data:image/png;base64," +
                           base64(bolt_check::png(2, 2, 2, 3, pix)) +
                           "\"}],\"samplers\":[{\"wrapS\":33071,\"wrapT\":10497,"
                           "\"magFilter\":9728}]";
            floor_texture = std::string(",\"baseColorTexture\":{\"index\":0") +
                            (o.texture == "texcoord1" ? ",\"texCoord\":1" : "") +
                            (o.texture == "transform"
                                 ? ",\"extensions\":{\"KHR_texture_transform\":{\"scale\":[2,2]}}"
                                 : "") +
                            "}";
        }
        const std::string floor_factor = o.texture.empty() ? "0.5,0.5,0.5,1" : "1,1,1,1";
        const std::string floor_uv = o.texture.empty() ? "" : ",\"TEXCOORD_0\":6";
        std::string json =
            "{\"asset\":{\"version\":\"2.0\"},"
            "\"extensionsUsed\":[\"KHR_materials_emissive_strength\"],"
            "\"scene\":0,\"scenes\":[{\"nodes\":[0,1,3,5]}],"
            "\"nodes\":["
            "{\"name\":\"floor\",\"mesh\":0},"
            "{\"name\":\"parent\",\"translation\":[0,0.5,0],\"children\":[2]},"
            "{\"name\":\"box\",\"mesh\":1,\"rotation\":" + rot +
            ",\"translation\":[0.5,0,0]},"
            "{\"name\":\"lamp\",\"mesh\":2,\"translation\":[0,1.9,0]},"
            "{\"name\":\"unused\"},"
            "{\"name\":\"eye\",\"camera\":0,\"translation\":[0,1,4]}],"
            "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":" +
            number(YFOV) + ",\"znear\":0.1,\"aspectRatio\":3}}],"
            "\"meshes\":["
            "{\"primitives\":[{\"attributes\":{\"POSITION\":0" + floor_uv + "},\"indices\":1,\"material\":0}]},"
            "{\"primitives\":[{\"attributes\":{\"POSITION\":2},\"indices\":3,\"material\":1}]},"
            "{\"primitives\":[{\"attributes\":{\"POSITION\":4},\"indices\":5,\"material\":2}]}],"
            "\"materials\":["
            "{\"name\":\"floor\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[" + floor_factor +
            "],\"metallicFactor\":0,\"roughnessFactor\":1" + floor_texture + "}},"
            "{\"name\":\"box\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.75,0.25,0.125,1],"
            "\"metallicFactor\":" + number(o.box_metallic) + ",\"roughnessFactor\":1}},"
            "{\"name\":\"lamp\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[" +
            number(o.lamp_base) + "," + number(o.lamp_base) + "," + number(o.lamp_base) +
            ",1],\"metallicFactor\":0,\"roughnessFactor\":1},\"emissiveFactor\":[1,1,1],"
            "\"extensions\":{\"KHR_materials_emissive_strength\":{\"emissiveStrength\":8}}}]" +
            texture_json + ",\"bufferViews\":[" + views + "],\"accessors\":[" + accessors + "],"
            "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size());
        std::string path;
        if (o.form == "glb") {
            json += "}]}";
            while (json.size() % 4 != 0) {
                json += ' ';
            }
            while (bin.size() % 4 != 0) {
                bin += '\0';
            }
            std::string file;
            put(file, 0x46546C67, 4);
            put(file, 2, 4);
            put(file, static_cast<std::uint32_t>(12 + 8 + json.size() + 8 + bin.size()), 4);
            put(file, static_cast<std::uint32_t>(json.size()), 4);
            put(file, 0x4E4F534A, 4);
            file += json;
            put(file, static_cast<std::uint32_t>(bin.size()), 4);
            put(file, 0x004E4942, 4);
            file += bin;
            path = dir + "/" + name + ".glb";
            std::ofstream(path, std::ios::binary) << file;
        } else {
            if (o.form == "uri") {
                json += ",\"uri\":\"data:application/octet-stream;base64," + base64(bin) +
                        "\"}]}";
            } else {
                json += ",\"uri\":\"" + name + ".bin\"}]}";
                std::ofstream(dir + "/" + name + ".bin", std::ios::binary) << bin;
            }
            path = dir + "/" + name + ".gltf";
            std::ofstream(path) << json;
        }
        std::ofstream regions(dir + "/" + name + ".regions");
        regions << "# regions of the check's scene\n"
                   "box floor -2 -0.2 -2 2 0 2\n"
                   "box ceiling -2 1.9 -2 2 2 2\n"
                   "box box 0 0 -0.5 1 1 0.5\n"
                << o.override_line << "\n";
        return path;
    }

    // The same scene by hand.
    Scene by_hand(const Options& o) {
        Scene s;
        s.name = "hand";
        const Real mid = 0.5, hi = 0.75;
        s.materials.push_back({{mid, mid, mid}, {}});
        s.materials.push_back({{hi, 0.25, 0.125}, {}});
        s.materials.push_back({{o.lamp_base, o.lamp_base, o.lamp_base}, {8.0, 8.0, 8.0}});
        auto add = [&](const Mesh& m, int material, int mesh, auto place) {
            for (std::size_t k = 0; k < m.index.size(); k += 3) {
                Triangle t;
                for (int c = 0; c < 3; ++c) {
                    t.p[static_cast<std::size_t>(c)] =
                        place(m.p[static_cast<std::size_t>(m.index[k + static_cast<std::size_t>(c)])]);
                }
                t.material = material;
                t.mesh = mesh;
                s.triangles.push_back(t);
            }
        };
        add(floor_mesh(), 0, -1, [](Vec3 p) { return p; });
        add(box_mesh(), 1, 0, [&](Vec3 p) {
            // A turn by 180 degrees about y (exact), or by 90 degrees.
            const Vec3 r = o.quarter_turn ? Vec3{p.z, p.y, -p.x} : Vec3{-p.x, p.y, -p.z};
            return r + Vec3{0.5, 0.5, 0.0};
        });
        add(lamp_mesh(), 2, -1, [](Vec3 p) { return p + Vec3{0.0, 1.9, 0.0}; });
        auto box = [](const char* name, Vec3 lo, Vec3 up) {
            return Region{name, 0.5 * (lo + up),
                          {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}}, 0.5 * (up - lo)};
        };
        s.regions.push_back(box("floor", {-2, -0.2, -2}, {2, 0, 2}));
        s.regions.push_back(box("ceiling", {-2, 1.9, -2}, {2, 2, 2}));
        s.regions.push_back(box("box", {0, 0, -0.5}, {1, 1, 0.5}));
        Camera c;
        c.eye = {0, 1, 4};
        c.forward = {0, 0, -1};
        c.right = {1, 0, 0};
        c.up = {0, 1, 0};
        c.tan_half_y = std::tan(0.5 * YFOV);
        c.tan_half_x = c.tan_half_y * static_cast<Real>(WIDTH) / static_cast<Real>(HEIGHT);
        c.width = WIDTH;
        c.height = HEIGHT;
        s.camera = c;
        return s;
    }

    // The largest difference of two scenes' vertices, relative to the scene's extent;
    // negative when their structure (counts, materials, flags) differs.
    Real compare(const Scene& a, const Scene& b) {
        if (a.triangles.size() != b.triangles.size() ||
            a.materials.size() != b.materials.size() || a.regions.size() != b.regions.size()) {
            return -1.0;
        }
        Real worst = 0.0, extent = 0.0;
        for (std::size_t k = 0; k < a.triangles.size(); ++k) {
            const Triangle &x = a.triangles[k], &y = b.triangles[k];
            if (x.material != y.material || x.mesh != y.mesh || x.two_sided != y.two_sided) {
                return -1.0;
            }
            for (int c = 0; c < 3; ++c) {
                const Vec3 d = x.p[static_cast<std::size_t>(c)] - y.p[static_cast<std::size_t>(c)];
                worst = std::max({worst, std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
                const Vec3 p = x.p[static_cast<std::size_t>(c)];
                extent = std::max({extent, std::fabs(p.x), std::fabs(p.y), std::fabs(p.z)});
            }
        }
        for (std::size_t k = 0; k < a.materials.size(); ++k) {
            const Material &x = a.materials[k], &y = b.materials[k];
            if (x.rho.x != y.rho.x || x.rho.y != y.rho.y || x.rho.z != y.rho.z ||
                x.emitted.x != y.emitted.x || x.emitted.y != y.emitted.y ||
                x.emitted.z != y.emitted.z || x.mirror != y.mirror) {
                return -1.0;
            }
        }
        return worst / extent;
    }

    std::vector<Real> picture(const Scene& s) {
        const World world(s, make_cells(s, own_scene(s)));
        return render(world, s.camera, SAMPLES).mean;
    }

    // Whether loading fails with a message containing `part`.
    bool refused(const std::string& path, const std::string& part) {
        try {
            (void)load_gltf(path, WIDTH, HEIGHT);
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
        std::filesystem::temp_directory_path() / ("bolt_gltf_check_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    int failures = 0;
    auto verdict = [&](const char* what, bool ok) {
        std::printf("%-58s %s\n", what, ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    };

    // The three forms against the hand-built scene: vertices exact, picture to the bit.
    const Scene hand = by_hand({});
    const std::vector<Real> expected = picture(hand);
    Real mean = 0.0;
    for (const Real v : expected) {
        mean += v;
    }
    std::printf("hand-built scene: %zu triangles, picture mean %.6f\n", hand.triangles.size(),
                mean / static_cast<Real>(expected.size()));
    verdict("the picture is not black", mean > 0.0);
    for (const char* form : {"bin", "uri", "glb"}) {
        Options o;
        o.form = form;
        const GltfScene g = load_gltf(write_scene(dir.string(), form, o), WIDTH, HEIGHT);
        const Real diff = compare(g.scene, hand);
        const std::vector<Real> got = picture(g.scene);
        bool same = got.size() == expected.size();
        for (std::size_t k = 0; same && k < got.size(); ++k) {
            same = got[k] == expected[k];
        }
        bool regions = true, camera = true;
        for (std::size_t k = 0; k < hand.regions.size(); ++k) {
            const Region &x = g.scene.regions[k], &y = hand.regions[k];
            regions = regions && x.name == y.name && x.centre.x == y.centre.x &&
                      x.centre.y == y.centre.y && x.centre.z == y.centre.z &&
                      x.half.x == y.half.x && x.half.y == y.half.y && x.half.z == y.half.z;
        }
        const Camera &c = g.scene.camera, &d = hand.camera;
        camera = c.eye.x == d.eye.x && c.eye.y == d.eye.y && c.eye.z == d.eye.z &&
                 c.forward.z == d.forward.z && c.right.x == d.right.x && c.up.y == d.up.y &&
                 c.tan_half_x == d.tan_half_x && c.tan_half_y == d.tan_half_y;
        std::printf("%s: vertices differ by %.3e of the extent\n", form, diff);
        verdict((std::string(form) + ": triangles, materials equal").c_str(), diff == 0.0);
        verdict((std::string(form) + ": regions equal").c_str(), regions);
        verdict((std::string(form) + ": camera equal").c_str(), camera);
        verdict((std::string(form) + ": picture equal to the bit").c_str(), same);
        if (std::string(form) == "bin") {
            std::printf("report:\n%s", g.report.c_str());
        }
    }

    // A quaternion turn of a quarter: the vertices to rounding.
    {
        Options o;
        o.quarter_turn = true;
        const GltfScene g = load_gltf(write_scene(dir.string(), "quarter", o), WIDTH, HEIGHT);
        const Real diff = compare(g.scene, by_hand(o));
        std::printf("quarter turn: vertices differ by %.3e of the extent (limit %.1e)\n", diff,
                    numerics().check_gltf_vertices);
        verdict("a quaternion of a quarter turn", diff >= 0.0 && diff <= numerics().check_gltf_vertices);
    }

    // Refusals by name, and an override applied and reported.
    {
        Options lamp;
        lamp.lamp_base = 1.0;
        verdict("a base colour of 1 is refused by the loader",
                refused(write_scene(dir.string(), "lamp1", lamp), "base colour channel"));
        lamp.override_line = "material lamp base_colour 0.5 0.5 0.5";
        const GltfScene g = load_gltf(write_scene(dir.string(), "lamp1o", lamp), WIDTH, HEIGHT);
        verdict("the override makes it load and is reported",
                g.report.find("override applied: material 2 (lamp) base_colour") !=
                        std::string::npos &&
                    g.scene.materials[2].rho.x == 0.5);
        Options mixed;
        mixed.box_metallic = 0.5;
        verdict("a metallic of 0.5 is refused",
                refused(write_scene(dir.string(), "mixed", mixed), "metallic"));
        for (const auto& [mode, part] :
             {std::pair<const char*, const char*>{"texcoord1", "baseColorTexture with texCoord 1"},
              {"transform", "baseColorTexture with KHR_texture_transform"},
              {"white", "reaches"}}) {
            Options tex;
            tex.texture = mode;
            verdict((std::string("a texture refused by name: ") + mode).c_str(),
                    refused(write_scene(dir.string(), std::string("tex_") + mode, tex), part));
        }
        {
            // A texture the scene holds: the image decoded, the sampler read, the UV on
            // the triangles, base_colour the factor times the texel.
            Options tex;
            tex.texture = "ok";
            const GltfScene g = load_gltf(write_scene(dir.string(), "tex_ok", tex), WIDTH, HEIGHT);
            const bool held = g.scene.textures.size() == 1 && g.scene.materials[0].base_texture == 0 &&
                              g.scene.textures[0].image.width == 2 &&
                              g.scene.textures[0].wrap_u == Wrap::CLAMP &&
                              g.scene.textures[0].wrap_v == Wrap::REPEAT && g.scene.textures[0].nearest;
            verdict("a texture is read: image, sampler", held);
            const Triangle& t0 = g.scene.triangles[0];
            verdict("TEXCOORD_0 is on the triangles' corners",
                    t0.uv[0].x == 0.0 && t0.uv[0].y == 0.0 && t0.uv[1].x == 0.0 &&
                        t0.uv[1].y == 1.0 && t0.uv[2].x == 1.0 && t0.uv[2].y == 1.0);
            // At corner 2 of triangle 0, uv (1, 1): u clamps to texel 1, v = 1 repeats to row 0:
            // texel (1, 0), bytes 3 to 5 of the image, codes 30 + 17 k.
            const Colour c = base_colour(g.scene, 0, {0.0, 0.0, 1.0});
            verdict("base_colour at a corner is the texel",
                    c.x == srgb_to_linear(30 + 17 * 3) && c.y == srgb_to_linear(30 + 17 * 4) &&
                        c.z == srgb_to_linear(30 + 17 * 5));
        }
        Options bad;
        bad.override_line = "material nothing roughness 0";
        verdict("an override of a missing material is refused",
                refused(write_scene(dir.string(), "bad", bad), "nothing"));
    }

    // The control reads opacity, the clear coat over a Lambert or a metallic-roughness surface, the
    // normal map and the lamps with no geometry and the sky map (docs/implementation.md 1.3, 13.4 to
    // 13.7): it builds each kit scene that carries one, and the reading shows in its answers (the
    // lamps' power and radiance by 1.3's formulae from the scene's own numbers, the coverage of a
    // point, an event answered by its law). What it still refuses by a sentence: a clear coat over a
    // mirror or a dielectric.
    {
        const auto near_to = [](Real a, Real b) { return std::abs(a - b) <= 1e-12 * std::abs(b); };
        const auto centroid = [](const Triangle& t) { return (1.0 / 3.0) * (t.p[0] + t.p[1] + t.p[2]); };
        {
            const Scene s = scene_by_name("point_room", 32, 18);
            const ControlTracer tracer(s);
            const Colour i = s.points[0].intensity;
            verdict("the control reads a point light: one lamp no line meets, its power 4 I in the source table",
                    unread_by_control(s).empty() && tracer.lamps().count() == 1 && tracer.lamps().delta(0) &&
                        near_to(tracer.total_source_power(), 4.0 * (i.x + i.y + i.z)));
        }
        {
            const Scene s = scene_by_name("spot_room", 32, 18);
            const ControlTracer tracer(s);
            const SpotLamp& l = s.spots[0];
            const Real ci = std::cos(l.inner_angle), co = std::cos(l.outer_angle);
            verdict("the control reads a spot light: its power 2 ((1 - cos i) + (cos i - cos o) / 3) I",
                    unread_by_control(s).empty() && tracer.lamps().count() == 1 && tracer.lamps().delta(0) &&
                        near_to(tracer.total_source_power(), 2.0 * ((1.0 - ci) + (ci - co) / 3.0) * (l.intensity.x + l.intensity.y + l.intensity.z)));
        }
        {
            const Scene s = scene_by_name("sun_room", 32, 18);
            const ControlTracer tracer(s);
            const DirectionalLamp& l = s.directionals[0];
            const Real omega = 2.0 * PI * (1.0 - std::cos(l.half_angle));
            const Colour seen = tracer.lamps().radiance(0, -1.0 * l.direction);
            const Colour beside = tracer.lamps().radiance(0, l.direction);
            verdict("the control reads a directional light: a disc of radiance E / Omega about -direction, nothing elsewhere",
                    unread_by_control(s).empty() && tracer.lamps().count() == 1 && !tracer.lamps().delta(0) &&
                        near_to(seen.x, l.irradiance.x / omega) && near_to(seen.z, l.irradiance.z / omega) &&
                        beside.x == 0.0 && beside.y == 0.0 && beside.z == 0.0);
        }
        {
            const Scene s = scene_by_name("sky_room", 32, 18);
            const ControlTracer tracer(s);
            // The centre of the pixel (row 5, column 9): its polar angle from +y, its azimuth of atan2(z, x).
            const int row = 5, column = 9;
            const Real th = PI * (row + 0.5) / s.sky.height, ph = 2.0 * PI * (column + 0.5) / s.sky.width;
            const Colour seen = tracer.lamps().radiance(0, Vec3{std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph)});
            const std::size_t k = 3 * static_cast<std::size_t>(row * s.sky.width + column);
            verdict("the control reads a sky map: a line leaving along a pixel's direction finds the pixel's radiance",
                    unread_by_control(s).empty() && tracer.lamps().count() == 1 && !tracer.lamps().delta(0) &&
                        seen.x == s.sky.rgb[k] && seen.y == s.sky.rgb[k + 1] && seen.z == s.sky.rgb[k + 2]);
        }
        {
            // A BLEND pane with no texture is covered by its factor's alpha at every point.
            const Scene s = scene_by_name("opacity_pane", 32, 18);
            const ControlTracer tracer(s);
            bool found = false, good = true;
            for (std::size_t i = 0; i < s.triangles.size(); ++i) {
                const OpacityLaw& law = s.materials[static_cast<std::size_t>(s.triangles[i].material)].opacity;
                if (law.mode == AlphaMode::BLEND && law.texture < 0) {
                    found = true;
                    good = good && tracer.coverage(static_cast<int>(i), centroid(s.triangles[i])) == law.factor && law.factor > 0.0 && law.factor < 1.0;
                }
            }
            verdict("the control reads BLEND: the coverage of a point is the alpha", unread_by_control(s).empty() && found && good);
        }
        {
            // A MASK card: every point is there or not, and the texture cuts some of each.
            const Scene s = scene_by_name("opacity_leaf", 32, 18);
            const ControlTracer tracer(s);
            long there = 0, cut = 0, other = 0;
            for (std::size_t i = 0; i < s.triangles.size(); ++i) {
                const Triangle& t = s.triangles[i];
                if (s.materials[static_cast<std::size_t>(t.material)].opacity.mode != AlphaMode::MASK) {
                    continue;
                }
                for (int a = 1; a < 16; ++a) {
                    for (int b = 1; a + b < 16; ++b) {
                        const Real wa = a / 16.0, wb = b / 16.0;
                        const Real c = tracer.coverage(static_cast<int>(i), (1.0 - wa - wb) * t.p[0] + wa * t.p[1] + wb * t.p[2]);
                        (c == 1.0 ? there : c == 0.0 ? cut : other) += 1;
                    }
                }
            }
            verdict("the control reads MASK: a point is covered or cut, and the card has both",
                    unread_by_control(s).empty() && there > 0 && cut > 0 && other == 0);
        }
        {
            // A coated ball's event is answered by its law, a bare wall's by its albedo.
            const Scene s = scene_by_name("coat_ball", 32, 18);
            const ControlTracer tracer(s);
            long coated = 0, by_law = 0, bare = 0, by_albedo = 0;
            for (std::size_t i = 0; i < s.triangles.size(); ++i) {
                const Material& m = s.materials[static_cast<std::size_t>(s.triangles[i].material)];
                const PathEvent e = tracer.event(static_cast<int>(i), centroid(s.triangles[i]), false);
                if (m.coat.present()) {
                    coated += 1;
                    by_law += e.lambert ? 0 : 1;
                } else if (!m.gltf && !m.mirror && !s.triangles[i].smooth() && !m.normal.present()) {
                    bare += 1;
                    by_albedo += e.lambert ? 1 : 0;
                }
            }
            verdict("the control reads a clear coat: a coated point is answered by its law",
                    unread_by_control(s).empty() && coated > 0 && by_law == coated && bare > 0 && by_albedo == bare);
        }
        {
            const Scene s = scene_by_name("normal_plate", 32, 18);
            const ControlTracer tracer(s);
            long mapped = 0, shaded = 0;
            for (std::size_t i = 0; i < s.triangles.size(); ++i) {
                if (s.materials[static_cast<std::size_t>(s.triangles[i].material)].normal.present()) {
                    mapped += 1;
                    shaded += tracer.shaded(static_cast<int>(i)) && !tracer.event(static_cast<int>(i), centroid(s.triangles[i]), false).lambert ? 1 : 0;
                }
            }
            verdict("the control reads a normal map: a mapped point has a shading normal and is answered by its law",
                    unread_by_control(s).empty() && mapped > 0 && shaded == mapped);
        }
        const auto control_refuses = [](const Scene& s, const char* part) {
            try {
                const ControlTracer tracer(s);
            } catch (const std::invalid_argument& e) {
                return std::string(e.what()).find(part) != std::string::npos;
            }
            return false;
        };
        {
            Scene over_mirror = scene_by_name("room", 32, 18);
            const std::size_t used = static_cast<std::size_t>(over_mirror.triangles[0].material);
            over_mirror.materials[used].emitted = {};
            over_mirror.materials[used].mirror = true;
            over_mirror.materials[used].coat.factor = 1.0;
            verdict("the control refuses a clear coat over a mirror",
                    control_refuses(over_mirror, "a clear coat over a mirror or a dielectric"));
            Scene over_glass = scene_by_name("glass_slab", 32, 18);
            bool set = false;
            for (const Triangle& t : over_glass.triangles) {
                Material& m = over_glass.materials[static_cast<std::size_t>(t.material)];
                if (m.gltf && m.transmission > 0.0) {
                    m.coat.factor = 1.0;
                    set = true;
                }
            }
            verdict("the control refuses a clear coat over a dielectric",
                    set && control_refuses(over_glass, "a clear coat over a mirror or a dielectric"));
        }
        verdict("a scene with none of them is built", [] {
            const Scene room = scene_by_name("room", 32, 18);
            const ControlTracer tracer(room);
            return unread_by_control(room).empty();
        }());
    }

    std::filesystem::remove_all(dir);
    return failures == 0 ? 0 : 1;
}
