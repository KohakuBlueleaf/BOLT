#include "bolt/scene/gltf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/image.hpp"
#include "bolt/scene/lamp_rules.hpp"
#include "bolt/scene/material_rules.hpp"
#include "bolt/scene/scenes.hpp"
#include "gltf_document.hpp"

namespace bolt {

    namespace {

        // A 4 x 4 matrix, column-major as glTF writes it: element (row, col) at
        // [4 * col + row].
        using Mat = std::array<Real, 16>;

        Mat identity() {
            Mat m{};
            m[0] = m[5] = m[10] = m[15] = 1.0;
            return m;
        }

        Mat multiply(const Mat& a, const Mat& b) {
            Mat r{};
            for (int c = 0; c < 4; ++c) {
                for (int row = 0; row < 4; ++row) {
                    Real s = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        s += a[4 * k + row] * b[4 * c + k];
                    }
                    r[4 * c + row] = s;
                }
            }
            return r;
        }

        // T R S of a node's translation, rotation (the quaternion x y z w) and scale.
        Mat from_trs(Vec3 t, std::array<Real, 4> q, Vec3 s) {
            const Real n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            const Real x = q[0] / n, y = q[1] / n, z = q[2] / n, w = q[3] / n;
            const Real r[3][3] = {{Real(1.0 - 2.0 * (y * y + z * z)), Real(2.0 * (x * y - z * w)),
                                   Real(2.0 * (x * z + y * w))},
                                  {Real(2.0 * (x * y + z * w)), Real(1.0 - 2.0 * (x * x + z * z)),
                                   Real(2.0 * (y * z - x * w))},
                                  {Real(2.0 * (x * z - y * w)), Real(2.0 * (y * z + x * w)),
                                   Real(1.0 - 2.0 * (x * x + y * y))}};
            const Real scale[3] = {s.x, s.y, s.z};
            Mat m = identity();
            for (int c = 0; c < 3; ++c) {
                for (int row = 0; row < 3; ++row) {
                    m[4 * c + row] = r[row][c] * scale[c];
                }
            }
            m[12] = t.x;
            m[13] = t.y;
            m[14] = t.z;
            return m;
        }

        Vec3 column(const Mat& m, int c) {
            return {m[4 * c], m[4 * c + 1], m[4 * c + 2]};
        }

        Vec3 transform_point(const Mat& m, Vec3 p) {
            return p.x * column(m, 0) + p.y * column(m, 1) + p.z * column(m, 2) +
                   column(m, 3);
        }

        // The determinant of the matrix's upper 3 x 3.
        Real determinant(const Mat& m) {
            return dot(column(m, 0), cross(column(m, 1), column(m, 2)));
        }

        // A normal by the inverse transpose of the upper 3 x 3, unit length.
        Vec3 transform_normal(const Mat& m, Vec3 n) {
            const Vec3 c0 = column(m, 0), c1 = column(m, 1), c2 = column(m, 2);
            const Vec3 v = n.x * cross(c1, c2) + n.y * cross(c2, c0) + n.z * cross(c0, c1);
            return normalize(determinant(m) < 0.0 ? -v : v);
        }

        bool finite(Vec3 v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        const std::set<std::string>& read_extensions() {
            static const std::set<std::string> names = {
                "KHR_materials_emissive_strength", "KHR_lights_punctual",
                "KHR_materials_ior", "KHR_materials_volume",
                "KHR_materials_transmission", "KHR_mesh_quantization"};
            return names;
        }

        void triple(const Json& j, const char* key, Vec3 otherwise, Vec3& out) {
            out = otherwise;
            if (const Json* v = j.find(key)) {
                if (!v->is_array() || v->items.size() != 3) {
                    throw std::invalid_argument(std::string("glTF: '") + key +
                                                "' is not three numbers");
                }
                out = {v->items[0].number, v->items[1].number, v->items[2].number};
            }
        }

        class Loader {
        public:
            Loader(const std::string& path, int width, int height)
                : path_(path), width_(width), height_(height), doc_(path) {}

            GltfScene run();

        private:
            std::string path_;
            int width_, height_;
            GltfDocument doc_;
            GltfScene out_;
            std::vector<std::string> refusals_, report_;
            std::vector<int> triangles_of_;  // by material
            int meshes_made_ = 0, dropped_ = 0, closed_ = 0, instances_ = 0;
            bool have_camera_ = false;
            Camera camera_;
            std::map<std::string, int> attribute_seen_, mode_seen_;

            void refuse(const std::string& what) { refusals_.push_back(what); }
            void note(const std::string& what) { report_.push_back(what); }

            void read_materials();
            void apply_overrides(const RegionFile& rf);
            void map_materials();
            int scene_texture(int index, std::vector<std::string>& why);
            std::map<int, int> texture_of_;
            void walk(int node, const Mat& parent, int depth);
            void add_mesh(int mesh, const Mat& world, int node);
            void add_primitive(const Json& prim, const Mat& world, int mesh, int node);
            void add_camera(const Json& cam, const Mat& world, int node);
            void add_light(int index, const Mat& world, int node);
            std::string finish_report() const;
            int default_material();
            int default_material_ = -1;
        };

        void Loader::read_materials() {
            const Json* ms = doc_.root().find("materials");
            const std::size_t count = ms == nullptr ? 0 : ms->items.size();
            for (std::size_t i = 0; i < count; ++i) {
                const Json& j = ms->items[i];
                GltfMaterial m;
                m.name = j.string_or("name", "");
                if (const Json* pbr = j.find("pbrMetallicRoughness")) {
                    if (const Json* bc = pbr->find("baseColorFactor")) {
                        for (std::size_t k = 0; k < 4 && k < bc->items.size(); ++k) {
                            m.base_colour[k] = bc->items[k].number;
                        }
                    }
                    m.metallic = pbr->number_or("metallicFactor", 1.0);
                    m.roughness = pbr->number_or("roughnessFactor", 1.0);
                    if (const Json* bt = pbr->find("baseColorTexture")) {
                        m.base_texture = static_cast<int>(bt->integer_or("index", -1));
                        if (bt->integer_or("texCoord", 0) != 0) {
                            m.textures.push_back("baseColorTexture with texCoord " +
                                                 std::to_string(bt->integer_or("texCoord", 0)));
                        }
                        if (const Json* ex = bt->find("extensions")) {
                            for (const auto& [name, e] : ex->members) {
                                (void)e;
                                m.textures.push_back("baseColorTexture with " + name);
                            }
                        }
                    }
                    if (pbr->has("metallicRoughnessTexture"))
                        m.textures.push_back("metallicRoughnessTexture");
                }
                triple(j, "emissiveFactor", {0.0, 0.0, 0.0}, m.emissive);
                m.double_sided = j.has("doubleSided") && j.at("doubleSided").boolean;
                m.alpha_mode = j.string_or("alphaMode", "OPAQUE");
                m.alpha_cutoff = j.number_or("alphaCutoff", 0.5);
                if (j.has("emissiveTexture")) m.textures.push_back("emissiveTexture");
                if (const Json* nt = j.find("normalTexture")) {
                    // texCoord 0, no transform; the scale multiplies x and y.
                    m.normal_texture = static_cast<int>(nt->integer_or("index", -1));
                    m.normal_scale = nt->number_or("scale", 1.0);
                    if (nt->integer_or("texCoord", 0) != 0) {
                        m.textures.push_back("normalTexture with texCoord " +
                                             std::to_string(nt->integer_or("texCoord", 0)));
                    }
                    if (const Json* ex = nt->find("extensions")) {
                        for (const auto& [name, e] : ex->members) {
                            (void)e;
                            m.textures.push_back("normalTexture with " + name);
                        }
                    }
                }
                if (j.has("occlusionTexture")) m.textures.push_back("occlusionTexture");
                if (const Json* ex = j.find("extensions")) {
                    for (const auto& [name, e] : ex->members) {
                        if (name == "KHR_materials_emissive_strength") {
                            m.emissive_strength = e.number_or("emissiveStrength", 1.0);
                        } else if (name == "KHR_materials_ior") {
                            m.ior = e.number_or("ior", 1.5);
                        } else if (name == "KHR_materials_transmission") {
                            m.transmission = e.number_or("transmissionFactor", 0.0);
                            if (e.has("transmissionTexture"))
                                m.textures.push_back("transmissionTexture");
                        } else if (name == "KHR_materials_volume") {
                            m.thickness = e.number_or("thicknessFactor", 0.0);
                            m.attenuation_distance = e.number_or("attenuationDistance", 0.0);
                            triple(e, "attenuationColor", {1.0, 1.0, 1.0},
                                   m.attenuation_colour);
                            if (e.has("thicknessTexture"))
                                m.textures.push_back("thicknessTexture");
                        } else if (name == "KHR_materials_clearcoat") {
                            m.coat_factor = e.number_or("clearcoatFactor", 0.0);
                            m.coat_roughness = e.number_or("clearcoatRoughnessFactor", 0.0);
                            // The coat's textures: red the factor, green the roughness
                            // (texCoord 0, no transform); its normal map is not read.
                            auto slot = [&](const char* key, int& index) {
                                const Json* t = e.find(key);
                                if (t == nullptr) {
                                    return;
                                }
                                index = static_cast<int>(t->integer_or("index", -1));
                                if (t->integer_or("texCoord", 0) != 0) {
                                    m.textures.push_back(std::string(key) + " with texCoord " +
                                                         std::to_string(t->integer_or("texCoord", 0)));
                                }
                                if (const Json* tx = t->find("extensions")) {
                                    for (const auto& [en, ev] : tx->members) {
                                        (void)ev;
                                        m.textures.push_back(std::string(key) + " with " + en);
                                    }
                                }
                            };
                            slot("clearcoatTexture", m.coat_texture);
                            slot("clearcoatRoughnessTexture", m.coat_roughness_texture);
                            if (e.has("clearcoatNormalTexture")) {
                                m.textures.push_back("KHR_materials_clearcoat clearcoatNormalTexture");
                            }
                        } else {
                            m.textures.push_back("extension:" + name);
                        }
                    }
                }
                out_.materials.push_back(m);
            }
        }

        // Applies the regions file's overrides to the factors, each reported.
        void Loader::apply_overrides(const RegionFile& rf) {
            for (const MaterialOverride& o : rf.overrides) {
                std::size_t at = out_.materials.size();
                if (!o.material.empty() && o.material[0] == '#') {
                    at = static_cast<std::size_t>(std::atol(o.material.c_str() + 1));
                } else {
                    for (std::size_t k = 0; k < out_.materials.size(); ++k) {
                        if (out_.materials[k].name == o.material) {
                            at = k;
                            break;
                        }
                    }
                }
                if (at >= out_.materials.size()) {
                    refuse("regions file: override names material " + o.material +
                           ", which the file does not have");
                    continue;
                }
                GltfMaterial& m = out_.materials[at];
                std::ostringstream line;
                line << "override applied: material " << at << " (" << m.name << ") "
                     << o.key;
                for (const Real v : o.values) {
                    line << ' ' << v;
                }
                if (o.key == "base_colour") {
                    line << " (was " << m.base_colour[0] << ' ' << m.base_colour[1] << ' '
                         << m.base_colour[2] << ')';
                    m.base_colour = {o.values[0], o.values[1], o.values[2],
                                     m.base_colour[3]};
                } else if (o.key == "emissive") {
                    line << " (was " << m.emissive_strength * m.emissive.x << ' '
                         << m.emissive_strength * m.emissive.y << ' '
                         << m.emissive_strength * m.emissive.z << ')';
                    m.emissive = {o.values[0], o.values[1], o.values[2]};
                    m.emissive_strength = 1.0;
                } else if (o.key == "metallic") {
                    line << " (was " << m.metallic << ')';
                    m.metallic = o.values[0];
                } else {
                    line << " (was " << m.roughness << ')';
                    m.roughness = o.values[0];
                }
                note(line.str());
            }
        }

        // The Material of each glTF material that a triangle uses; what the repository
        // cannot hold is refused by name.
        void Loader::map_materials() {
            for (std::size_t k = 0; k < out_.materials.size(); ++k) {
                const GltfMaterial& m = out_.materials[k];
                Material made;
                std::vector<std::string> why;
                const Colour base{m.base_colour[0], m.base_colour[1], m.base_colour[2]};
                if (m.alpha_mode == "MASK") {
                    made.opacity.mode = AlphaMode::MASK;
                } else if (m.alpha_mode == "BLEND") {
                    made.opacity.mode = AlphaMode::BLEND;
                } else if (m.alpha_mode != "OPAQUE") {
                    why.push_back("alphaMode " + m.alpha_mode + " is none of OPAQUE, MASK, BLEND");
                }
                made.opacity.cutoff = m.alpha_cutoff;
                made.opacity.factor = m.base_colour[3];
                made.coat.factor = m.coat_factor;
                made.coat.roughness = m.coat_roughness;
                if (m.transmission > 0.0) {
                    why.push_back("KHR_materials_transmission " +
                                  std::to_string(m.transmission));
                }
                for (const std::string& t : m.textures) {
                    if (t != "occlusionTexture") {
                        why.push_back(t.rfind("extension:", 0) == 0 ? t.substr(10) : t);
                    }
                }
                if (m.metallic == 1.0 && base.x == 0.0 && base.y == 0.0 && base.z == 0.0) {
                    made.rho = {};  // a metal of base colour 0 reflects nothing
                } else if (m.metallic == 0.0 && m.roughness == 1.0) {
                    made.rho = base;  // the dielectric of roughness 1 as a Lambert surface
                } else if (m.metallic == 1.0 && m.roughness == 0.0) {
                    made.rho = base;
                    made.mirror = true;
                } else {
                    why.push_back("metallic " + std::to_string(m.metallic) + " roughness " +
                                  std::to_string(m.roughness) +
                                  " (a surface that is no Lambert and no mirror)");
                }
                // The largest base colour a channel takes: the factor times the largest texel
                // of a textured surface.
                std::array<Real, 3> largest{made.rho.x, made.rho.y, made.rho.z};
                if (m.base_texture >= 0 && triangles_of_[k] > 0) {
                    made.base_texture = scene_texture(m.base_texture, why);
                    if (made.base_texture >= 0) {
                        const Image& im =
                            out_.scene.textures[static_cast<std::size_t>(made.base_texture)].image;
                        for (std::size_t c = 0; c < 3; ++c) {
                            int top = 0;
                            for (int y = 0; y < im.height; ++y) {
                                for (int x = 0; x < im.width; ++x) {
                                    top = std::max<int>(
                                        top, im.at(x, y, static_cast<int>(im.channels < 3 ? 0 : c)));
                                }
                            }
                            largest[c] *= srgb_to_linear(top);
                        }
                    }
                }
                // The alpha channel of the base colour texture is the opacity's texture (a
                // texture with no alpha channel reads as 1 where it is used).
                if (made.opacity.partial() && made.base_texture >= 0) {
                    made.opacity.texture = made.base_texture;
                }
                made.normal.scale = m.normal_scale;
                if (triangles_of_[k] > 0 && m.normal_texture >= 0) {
                    made.normal.texture = scene_texture(m.normal_texture, why);
                }
                if (triangles_of_[k] > 0) {
                    if (m.coat_texture >= 0) {
                        made.coat.factor_texture = scene_texture(m.coat_texture, why);
                    }
                    if (m.coat_roughness_texture >= 0) {
                        made.coat.roughness_texture = scene_texture(m.coat_roughness_texture, why);
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    const Real v = largest[static_cast<std::size_t>(c)];
                    if (!(v >= 0.0 && v < 1.0)) {
                        why.push_back("base colour channel " + std::to_string(c) +
                                      " reaches " + std::to_string(v) + ", not in [0, 1)");
                    }
                }
                made.emitted = m.emissive_strength * m.emissive;
                if (!(made.emitted.x >= 0.0 && made.emitted.y >= 0.0 &&
                      made.emitted.z >= 0.0)) {
                    why.push_back("a negative emission");
                }
                out_.scene.materials.push_back(made);
                if (triangles_of_[k] == 0) {
                    note("material " + std::to_string(k) + " (" + m.name +
                         ") is used by no triangle");
                    continue;
                }
                for (const std::string& w : why) {
                    refuse("material " + std::to_string(k) + " (" + m.name + "): " + w);
                }
                if (m.ior != 1.5 || m.thickness != 0.0) {
                    note("material " + std::to_string(k) + " (" + m.name +
                         "): ior and volume factors read, no effect on a Lambert or mirror "
                         "surface");
                }
                if (std::find(m.textures.begin(), m.textures.end(), "occlusionTexture") !=
                    m.textures.end()) {
                    note("material " + std::to_string(k) + " (" + m.name +
                         "): occlusionTexture read, not used");
                }
            }
        }

        // The scene's texture made of glTF texture `index` (its image decoded, its
        // sampler's wraps and magnification filter), or -1 with the reason in `why`.
        int Loader::scene_texture(int index, std::vector<std::string>& why) {
            const auto cached = texture_of_.find(index);
            if (cached != texture_of_.end()) {
                return cached->second;
            }
            const Json* textures = doc_.root().find("textures");
            if (textures == nullptr || index < 0 ||
                static_cast<std::size_t>(index) >= textures->items.size()) {
                why.push_back("texture " + std::to_string(index) + " does not exist");
                return -1;
            }
            const Json& t = textures->items[static_cast<std::size_t>(index)];
            const Json* source = t.find("source");
            const Json* images = doc_.root().find("images");
            if (source == nullptr || images == nullptr ||
                static_cast<std::size_t>(source->number) >= images->items.size()) {
                why.push_back("texture " + std::to_string(index) +
                              " has no image of a format the file's `source` gives");
                return -1;
            }
            const Json& im = images->items[static_cast<std::size_t>(source->number)];
            Texture out;
            try {
                std::string bytes;
                if (const Json* uri = im.find("uri")) {
                    bytes = doc_.uri_bytes(uri->text);
                } else if (const Json* view = im.find("bufferView")) {
                    bytes = doc_.view_bytes(static_cast<int>(view->number));
                } else {
                    throw std::invalid_argument("image: no uri and no bufferView");
                }
                out.image = decode_image(bytes);
            } catch (const std::invalid_argument& e) {
                why.push_back("texture " + std::to_string(index) + " image " +
                              std::to_string(static_cast<int>(source->number)) + ": " +
                              e.what());
                return -1;
            }
            if (const Json* sampler = t.find("sampler")) {
                const Json& sj =
                    doc_.root().at("samplers").items.at(static_cast<std::size_t>(sampler->number));
                auto wrap = [](long mode) {
                    return mode == 33071 ? Wrap::CLAMP : mode == 33648 ? Wrap::MIRROR : Wrap::REPEAT;
                };
                out.wrap_u = wrap(sj.integer_or("wrapS", 10497));
                out.wrap_v = wrap(sj.integer_or("wrapT", 10497));
                out.nearest = sj.integer_or("magFilter", 9729) == 9728;
            }
            out_.scene.textures.push_back(std::move(out));
            const int made = static_cast<int>(out_.scene.textures.size()) - 1;
            texture_of_[index] = made;
            note("texture " + std::to_string(index) + ": " +
                 std::to_string(out_.scene.textures.back().image.width) + " x " +
                 std::to_string(out_.scene.textures.back().image.height) + ", " +
                 std::to_string(out_.scene.textures.back().image.channels) +
                 " channels; bilinear at the image's own resolution, no mip levels");
            return made;
        }

        int Loader::default_material() {
            if (default_material_ < 0) {
                // The specification's default material: white, metallic 1, roughness 1.
                GltfMaterial m;
                m.name = "(default)";
                out_.materials.push_back(m);
                triangles_of_.push_back(0);
                default_material_ = static_cast<int>(out_.materials.size()) - 1;
            }
            return default_material_;
        }

        // A KHR_lights_punctual light on a node: its place the node's, its direction the
        // node's -Z; colour times intensity taken as the scene's radiometric intensity
        // (point, spot: per steradian) or irradiance (directional) as given: the file's
        // candela and lux are not converted by the luminous efficacy.
        void Loader::add_light(int index, const Mat& world, int node) {
            const std::string where = "light " + std::to_string(index) + " (node " +
                                      std::to_string(node) + ")";
            const Json* ext = doc_.root().find("extensions");
            const Json* lamps = ext == nullptr ? nullptr : ext->find("KHR_lights_punctual");
            const Json* list = lamps == nullptr ? nullptr : lamps->find("lights");
            if (list == nullptr || index < 0 ||
                static_cast<std::size_t>(index) >= list->items.size()) {
                refuse(where + " does not exist");
                return;
            }
            const Json& l = list->items[static_cast<std::size_t>(index)];
            const std::string type = l.string_or("type", "");
            Vec3 colour;
            triple(l, "color", {1.0, 1.0, 1.0}, colour);
            const Colour power = l.number_or("intensity", 1.0) * colour;
            const Vec3 at = column(world, 3);
            const Vec3 toward = normalize(-1.0 * column(world, 2));
            if (l.has("range")) {
                note(where + ": range read, not used (a lamp is not cut off)");
            }
            if (type == "point") {
                out_.scene.points.push_back({at, power});
            } else if (type == "spot") {
                const Json* sp = l.find("spot");
                const Real inner = sp == nullptr ? 0.0 : sp->number_or("innerConeAngle", 0.0);
                const Real outer = sp == nullptr ? 0.25 * PI : sp->number_or("outerConeAngle", 0.25 * PI);
                out_.scene.spots.push_back({at, toward, inner, outer, power});
            } else if (type == "directional") {
                out_.scene.directionals.push_back({toward, power, 0.0});
            } else {
                refuse(where + ": type " + type + " is not read");
                return;
            }
            note(where + ": " + type + " light read; intensity as given, not converted from "
                 "candela or lux");
        }

        void Loader::add_camera(const Json& cam, const Mat& world, int node) {
            const std::string type = cam.string_or("type", "");
            if (type != "perspective") {
                note("camera of node " + std::to_string(node) + " is " + type +
                     ", not read");
                return;
            }
            if (have_camera_) {
                note("camera of node " + std::to_string(node) + " read, not the first");
                return;
            }
            const Json& p = cam.at("perspective");
            const Real yfov = p.at("yfov").number;
            if (!(yfov > 0.0 && yfov < PI)) {
                refuse("camera of node " + std::to_string(node) + ": yfov out of (0, pi)");
                return;
            }
            Camera c;
            c.eye = column(world, 3);
            c.forward = normalize(-1.0 * column(world, 2));
            const Vec3 up0 = normalize(column(world, 1));
            c.right = normalize(cross(c.forward, up0));
            c.up = cross(c.right, c.forward);
            c.tan_half_y = std::tan(0.5 * yfov);
            c.tan_half_x = c.tan_half_y * static_cast<Real>(width_) / static_cast<Real>(height_);
            c.width = width_;
            c.height = height_;
            camera_ = c;
            have_camera_ = true;
            note("camera: node " + std::to_string(node) + ", yfov " + std::to_string(yfov) +
                 " rad, the picture's aspect used (the file's aspectRatio is not)");
        }

        void Loader::add_primitive(const Json& prim, const Mat& world, int mesh,
                                   int node) {
            const std::string where = "mesh " + std::to_string(mesh) + " (node " +
                                      std::to_string(node) + ")";
            const int mode = static_cast<int>(prim.integer_or("mode", 4));
            if (mode < 4 || mode > 6) {
                ++mode_seen_["mode " + std::to_string(mode) + " (not a surface, not drawn)"];
                return;
            }
            if (prim.has("targets")) {
                refuse(where + ": morph targets");
                return;
            }
            const Json& attrs = prim.at("attributes");
            for (const auto& [name, v] : attrs.members) {
                (void)v;
                if (name == "POSITION" || name == "NORMAL" || name == "TEXCOORD_0" ||
                    name == "TANGENT") {
                    continue;
                }
                if (name == "COLOR_0") {
                    refuse(where + ": COLOR_0 (vertex colours multiply the base colour)");
                } else {
                    ++attribute_seen_[name];
                }
            }
            if (!attrs.has("POSITION")) {
                refuse(where + ": a primitive without POSITION");
                return;
            }
            const int pos_accessor = static_cast<int>(attrs.at("POSITION").number);
            if (doc_.is_sparse(pos_accessor)) {
                refuse(where + ": a sparse accessor");
                return;
            }
            const Accessed pos = doc_.read(pos_accessor);
            if (pos.components != 3) {
                refuse(where + ": POSITION is not VEC3");
                return;
            }
            const std::size_t nv = pos.values.size() / 3;
            Accessed nor, uv;
            if (const Json* a = attrs.find("NORMAL")) {
                nor = doc_.read(static_cast<int>(a->number));
            }
            if (const Json* a = attrs.find("TEXCOORD_0")) {
                uv = doc_.read(static_cast<int>(a->number));
            }
            Accessed tan;
            if (const Json* a = attrs.find("TANGENT")) {
                tan = doc_.read(static_cast<int>(a->number));
            }
            const bool has_tan = tan.components == 4 && tan.values.size() == 4 * nv;
            const bool has_nor = nor.components == 3 && nor.values.size() == 3 * nv;
            const bool has_uv = uv.components == 2 && uv.values.size() == 2 * nv;

            std::vector<std::uint32_t> index;
            if (const Json* a = prim.find("indices")) {
                index = doc_.read_indices(static_cast<int>(a->number));
            } else {
                for (std::size_t k = 0; k < nv; ++k) {
                    index.push_back(static_cast<std::uint32_t>(k));
                }
            }
            for (const std::uint32_t i : index) {
                if (i >= nv) {
                    refuse(where + ": an index past the vertices");
                    return;
                }
            }
            // The corner triples of the three drawing modes.
            std::vector<std::array<std::uint32_t, 3>> tris;
            if (mode == 4) {
                for (std::size_t k = 0; k + 2 < index.size(); k += 3) {
                    tris.push_back({index[k], index[k + 1], index[k + 2]});
                }
            } else if (mode == 5) {
                for (std::size_t k = 0; k + 2 < index.size(); ++k) {
                    tris.push_back(k % 2 == 0
                                       ? std::array<std::uint32_t, 3>{index[k], index[k + 1],
                                                                      index[k + 2]}
                                       : std::array<std::uint32_t, 3>{index[k], index[k + 2],
                                                                      index[k + 1]});
                }
            } else {
                for (std::size_t k = 1; k + 1 < index.size(); ++k) {
                    tris.push_back({index[k], index[k + 1], index[0]});
                }
            }

            const int material = prim.has("material")
                                     ? static_cast<int>(prim.at("material").number)
                                     : default_material();
            if (material < 0 || static_cast<std::size_t>(material) >= out_.materials.size()) {
                refuse(where + ": material " + std::to_string(material) + " does not exist");
                return;
            }
            if (out_.materials[static_cast<std::size_t>(material)].base_texture >= 0 &&
                !has_uv) {
                refuse(where + ": a textured material on a primitive without TEXCOORD_0");
                return;
            }
            const bool flip = determinant(world) < 0.0;
            const bool two_sided = out_.materials[static_cast<std::size_t>(material)].double_sided;

            // The triangles in the world, the winding kept as the file means it.
            std::vector<Triangle> made;
            std::vector<std::array<Vec3, 3>> made_nor;

            std::vector<std::array<std::uint32_t, 3>> kept;
            for (const auto& t : tris) {
                std::array<std::uint32_t, 3> c = t;
                if (flip) {
                    std::swap(c[1], c[2]);
                }
                std::array<Vec3, 3> p;
                std::array<Vec3, 3> src;
                for (int k = 0; k < 3; ++k) {
                    const std::size_t v = c[static_cast<std::size_t>(k)];
                    src[static_cast<std::size_t>(k)] = {pos.values[3 * v], pos.values[3 * v + 1],
                                                       pos.values[3 * v + 2]};
                    p[static_cast<std::size_t>(k)] =
                        transform_point(world, src[static_cast<std::size_t>(k)]);
                    if (!finite(p[static_cast<std::size_t>(k)])) {
                        refuse(where + ": a position is not finite");
                        return;
                    }
                }
                const Vec3 area2 = cross(src[1] - src[0], src[2] - src[0]);
                if (area2.x == 0.0 && area2.y == 0.0 && area2.z == 0.0) {
                    ++dropped_;
                    continue;
                }
                Triangle tri;
                tri.p = p;
                tri.material = material;
                tri.two_sided = two_sided;
                kept.push_back(c);
                std::array<Vec2, 3> u{};
                std::array<Vec3, 3> n;
                const Vec3 flat = normalize(cross(p[1] - p[0], p[2] - p[0]));
                for (int k = 0; k < 3; ++k) {
                    const std::size_t v = c[static_cast<std::size_t>(k)];
                    if (has_uv) {
                        u[static_cast<std::size_t>(k)] = {uv.values[2 * v], uv.values[2 * v + 1]};
                    }
                    n[static_cast<std::size_t>(k)] =
                        has_nor ? transform_normal(world, {nor.values[3 * v],
                                                           nor.values[3 * v + 1],
                                                           nor.values[3 * v + 2]})
                                : flat;
                }
                tri.uv = u;
                if (has_nor) {
                    tri.normal = n;
                }
                if (has_tan) {
                    const Real hand = determinant(world) < 0.0 ? -1.0 : 1.0;
                    for (int k = 0; k < 3; ++k) {
                        const std::size_t v = c[static_cast<std::size_t>(k)];
                        const std::size_t kk = static_cast<std::size_t>(k);
                        const Vec3 d = {tan.values[4 * v], tan.values[4 * v + 1], tan.values[4 * v + 2]};
                        const Real w = tan.values[4 * v + 3];
                        if (!(std::fabs(length(d) - 1.0) <= numerics().region_unit_length) ||
                            !(w == 1.0 || w == -1.0) ||
                            (has_nor && length(cross(d, n[kk])) == 0.0)) {
                            refuse(where + ": a TANGENT that is not a unit vector, a w that is not "
                                           "+1 or -1, or a tangent parallel to its normal");
                            return;
                        }
                        // The tangent's xyz by the node's matrix as a direction, its w times
                        // the sign of the matrix's determinant.
                        tri.tangent[kk] = normalize(d.x * column(world, 0) + d.y * column(world, 1) +
                                                    d.z * column(world, 2));
                        tri.tangent_w[kk] = hand * w;
                    }
                }
                made.push_back(tri);
                made_nor.push_back(n);
            }

            // A closed one-sided primitive of outward normals is a closed mesh: its
            // inside is opaque (docs/implementation.md 1). Closed: every directed edge
            // between welded vertices (equal positions) has its reverse once.
            if (!two_sided && !made.empty()) {
                std::map<std::array<Real, 3>, int> weld;
                auto id = [&](std::uint32_t v) {
                    const std::array<Real, 3> key{pos.values[3 * v], pos.values[3 * v + 1],
                                                  pos.values[3 * v + 2]};
                    return weld.emplace(key, static_cast<int>(weld.size())).first->second;
                };
                std::map<std::pair<int, int>, int> edges;
                for (const auto& c : kept) {
                    for (int k = 0; k < 3; ++k) {
                        ++edges[{id(c[static_cast<std::size_t>(k)]),
                                 id(c[static_cast<std::size_t>((k + 1) % 3)])}];
                    }
                }
                bool closed = true;
                for (const auto& [e, n] : edges) {
                    const auto back = edges.find({e.second, e.first});
                    closed = closed && n == 1 && back != edges.end() && back->second == 1 &&
                             e.first != e.second;
                }
                Real volume = 0.0;
                for (const Triangle& t : made) {
                    volume += dot(t.p[0], cross(t.p[1], t.p[2])) / 6.0;
                }
                if (closed && volume > 0.0) {
                    for (Triangle& t : made) {
                        t.mesh = meshes_made_;
                    }
                    ++meshes_made_;
                    ++closed_;
                } else if (closed) {
                    note(where + ": a closed surface with inward normals, kept as "
                                 "one-sided surfaces");
                }
            }
            triangles_of_[static_cast<std::size_t>(material)] +=
                static_cast<int>(made.size());
            for (std::size_t k = 0; k < made.size(); ++k) {
                out_.scene.triangles.push_back(made[k]);
                out_.normals.push_back(made_nor[k]);
            }
            ++instances_;
        }

        void Loader::add_mesh(int mesh, const Mat& world, int node) {
            const Json& ms = doc_.root().at("meshes");
            if (mesh < 0 || static_cast<std::size_t>(mesh) >= ms.items.size()) {
                refuse("node " + std::to_string(node) + " names mesh " +
                       std::to_string(mesh) + ", which does not exist");
                return;
            }
            for (const Json& prim : ms.items[static_cast<std::size_t>(mesh)].at("primitives").items) {
                add_primitive(prim, world, mesh, node);
            }
        }

        void Loader::walk(int node, const Mat& parent, int depth) {
            const Json& nodes = doc_.root().at("nodes");
            if (node < 0 || static_cast<std::size_t>(node) >= nodes.items.size() ||
                depth > static_cast<int>(nodes.items.size())) {
                refuse("node " + std::to_string(node) + " does not exist or the tree loops");
                return;
            }
            const Json& n = nodes.items[static_cast<std::size_t>(node)];
            Mat local;
            if (const Json* m = n.find("matrix")) {
                if (m->items.size() != 16) {
                    refuse("node " + std::to_string(node) + ": a matrix of other than 16 numbers");
                    return;
                }
                for (std::size_t k = 0; k < 16; ++k) {
                    local[k] = m->items[k].number;
                }
            } else {
                Vec3 t, s;
                triple(n, "translation", {0.0, 0.0, 0.0}, t);
                triple(n, "scale", {1.0, 1.0, 1.0}, s);
                std::array<Real, 4> q{0.0, 0.0, 0.0, 1.0};
                if (const Json* r = n.find("rotation")) {
                    for (std::size_t k = 0; k < 4 && k < r->items.size(); ++k) {
                        q[k] = r->items[k].number;
                    }
                }
                local = from_trs(t, q, s);
            }
            const Mat world = multiply(parent, local);
            if (n.has("skin")) {
                refuse("node " + std::to_string(node) + ": a skin");
            }
            if (const Json* m = n.find("mesh")) {
                add_mesh(static_cast<int>(m->number), world, node);
            }
            if (const Json* c = n.find("camera")) {
                const Json& cams = doc_.root().at("cameras");
                add_camera(cams.items.at(static_cast<std::size_t>(c->number)), world, node);
            }
            if (const Json* ex = n.find("extensions")) {
                if (const Json* l = ex->find("KHR_lights_punctual")) {
                    add_light(static_cast<int>(l->integer_or("light", 0)), world, node);
                }
            }
            if (const Json* ch = n.find("children")) {
                for (const Json& c : ch->items) {
                    walk(static_cast<int>(c.number), world, depth + 1);
                }
            }
        }

        std::string Loader::finish_report() const {
            std::ostringstream r;
            r << "glTF " << out_.scene.name << ": " << out_.scene.triangles.size()
              << " triangles in " << instances_ << " primitives (" << closed_
              << " closed meshes), " << out_.materials.size() << " materials, "
              << out_.scene.regions.size() << " regions, " << dropped_
              << " zero-area triangles dropped\n";
            r << "convention: a triangle is two-sided where its material is doubleSided, "
                 "else one-sided (from behind it absorbs); a metal of roughness 0 is a "
                 "mirror, metallic 0 with roughness 1 a Lambert surface of the base colour\n";
            for (const auto& [name, n] : attribute_seen_) {
                r << "attribute " << name << " read, not used (" << n << " primitives)\n";
            }
            for (const auto& [name, n] : mode_seen_) {
                r << name << ": " << n << " primitives\n";
            }
            for (const std::string& s : report_) {
                r << s << '\n';
            }
            return r.str();
        }

        GltfScene Loader::run() {
            const Json& root = doc_.root();
            const std::string version = root.at("asset").string_or("version", "");
            if (version.rfind("2.", 0) != 0) {
                throw std::invalid_argument("glTF: asset version " + version +
                                            " is not 2.x");
            }
            if (const Json* req = root.find("extensionsRequired")) {
                for (const Json& e : req->items) {
                    if (read_extensions().count(e.text) == 0) {
                        refuse("extensionsRequired names " + e.text + ", which is not read");
                    }
                }
            }
            if (const Json* used = root.find("extensionsUsed")) {
                for (const Json& e : used->items) {
                    if (read_extensions().count(e.text) == 0) {
                        note("extension " + e.text + " is used by the file and not read");
                    }
                }
            }
            for (const char* key : {"animations", "skins"}) {
                if (const Json* a = root.find(key)) {
                    if (!a->items.empty()) {
                        note(std::string(key) + ": " + std::to_string(a->items.size()) +
                             " in the file, not applied (the static state is read)");
                    }
                }
            }

            const std::size_t slash = path_.find_last_of('/');
            const std::string file = slash == std::string::npos ? path_ : path_.substr(slash + 1);
            const std::string stem = file.substr(0, file.find_last_of('.'));
            out_.scene.name = stem;
            const std::size_t dot = path_.find_last_of('.');
            const std::string regions_path =
                (dot == std::string::npos || (slash != std::string::npos && dot < slash)
                     ? path_
                     : path_.substr(0, dot)) +
                ".regions";

            read_materials();
            triangles_of_.assign(out_.materials.size(), 0);

            RegionFile rf;
            if (std::filesystem::exists(regions_path)) {
                rf = read_region_file(regions_path);
            } else {
                refuse("no regions file " + regions_path +
                       " (a scene file gives its regions: cutting is not part of the "
                       "algorithm)");
            }
            apply_overrides(rf);
            out_.scene.regions = rf.regions;
            out_.scene.environment = rf.environment;
            for (const PointLamp& l : rf.points) out_.scene.points.push_back(l);
            for (const SpotLamp& l : rf.spots) out_.scene.spots.push_back(l);
            for (const DirectionalLamp& l : rf.directionals) out_.scene.directionals.push_back(l);

            // The scene's roots, depth first.
            std::vector<int> roots;
            const Json* nodes = root.find("nodes");
            const long scene_index = root.integer_or("scene", 0);
            if (const Json* scenes = root.find("scenes")) {
                if (scene_index < 0 ||
                    static_cast<std::size_t>(scene_index) >= scenes->items.size()) {
                    throw std::invalid_argument("glTF: the scene " + std::to_string(scene_index) +
                                                " does not exist");
                }
                for (const Json& n : scenes->items[static_cast<std::size_t>(scene_index)]
                                         .at("nodes")
                                         .items) {
                    roots.push_back(static_cast<int>(n.number));
                }
                if (scenes->items.size() > 1) {
                    note("scene " + std::to_string(scene_index) + " of " +
                         std::to_string(scenes->items.size()) + " read");
                }
            } else if (nodes != nullptr) {
                std::set<int> child;
                for (const Json& n : nodes->items) {
                    if (const Json* ch = n.find("children")) {
                        for (const Json& c : ch->items) {
                            child.insert(static_cast<int>(c.number));
                        }
                    }
                }
                for (int k = 0; k < static_cast<int>(nodes->items.size()); ++k) {
                    if (child.count(k) == 0) {
                        roots.push_back(k);
                    }
                }
            }
            if (nodes != nullptr) {
                for (const int r : roots) {
                    walk(r, identity(), 0);
                }
            }
            if (out_.scene.triangles.empty()) {
                refuse("the scene has no triangles");
            }
            map_materials();

            if (have_camera_) {
                out_.scene.camera = camera_;
            } else if (rf.has_camera) {
                Camera c = look_at(rf.eye, rf.target, 90.0, width_, height_);
                c.tan_half_y = std::tan(0.5 * rf.fov_y_degrees * PI / 180.0);
                c.tan_half_x = c.tan_half_y * static_cast<Real>(width_) / static_cast<Real>(height_);
                out_.scene.camera = c;
                note("camera: the regions file's");
            } else {
                refuse("no camera in the file or in the regions file");
            }

            try {
                validate_materials(out_.scene);
            } catch (const std::invalid_argument& e) {
                refuse(e.what());
            }
            try {
                validate_lamps(out_.scene);
            } catch (const std::invalid_argument& e) {
                refuse(e.what());
            }
            if (!refusals_.empty()) {
                std::string all = "glTF " + path_ + " refused:";
                for (const std::string& r : refusals_) {
                    all += "\n  - " + r;
                }
                throw std::invalid_argument(all);
            }
            out_.report = finish_report();
            return std::move(out_);
        }

    }  // namespace

    GltfScene load_gltf(const std::string& path, int width, int height) {
        return Loader(path, width, height).run();
    }

}  // namespace bolt
