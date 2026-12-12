// The materials of a glTF file: read, overridden by the regions file, mapped to the scene's, and their textures.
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
#include "gltf_loader.hpp"

namespace bolt {

    using namespace gltf_detail;

    namespace gltf_detail {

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

    }  // namespace gltf_detail

}  // namespace bolt
