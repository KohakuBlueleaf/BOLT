// The meshes of a glTF file: a primitive, a mesh, the walk of the node tree.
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

    namespace {

        bool finite(Vec3 v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

    }  // namespace

    namespace gltf_detail {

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

    }  // namespace gltf_detail

}  // namespace bolt
