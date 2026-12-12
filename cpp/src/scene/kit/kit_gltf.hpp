// A glTF 2.0 file written by the kit and read back by the repository's own reader (private to
// scene/): the kit's scenes of opacity and the clear coat are given to the reader this way, so
// that what the reader fills is what the scene holds.
#pragma once

#include <string>
#include <vector>

#include "bolt/scene/gltf.hpp"
#include "bolt/scene/image.hpp"

namespace bolt {

    class KitGltf {
    public:
        // A mesh of triangles (corner positions, optional TEXCOORD_0 per vertex, indices) with
        // the material `material`; its index.
        // `normal` and `tangent` (xyz, w = 1) are written when given, one for each vertex.
        int mesh(const std::vector<Vec3>& position, const std::vector<Vec2>& uv,
                 const std::vector<unsigned>& index, int material,
                 const std::vector<Vec3>& normal = {}, const std::vector<Vec3>& tangent = {});
        // A node of the mesh at `translation`.
        void node(int mesh, Vec3 translation);
        // A material by the JSON text of its members (without the braces); its index.
        int material(const std::string& members);
        // A texture of the picture (clamped in both axes when `clamp`, else repeating,
        // bilinear); its index.
        int texture(const Image& image, bool clamp);
        // A line of the regions file.
        void region_line(const std::string& line);

        // Writes the file and its regions file to a folder of its own, reads it for a picture
        // of width x height and removes the folder. Throws what load_gltf throws.
        GltfScene load(const std::string& name, int width, int height) const;

    private:
        std::string bin_, meshes_, nodes_, materials_, textures_, images_, samplers_, regions_;
        std::string views_, accessors_;
        int mesh_count_ = 0, node_count_ = 0, material_count_ = 0, texture_count_ = 0,
            view_count_ = 0, accessor_count_ = 0;
        std::string add_view(const std::string& data);
        int accessor(const std::string& data, int component_type, int count, const char* type,
                     const std::string& extra);
    };

}  // namespace bolt
