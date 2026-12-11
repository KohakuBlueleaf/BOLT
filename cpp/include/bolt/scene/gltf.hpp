// A scene read from a glTF 2.0 file (.gltf with its buffers, or .glb) and its regions
// file. The file gives surfaces, materials and the camera; the regions file (the same
// path with the extension .regions) gives the regions, which glTF has no word for
// (docs/implementation.md 1: the scene file gives the regions), and may give a camera
// and material overrides. What the ray end cannot hold yet is refused at load, naming
// it; what is read and not used is named in the load report.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // A glTF material's factors as the file gives them (the defaults of the
    // specification where it gives none), kept beside the Material made of them.
    struct GltfMaterial {
        std::string name;
        std::array<Real, 4> base_colour{1.0, 1.0, 1.0, 1.0};
        Real metallic = 1.0, roughness = 1.0;
        Colour emissive{};
        Real emissive_strength = 1.0;
        bool double_sided = false;
        std::string alpha_mode = "OPAQUE";
        Real alpha_cutoff = 0.5;
        // KHR_materials_clearcoat: the factor and roughness, and the glTF textures that
        // multiply them (-1: none); the base colour's alpha is base_colour[3].
        Real coat_factor = 0.0, coat_roughness = 0.0;
        int coat_texture = -1, coat_roughness_texture = -1;
        // normalTexture (texCoord 0, no transform) and its scale.
        int normal_texture = -1;
        Real normal_scale = 1.0;
        // KHR_materials_transmission, _ior, _volume.
        Real transmission = 0.0, ior = 1.5, thickness = 0.0;
        Real attenuation_distance = 0.0;  // 0: infinite (the specification's default)
        Colour attenuation_colour{1.0, 1.0, 1.0};
        // The glTF texture of baseColorTexture (texCoord 0, no KHR_texture_transform),
        // or -1.
        int base_texture = -1;
        // The texture slots the material names and the scene cannot hold (by slot name;
        // an extension by "extension:NAME"), refused where a triangle uses the material.
        std::vector<std::string> textures;
    };

    // What a glTF file gave besides the Scene: the materials' factors (materials[k]
    // belongs to Scene::materials[k]; a material the file leaves out of a primitive is
    // the specification's default, appended last), each scene triangle's corners'
    // normals (NORMAL, transformed to the world; the flat normal where it has none), and
    // the load report. The corners' UV (TEXCOORD_0) are in Scene::triangles.
    struct GltfScene {
        Scene scene;
        std::vector<GltfMaterial> materials;
        std::vector<std::array<Vec3, 3>> normals;
        std::string report;
    };

    // One line `material NAME KEY values` of a regions file: NAME is a material's name
    // or #INDEX; KEY base_colour (3 numbers), emissive (3: the radiance, replacing the
    // factor times its strength), metallic or roughness (1).
    struct MaterialOverride {
        std::string material, key;
        std::vector<Real> values;
    };

    // The regions file: lines (blank lines and lines beginning with # skipped)
    //   box NAME lo_x lo_y lo_z hi_x hi_y hi_z          an axis-aligned box
    //   obox NAME c_x c_y c_z a0 a1 a2 h_x h_y h_z      an oriented box (a0, a1, a2 three
    //                                                   orthonormal axes, 3 numbers each;
    //                                                   h the half-extents)
    //   polyhedron NAME F                               a convex region of F faces,
    //   face n_x n_y n_z p_x p_y p_z u_x u_y u_z        followed by F face lines
    //   camera e_x e_y e_z t_x t_y t_z FOV_Y_DEGREES    the camera, when the file has none
    //   environment r g b                               the environment's radiance
    //   point x y z r g b                               a point light (intensity)
    //   spot x y z ax ay az inner outer r g b           a spot light (axis a, angles in radians)
    //   directional dx dy dz r g b [half_angle]         a directional light (irradiance)
    //   material NAME KEY values...                     an override (MaterialOverride)
    struct RegionFile {
        std::vector<Region> regions;
        bool has_camera = false;
        Vec3 eye, target;
        Real fov_y_degrees = 0.0;
        Colour environment{};
        std::vector<PointLamp> points;
        std::vector<SpotLamp> spots;
        std::vector<DirectionalLamp> directionals;
        std::vector<MaterialOverride> overrides;
    };

    // Reads a regions file; throws std::invalid_argument naming the line of a fault.
    RegionFile read_region_file(const std::string& path);

    // The scene of the glTF file at `path` (its default scene, else scene 0) with the
    // regions file `path` with the extension .regions, for a picture of width x height.
    // The camera is the first perspective camera of the scene's nodes, else the regions
    // file's; its vertical field of view is the file's, the horizontal one that and the
    // picture's aspect. A triangle is two-sided where its material is doubleSided. Throws
    // std::invalid_argument listing every refusal.
    GltfScene load_gltf(const std::string& path, int width, int height);

}  // namespace bolt
