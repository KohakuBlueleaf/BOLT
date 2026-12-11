// The scene as every stage sees it (docs/implementation.md 1): surfaces, materials,
// regions, the camera. A region's faces and their own two axes are defined in
// geometry/convex_region.hpp, once.
#pragma once

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/colour.hpp"
#include "bolt/core/frame.hpp"
#include "bolt/core/vec.hpp"
#include "bolt/geometry/convex_region.hpp"
#include "bolt/material/clearcoat_law.hpp"
#include "bolt/material/opacity.hpp"
#include "bolt/scene/lamps.hpp"
#include "bolt/scene/texture.hpp"

namespace bolt {

    // glTF's normalTexture of a material: the scene's texture (a tangent-space normal, its
    // three channels read as linear numbers c / 255 and mapped to [-1, 1] as 2 c - 1; texCoord
    // 0) and the `scale` that multiplies the x and y of the mapped normal before it is
    // normalised. No normal map: texture -1.
    struct NormalMap {
        int texture = -1;
        Real scale = 1.0;
        bool present() const { return texture >= 0; }
    };

    // The vertex data of one triangle that a normal map needs, in the order of its corners:
    // NORMAL, TANGENT's xyz and its handedness w (+1 or -1). Read where the triangle's
    // material has a normal texture; `has_*` say which the file gave.
    struct VertexFrame {
        bool has_normal = false, has_tangent = false;
        std::array<Vec3, 3> normal{}, tangent{};
        std::array<Real, 3> tangent_w{};
    };

    // A surface's material (docs/implementation.md 1 and 11): a Lambert reflector that
    // may emit (albedo rho in [0, 1) a channel, emitted radiance), or a mirror
    // (`mirror`: one branch, the reflected direction, with weight rho in [0, 1) a
    // channel). A mirror may emit as a Lambert emitter does: that light is met by
    // lines only (never drawn by next-event estimation: a shadow ray does not pass a
    // sharp surface), so a line counts it whenever it meets it. `gltf`: the surface of
    // the glTF 2.0 material model (docs/implementation.md 13), `rho` its base colour;
    // it does not emit.
    struct Material {
        Colour rho;
        Colour emitted;
        bool mirror = false;
        // The scene's texture (Scene::textures) multiplying rho over the surface, or -1:
        // the base colour of a point is rho times the texture's linear colour there
        // (scene/base_colour.hpp).
        int base_texture = -1;
        bool gltf = false;
        // The metallic-roughness surface (13.1): metallic and roughness in [0, 1].
        Real metallic = 0.0, roughness = 1.0;
        // The transmitting surface (13.2): transmission in [0, 1], the index of the
        // inside of a closed mesh (the outside is 1), the volume's attenuation sigma
        // (per unit length, a channel).
        Real transmission = 0.0, ior = 1.5;
        Colour attenuation{};
        // Opacity (13.5) and the clear coat (13.6): opaque and uncoated by default.
        OpacityLaw opacity{};
        ClearCoatLaw coat{};
        // The normal map (docs/implementation.md 1.2): glTF's normalTexture.
        NormalMap normal{};
    };

    // A triangle; its front side is the side its counter-clockwise normal looks out of.
    struct Triangle {
        std::array<Vec3, 3> p;
        int material = 0;
        bool two_sided = false;
        // The closed mesh the triangle belongs to, or -1: the inside of a closed mesh
        // is opaque.
        int mesh = -1;
        // The texture coordinates of the three corners (glTF's: (0, 0) the image's upper
        // left); read where the material has a texture.
        std::array<Vec2, 3> uv{};
        // The unit normals at the three corners (docs/implementation.md 13.4), interpolated
        // by the barycentric weights at a hit for the lobes' normal; none (all 0) for a
        // flat triangle, whose geometric normal the lobes take.
        std::array<Vec3, 3> normal{};
        bool smooth() const { return dot(normal[0], normal[0]) > 0.0; }
    };

    // A pinhole camera: pixel (i, j) of width x height looks along
    // forward + (2 (i + 0.5) / width - 1) * tan_half_x * right - (2 (j + 0.5) / height
    // - 1) * tan_half_y * up.
    struct Camera {
        Vec3 eye, forward, right, up;
        Real tan_half_x = 0.0, tan_half_y = 0.0;
        int width = 0, height = 0;
    };

    // A homogeneous participating medium filling one region, its whole content
    // (docs/implementation.md 13): the extinction (per unit length, one for the three
    // channels), the albedo a channel in [0, 1), the Henyey-Greenstein phase function's
    // mean cosine g in (-1, 1), and the radiance a collision emits (the medium emits
    // extinction x emitted per unit length).
    struct Medium {
        int region = -1;
        Real extinction = 0.0;
        Colour albedo;
        Real g = 0.0;
        Colour emitted;
    };

    struct Scene {
        std::string name;
        std::vector<Material> materials;
        std::vector<Triangle> triangles;
        // The textures the materials name (Material::base_texture).
        std::vector<Texture> textures;
        // Empty, or one VertexFrame for each triangle of `triangles` (zero for a triangle
        // whose material has no normal texture): filled only where a normal map is present.
        std::vector<VertexFrame> frames;
        std::vector<Region> regions;
        // The media, each filling a region of its own (docs/implementation.md 13).
        std::vector<Medium> media;
        Camera camera;
        // The environment's radiance, arriving from every direction
        // (docs/implementation.md 4.1): the object beyond the sink; zero unless the
        // scene sets it.
        Colour environment{};
        // The lamps with no geometry and the sky (docs/implementation.md 1.3). The sky map
        // and a non-zero `environment` are exclusive: the environment is one or the other.
        std::vector<PointLamp> points;
        std::vector<SpotLamp> spots;
        std::vector<DirectionalLamp> directionals;
        SkyMap sky;
    };

    // Throws std::invalid_argument(message) if a region of the scene is not a box: what
    // a stage built for boxes only says before it starts.
    inline void require_boxes(const Scene& scene, const char* message) {
        for (const Region& r : scene.regions) {
            if (!r.is_box()) {
                throw std::invalid_argument(message);
            }
        }
    }

}  // namespace bolt
