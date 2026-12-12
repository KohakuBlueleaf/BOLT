// The loader of a glTF 2.0 file (private to the scene module): its state, and the stages it runs in the files
// of this folder (the transforms of the node tree, the materials, the lights and the camera, the geometry, the run).
#pragma once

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

    namespace gltf_detail {


        // A 4 x 4 matrix, column-major as glTF writes it: element (row, col) at
        // [4 * col + row].
        using Mat = std::array<Real, 16>;

        Mat identity();

        Mat multiply(const Mat& a, const Mat& b);

        // T R S of a node's translation, rotation (the quaternion x y z w) and scale.
        Mat from_trs(Vec3 t, std::array<Real, 4> q, Vec3 s);

        Vec3 column(const Mat& m, int c);

        Vec3 transform_point(const Mat& m, Vec3 p);

        // The determinant of the matrix's upper 3 x 3.
        Real determinant(const Mat& m);

        // A normal by the inverse transpose of the upper 3 x 3, unit length.
        Vec3 transform_normal(const Mat& m, Vec3 n);

        void triple(const Json& j, const char* key, Vec3 otherwise, Vec3& out);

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

    }  // namespace gltf_detail

}  // namespace bolt
