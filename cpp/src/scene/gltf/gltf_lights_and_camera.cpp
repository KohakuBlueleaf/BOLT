// The punctual lights and the cameras of a glTF file.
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

    }  // namespace gltf_detail

}  // namespace bolt
