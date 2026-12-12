// The loader of a glTF 2.0 file: the parts several stages share.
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

    namespace gltf_detail {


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

    }  // namespace gltf_detail

}  // namespace bolt
