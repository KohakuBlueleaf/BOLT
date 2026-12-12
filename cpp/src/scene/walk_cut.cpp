// The cut of a walk by the largest albedo (docs/implementation.md 5).
#include "bolt/scene/scenes.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/vertex_normals.hpp"
#include "bolt/core/numerics.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/regions.hpp"

namespace bolt {

    int walk_cut(Real rho_max) {
        return walk_cut(rho_max, numerics().walk_cut_weight);
    }

    int sharp_chain_cut(Real k_max) {
        return walk_cut(k_max, numerics().sharp_chain_cut_weight);
    }

    int walk_cut(Real rho_max, Real weight) {
        if (!(rho_max >= 0.0 && rho_max < 1.0)) {
            throw std::invalid_argument("walk_cut: an albedo must lie in [0, 1), not " +
                                        std::to_string(rho_max));
        }
        int n = 1;
        for (Real w = rho_max; w > weight; w *= rho_max) {
            ++n;
        }
        return n;
    }

    Real largest_albedo(const Scene& scene) {
        // Each material a surface uses, once: rho's largest channel, or the rough law's
        // largest directional albedo (docs/implementation.md 13.1).
        std::vector<char> used(scene.materials.size(), 0);
        for (const Triangle& t : scene.triangles) {
            used[static_cast<std::size_t>(t.material)] = 1;
        }
        Real rho = 0.0;
        for (std::size_t m = 0; m < used.size(); ++m) {
            if (used[m]) {
                rho = std::max(rho, albedo_bound(scene.materials[m]));
            }
        }
        // A medium that can scatter (docs/implementation.md 13).
        for (const Medium& m : scene.media) {
            if (m.extinction > 0.0) {
                rho = std::max({rho, m.albedo.x, m.albedo.y, m.albedo.z});
            }
        }
        return rho;
    }

}  // namespace bolt
