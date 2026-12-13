// The toy scenes of direct light through two partly covered sheets, and through them by a mirror.
#include "bolt/scene/toy_scenes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <limits>
#include <stdexcept>
#include <utility>
#include "bolt/core/squares.hpp"
#include "kit.hpp"
#include "parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace toy_detail;

    namespace {

        // A partly covered sheet: a metallic-roughness material of BASE COLOUR 0 and coverage `cover` (BLEND, alpha
        // factor `cover`, no texture: the coverage is `cover` at every point and every angle). The sheet only
        // covers: a line through it keeps 1 - cover of its light and the rest is absorbed; it reflects nothing.
        // (With a base colour above 0 the pixel at P holds, besides the direct light, the light the sheets
        // reflect: the lamp of the mirror scene lights the sheets' undersides at 0.8 and 1.2 and they light P;
        // the first version had 0.3 and its expected value was not what the picture holds, see below.)
        int sheet_material(Kit& k, Real cover) {
            Material m;
            m.rho = {0.0, 0.0, 0.0};
            // A plain Lambert surface of albedo 0, NOT a glTF metallic-roughness one: that model has a dielectric
            // specular lobe (F0 = 0.04) that a base colour of 0 does not remove, and the sheets then reflect the
            // lamp's image to P (see the mirror scene).
            m.opacity.mode = AlphaMode::BLEND;
            m.opacity.factor = cover;
            k.scene.materials.push_back(m);
            return static_cast<int>(k.scene.materials.size()) - 1;
        }

        // A horizontal sheet (two-sided: a line passes it from either side) of half side `half` at height y,
        // with a thin region round it.
        void horizontal_sheet(Kit& k, const std::string& name, Real y, Real half, int material) {
            const std::size_t first = k.scene.triangles.size();
            k.quad({-half, y, -half}, 2.0 * half * X, 2.0 * half * Z, -1.0 * Y, material, -1);
            for (std::size_t t = first; t < k.scene.triangles.size(); ++t) {
                k.scene.triangles[t].two_sided = true;
            }
            k.region(name, {-half, Real(y - 0.02), -half}, {half, Real(y + 0.02), half});
        }

    }  // namespace

    namespace toy_detail {

        Scene toy_two_sheets(int w, int h) {
            Kit k("toy_two_sheets");
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({FLOOR_RHO, FLOOR_RHO, FLOOR_RHO}));
            lamp_down(k, "lamp", 0.0, 0.0, SHEET_LAMP_H, SHEET_LAMP_HALF, SHEET_LAMP_HALF, SHEET_LAMP_L);
            horizontal_sheet(k, "sheet_a", SHEET_Y_A, 1.5, sheet_material(k, SHEET_COVER_A));
            horizontal_sheet(k, "sheet_b", SHEET_Y_B, 1.5, sheet_material(k, SHEET_COVER_B));
            k.camera({1.0, 0.4, 1.0}, {0.0, 0.05, 0.0}, 50.0, w,
                     h);  // below the sheets: P is seen with nothing between
            return k.scene;
        }

        Scene toy_two_sheets_mirror(int w, int h) {
            Kit k("toy_two_sheets_mirror");
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({FLOOR_RHO, FLOOR_RHO, FLOOR_RHO}));
            k.slab("mirror", {-3.0, 2.0, -3.0}, {3.0, 2.1, 3.0}, k.mirror({MIRROR_RHO, MIRROR_RHO, MIRROR_RHO}));
            const int lit = lambert(k, {}, {SHEET_LAMP_L, SHEET_LAMP_L, SHEET_LAMP_L});
            k.quad({Real(1.0 - MIRROR_LAMP_HALF), 0.002, Real(-MIRROR_LAMP_HALF)}, 2.0 * MIRROR_LAMP_HALF * X,
                   2.0 * MIRROR_LAMP_HALF * Z, Y, lit, -1);
            k.region("lamp", {Real(1.0 - MIRROR_LAMP_HALF), 0.0, Real(-MIRROR_LAMP_HALF)},
                     {Real(1.0 + MIRROR_LAMP_HALF), 0.02, Real(MIRROR_LAMP_HALF)});
            horizontal_sheet(k, "sheet_a", SHEET_Y_A, 1.5, sheet_material(k, SHEET_COVER_A));
            horizontal_sheet(k, "sheet_b", SHEET_Y_B, 1.5, sheet_material(k, SHEET_COVER_B));
            k.camera({-1.0, 0.4, 1.0}, {0.0, 0.05, 0.0}, 50.0, w, h);  // below the sheets
            return k.scene;
        }

    }  // namespace toy_detail

}  // namespace bolt
