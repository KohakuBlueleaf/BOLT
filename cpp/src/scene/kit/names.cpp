// The scenes of the scene kit by name.
#include "bolt/scene/kit_scenes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include "bolt/core/squares.hpp"
#include "bolt/scene/gltf.hpp"
#include "bolt/scene/scenes.hpp"
#include "kit.hpp"
#include "complex/kit_complex.hpp"
#include "kit_gltf.hpp"
#include "scene_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace kit_scene_detail;

    std::vector<std::string> kit_scene_names() {
        return {"mat_diffuse",
                "contact_stage",
                "cell_contact",
                "cell_turned",
                "cell_motion_a",
                "cell_motion_b",
                "cell_motion_free_a",
                "cell_motion_free_b",
                "env_constant",
                "cell_medium",
                "glass_ball_in_fog",
                "tex_base",
                "mat_plastic",
                "mat_metal",
                "mat_rough_row",
                "cell_instances",
                "cell_instances_unique",
                "blog_phen_metal",
                "blog_phen_mixed",
                "blog_ladder",
                "light_rect",
                "mat_glass_solid",
                "contact_plate",
                "contact_plate_lifted",
                "gs_block",
                "gs_plate",
                "gs_block_lifted",
                "gs_block_lifted2",
                "gs_block_lifted3",
                "gs_glass_stack",
                "gs_glass_beside",
                "gs_glass_by_box",
                "gs_mirror_cell",
                "gs_glass_wall",
                "gs_ball_near",
                "blog_spheres",
                "blog_phen_spheres",
                "point_room",
                "point_fog",
                "spot_room",
                "sun_room",
                "sky_room",
                "opacity_leaf",
                "opacity_pane",
                "coat_ball",
                "normal_plate",
                "reading_room",
                "arcade",
                "workshop",
                "blog_contract_room",
                "touch_glass_g0",
                "touch_glass_g3",
                "touch_glass_g5",
                "touch_emit_g0",
                "touch_emit_g3",
                "touch_emit_g5",
                "touch_mask_g0",
                "touch_mask_g3",
                "touch_mask_g5",
                "blog_mirror",
                "blog_bleed",
                "blog_nextroom",
                "blog_swap_room",
                "blog_readout_room",
                "cert_mixed",
                "cert_sheet",
                "cert_zero",
                "cert_close"};
    }

    Scene kit_scene_by_name(const std::string& name, int width, int height) {
        if (name == "mat_diffuse")
            return mat_diffuse(width, height);
        if (name == "contact_stage")
            return contact_stage(width, height);
        if (name == "cell_contact")
            return cell_contact(width, height);
        if (name == "cell_turned")
            return cell_turned(width, height);
        if (name == "cell_motion_a")
            return cell_motion(name, 0.0, false, width, height);
        if (name == "cell_motion_b")
            return cell_motion(name, 0.0, true, width, height);
        if (name == "cell_motion_free_a")
            return cell_motion(name, 0.6, false, width, height);
        if (name == "cell_motion_free_b")
            return cell_motion(name, 0.6, true, width, height);
        if (name == "mat_plastic")
            return mat_plastic(width, height);
        if (name == "cert_mixed")
            return cert_mixed(width, height);
        if (name == "cert_sheet")
            return cert_sheet(width, height);
        if (name == "cert_zero")
            return cert_zero(width, height);
        if (name == "cert_close")
            return cert_close(width, height);
        if (name == "mat_metal")
            return mat_metal(width, height);
        if (name == "mat_rough_row")
            return mat_rough_row(width, height);
        if (name == "cell_instances" || name == "cell_instances_unique")
            return cell_instances(name, width, height);
        if (name == "blog_phen_metal")
            return blog_phen_metal(width, height);
        if (name == "blog_phen_mixed")
            return blog_phen_mixed(width, height);
        if (name == "blog_ladder")
            return blog_ladder(width, height);
        if (name == "mat_glass_solid")
            return mat_glass_solid(width, height);
        if (name == "contact_plate")
            return contact_plate(name, 0.0, width, height);
        if (name == "contact_plate_lifted")
            return contact_plate(name, 0.05, width, height);
        if (name == "gs_block")
            return glass_block(name, false, 0.0, width, height);
        if (name == "gs_plate")
            return glass_block(name, true, 0.0, width, height);
        if (name == "gs_block_lifted")
            return glass_block(name, false, 0.5 / 1000.0, width, height);
        if (name == "gs_block_lifted2")
            return glass_block(name, false, 0.5 / 100000.0, width, height);
        if (name == "gs_block_lifted3")
            return glass_block(name, false, 0.5 / 100.0, width, height);
        if (name == "gs_glass_stack")
            return glass_contents(name, 0, width, height);
        if (name == "gs_glass_beside")
            return glass_contents(name, 1, width, height);
        if (name == "gs_glass_by_box")
            return glass_contents(name, 2, width, height);
        if (name == "gs_mirror_cell")
            return gs_mirror_cell(width, height);
        if (name == "gs_glass_wall")
            return gs_glass_wall(width, height);
        if (name == "gs_ball_near")
            return gs_ball_near(width, height);
        if (name == "blog_spheres")
            return blog_spheres(width, height);
        if (name == "blog_phen_spheres")
            return blog_phen_spheres(width, height);
        if (name == "opacity_leaf")
            return opacity_leaf(width, height);
        if (name == "opacity_pane")
            return opacity_pane(width, height);
        if (name == "coat_ball")
            return coat_ball(width, height);
        if (name == "touch_glass_g0")
            return touching(0, 0.0, width, height);
        if (name == "touch_glass_g3")
            return touching(0, 0.001, width, height);
        if (name == "touch_glass_g5")
            return touching(0, 1.0 / 100000.0, width, height);
        if (name == "touch_emit_g0")
            return touching(1, 0.0, width, height);
        if (name == "touch_emit_g3")
            return touching(1, 0.001, width, height);
        if (name == "touch_emit_g5")
            return touching(1, 1.0 / 100000.0, width, height);
        if (name == "touch_mask_g0")
            return touching(2, 0.0, width, height);
        if (name == "touch_mask_g3")
            return touching(2, 0.001, width, height);
        if (name == "touch_mask_g5")
            return touching(2, 1.0 / 100000.0, width, height);
        if (name == "blog_contract_room")
            return blog_contract_room(width, height);
        if (name == "reading_room")
            return kit_reading_room(width, height);
        if (name == "arcade")
            return kit_arcade(width, height);
        if (name == "workshop")
            return kit_workshop(width, height);
        if (name == "normal_plate")
            return normal_plate(width, height);
        if (name == "point_room")
            return point_room(width, height);
        if (name == "point_fog")
            return point_fog(width, height);
        if (name == "spot_room")
            return spot_room(width, height);
        if (name == "sun_room")
            return sun_room(width, height);
        if (name == "sky_room")
            return sky_room(width, height);
        if (name == "light_rect")
            return light_rect(width, height);
        if (name == "tex_base")
            return tex_base(width, height);
        if (name == "cell_medium")
            return cell_medium(width, height);
        if (name == "glass_ball_in_fog")
            return glass_ball_in_fog(width, height);
        if (name == "env_constant")
            return env_constant(width, height);
        if (name == "blog_mirror")
            return blog_mirror(width, height);
        if (name == "blog_bleed")
            return blog_bleed(width, height);
        if (name == "blog_nextroom")
            return blog_nextroom(width, height);
        if (name == "blog_swap_room")
            return blog_swap_room(width, height);
        if (name == "blog_readout_room")
            return blog_readout_room(width, height);
        // A glTF file (with its regions file beside it) by its path.
        const auto ends = [&](const std::string& tail) {
            return name.size() > tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
        };
        if (ends(".gltf") || ends(".glb")) {
            return load_gltf(name, width, height).scene;
        }
        throw std::invalid_argument("unknown scene: " + name);
    }

}  // namespace bolt
