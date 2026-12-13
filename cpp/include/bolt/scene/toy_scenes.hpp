// The toy scenes (docs/implementation.md 10.2): hand-made scenes of a few surfaces whose right answer is known
// in closed form. Each is a scene like any other (run by read_scene and read_bench, no check program), and each
// carries the closed form: the expected values, written where the scene is made and printed by the bench.
#pragma once

#include <string>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // One value the closed form gives for a scene: what it is (`label`, with the place it is taken at), its value
    // and how it follows (`meaning`: the formula in words).
    struct ToyExpected {
        std::string label;
        Real value = 0.0;
        std::string meaning;
        // 1: the lower end of a band, 2: its upper end (the line after it): the measured value belongs between.
        int band = 0;
    };

    // The names: toy_uniform, toy_ramp, toy_narrow_beam, toy_identity_10, toy_corner_layers, toy_two_sheets,
    // toy_two_sheets_mirror, toy_occluders_none, toy_occluders_slits, toy_occluders_overlap,
    // toy_occluders_small_lamp, toy_fog_slab, toy_fog_sheet, toy_black_channel.
    std::vector<std::string> toy_scene_names();

    // The scene by name, for a picture of width x height; an unknown name throws std::invalid_argument.
    Scene toy_scene_by_name(const std::string& name, int width, int height);

    // The furnace of crossings (for the control path tracer; no regions): a closed room [-1.5, 1.5] x [0, 2] x
    // [-2, 1.5] whose every surface reflects `rho` and emits `e` in every channel, so that every camera line
    // reads e / (1 - rho) whatever stands inside that loses nothing. `variant`: "empty"; "plate_mask" (a
    // perforated two-sided plate 2 mm thick, MASK opacity by a holes texture, its back face in the plane of the back
    // wall); "plate_blend" (the same plate with BLEND coverage 0.5); "glass_blocks" (a glass block (tint 0.999)
    // standing on the floor, its bottom face in the floor's plane, and a second against the side wall); "glass_ball" (a
    // glass ball (tint 0.999) with smooth normals, free in the room).
    Scene toy_furnace_crossings(const std::string& variant, Real rho, Real e, int width, int height);

    // The closed form of the scene: its expected values; an unknown name throws std::invalid_argument.
    std::vector<ToyExpected> toy_expected(const std::string& name);

    // The value of each expected line MEASURED in the picture the read wrote: one value for each line of
    // toy_expected(name), in its order, NaN where the picture cannot give that line. `camera` is the scene's own
    // camera and `rgb` the linear picture (height x width x 3, rows from the top). Nothing is traced: a pixel's
    // line meets a known plane of the scene (the camera's geometry); a radiance at a named point is the mean of the
    // pixels whose line lands within a small window of the point (at least the pixel's own footprint), and a flux,
    // a centroid and a mean squared distance on a lit face are sums over the pixels that see the face, each pixel's
    // irradiance pi L / rho times the area of the face it covers. An unknown name throws std::invalid_argument.
    std::vector<Real> toy_measured(const std::string& name, const Camera& camera, const std::vector<Real>& rgb,
                                   std::vector<std::string>* notes = nullptr);
    // (`notes`, when given, is filled one string a line: empty, or why the line is n/a. A pixel counts only where
    // its whole footprint lies on the face the line is measured on, and a pixel wider than the window is no measure
    // of the point: a window that no pixel can fill is n/a with the footprint and the window in the note.)

}  // namespace bolt
