// What a picture of a toy scene measures, to be held against its closed form.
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
#include "toy_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace toy_detail;

    std::vector<Real> toy_measured(const std::string& name, const Camera& cam, const std::vector<Real>& rgb,
                                   std::vector<std::string>* notes) {
        if (rgb.size() != static_cast<std::size_t>(cam.width) * cam.height * 3) {
            throw std::invalid_argument("toy_measured: the picture is not the camera's size");
        }
        std::vector<Real> out;
        std::vector<std::string> why;  // one note a line: "" or the reason the line is n/a
        const Real nan = NOT_MEASURED;
        // A window measure: the value, and its reason into the notes when it is n/a.
        const auto measure = [&](const PlaneView& view, Real u0, Real v0, Real wu, Real wv, int c) {
            std::string reason;
            const Real v = view.window(u0, v0, wu, wv, c, &reason);
            out.push_back(v);
            why.push_back(reason);
            return v;
        };
        if (name == "toy_uniform") {
            double sum = 0.0;
            for (const Real v : rgb) {
                sum += v;
            }
            out.push_back(static_cast<Real>(sum / static_cast<double>(rgb.size())));
        } else if (name == "toy_ramp") {
            const PlaneView floor{cam, rgb, 1, 0.0, -0.5, 0.5, 0.0, 1.0};  // the strip: u = z, v = x
            for (const Real x : {0.25, 0.5, 0.75}) {
                measure(floor, 0.0, x, 0.2, 0.02, -1);
            }
        } else if (name == "toy_narrow_beam") {
            const PlaneView floor{cam, rgb, 1, 0.0, -1.0, 1.0, -1.0, 1.0};  // u = z, v = x
            const PlaneView::Moments m = floor.moments(BEAM_RHO, 0.0, 0.0);
            out.push_back(m.flux);
            out.push_back(m.reflected);
            out.push_back(m.centroid_v);  // x
            out.push_back(m.centroid_u);  // z
            out.push_back(m.spread);
        } else if (name == "toy_identity_10") {
            const PlaneView wall{cam, rgb, 2, 3.0, -1.0, 1.0, 0.0, 2.0};  // u = x, v = y
            const PlaneView::Moments m = wall.moments(0.5, 0.0, 1.0);
            out.push_back(m.flux);
            out.push_back(m.centroid_u);
            out.push_back(m.centroid_v);
            out.push_back(m.spread);
        } else if (name == "toy_corner_layers") {
            const PlaneView floor{cam, rgb, 1, 0.0, -2.0, 2.0, -CORNER_W, CORNER_W};  // u = z, v = x
            for (const Real s : {0.05, 0.5, 2.0}) {
                for (int c = 0; c < 3; ++c) {
                    const Real v = measure(floor, -2.0 + s, 0.0, std::max<Real>(0.1 * s, 0.025), 0.3, c);
                    out.push_back(v);  // the upper end's line: one measurement between the two ends
                    why.push_back(why.back());
                }
            }
        } else if (name == "toy_two_sheets") {
            const PlaneView floor{cam, rgb, 1, 0.0, -3.0, 3.0, -3.0, 3.0};
            std::string reason;
            const Real e = PI * floor.window(0.0, 0.0, 0.05, 0.05, -1, &reason) / FLOOR_RHO;
            const Real e0 = rectangle_irradiance(SHEET_LAMP_L, SHEET_LAMP_HALF, SHEET_LAMP_HALF, SHEET_LAMP_H);
            out.push_back(e / e0);  // the measured irradiance over the unobstructed closed form
            out.push_back(nan);     // the unobstructed lamp is not in this picture
            out.push_back(e);
            why.push_back(reason);
            why.push_back("the unobstructed lamp is not in this picture");
            why.push_back(reason);
        } else if (name == "toy_two_sheets_mirror") {
            const PlaneView floor{cam, rgb, 1, 0.0, -3.0, 3.0, -3.0, 3.0};
            std::string reason;
            const Real e = PI * floor.window(0.0, 0.0, 0.05, 0.05, -1, &reason) / FLOOR_RHO;
            out.push_back(e / (mirror_irradiance() / (sheet_coefficient() * sheet_coefficient())));
            out.push_back(e);
            out.push_back(nan);
            why.push_back(reason);
            why.push_back(reason);
            why.push_back("the picture holds all trips, not the first term alone");
        } else if (name.rfind("toy_occluders_", 0) == 0) {
            const OccluderSetup s = occluder_setup(name.substr(14));
            const PlaneView floor{cam, rgb, 1, 0.0, -3.0, 3.0, -3.0, 3.0};  // u = z, v = x
            const Real window_x = s.half < 0.1 ? 0.002 : 0.02;
            for (const Real x : s.points) {
                std::string reason;
                const Real e = PI * floor.window(0.0, x, 0.05, window_x, -1, &reason) / FLOOR_RHO;
                out.push_back(e / (OCCLUDER_LAMP_L * weight_integral(s, x, -s.half, s.half)));
                out.push_back(nan);  // the area fraction is not a thing a picture gives
                why.push_back(reason);
                why.push_back("the area fraction is not a thing a picture gives");
            }
        } else if (name == "toy_fog_slab" || name == "toy_fog_sheet") {
            const PlaneView wall{cam, rgb, 0, FOG_D, -0.6, 0.6, -0.6, 0.6};  // u = y, v = z
            measure(wall, 0.0, 0.0, 0.1, 0.1, -1);
            out.push_back(out.back());
            why.push_back(why.back());
        } else if (name == "toy_black_channel") {
            const PlaneView wall{cam, rgb, 2, 0.0, -1.0, 1.0, 0.0, 2.0};     // u = x, v = y
            const PlaneView patch{cam, rgb, 2, 0.002, 0.2, 0.6, 0.5, 1.0};   // the emitting quad
            for (int c = 0; c < 3; ++c) {
                measure(wall, -0.5, 1.0, 0.05, 0.05, c);
            }
            measure(patch, 0.4, 0.75, 0.05, 0.05, -1);
        } else {
            throw std::invalid_argument("unknown toy scene '" + name + "'");
        }
        why.resize(out.size());
        if (notes) {
            *notes = why;
        }
        if (out.size() != toy_expected(name).size()) {
            throw std::logic_error("toy_measured: " + name + " measures " + std::to_string(out.size()) +
                                   " values for " + std::to_string(toy_expected(name).size()) + " expected lines");
        }
        return out;
    }

}  // namespace bolt
