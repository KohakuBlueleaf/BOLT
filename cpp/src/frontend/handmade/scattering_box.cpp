#include "bolt/frontend/handmade/scattering_box.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include "box_cell.hpp"

namespace bolt {

    using namespace detail;

    HandmadeCell scattering_box(Vec3 half, int n, int K, Real sigma, Colour albedo) {
        if (!(sigma >= 0.0 && std::isfinite(sigma))) {
            throw std::invalid_argument("scattering box: an extinction below 0");
        }
        for (const Real v : {albedo.x, albedo.y, albedo.z}) {
            if (!(v >= 0.0 && v < 1.0)) {
                throw std::invalid_argument("scattering box: an albedo outside [0, 1)");
            }
        }
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, -1, &box);
        h.cell.declaration.content = content_id(8, *box, albedo, sigma);
        h.cell.declaration.gives = Gives::RAYS_ONLY;
        h.cell.declaration.premise =
            "the framework builds the field part from the lines";
        RayPart& r = h.cell.rays;
        r.answer = [box, sigma](const Line& line, Receiver&) {
            const Box& b = *box;
            const Vec3 o = line_origin(b, line);
            RayExit x;
            if (!ray_exit(b.geometry, o, line.direction, x)) {
                return ended(0.0);
            }
            const Real way = std::max<Real>(0.0, x.distance);
            const Real u = keyed_uniform(line.key, 0, 0, PURPOSE_FLIGHT);
            const Real flight = -std::log(1.0 - u) / sigma;
            if (flight >= way) {
                return box_pass(b, o, line.direction, line.weight);
            }
            Answer a;
            a.kind = Answer::Kind::EVENT;
            a.distance = flight;
            a.point = o + flight * line.direction;
            a.handle = {};
            const Real p[3] = {a.point.x, a.point.y, a.point.z};
            for (int i = 0; i < 3; ++i) {
                Real v = p[i];
                std::memcpy(&a.handle.word[static_cast<std::size_t>(i)], &v,
                            sizeof(Real));
            }
            a.lines = 0;
            a.visibility = {a.point, {}, {}, 1, 0};
            return a;
        };
        const auto point_of = [](const Handle& hd) {
            Real p[3];
            for (int i = 0; i < 3; ++i) {
                std::memcpy(&p[i], &hd.word[static_cast<std::size_t>(i)], sizeof(Real));
            }
            return Vec3{p[0], p[1], p[2]};
        };
        r.line = [albedo, point_of](const Handle& hd, int, Vec2 u) {
            LineDraw d;
            d.origin = point_of(hd);
            d.direction = uniform_sphere(u);
            d.weight = albedo;
            d.density = 1.0 / (4.0 * PI);
            return d;
        };
        r.kernel = [box, albedo, point_of](const Handle& hd, const Toward& to) {
            KernelValue k;
            k.leaving = leaving_segment(*box, point_of(hd), to);
            k.value = (1.0 / (4.0 * PI)) * albedo;
            k.density = 1.0 / (4.0 * PI);
            return k;
        };
        // The segment is the whole connection (from the event to its target, in the
        // box's frame): only the length inside the box scatters (0 inside: 1).
        r.transmit = [box, sigma](const LineSegment& s) {
            const Real t = std::exp(-sigma * inside_length(*box, s));
            return Colour{t, t, t};
        };
        return h;
    }

}  // namespace bolt
