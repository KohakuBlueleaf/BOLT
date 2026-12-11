#include "bolt/frontend/handmade/mirror_slab.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

#include "box_cell.hpp"

namespace bolt {

    using namespace detail;

    HandmadeCell mirror_slab(Vec3 half, int n, int K, int face, Colour k) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        h.cell.declaration.content = content_id(2, *box, k, 0.0);
        h.cell.declaration.gives = Gives::RAYS_ONLY;
        h.cell.declaration.premise =
            "the response has no smooth part: the mirror is all sharp";

        h.cell.rays.answer = [box, k](const Line& line, Receiver&) {
            const Box& b = *box;
            if (line.start == Line::Start::LEAVE) {
                return ended(0.0);
            }
            const Trace t = trace(b, line);
            if (t.kind == Trace::Kind::PASS) {
                return passed(t, line.weight);
            }
            if (t.kind == Trace::Kind::BACK) {
                return ended(t.distance);
            }
            Trace out = t;
            out.direction =
                line.direction - (2.0 * dot(line.direction, b.normal)) * b.normal;
            return passed(out, line.weight * k);
        };
        h.cell.rays.transmit = [box](const LineSegment& s) {
            return visibility_of(crosses_surface(*box, s));
        };
        return h;
    }

}  // namespace bolt
