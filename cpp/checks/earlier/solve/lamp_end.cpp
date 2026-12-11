// Check (docs/implementation.md 4.1, 6 and 8, the lamp end): its ledger closes, emitted +
// entered (the environment's lines that enter a region, on open_sky) = sink + absorbed +
// cut + lost + sum S, to 1e-10 (rounding of millions of lines); no value of S
// is negative; the scene scaled by 10, turned by 37 degrees and moved gives the same S
// (times 100, the power) to 1e-12; a panel hung inside a region books its power; and S
// holds against light particles tallied as S is defined (a particle's first exit after
// its first surface event) entry by entry within the noise: the entries beyond 3 standard
// errors no more than chance allows (with four of its standard deviations), the total
// within 4 standard errors.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/earlier/solve/solve.hpp"
#include "bolt/earlier/solve/truth.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    void expect(bool ok, const char* what) {
        if (!ok) {
            std::printf("    FAIL: %s\n", what);
            failures += 1;
        }
    }

    Real max_channel(Colour c) {
        return std::max({std::abs(c.x), std::abs(c.y), std::abs(c.z)});
    }

    LampEnd lamp(const Scene& s, const Interface& itf, int lamp_p, int lamp_d) {
        const Ownership own = own_scene(s);
        const auto cells = make_cells(s, own);
        // The environment's lines at the lamps' counts.
        return lamp_end(s, itf, make_cells(s, own), cells, lamp_p, lamp_d, lamp_p, lamp_d);
    }

    LampEnd booked(const char* what, const Scene& s, const Interface& itf, int lamp_p,
                   int lamp_d) {
        const LampEnd le = lamp(s, itf, lamp_p, lamp_d);
        Colour sum{};
        Real smallest = 0.0;
        for (const Colour& c : le.S) {
            sum = sum + c;
            smallest = std::min({smallest, c.x, c.y, c.z});
        }
        const Colour in = le.emitted + le.entered;
        const Colour rest = in - le.sink - le.env_sink - le.absorbed - le.cut - le.lost - sum;
        std::printf("  %-10s lamp %dx%d: %ld + %ld lines; emitted %.6f + entered %.6f = sink "
                    "%.6f + absorbed %.6f + cut %.1e + lost %.1e + S %.6f; |rest| %.2e of it; "
                    "smallest %.1e\n",
                    what, lamp_p, lamp_d, le.lines, le.env_lines, le.emitted.x, le.entered.x,
                    le.sink.x + le.env_sink.x, le.absorbed.x, le.cut.x, le.lost.x, sum.x,
                    max_channel(rest) / max_channel(in), smallest);
        expect(max_channel(rest) <= numerics().check_field_ledger * max_channel(in), "the lamp end's ledger");
        expect(smallest >= 0.0, "no value of S negative");
        return le;
    }

    // A panel hung inside a region, facing a floor inside the same region.
    Scene hung_panel() {
        Scene s;
        s.name = "hung_panel";
        s.materials.push_back({{0.6, 0.5, 0.4}, {}});
        s.materials.push_back({{0.5, 0.5, 0.5}, {4.0, 3.0, 2.0}});
        Region r;
        r.name = "box";
        r.centre = {1.0, 1.0, 1.0};
        r.axis = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
        r.half = {1.0, 1.0, 1.0};
        s.regions.push_back(r);
        auto quad = [&](Vec3 o, Vec3 a, Vec3 b, int m) {
            s.triangles.push_back({{o, o + a, o + a + b}, m, false, -1});
            s.triangles.push_back({{o, o + a + b, o + b}, m, false, -1});
        };
        quad({0.3, 0.2, 0.3}, {0, 0, 1.4}, {1.4, 0, 0}, 0);  // floor, facing +y
        quad({0.7, 1.5, 0.7}, {0.6, 0, 0}, {0, 0, 0.6}, 1);  // panel, facing -y
        return s;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::printf("the lamp end's ledger\n");
    const Scene room = scene_by_name("room", 16, 9);
    const Scene box = scene_by_name("box", 16, 9);
    const Interface room_itf = build_interface(room, 4, 2);
    const Interface box_itf = build_interface(box, 4, 2);
    const LampEnd le_room = booked("room", room, room_itf, 64, 64);
    booked("box", box, box_itf, 32, 32);
    const Scene sky = scene_by_name("open_sky", 16, 9);
    booked("open_sky", sky, build_interface(sky, 4, 2), 32, 32);
    const Scene hp = hung_panel();
    const LampEnd le_hp = booked("hung panel", hp, build_interface(hp, 4, 2), 16, 16);

    std::printf("the scene moved\n");
    for (const Scene* s : {&room, &hp}) {
        const Scene m =
            transform_scene(*s, 10.0, normalize(Vec3{1.0, 2.0, 3.0}), 37.0, {3.0, -1.0, 2.0});
        const LampEnd& a = s == &room ? le_room : le_hp;
        const LampEnd b = lamp(m, build_interface(m, 4, 2), s == &room ? 64 : 16,
                               s == &room ? 64 : 16);
        Real d = 0.0;
        for (std::size_t e = 0; e < a.S.size(); ++e) {
            d = std::max(d, max_channel(100.0 * a.S[e] - b.S[e]));
        }
        d /= 100.0 * max_channel(a.emitted);
        std::printf("  %-10s moved (x10, 37 deg): S differs by %.2e of the power\n",
                    s->name.c_str(), d);
        expect(d <= numerics().check_field_moved, "the moved scene has the same S");
    }

    std::printf("S against particles (room, n 4, K 2, lamp 64x64)\n");
    const ParticleCounts c = count_particles(room, room_itf, 62500, 32);
    const std::vector<Agreement> a = report_against_particles(room_itf, le_room.S, nullptr, c, false);
    const Real allowed = a[0].allowed + 4.0 * std::sqrt(a[0].allowed) + 2.0;
    Real tse = 0.0;
    {
        const std::vector<Real>& t = c.batch_totals[0];
        Real m = 0.0, q = 0.0;
        for (Real v : t) {
            m += v;
            q += v * v;
        }
        m /= c.batches;
        tse = std::sqrt(std::max(0.0, q / c.batches - m * m) / (c.batches - 1.0));
    }
    expect(a[0].beyond <= allowed, "S entry by entry within the noise");
    expect(std::abs(a[0].solved_total - a[0].counted_total) <= 4.0 * tse,
           "S's total within the noise");
    return failures == 0 ? 0 : 1;
}
