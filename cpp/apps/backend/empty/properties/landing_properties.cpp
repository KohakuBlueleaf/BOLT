// Exact fixed-direction checks. No table construction, quadrature, solver or scene assets.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../common/configs.hpp"
#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/core/numerics.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {
    // Normal projection from x=0 to x=1. A square of side h falls entirely on a
    // unit receiving face. With a 2x2 grid the footprint at the centre crosses
    // both grid lines: its four quarters have centroid offsets (+/-1/4,+/-1/4)
    // in source coordinates. Directions on angular ties are summed by piece.
    void projection(Real h, Real centre, int grid) {
        std::vector<AssemblyCell> cells(2);
        const Real a = centre - h / 2, b = centre + h / 2;
        cells[0].region = configs::span("sender", {-h, a, a}, {0, b, b});
        cells[1].region = configs::span("receiver", {1, 0, 0}, {2, 1, 1});
        cells[0].n = 1;
        cells[1].n = grid;
        cells[0].K = cells[1].K = 2;
        const Interface f = build_interface(cells);
        const int sender = find_entry(f, 0, 1, {Real(0.5), Real(0.5)}, {1, 0, 0});
        if (sender < 0) throw std::runtime_error("missing sender");
        const int piece = f.entry_piece(sender);
        const Landing l = land(f, piece, {1, 0, 0});
        std::vector<Real> mass(f.pieces.size());
        std::vector<Vec2> moment(f.pieces.size());
        for (std::size_t j = 0; j < l.entries.size(); ++j) {
            const int p = f.entry_piece(l.entries[j]);
            mass[p] += l.shares[j];
            moment[p] = moment[p] + Vec2{l.pos[j][0], l.pos[j][1]};
        }
        Real dm = 0, dp = 0;
        const Real w = Real(1) / (grid * grid);
        for (int j = 0; j < grid; ++j) {
            for (int i = 0; i < grid; ++i) {
                const Vec2 st{(i + Real(0.5)) / grid, (j + Real(0.5)) / grid};
                const Vec3 q = f.plane(0, 1).point(st) + Vec3{1, 0, 0};
                const int e = find_entry_at(f, 1, 0, q, {1, 0, 0});
                if (e < 0) throw std::runtime_error("missing receiver");
                const int p = f.entry_piece(e);
                mass[p] -= w;
                moment[p] = moment[p] - w * (st - Vec2{Real(0.5), Real(0.5)});
            }
        }
        for (std::size_t p = 0; p < mass.size(); ++p) {
            dm = std::max(dm, std::abs(mass[p]));
            dp = std::max({dp, std::abs(moment[p].x), std::abs(moment[p].y)});
        }
        const Real residual = std::max({std::abs(l.lost_pos[0]), std::abs(l.lost_pos[1]),
                                        std::abs(l.sink_pos[0]), std::abs(l.sink_pos[1])});
        property_line("normal projection preserves each piece's area and position moment",
                      "side " + num(h) + ", centre " + num(centre) + ", grid " + num(grid),
                      "max mass error " + sci(dm) + ", max moment error " + sci(dp) + ", sink " + sci(l.sink) +
                          ", lost " + sci(l.lost) + ", escape moment " + sci(residual),
                      "all zero", sci(std::max({dm, dp, std::abs(l.sink), std::abs(l.lost), residual})));
    }
}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    for (const int k : {3, 10, 12, 13}) {
        const Real h = Real(1) / (1 << k);
        projection(h, h / 2, 1);
        projection(h, Real(0.75), 1);
        projection(h, Real(0.5), 2);
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
