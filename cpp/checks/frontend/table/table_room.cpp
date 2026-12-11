// Check: the table kind's premise in a scene (frontend/table). A table is given on its
// own bins and declares them the resolution of its light; where a touching cell cuts a
// bin, the re-expression by area puts light on the part of the bin the contact covers.
// The room's floor (a diffuse slab) is tabulated on its own bins at n = 3, 6, 12 (K =
// 2)
// and the room is solved and read at e = 0.02 against the rays-only truth of the
// handmade room: the picture's mean deviation and the share of the solved light that
// goes to the sink (through the walls the covered part leads into) are the premise's
// error; both must fall as n grows.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "common/chain_run.hpp"
#include "frontend/table/table_room.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Real mean_of(const std::vector<Real>& v) {
        Real s = 0.0;
        for (const Real x : v) {
            s += x;
        }
        return s / static_cast<Real>(v.size());
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    chain_run::Options o;
    o.samples = 16;
    o.truth = 64;
    o.lines = 200000;
    o.K = 2;
    o.q = 8;
    const int width = 64, height = 48;
    std::printf("the table room: the floor tabulated on its own bins, against the "
                "handmade room\n");
    // The rays-only truth does not depend on the bins' counts.
    ArrangementCounts base = chain_run::counts_of(o);
    BoundArrangement original = bind(make_arrangement("room", width, height, base),
                                     base);
    const CarryPicture truth = chain_run::truth_of(original, o);
    const Real truth_mean = mean_of(truth.mean);
    Real deviation[3], sink[3];
    const int sides[3] = {3, 6, 12};
    for (int i = 0; i < 3; ++i) {
        o.n = sides[i];
        const ArrangementCounts counts = chain_run::counts_of(o);
        BoundArrangement b = table_check::bind_tabulated(
            make_arrangement("room", width, height, counts), counts);
        const Carrier carrier(b.pointers());
        const chain_run::Solved solved = chain_run::solve_chain(b, carrier, o);
        const FieldLedger& F = solved.solution.ledger;
        sink[i] = chain_run::sum3(F.sink) / chain_run::sum3(F.S + F.laid_in);
        const ReadPicture picture = chain_run::read_at(b, carrier, solved, 0.02, o);
        deviation[i] = (mean_of(picture.mean) - truth_mean) / truth_mean;
        std::printf("    n %2d: the picture's mean is %+.2f %% of the truth's; %.2f %% "
                    "of "
                    "the solved light goes to the sink\n",
                    sides[i], 100.0 * deviation[i], 100.0 * sink[i]);
    }
    expect(std::abs(deviation[0]) > std::abs(deviation[1]) &&
               std::abs(deviation[1]) > std::abs(deviation[2]) &&
               std::abs(deviation[2]) < 0.5 * std::abs(deviation[0]),
           "the picture's mean deviation falls with n (3, 6, 12): the premise of the "
           "by-area re-expression");
    expect(sink[0] > sink[1] && sink[1] > sink[2],
           "the share of the solved light that goes to the sink falls with n");
    std::printf("%s\n", bad == 0 ? "table_room: ok" : "table_room: FAILED");
    return bad == 0 ? 0 : 1;
}
