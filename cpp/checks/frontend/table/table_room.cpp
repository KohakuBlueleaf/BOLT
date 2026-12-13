// Check: the table kind's premise in a scene (frontend/table). A table is given on its
// own bins and declares them the resolution of its light; where a touching cell cuts a
// bin, the re-expression by area puts light on the part of the bin the contact covers.
// The room's floor (a diffuse slab) is tabulated on its own bins at n = 3, 6, 12 (K =
// 2)
// and the room is solved and read at e = 0.02 against the rays-only truth of the
// handmade room: the picture's mean deviation is the premise's error and must fall as n
// grows; with one set of pieces on a shared part the position hand-over is the identity, so
// no light goes to the sink through a bin the contact covers in part: the share is 0.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "../../../apps/common/chain_run.hpp"
#include "../../../apps/frontend/table/table_room.hpp"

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
    o.q = 4;
    o.s = 4;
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
        const CarryCamera camera = b.camera;
        const FrameResult frame = chain_run::solve_chain(b, o);
        const FieldLedger& F = frame.solution().ledger;
        sink[i] = chain_run::sum3(F.sink) / chain_run::sum3(F.S + F.laid_in);
        const ReadPicture picture = chain_run::read_at(frame, camera, 0.02, o);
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
    expect(sink[0] <= numerics().check_field_ledger && sink[1] <= numerics().check_field_ledger &&
               sink[2] <= numerics().check_field_ledger,
           "no solved light goes to the sink (the position hand-over is the identity on a shared part)");
    std::printf("%s\n", bad == 0 ? "table_room: ok" : "table_room: FAILED");
    return bad == 0 ? 0 : 1;
}
