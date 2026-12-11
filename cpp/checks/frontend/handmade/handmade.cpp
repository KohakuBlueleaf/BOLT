// Check: the hand-written unified cells (the diffuse slab in its three forms, a mirror
// slab, a lamp, the empty space, a glass ball, a glossy slab, a scattering box, a slab
// with a private product, the premise cells): each is legal (legal(), row by row); the
// three diffuse slabs have the same field part within the noise; the answers of each
// are the formulas the cell is written from; transmit and kernel take a connection's
// whole segment; every cell with a field part is held to entries the assembly cut. One
// section a cell, one header a section (checks/frontend/handmade/<cell>_checks.hpp).
#include "bolt/core/numerics.hpp"
#include "frontend/handmade/cut_entries_checks.hpp"
#include "frontend/handmade/diffuse_slab_checks.hpp"
#include "frontend/handmade/empty_space_checks.hpp"
#include "frontend/handmade/glass_ball_checks.hpp"
#include "frontend/handmade/glossy_slab_checks.hpp"
#include "frontend/handmade/handmade_support.hpp"
#include "frontend/handmade/lamp_checks.hpp"
#include "frontend/handmade/legality_checks.hpp"
#include "frontend/handmade/mirror_slab_checks.hpp"
#include "frontend/handmade/premise_checks.hpp"
#include "frontend/handmade/product_slab_checks.hpp"
#include "frontend/handmade/scattering_box_checks.hpp"
#include "frontend/handmade/transmit_checks.hpp"

using namespace handmade_check;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    Fixture f;
    std::printf("box %g x %g x %g, n %d, K %d: %zu pieces, %d in-entries\n", 2 * HALF.x,
                2 * HALF.y, 2 * HALF.z, N, K, f.both.entries.pieces.size(), f.n_in);
    check_legality(f);
    check_diffuse_field(f);
    check_closed_form(f);
    check_diffuse_event(f);
    check_mirror(f);
    check_lamp(f);
    check_empty_space(f);
    check_transmit(f);
    check_glass_ball(f);
    check_glossy_slab(f);
    check_scattering_box(f);
    check_product_slab(f);
    check_premise(f);
    check_cut_entries(f);

    std::printf("%s\n", bad == 0 ? "handmade: ok" : "handmade: FAILED");
    return bad == 0 ? 0 : 1;
}
