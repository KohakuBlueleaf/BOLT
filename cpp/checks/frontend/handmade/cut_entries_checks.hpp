// Check of check_handmade: the cells on entries the assembly cut.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_cut_entries(Fixture& f) {
        [[maybe_unused]] HandmadeCell& both = f.both;
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] HandmadeCell& field = f.field;
        [[maybe_unused]] const FieldBuildCounts& build = f.build;
        [[maybe_unused]] const FieldBuildCounts& fine = f.fine;

        // --- on the assembly's entries: a face's grid cells cut in two pieces each ---
        std::printf(
            "on cut entries (the surface's face: every grid cell is two pieces)\n");
        {
            // Fresh cells (a cell's rows follow the entries express was given last).
            HandmadeCell cells[3] = {
                diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::BOTH, fine),
                diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::FIELD_ONLY, fine),
                diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::RAYS_ONLY, fine)};
            const char* names[3] = {"both parts", "field only",
                                    "rays only (no express)"};
            const CellEntries cut =
                split_pieces(cells[0].cell.geometry, cells[0].entries, SURFACE);
            const BuiltFieldPart reference =
                build_field_part(cells[2].cell, cut, {8, 8, WALK_EVENTS, 9});
            for (int c = 0; c < 3; ++c) {
                HandmadeCell& h = cells[c];
                h.entries = cut;
                h.field_rays.clear();
                if (h.cell.callbacks.express) {
                    h.cell.field = h.cell.callbacks.express(cut);
                    h.field_rays.assign(static_cast<std::size_t>(cut.in_count()), 0);
                    for (int i = 0; i < cut.in_count(); ++i) {
                        const int piece = cut.in_ref[static_cast<std::size_t>(i)].piece;
                        h.field_rays[static_cast<std::size_t>(i)] =
                            cut.pieces[static_cast<std::size_t>(piece)].face == SURFACE
                                ? 0
                                : reference.rays[static_cast<std::size_t>(i)];
                    }
                }
                check_legal((std::string("diffuse slab, ") + names[c] + ", cut entries")
                                .c_str(),
                            h, build);
                if (!h.cell.callbacks.express) {
                    continue;
                }
                // The surface's columns: rho / K^2 on every out-entry of the piece,
                // exactly.
                const std::vector<Colour> t =
                    table(h.cell.field, cut.out_count(), cut.in_count());
                bool exact = true;
                for (int i = 0; i < cut.in_count(); ++i) {
                    const EntryRef r = cut.in_ref[static_cast<std::size_t>(i)];
                    if (cut.pieces[static_cast<std::size_t>(r.piece)].face != SURFACE) {
                        continue;
                    }
                    for (int o = 0; o < cut.out_count(); ++o) {
                        const Colour v =
                            t[static_cast<std::size_t>(o) * cut.in_count() + i];
                        const bool own =
                            cut.out_ref[static_cast<std::size_t>(o)].piece == r.piece;
                        exact = exact && (own ? near(v, (1.0 / (K * K)) * RHO,
                                                     numerics().check_legal_round)
                                              : v.x == 0.0 && v.y == 0.0 && v.z == 0.0);
                    }
                }
                expect(
                    exact,
                    std::string(names[c]) +
                        ": a surface column sends rho / K^2 to each out-entry of its "
                        "piece and nothing else");
            }
            // The cells that carry a callback or a source are held to it too.
            HandmadeCell prod =
                diffuse_slab_with_product(HALF, N, K, SURFACE, RHO, fine);
            prod.entries = cut;
            prod.cell.field = prod.cell.callbacks.express(cut);
            prod.field_rays = cells[0].field_rays;
            check_legal("slab with a private product, cut entries", prod, build);
            HandmadeCell gl = glossy_slab(HALF, N, K, SURFACE, {0.5, 0.4, 0.3},
                                          {0.3, 0.3, 0.3}, 100.0, fine);
            gl.entries = cut;
            gl.cell.field = gl.cell.callbacks.express(cut);
            gl.field_rays.assign(static_cast<std::size_t>(cut.in_count()), 0);
            for (int i = 0; i < cut.in_count(); ++i) {
                gl.field_rays[static_cast<std::size_t>(i)] =
                    reference.rays[static_cast<std::size_t>(i)];
            }
            check_legal("glossy slab, cut entries", gl, build);
        }
    }

}  // namespace handmade_check
