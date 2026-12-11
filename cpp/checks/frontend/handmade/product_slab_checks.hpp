// Check of check_handmade: the slab with a private product.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_product_slab(Fixture& f) {
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] HandmadeCell& field = f.field;
        [[maybe_unused]] const FieldBuildCounts& build = f.build;
        [[maybe_unused]] const FieldBuildCounts& fine = f.fine;

        // --- a private product ---
        std::printf("the slab with a private product\n");
        {
            HandmadeCell plain =
                diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::BOTH, fine);
            HandmadeCell prod =
                diffuse_slab_with_product(HALF, N, K, SURFACE, RHO, fine);
            check_legal("slab with a private product", prod, build);
            std::vector<Colour> in_field(
                static_cast<std::size_t>(plain.entries.in_count()));
            for (std::size_t i = 0; i < in_field.size(); ++i) {
                in_field[i] = {keyed_uniform(21, i, 0, 1), keyed_uniform(21, i, 0, 2),
                               keyed_uniform(21, i, 0, 3)};
            }
            std::map<std::string, std::vector<Colour>> products;
            CellVectors view;
            view.in_field = in_field;
            view.products = &products;
            const Callback& cb = prod.cell.callbacks.items.at("irradiance");
            cb.run(view);
            Line l =
                entering(plain, SURFACE, {0.4, 0.6}, normalize(Vec3{0.3, -0.2, -1.0}));
            l.carries = Line::Carries::RADIANCE;
            l.weight = {1.0, 1.0, 1.0};
            Collect plain_row, prod_row;
            plain.cell.rays.answer(l, plain_row);
            prod.cell.rays.answer(l, prod_row);
            Colour read_plain{}, read_prod{};
            for (const auto& r : plain_row.rows) {
                read_plain =
                    read_plain +
                    r.second * in_field[static_cast<std::size_t>(r.first.index)];
            }
            const std::vector<std::string> names = prod.cell.callbacks.product_names();
            bool pointing =
                prod_row.rows.size() == 1 &&
                prod_row.rows[0].first.set.kind == SetKind::PRODUCT &&
                names[static_cast<std::size_t>(prod_row.rows[0].first.set.index)] ==
                    "irradiance";
            for (const auto& r : prod_row.rows) {
                read_prod =
                    read_prod +
                    r.second *
                        products.at(
                            "irradiance")[static_cast<std::size_t>(r.first.index)];
            }
            std::printf("  read of a random in-field: plain (%.6f, %.6f, %.6f), by the "
                        "product (%.6f, %.6f, %.6f)\n",
                        read_plain.x, read_plain.y, read_plain.z, read_prod.x,
                        read_prod.y, read_prod.z);
            expect(pointing &&
                       near(read_plain, read_prod, numerics().check_legal_round),
                   "the row reads one unknown of the named product and gives the plain "
                   "slab's value");
        }
    }

}  // namespace handmade_check
