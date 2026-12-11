#include "bolt/frontend/handmade/zero_field_slab.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

#include "diffuse_surface.hpp"

namespace bolt {

    using namespace detail;

    HandmadeCell zero_field_slab(Vec3 half, int n, int K, int face, Colour rho) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        const RayPart rays = diffuse_rays(box, rho, -1, true);
        h.cell.declaration.content = content_id(5, *box, rho, 0.0);
        h.cell.declaration.gives = Gives::FIELD_ONLY;
        h.cell.declaration.premise = "the rays left out add nothing: the cell is black";
        h.cell.declaration.premise_test = "the largest column sum of the left-out "
                                          "rays' operator, built by the framework";
        h.cell.declaration.premise_bound = 0.0;
        // The test builds the operator the dropped ray part would have, and measures
        // it.
        h.cell.declaration.premise_measure = [box, rays] {
            UnifiedCell full;
            full.geometry = box->geometry;
            full.rays = rays;
            FieldBuildCounts counts;
            counts.max_events = 64;
            const BuiltFieldPart b = build_field_part(full, box->entries, counts);
            const SparseBlock& s = std::get<SparseBlock>(b.part.blocks[0].payload);
            std::vector<Colour> sum(static_cast<std::size_t>(box->entries.in_count()));
            for (std::size_t k = 0; k < s.vals.size(); ++k) {
                sum[static_cast<std::size_t>(s.cols[k])] =
                    sum[static_cast<std::size_t>(s.cols[k])] + s.vals[k];
            }
            Real size = 0.0;
            for (const Colour& c : sum) {
                size = std::max(size, largest_channel(c));
            }
            return size;
        };
        // The field part declared zero: one empty block, on any entries.
        h.cell.callbacks.express = [box](const CellEntries& e) {
            box->rebind(e);
            FieldPart part;
            Block block;
            block.from = {SetKind::IN, 0};
            block.to = {SetKind::OUT, 0};
            block.payload = make_sparse_block(
                {}, {}, {}, std::vector<int>(static_cast<std::size_t>(e.in_count()), 0),
                1);
            part.blocks.push_back(std::move(block));
            return part;
        };
        h.cell.field = h.cell.callbacks.express(h.entries);
        return h;
    }

}  // namespace bolt
