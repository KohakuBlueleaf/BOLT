// What prepare_operators may have made elsewhere than on the host (frontend/triangles/optix makes it on a GPU,
// from the builds it holds there): the receivers' spreads and ray shares under HandOn::NONE, and the builder's
// cells' sparse blocks. The backend knows only this interface.
#pragma once
#include <cstddef>
#include <memory>
#include <vector>

#include "bolt/backend/channels/bundle_reach.hpp"
#include "bolt/backend/solve/operators.hpp"

namespace bolt {

    class OperatorMaker {
    public:
        virtual ~OperatorMaker() = default;
        // Whether every build of `built` (by cell, null where none) is one this maker holds.
        virtual bool holds(const std::vector<std::shared_ptr<const BuiltFieldPart>>& built) const = 0;
        // The builds' exits, which may still be on their way to the host, present on return.
        virtual void built_complete() = 0;
        // What finds the channels' lists for the landing rule, when it makes its own (empty: the host).
        virtual BundleLister bundle_reach() = 0;
        // ops.spread on the out-entries (the hand-over's weighted mean of ops.spread_direct, the table's own
        // spread where nothing is handed over) and ops.shares.slots and .r by cell, under HandOn::NONE.
        virtual void shares(Operators& ops, const AssembledScene& scene, ShareSetting setting) = 0;
        // make_field_part of ops.built[u] with ops.shares.r[u] and ops.exit_fine[u], for every u of `cells`,
        // in their order.
        virtual std::vector<std::shared_ptr<const FieldPart>> parts(const Operators& ops, const AssembledScene& scene,
                                                                    const std::vector<std::size_t>& cells) = 0;
    };

}  // namespace bolt
