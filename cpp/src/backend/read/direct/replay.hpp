#pragma once
#include "bolt/backend/interface/interface.hpp"
#include "bolt/backend/solve/relation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace bolt::observation {
    // Sums of nonnegative coefficients in potentially different orders. No
    // absolute floor: losing an entire tiny positive column must still fail.
    inline bool same_sum(Colour a, Colour b, std::size_t terms) {
        const Real u = std::numeric_limits<Real>::epsilon() / 2;
        const Real nu = (terms + 1) * u;
        if (nu >= 1) return false;
        for (int ch = 0; ch < 3; ++ch) {
            if (!(std::isfinite(a[ch]) && std::isfinite(b[ch]) && a[ch] >= 0 && b[ch] >= 0)) return false;
            if (std::abs(a[ch] - b[ch]) > (2 * nu / (1 - nu)) * std::max(a[ch], b[ch])) return false;
        }
        return true;
    }

    // A terminal deposit is not a transit crossing. Validate even the columns
    // that happen to be dark in the final solution.
    inline bool same_crossings(const EntryRelation& r, const Interface& faces) {
        const auto csr = [&](const std::vector<int>& start, size_t size) {
            return start.size() == size_t(r.unknowns) + 1 && start.front() == 0 &&
                   size_t(start.back()) == size && std::is_sorted(start.begin(), start.end());
        };
        if (!r.paths || r.entries != faces.entry_count() || r.unknowns < r.entries ||
            !csr(r.cross_start, r.cross_entry.size()) || r.cross_entry.size() != r.cross_weight.size() ||
            !csr(r.row_start, r.row_out.size()) || r.row_out.size() != r.row_weight.size()) return false;
        std::vector<bool> seen(r.unknowns);
        struct Sum { Colour weight{}; size_t count = 0; };
        for (const auto& path : *r.paths) {
            const int g = path.origin;
            if (g < 0 || g >= r.unknowns || seen[g]) return false;
            seen[g] = true;
            std::map<int, Sum> sums;
            int out = -1;
            auto history = PathHistory::UNKNOWN;
            for (const auto& hit : path.visits) {
                const int e = hit.entry;
                if (e < 0 || e >= r.entries || hit.terminal ||
                    !(hit.history == PathHistory::STRAIGHT || hit.history == PathHistory::CHANGED)) return false;
                if (faces.entry_side(e) == SIDE_IN) {
                    if (out < 0 || hit.preceding != out || history != hit.history) return false;
                    out = -1;
                } else {
                    if (hit.preceding != -1) return false;
                    out = e;
                    history = hit.history;
                }
                for (int ch = 0; ch < 3; ++ch)
                    if (!(std::isfinite(hit.weight[ch]) && hit.weight[ch] >= 0)) return false;
                auto& sum = sums[e];
                sum.weight = sum.weight + hit.weight;
                ++sum.count;
            }
            for (int j = r.cross_start[g]; j < r.cross_start[g+1]; ++j) {
                const int e = r.cross_entry[j];
                if (e < 0 || e >= r.entries) return false;
                auto& sum = sums[e];
                if (!same_sum(sum.weight, r.cross_weight[j], sum.count)) return false;
                sums.erase(e);
            }
            for (const auto& [e, sum] : sums) if (!same_sum(sum.weight, {}, sum.count)) return false;
        }
        for (int g = 0; g < r.unknowns; ++g) {
            if (!seen[g] && r.cross_start[g] != r.cross_start[g+1]) return false;
            for (int j = r.row_start[g]; j < r.row_start[g+1]; ++j) {
                const int e = r.row_out[j];
                if (e < 0 || e >= r.unknowns || (e < r.entries && faces.entry_side(e) == SIDE_IN)) return false;
            }
        }
        return true;
    }
}  // namespace bolt::observation
