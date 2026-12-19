#pragma once
#include "follow.hpp"

namespace bolt::lamp_detail {
    // A survey column can become the final column without another trace
    // when neither of the two global share calculations can affect it.
    struct Columns {
        using Rows = std::vector<std::vector<std::pair<int, Colour>>>;
        Rows rows, crossings, incidents, straight, straight_out;
        std::vector<Colour> kept, absorbed, cut, unresolved, sink, lost, laid, dropped;
        std::vector<char> complete;

        void resize(size_t n) {
            for (auto* group : {&rows, &crossings, &incidents, &straight, &straight_out})
                group->resize(n);
            for (auto* group : {&kept, &absorbed, &cut, &unresolved, &sink, &lost, &laid, &dropped})
                group->resize(n);
        }
        // An origin emitting any stopped records participates in beam
        // pooling. Other origins are independent once event shares are known.
        long select(const std::vector<std::vector<EventRecord>>& events, const EventShares& shares) {
            long count = 0;
#pragma omp parallel for reduction(+ : count) schedule(static)
            for (long w = 0; w < static_cast<long>(complete.size()); ++w) {
                if (complete[w]) {
                    for (const auto& e : events[w]) {
                        if (shares.at(e.cell, e.piece) > 0) {
                            complete[w] = 0;
                            break;
                        }
                    }
                }
                if (complete[w]) {
                    ++count;
                } else {
                    for (auto* group : {&rows, &crossings, &incidents, &straight, &straight_out})
                        (*group)[w].clear();
                    for (auto* group : {&kept, &absorbed, &cut, &unresolved, &sink, &lost, &laid, &dropped})
                        (*group)[w] = {};
                }
            }
            return count;
        }
    };
}  // namespace bolt::lamp_detail
