// What the read counted of the receiver's own shadows of a parallel beam (docs/implementation.md 7.2).
#pragma once

#include "bolt/core/sum.hpp"

namespace bolt {

    struct OwnShadowCounts {
        // The requests: a beam of the actual event whose map share is neither 0 nor 1 and whose receiver lends
        // triangles; of them the beams that do not face the front hemisphere, those answered by the support
        // plane, and those with cones (and the cones made); the rest had no cone.
        long long requests = 0, away = 0, support_clear = 0, with_cones = 0, cones = 0;
        // The triangle records the support plane reads, the events it is made for (once each) and those it clears.
        long long support_triangles = 0, support_events = 0, support_events_clear = 0;
        // The mask: the rows an interval is made in, the samples of the map it reads, the shares that it
        // took to zero and the sum of what was taken (in shares of the footprint).
        long long mask_rows = 0, mask_reads = 0, floored = 0;
        CompensatedSum floor_excess;
        // The beams of a sky skipped as dark before their material is read (7.3).
        long long dark_skipped = 0;

        void add(const OwnShadowCounts& o) {
            requests += o.requests;
            away += o.away;
            support_clear += o.support_clear;
            with_cones += o.with_cones;
            cones += o.cones;
            support_triangles += o.support_triangles;
            support_events += o.support_events;
            support_events_clear += o.support_events_clear;
            mask_rows += o.mask_rows;
            mask_reads += o.mask_reads;
            floored += o.floored;
            floor_excess.add(o.floor_excess);
            dark_skipped += o.dark_skipped;
        }
    };

}  // namespace bolt
