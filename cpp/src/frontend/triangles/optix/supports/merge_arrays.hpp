// The flat arrays of the joining of the contact classes' polygons on the device (private to
// frontend/triangles/optix): plain structures read by the host side (merge_host.cpp) and the kernels
// (merge_kernel.cu).
#pragma once
#include "../empty/table_arrays.hpp"

namespace bolt::device_merge {

    using device_walk::V2;

    // Two polygons with a shared whole edge: a's edge i runs against b's edge j (a < b, of one set).
    struct SharedEdge {
        int a, b, i, j;
    };
    // The polygons of all the sets, those of one set side by side: polygon p has size[p] corners from
    // v[first[p]] (0: joined into another) and its set ends before polygon end[p].
    struct MergeArrays {
        const V2* v;
        const int* first;
        const int* size;
        const int* end;
        int polygon_count;
        // The polygons that had an edge to join in the last round (all, before the first): only a pair with one of
        // them is looked at, for two polygons that could not be joined and have not changed cannot be now.
        int* active;
        // The members of numerics() of these names.
        Real vertex_merge, collinear, sliver;
    };

    // The shared edges each polygon has with the later ones of its set, counted and then written from at[p].
    void count_edges(const MergeArrays& m, int* counts, cudaStream_t s);
    void write_edges(const MergeArrays& m, const int* at, SharedEdge* edges, cudaStream_t s);
    // The corners each shared edge's joined polygon needs room for.
    void join_rooms(const MergeArrays& m, const SharedEdge* edges, int count, int* rooms, cudaStream_t s);
    // The joined polygon of each shared edge from scratch[at[e]]; size 0 where the two may not be joined.
    void join_edges(const MergeArrays& m, const SharedEdge* edges, int count, const int* at, V2* scratch, int* joined,
                    cudaStream_t s);
    // Each polygon picks one of its joinable edges; an edge both its polygons pick is taken: take[a] is that
    // edge, take[b] is -2, else -1. `taken` counts them.
    void match_edges(const MergeArrays& m, const SharedEdge* edges, int count, const int* joined,
                     unsigned long long* best, int* take, int* taken, cudaStream_t s);
    // Each polygon's corners after the round.
    void new_sizes(const MergeArrays& m, const int* take, const int* joined, int* sizes, cudaStream_t s);
    void write_polygons(const MergeArrays& m, const int* take, const int* at, const V2* scratch, const int* new_first,
                        const int* sizes, V2* out, cudaStream_t s);

}  // namespace bolt::device_merge
