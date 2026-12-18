// The flat arrays of the empty space's table on the device (private to frontend/triangles/optix): plain structures read
// by the host side (table_host.cpp) and the kernels (table_reach.cu, table_nodes.cu, table_land.cu, table_sums.cu).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "../walk/walk_arrays.hpp"

namespace bolt::device_table {

    using device_walk::V2;
    using device_walk::V3;

    // The kernels' room: the vertices of a face, of a fragment, and of a polygon being clipped; the squares of a face;
    // the receivers and the pending fragments a thread holds itself; those a thread of the wide nodes holds.
    constexpr int FACE_ROOM = 8, FRAGMENT_ROOM = 24, CLIP_ROOM = 40, SQUARE_ROOM = 64;
    constexpr int OWN_RECEIVERS = 24, OWN_PENDING = 12, WIDE_RECEIVERS = 320, WIDE_PENDING = 64;
    // The receivers a thread passes its fragments by before it hands the pending ones on, and the threads of a launch
    // of wide nodes.
    constexpr int OWN_STEPS = 64, WIDE_STEPS = 512, WIDE_THREADS = 4096;
    // The most parts a node's size may stand for along a coordinate (table.cpp's NODE_CAP).
    constexpr int NODE_CAP = 16;
    // A direction square is tested as PARTS x PARTS parts (reach.cpp's).
    constexpr int PARTS = 4;

    struct Box3 {
        V3 lo, hi;
    };
    // A face of a region: its rectangle, its frame, its plane, its grid of pieces and its polygon's vertices.
    struct Face {
        V3 origin, eu, ev, normal;
        V3 t1, t2, m;
        V3 plane_normal, plane_point;
        V3 vertex[FACE_ROOM];
        int vertices, region, nu, nv, grid;
    };
    struct Cell {
        V3 lo, hi;
        int face, faces, K;
    };
    struct Piece {
        V2 lo, hi, centroid, median;
        Real area, polygon_area;
        // Its polygons; its first entry; whether its part is shared (no light of the empty space).
        int polygon, polygons, entry, face, shared;
    };
    struct Loop {
        Real area;
        int vertex, vertices;
    };
    // A piece that sends into the empty space: its box of vertices in its face's frame and its extent.
    struct Sender {
        Box3 box;
        Real extent;
        int piece;
    };
    // An out-entry: the sender and the square.
    struct Column {
        int sender, square;
    };

    struct TableScene {
        const Face* faces;
        const Cell* regions;
        const Piece* pieces;
        const Loop* polygons;
        const V2* vertices;
        const int *grid_first, *grid_piece;
        const Sender* senders;
        const Column* columns;
        // By K: the box of directions of each square (coarse) and of each of its parts (fine), from box_first[K].
        const Box3* boxes;
        const int *coarse_first, *fine_first;
        int face_count, column_count, words;
        // By column, from table_reach.cu: the faces it can meet and their regions, ascending.
        int *meet_first, *meet_face, *region_first, *region_of;
        int s;
        Real c, channel_pad, plane_reach, count_tie, vertex_merge, sliver, touch, square_boundary, entry_settle;
    };

    // A node (table.cpp's Node) of a column.
    struct Node {
        Real x0, x1, y0, y1, lo, hi;
        int column;
        std::uint8_t px, py, pd, divided;
    };
    struct Leaf {
        Node node;
        Real weight;
        V2 point;
    };
    struct Fragment {
        V2 v[FRAGMENT_ROOM];
        int n, owner, next;
    };
    // A fragment handed on to the next launch.
    struct Handed {
        Fragment f;
        int leaf;
    };
    struct Receiver {
        V2 shadow[FACE_ROOM];
        V2 lo, hi, grad;
        Real depth;
        int n, face, meet;
    };
    // What a column's landings add up to besides its entries.
    struct ColumnSums {
        Real sink, lost, depth, landed;
        Real sink_moment[4], lost_moment[4];
    };
    // A place of the hash table of (column, entry).
    struct Slot {
        unsigned long long key;
        Real v[5];
        int pad;
    };

    // What the kernels count, and what stops a batch (a buffer full) or the whole table (a room too small).
    struct Counters {
        int nodes, leaves, wide, handed, handed_wide, used, full, refused;
    };
    constexpr int FULL_NODES = 1, FULL_LEAVES = 2, FULL_HANDED = 4, FULL_SLOTS = 8;
    constexpr int REFUSED_VERTICES = 1, REFUSED_RECEIVERS = 2, REFUSED_PENDING = 4;

    // A batch's buffers.
    struct Batch {
        Node *nodes, *next;
        Leaf* leaves;
        int* wide;
        Handed *handed, *handed_next;
        Slot* slots;
        ColumnSums* sums;
        // By column of the batch and class (the faces it can meet, then the sink): the landed shares of its quarters.
        Real* classes;
        Receiver* wide_receivers;
        Fragment* wide_pending;
        Counters* count;
        int node_room, leaf_room, handed_room, slot_mask;
        int column, columns, class_count;
    };

    // The columns' faces and regions: meet_first and region_first hold the counts' running sums (columns + 1 each), the
    // lists are made once they have room. `masks`: 2 words arrays of column_count x words.
    void mark_faces(const TableScene& scene, unsigned int* masks, int* face_counts, int* region_counts, cudaStream_t s);
    void list_faces(const TableScene& scene, const unsigned int* masks, cudaStream_t s);
    void running_sums(int* counts, int* first, int n, cudaStream_t s);
    // The first nodes of the batch's columns; a level of nodes (`n` of batch.nodes) divided into batch.next or landed
    // in batch.leaves.
    void first_nodes(const TableScene& scene, const Batch& batch, cudaStream_t s);
    void divide_nodes(const TableScene& scene, const Batch& batch, int n, cudaStream_t s);
    // The landings: of `n` nodes from the first of the batch's leaves, of `n` handed on fragments, and the same of the
    // wide nodes.
    void land_leaves(const TableScene& scene, const Batch& batch, int n, cudaStream_t s);
    void land_handed(const TableScene& scene, const Batch& batch, int n, cudaStream_t s);
    void land_wide(const TableScene& scene, const Batch& batch, int first, int n, cudaStream_t s);
    void land_wide_handed(const TableScene& scene, const Batch& batch, int first, int n, cudaStream_t s);
    // The table emptied, and its entries in the order (column, entry): the keys, then the five values of each.
    void clear_sums(const Batch& batch, cudaStream_t s);
    std::size_t sort_bytes(int room);
    void sort_entries(const Batch& batch, int n, unsigned long long* keys, unsigned long long* keys_alt, int* at,
                      int* at_alt, char* scratch, std::size_t scratch_bytes, Real* values, cudaStream_t s);
    // By column of the batch: the spread of its classes (table_effect, exact).
    void spreads(const TableScene& scene, const Batch& batch, Real* spread, cudaStream_t s);

}  // namespace bolt::device_table
