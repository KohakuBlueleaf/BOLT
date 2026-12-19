// The flat arrays of the empty space's table on the device (private to frontend/triangles/optix): plain structures read
// by the host side (table_host.cpp, table_rays.cpp) and the kernels (table_reach.cu, table_nodes.cu, table_rays.cu,
// table_sums.cu).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "../walk/walk_arrays.hpp"

namespace bolt::device_table {

    using device_walk::V2;
    using device_walk::V3;

    // The vertices a face has at most.
    constexpr int FACE_ROOM = 8;
    // The rays of a node, a power of two (the sequence they follow is stratified at those).
    constexpr int NODE_RAYS = 16;
    // The faces a column can meet are marked in a warp's threads, MEET_WORDS words each.
    constexpr int MEET_WORDS = 8, MEET_ROOM = MEET_WORDS * 32 * 32;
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
        // Its outline's edges (none when its part is shared).
        int edge, edges;
    };
    // An edge of an outline from its left end to the x of its right: the height it rises, 1 over its width, and its
    // turn, positive where the outline goes to the right.
    struct Edge {
        V2 left;
        Real right, rise, per, turn;
    };
    // A piece in a grid cell's list, with what most of those who pass by ask of it: its box, and its number of edges
    // (0 when its part is shared).
    struct alignas(8) GridPiece {
        V2 lo, hi;
        int piece, edges;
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
        const Edge* edges;
        // By cell of the faces' grids: the pieces there.
        const int* grid_first;
        const GridPiece* grid_pieces;
        const Sender* senders;
        const Column* columns;
        // By K: the box of directions of each square (coarse) and of each of its parts (fine), from box_first[K].
        const Box3* boxes;
        const int *coarse_first, *fine_first;
        int face_count, column_count, words;
        // By column, from table_reach.cu: the faces it can meet and their regions, ascending, and the place in
        // meet_face of each region's first.
        int *meet_first, *meet_face, *region_first, *region_of, *region_meet;
        Real c, channel_pad, plane_reach, count_tie, entry_settle;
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
        // Where its direction and its sub-directions' mean stand in the square.
        V2 point, mean;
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

    // Values of the table: the in-entry, the out-entry, the share, its four first moments.
    struct Entries {
        int *rows, *cols;
        Real *vals, *moments;
    };
    constexpr std::size_t ENTRY_BYTES = 2 * sizeof(int) + 5 * sizeof(Real);
    // What the table holds by entry (0 but for the out-entries of the columns).
    struct ByEntry {
        Real *sink, *lost, *spread, *distance, *sink_moment, *lost_moment;
    };
    constexpr std::size_t BY_ENTRY_REALS = 12;

    // What the kernels count, and what stops a batch (a buffer full).
    struct Counters {
        int nodes, leaves, used, full;
    };
    constexpr int FULL_NODES = 1, FULL_LEAVES = 2, FULL_SLOTS = 4;

    // A batch's buffers.
    struct Batch {
        Node *nodes, *next;
        Leaf* leaves;
        Slot* slots;
        ColumnSums* sums;
        // By column of the batch and class (the faces it can meet, then the sink): the landed shares of its quarters.
        Real* classes;
        Counters* count;
        int node_room, leaf_room, slot_mask;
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
    // The table emptied, and its entries in the order (column, entry): the out-entry of each by `column_entry`.
    void clear_sums(const Batch& batch, cudaStream_t s);
    std::size_t sort_bytes(int room);
    void sort_entries(const Batch& batch, int n, unsigned long long* keys, unsigned long long* keys_alt, int* at,
                      int* at_alt, char* scratch, std::size_t scratch_bytes, const int* column_entry, const Entries& to,
                      cudaStream_t s);
    // By column of the batch: its sums, and the spread of its classes (table_effect, exact).
    void finish_columns(const TableScene& scene, const Batch& batch, const int* column_entry, const ByEntry& to,
                        cudaStream_t s);

}  // namespace bolt::device_table
