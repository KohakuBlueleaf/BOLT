// The flat arrays of the empty space's table on the device (private to frontend/triangles/optix): plain structures read
// by the host side (table_host.cpp) and the kernels (table_reach.cu, table_nodes.cu, table_receive.cu,
// table_split.cu, table_land.cu, table_sums.cu).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "../walk/walk_arrays.hpp"

namespace bolt::device_table {

    using device_walk::V2;
    using device_walk::V3;

    // The kernels' room: the vertices of a face, of a fragment, and of a polygon being clipped; the squares of a face;
    // the pending fragments a group of threads holds itself; the most warps that split.
    constexpr int FACE_ROOM = 8, FRAGMENT_ROOM = 24, SQUARE_ROOM = 64;
    constexpr int PENDING_ROOM = 12, SPLIT_WARPS = 24 * 48;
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
        // Where its direction and its sub-directions' mean stand in the square.
        V2 point, mean;
    };
    struct Fragment {
        V2 v[FRAGMENT_ROOM];
        int n, owner, next;
    };
    // A fragment handed on to another group, with its node of the chunk. The broad ones, for which a group of
    // GROUP_VERTICES threads has too few, lie at the end of the list, the last first.
    constexpr int GROUP_VERTICES = 8;
    struct Handed {
        Fragment f;
        int node;
    };
    // A face that a node's direction meets: its shadow along the direction on the sender's plane, and the place of its
    // squares' weights once a fragment lands on it (-1 before). Beside it, each read in one load by threads that look
    // at receivers side by side: the shadow's box, and its depth over the sender's plane with the shadow's vertices.
    struct alignas(8) Corner {
        V2 v;
    };
    struct Receiver {
        Corner shadow[FACE_ROOM];
        int face, meet, weights;
    };
    struct alignas(16) ReceiverBox {
        V2 lo, hi;
    };
    struct alignas(16) ReceiverPlane {
        V2 grad;
        Real depth;
        int n;
    };
    // What the stages of a landing read of its node: the direction, the mean offset of its sub-directions, its
    // receivers (the first one's place and their number).
    struct NodeInfo {
        V3 d;
        V2 mean, at;
        int piece, receivers, receiver;
    };
    // A fragment at its end: its node (of the chunk), its owner's place among the receivers (-1: the sink), its
    // vertices' place. From the carry on: its share and moment, the map back from the receiving face, what landed.
    struct Done {
        int node, owner, vertex, n;
        Real share, depth, area, there_area, det, landed;
        V2 moment, x0, xu, xv, y0, yu, yv, landed_moment;
        int state;
    };
    constexpr int LANDS = 0, ALL_SUNK = 1, ALL_LOST = 2;
    // A landing fragment and a piece its box meets. Those with a piece of more than FEW_EDGES edges lie at the end of
    // the batch's pairs, the last first: a warp takes one of them.
    constexpr int FEW_EDGES = 8;
    struct Pair {
        int done, piece;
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

    // What the kernels count, and what stops a batch (a buffer full) or the whole table (a room too small).
    // Those after `refused` are a chunk's.
    struct Counters {
        int nodes, leaves, used, full, refused;
        int receivers, handed, taken, claimed, finished, done, vertices, weights, pairs, long_pairs, broad;
    };
    constexpr int FULL_NODES = 1, FULL_LEAVES = 2, FULL_SLOTS = 4, FULL_CHUNK = 8;
    constexpr int REFUSED_VERTICES = 1, REFUSED_RECEIVERS = 2;

    // A batch's buffers.
    struct Batch {
        Node *nodes, *next;
        Leaf* leaves;
        // The fragments handed on in a launch; one is written once its place in `ready` holds the launch's number.
        Handed* handed;
        int* ready;
        int number;
        Slot* slots;
        ColumnSums* sums;
        // By column of the batch and class (the faces it can meet, then the sink): the landed shares of its quarters.
        Real* classes;
        Counters* count;
        int node_room, leaf_room, handed_room, slot_mask;
        int column, columns, class_count;
        // The chunk of leaves being landed, and the lists from stage to stage.
        int first, chunk;
        NodeInfo* info;
        Receiver* receivers;
        ReceiverBox* boxes;
        ReceiverPlane* planes;
        Done* done;
        V2 *vertices, *there;
        // By (node, receiver) landed on: the receiver, its squares' weights (3 a square), the squares hit.
        int* weighed;
        Real* weights;
        unsigned long long* hits;
        Pair* pairs;
        int receiver_room, done_room, vertex_room, weight_room, pair_room, square_count;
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
    // The landings of a chunk of leaves, a stage after the other; until add_landings nothing is added to the sums, so a
    // chunk whose lists outgrow their room is made again smaller. The receivers of each node
    // (table_receive.cu); the pieces cut by them to fragments, from the nodes, then the broad ones
    // (table_split.cu); the fragments carried to the faces they land on with the pieces they may meet, the weights of
    // the squares there, the overlaps added by entry, and the rest added by column (table_land.cu).
    void list_receivers(const TableScene& scene, const Batch& batch, cudaStream_t s);
    void split_fragments(const TableScene& scene, const Batch& batch, int n, cudaStream_t s);
    void split_broad(const TableScene& scene, const Batch& batch, int n, cudaStream_t s);
    void carry_fragments(const TableScene& scene, const Batch& batch, int n, cudaStream_t s);
    void weigh_squares(const TableScene& scene, const Batch& batch, int n, cudaStream_t s);
    void add_overlaps(const TableScene& scene, const Batch& batch, int n, int many, cudaStream_t s);
    void add_landings(const TableScene& scene, const Batch& batch, int n, cudaStream_t s);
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
