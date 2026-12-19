// The interface's pieces as plain arrays, what the neighbours' kernels read (private to
// frontend/triangles/optix/neighbours). A bin is a grid cell of a face; the pieces of bin b are
// order[bin_start[b] .. bin_start[b + 1]).
#pragma once

#include "bolt/core/real.hpp"

namespace bolt::device_near {

    struct Piece {
        Real lo[2], hi[2];  // the box of its polygons in the face's (s, t)
        int face, face_bins, nu, nv, iu, iv, part;
        int first_polygon, polygon_count;
    };
    struct Face {
        Real origin[3], eu[3], ev[3];
    };
    struct Found {
        int piece;
        Real length;  // 0: the two share no edge
        int same_part;
    };
    struct Arrays {
        const Piece* pieces;
        const Face* faces;
        const int* polygon_start;  // by polygon, its first vertex; one more at the end
        const Real* vertices;      // (s, t) a vertex
        const int* vertex_polygon;
        const int* bin_start;
        const int* order;
        Real edge;  // numerics' neighbour_edge
        int piece_count;
    };

    // count[a]: the pieces of the nine bins around piece a whose box meets its box.
    void count_candidates(const Arrays& in, int* count);
    // found[start[a] .. start[a + 1]): those pieces.
    void list_candidates(const Arrays& in, const int* start, Found* found);
    // An item is one edge of piece a against one of its candidates; piece a's items are
    // item_start[a] .. item_start[a + 1], its candidates one after another, each with a's edges in order.
    // partial[item]: the length that edge shares with the candidate.
    void share_edges(const Arrays& in, const int* start, const Found* found, const int* item_start, int items,
                     Real* partial);
    // found[k].length: the sum of its items, in the edges' order.
    void sum_edges(const Arrays& in, const int* start, const int* item_start, const Real* partial, Found* found);

}  // namespace bolt::device_near
