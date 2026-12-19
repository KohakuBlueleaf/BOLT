// The flat arrays of putting the cells' pieces together on the device (private to frontend/triangles/optix): read by
// the host side (together_host.cpp) and the kernels (together_kernel.cu).
#pragma once
#include <functional>
#include <memory>

#include "bolt/frontend/triangles/ownership.hpp"
#include "cut_arrays.hpp"

namespace bolt::device_own {

    using device_walk::V2;

    // A face's two coordinates: of a box about its centre along two of its axes with their half extents, else from the
    // face's origin along its edges.
    struct FaceAxes {
        V3 base, u, v;
        Real hu, hv;
        int box;
    };
    // As Piece (ownership.hpp).
    struct FlatCellPiece {
        int triangle;
        V3 p[3];
        V3 t1, t2, m;
        int material;
        bool two_sided;
        int mesh, plane, face;
        V2 st[3];
        bool back_across;
        Real area;
    };
    // By triangle: its material, mesh and plane number.
    struct TriangleMarks {
        int material, mesh, plane;
    };
    struct TogetherArrays {
        const FlatPiece* pieces;
        const V3* corners;
        const int* two_sided;
        const TriangleMarks* marks;
        const FlatRegion* regions;
        const FaceAxes* faces;
    };

    // What a piece's hash reads of its material and of its parent triangle.
    struct HashMaterial {
        V3 rho, emitted;
        Real metallic, roughness;
        unsigned long long kinds;
        int base_texture, met;
    };
    struct HashArrays {
        const int* regions;  // by piece
        const V3* origins;   // by region
        const V3* corners;
        const HashMaterial* materials;
        const unsigned long long* parents;  // by triangle: triangle_content_hash
        unsigned long long seed;
    };
    void hash_pieces(const FlatCellPiece* pieces, const HashArrays& in, int total, unsigned long long* out,
                     cudaStream_t s);
    // The region of the piece order[j], by j.
    void piece_regions(const FlatPiece* pieces, const int* order, int total, int* regions, cudaStream_t s);

    // order: the pieces by region, a region's in their own order; start[r] the first of region r, start[regions] all.
    void order_by_region(const FlatPiece* pieces, int total, int regions, unsigned* keys, unsigned* sorted_keys,
                         int* ids, int* order, int* start, cudaStream_t s);
    // out[j] the piece order[j].
    void put_pieces(const TogetherArrays& in, const int* order, int total, FlatCellPiece* out, cudaStream_t s);

    // What own_scene calls (TriangleCut::put) for the `total` pieces at `pieces` on stream `s`, which `held` keeps
    // alive; `scene` and the triangles' corners and two-sided marks outlive it.
    PiecesPut keep_to_put(const Scene& scene, std::shared_ptr<void> held, const FlatPiece* pieces, int total,
                          const V3* corners, const int* two_sided, cudaStream_t s, bool hash);

}  // namespace bolt::device_own
