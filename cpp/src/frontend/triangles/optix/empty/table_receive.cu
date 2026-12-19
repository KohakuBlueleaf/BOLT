// The receivers of the nodes (backend/empty/table.cpp, land's first part) on the device: a warp a node, whose threads
// test the faces the node's column can meet side by side and keep those met in the faces' order.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        // Face f seen from the piece along d, when d enters it ahead and its shadow meets the piece.
        __device__ bool receives(const Face& f, const Face& own, const Piece& piece, V3 d, V2 at, V3 at3, Real dne,
                                 Receiver& r, ReceiverBox& box, ReceiverPlane& plane) {
            const Real dn = dot(d, f.normal);
            if (!(dn < 0)) {
                return false;
            }
            Real ahead = -INFINITY;
            for (int k = 0; k < f.vertices; ++k) {
                const Real back = dot(f.vertex[k] - at3, own.normal) / dne;
                ahead = most(ahead, back);
                r.shadow[k] = coords(own, f.vertex[k] - back * d);
            }
            if (!(ahead > 0)) {
                return false;
            }
            plane.n = f.vertices;
            bounds(r.shadow, plane.n, box.lo, box.hi);
            if (!(box.lo.x <= piece.hi.x && piece.lo.x <= box.hi.x && box.lo.y <= piece.hi.y &&
                  piece.lo.y <= box.hi.y)) {
                return false;
            }
            plane.depth = dot(f.origin - at3, f.normal) / dn;
            plane.grad = {-dot(own.eu, f.normal) / dn, -dot(own.ev, f.normal) / dn};
            HalfPlane h;
            return positive(plane.depth, plane.grad, at, &h) >= 0;
        }

        __global__ void receive_kernel(TableScene sc, Batch b, int fill) {
            const int i = (blockIdx.x * THREADS + threadIdx.x) / 32, lane = threadIdx.x % 32;
            if (i >= b.chunk) {
                return;
            }
            const Leaf& leaf = b.leaves[b.first + i];
            const int col = leaf.node.column, pid = sc.senders[sc.columns[col].sender].piece;
            const Piece& piece = sc.pieces[pid];
            const Face& own = sc.faces[piece.face];
            const V3 d = direction_out(own, leaf.point);
            const V2 at = sc.vertices[sc.polygons[piece.polygon].vertex];
            const V3 at3 = point(own, at);
            const Real dne = dot(d, own.normal);
            const int end = sc.meet_first[col + 1];
            int found = fill ? b.receiver_first[i] : 0;
            for (int at_meet = sc.meet_first[col]; at_meet < end; at_meet += 32) {
                const int k = at_meet + lane;
                Receiver r;
                ReceiverBox box;
                ReceiverPlane plane;
                const bool held =
                    k < end && receives(sc.faces[sc.meet_face[k]], own, piece, d, at, at3, dne, r, box, plane);
                const unsigned int mask = __ballot_sync(0xffffffffU, held);
                if (fill && held) {
                    if (signed_area(r.shadow, plane.n) < 0) {
                        for (int j = 0; j < plane.n / 2; ++j) {
                            const V2 t = r.shadow[j];
                            r.shadow[j] = r.shadow[plane.n - 1 - j];
                            r.shadow[plane.n - 1 - j] = t;
                        }
                    }
                    r.face = sc.meet_face[k];
                    r.meet = k - sc.meet_first[col];
                    r.weights = -1;
                    const int to = found + __popc(mask & ((1U << lane) - 1U));
                    b.receivers[to] = r;
                    b.boxes[to] = box;
                    b.planes[to] = plane;
                }
                found += __popc(mask);
            }
            if (lane != 0) {
                return;
            }
            if (!fill) {
                b.receiver_counts[i] = found;
                return;
            }
            // The sub-directions' mean offset from the square's centre: that of the rectangles they stand in.
            const int K = sc.regions[own.region].K, q = sc.columns[col].square;
            const V2 centre{(q % K + Real(0.5)) / K, (q / K + Real(0.5)) / K};
            Rect rects[2];
            const int n = RectMeasure(leaf.node.x0, leaf.node.x1, leaf.node.y0, leaf.node.y1)
                              .part(leaf.node.lo, leaf.node.hi, rects);
            V2 mean{0, 0};
            for (int k = 0; k < n; ++k) {
                const Rect& rc = rects[k];
                mean = mean + rc.share * (V2{Real(0.5) * (rc.x0 + rc.x1), Real(0.5) * (rc.y0 + rc.y1)} - centre);
            }
            b.info[i] = {d, mean, at, pid, found - b.receiver_first[i], b.receiver_first[i]};
        }

    }  // namespace

    void count_receivers(const TableScene& scene, const Batch& batch, cudaStream_t s) {
        receive_kernel<<<(batch.chunk * 32 + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, 0);
        running_sums(batch.receiver_counts, batch.receiver_first, batch.chunk + 1, s);
    }
    void list_receivers(const TableScene& scene, const Batch& batch, cudaStream_t s) {
        receive_kernel<<<(batch.chunk * 32 + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, 1);
    }

}  // namespace bolt::device_table
