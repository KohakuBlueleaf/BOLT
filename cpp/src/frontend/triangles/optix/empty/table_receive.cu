// The receivers of the nodes (backend/empty/table.cpp, land's first part) on the device: a warp a node, whose threads
// test the faces the node's column can meet side by side, take room for those met, and write them the nearest first, a
// thread one after the other.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        // Face f seen from the piece along d, when d enters it ahead and its shadow meets the piece.
        __device__ bool receives(const Face& f, const Face& own, const Piece& piece, V3 d, V2 at, V3 at3, Real dne,
                                 V2* shadow, ReceiverBox& box, ReceiverPlane& plane) {
            const Real dn = dot(d, f.normal);
            if (!(dn < 0)) {
                return false;
            }
            Real ahead = -INFINITY;
            for (int k = 0; k < f.vertices; ++k) {
                const Real back = dot(f.vertex[k] - at3, own.normal) / dne;
                ahead = most(ahead, back);
                shadow[k] = coords(own, f.vertex[k] - back * d);
            }
            if (!(ahead > 0)) {
                return false;
            }
            plane.n = f.vertices;
            bounds(shadow, plane.n, box.lo, box.hi);
            if (!(box.lo.x <= piece.hi.x && piece.lo.x <= box.hi.x && box.lo.y <= piece.hi.y &&
                  piece.lo.y <= box.hi.y)) {
                return false;
            }
            plane.depth = dot(f.origin - at3, f.normal) / dn;
            plane.grad = {-dot(own.eu, f.normal) / dn, -dot(own.ev, f.normal) / dn};
            HalfPlane h;
            return positive(plane.depth, plane.grad, at, &h) >= 0;
        }

        __global__ void receive_kernel(TableScene sc, Batch b) {
            constexpr unsigned int ALL = 0xffffffffU;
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
            const int first = sc.meet_first[col], meets = sc.meet_first[col + 1] - first, rounds = (meets + 31) / 32;
            V2 shadow[FACE_ROOM];
            ReceiverBox box;
            ReceiverPlane plane;
            // The faces met, 32 a round: word j is thread j % 32's.
            unsigned int words[MEET_WORDS];
            int found = 0;
            for (int j = 0; j < rounds; ++j) {
                const int k = 32 * j + lane;
                const bool held = k < meets && receives(sc.faces[sc.meet_face[first + k]], own, piece, d, at, at3, dne,
                                                        shadow, box, plane);
                const unsigned int mask = __ballot_sync(ALL, held);
                if (j % 32 == lane) {
                    words[j / 32] = mask;
                }
                found += __popc(mask);
            }
            int to = 0;
            if (lane == 0 && found > 0) {
                to = take(&b.count->receivers, found, b.receiver_room, b.count, FULL_CHUNK);
            }
            to = __shfl_sync(ALL, to, 0);
            if (to < 0) {
                // The chunk is made again: its nodes meet nothing meanwhile.
                to = found = 0;
            }
            for (int batch = 0; batch < found; batch += 32) {
                const int mine = batch + lane;
                int k = -1;
                for (int j = 0, before = 0; j < rounds; ++j) {
                    const unsigned int mask = __shfl_sync(ALL, j % 32 == lane ? words[j / 32] : 0U, j % 32);
                    const int more = __popc(mask);
                    if (mine >= before && mine < before + more) {
                        k = 32 * j + static_cast<int>(__fns(mask, 0, mine - before + 1));
                    }
                    before += more;
                }
                Real depth = INFINITY;
                if (k >= 0) {
                    receives(sc.faces[sc.meet_face[first + k]], own, piece, d, at, at3, dne, shadow, box, plane);
                    if (signed_area(shadow, plane.n) < 0) {
                        for (int j = 0; j < plane.n / 2; ++j) {
                            const V2 t = shadow[j];
                            shadow[j] = shadow[plane.n - 1 - j];
                            shadow[plane.n - 1 - j] = t;
                        }
                    }
                    depth = plane.depth + dot(plane.grad, piece.centroid - at);
                }
                // The nearest over the piece's centre first (of more than 32, among 32 at a time), so that the split
                // seldom gives a nearer one what a farther one took.
                int before = 0;
                for (int j = 0; j < 32 && j < found - batch; ++j) {
                    const Real other = __shfl_sync(ALL, depth, j);
                    before += other < depth || (other == depth && j < lane) ? 1 : 0;
                }
                if (k >= 0) {
                    const int place = to + batch + before;
                    Receiver& r = b.receivers[place];
                    for (int j = 0; j < plane.n; ++j) {
                        r.shadow[j] = {shadow[j]};
                    }
                    r.face = sc.meet_face[first + k];
                    r.meet = k;
                    r.weights = -1;
                    b.boxes[place] = box;
                    b.planes[place] = plane;
                }
            }
            if (lane != 0) {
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
            b.info[i] = {d, mean, at, pid, found, to};
        }

    }  // namespace

    void list_receivers(const TableScene& scene, const Batch& batch, cudaStream_t s) {
        receive_kernel<<<(batch.chunk * 32 + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch);
    }

}  // namespace bolt::device_table
