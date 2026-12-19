// The receivers of the nodes (backend/empty/table.cpp, land's first part) on the device: a warp a node, whose threads
// test the regions the node's column can meet, then the faces of those in sight, side by side, take room for those met,
// and write them the nearest first, a thread one after the other.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        // A point x seen along the node's direction, from `at` on the sender's plane: how far ahead of the plane it
        // lies is dot(x - at, ahead), its shadow's coordinates are `origin` and (dot(x - at, u), dot(x - at, v)) more.
        struct View {
            V3 at, ahead, u, v;
            V2 origin;

            __device__ View(const Face& own, V3 d, V2 from) : at(point(own, from)), origin(from) {
                ahead = (1 / dot(d, own.normal)) * own.normal;
                const Real uu = 1 / dot(own.eu, own.eu), vv = 1 / dot(own.ev, own.ev);
                u = uu * (own.eu - dot(d, own.eu) * ahead);
                v = vv * (own.ev - dot(d, own.ev) * ahead);
            }
            __device__ V2 shadow(V3 r) const { return origin + V2{dot(r, u), dot(r, v)}; }
        };
        __device__ __forceinline__ Real spread(V3 a, V3 half) {
            return magnitude(a.x) * half.x + magnitude(a.y) * half.y + magnitude(a.z) * half.z;
        }
        __device__ __forceinline__ bool apart(V2 lo, V2 hi, const Piece& piece) {
            return !(lo.x <= piece.hi.x && piece.lo.x <= hi.x && lo.y <= piece.hi.y && piece.lo.y <= hi.y);
        }

        // Whether some of the region's box lies ahead and the box's shadow meets the piece's.
        __device__ bool in_sight(const Cell& c, const Piece& piece, const View& view) {
            const V3 half = Real(0.5) * (c.hi - c.lo), mid = c.lo + half - view.at;
            if (!(dot(mid, view.ahead) + spread(view.ahead, half) > 0)) {
                return false;
            }
            const V2 at = view.shadow(mid), reach{spread(view.u, half), spread(view.v, half)};
            return !apart(at - reach, at + reach, piece);
        }

        // Face f seen from the piece along d, when d enters it ahead and its shadow meets the piece.
        __device__ bool receives(const Face& f, const Face& own, const Piece& piece, V3 d, const View& view, V2* shadow,
                                 ReceiverBox& box, ReceiverPlane& plane) {
            const Real dn = dot(d, f.normal);
            if (!(dn < 0)) {
                return false;
            }
            Real ahead = -INFINITY;
            for (int k = 0; k < f.vertices; ++k) {
                const V3 r = f.vertex[k] - view.at;
                ahead = most(ahead, dot(r, view.ahead));
                shadow[k] = view.shadow(r);
            }
            if (!(ahead > 0)) {
                return false;
            }
            plane.n = f.vertices;
            bounds(shadow, plane.n, box.lo, box.hi);
            if (apart(box.lo, box.hi, piece)) {
                return false;
            }
            plane.depth = dot(f.origin - view.at, f.normal) / dn;
            plane.grad = {-dot(own.eu, f.normal) / dn, -dot(own.ev, f.normal) / dn};
            HalfPlane h;
            return positive(plane.depth, plane.grad, view.origin, &h) >= 0;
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
            const View view(own, d, at);
            V2 shadow[FACE_ROOM];
            ReceiverBox box;
            ReceiverPlane plane;
            // The faces met, by their places in meet_face, ascending: the j-th is held by thread j % 32.
            constexpr int HELD = 32;
            int held[HELD], found = 0;
            const int first = sc.region_first[col], regions = sc.region_first[col + 1] - first;
            for (int from = 0; from < regions; from += 32) {
                // The regions in sight, a thread a region; then the faces of those, a thread a face.
                const int j = from + lane;
                int start = 0, faces = 0;
                if (j < regions && in_sight(sc.regions[sc.region_of[first + j]], piece, view)) {
                    start = sc.region_meet[first + j];
                    faces = (j + 1 < regions ? sc.region_meet[first + j + 1] : sc.meet_first[col + 1]) - start;
                }
                const unsigned int seen = __ballot_sync(ALL, faces > 0);
                int total = 32;
                for (int round = 0; round < total; round += 32) {
                    int k = -1, before = 0;
                    for (unsigned int bits = seen; bits != 0; bits &= bits - 1) {
                        const int other = __ffs(static_cast<int>(bits)) - 1;
                        const int n = __shfl_sync(ALL, faces, other), place = round + lane - before;
                        const int s = __shfl_sync(ALL, start, other);
                        if (place >= 0 && place < n) {
                            k = s + place;
                        }
                        before += n;
                    }
                    total = before;
                    const bool meets =
                        k >= 0 && receives(sc.faces[sc.meet_face[k]], own, piece, d, view, shadow, box, plane);
                    for (unsigned int bits = __ballot_sync(ALL, meets); bits != 0; bits &= bits - 1) {
                        const int one = __shfl_sync(ALL, k, __ffs(static_cast<int>(bits)) - 1);
                        if (found % 32 == lane && found < 32 * HELD) {
                            held[found / 32] = one;
                        }
                        ++found;
                    }
                }
            }
            if (found > 32 * HELD) {
                atomicOr(&b.count->refused, REFUSED_RECEIVERS);
                found = 0;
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
                const int k = batch + lane < found ? held[batch / 32] : -1;
                Real depth = INFINITY;
                if (k >= 0) {
                    receives(sc.faces[sc.meet_face[k]], own, piece, d, view, shadow, box, plane);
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
                    r.face = sc.meet_face[k];
                    r.meet = k - sc.meet_first[col];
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
