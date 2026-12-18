// The pieces cut by the shadows of their nodes' receivers (backend/empty/table.cpp, land's fragments) on the device.
// What becomes of a fragment depends on its own owner and the receivers still to come alone, so a thread follows one
// fragment, keeps the others it cuts off on a stack, and takes the next node as soon as it has none. All threads of a
// warp pass receivers by together, then cut together.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        __device__ void copy(const Fragment& from, Fragment& to) {
            for (int i = 0; i < from.n; ++i) {
                to.v[i] = from.v[i];
            }
            to.n = from.n;
            to.owner = from.owner;
            to.next = from.next;
        }
        __device__ bool hand_on(const Batch& b, const Fragment& f, int node) {
            const int i = take(&b.count->handed, 1, b.handed_room, b.count, FULL_CHUNK);
            if (i < 0) {
                return false;
            }
            copy(f, b.handed_next[i].f);
            b.handed_next[i].node = node;
            return true;
        }

        // The fragments a thread holds: the one it follows and those cut off it.
        struct Held {
            const Batch& b;
            int node = -1, depth = 0;
            Fragment f;
            Fragment pending[PENDING_ROOM];
            __device__ explicit Held(const Batch& batch) : b(batch) { f.n = 0; }
            // The part `v` of f outside receiver r, for the receivers after r.
            __device__ void cut_off(int n, const V2* v, int r) {
                if (depth == PENDING_ROOM) {
                    // No room: the oldest, with the most receivers to come, goes to another thread.
                    hand_on(b, pending[0], node);
                    for (int i = 1; i < depth; ++i) {
                        copy(pending[i], pending[i - 1]);
                    }
                    --depth;
                }
                Fragment& to = pending[depth++];
                for (int i = 0; i < n; ++i) {
                    to.v[i] = v[i];
                }
                to.n = n;
                to.owner = f.owner;
                to.next = r + 1;
            }
        };

        // f cut by receiver r (table.cpp's split): the parts outside kept pending, the part inside r's.
        __device__ void split(Held& held, const Receiver& rv, int r, const Receiver* owner, V2 at, Real merge,
                              bool* refused) {
            Fragment& f = held.f;
            HalfPlane planes[FACE_ROOM + 2];
            int count = rv.n;
            for (int i = 0; i < rv.n; ++i) {
                planes[i] = left_of(rv.shadow[i], rv.shadow[i + 1 == rv.n ? 0 : i + 1]);
            }
            HalfPlane h;
            if (positive(rv.depth, rv.grad, at, &h) == 0) {
                planes[count++] = h;
            }
            if (owner && positive(owner->depth - rv.depth, owner->grad - rv.grad, at, &h) == 0) {
                planes[count++] = h;
            }
            for (int k = 0; k < count && f.n > 0; ++k) {
                Real least_value = INFINITY, most_value = -INFINITY;
                for (int i = 0; i < f.n; ++i) {
                    const Real v = planes[k].value(f.v[i]);
                    least_value = least(least_value, v);
                    most_value = most(most_value, v);
                }
                if (least_value >= 0) {
                    continue;
                }
                if (most_value < 0) {
                    // All of it outside: it goes on as it was.
                    held.cut_off(f.n, f.v, r);
                    f.n = 0;
                    return;
                }
                V2 cut[FRAGMENT_ROOM];
                int n = clip(f.v, f.n, planes[k], true, cut, FRAGMENT_ROOM, merge, refused);
                if (n > 0 && signed_area(cut, n) > 0) {
                    held.cut_off(n, cut, r);
                }
                n = clip(f.v, f.n, planes[k], false, cut, FRAGMENT_ROOM, merge, refused);
                for (int i = 0; i < n; ++i) {
                    f.v[i] = cut[i];
                }
                f.n = n;
            }
            if (f.n > 0 && !(signed_area(f.v, f.n) > 0)) {
                f.n = 0;
            }
            if (f.n > 0) {
                f.owner = r;
            }
        }

        // Whether receiver r takes a part of f: their boxes meet and r is nearer than f's owner somewhere on f.
        __device__ bool takes(const Fragment& f, V2 lo, V2 hi, const Receiver& r, const Receiver* owner, V2 at) {
            if (!(lo.x <= r.hi.x && r.lo.x <= hi.x && lo.y <= r.hi.y && r.lo.y <= hi.y)) {
                return false;
            }
            if (!owner) {
                return true;
            }
            const Real value = owner->depth - r.depth;
            const V2 grad = owner->grad - r.grad;
            if (dot(grad, grad) == 0) {
                return value > 0;
            }
            for (int i = 0; i < f.n; ++i) {
                if (value + dot(grad, f.v[i] - at) > 0) {
                    return true;
                }
            }
            return false;
        }

        __global__ void split_kernel(TableScene sc, Batch b, int count, int handed) {
            Held held(b);
            Fragment& f = held.f;
            V2 lo{0, 0}, hi{0, 0};
            int loop = 0, loops = 0, late = 0;
            bool refused = false;
            for (;;) {
                while (f.n == 0) {
                    if (held.depth > 0) {
                        copy(held.pending[--held.depth], f);
                    } else if (loop < loops) {
                        const Loop& poly = sc.polygons[loop++];
                        if (poly.vertices > FRAGMENT_ROOM) {
                            refused = true;
                            continue;
                        }
                        for (int i = 0; i < poly.vertices; ++i) {
                            f.v[i] = sc.vertices[poly.vertex + i];
                        }
                        f.n = tidy(f.v, poly.vertices, sc.vertex_merge);
                        f.owner = -1;
                        f.next = 0;
                    } else {
                        const int i = atomicAdd(&b.count->taken, 1);
                        if (i >= count) {
                            break;
                        }
                        if (handed) {
                            copy(b.handed[i].f, f);
                            held.node = b.handed[i].node;
                        } else {
                            held.node = i;
                            const Piece& piece = sc.pieces[b.info[i].piece];
                            loop = piece.polygon;
                            loops = piece.polygon + piece.polygons;
                        }
                    }
                }
                if (f.n == 0) {
                    break;
                }
                bounds(f.v, f.n, lo, hi);
                const NodeInfo& node = b.info[held.node];
                const Receiver* list = b.receivers + node.receiver;
                const Receiver* owner = f.owner < 0 ? nullptr : list + f.owner;
                while (f.next < node.receivers && !takes(f, lo, hi, list[f.next], owner, node.at)) {
                    ++f.next;
                }
                if (f.next < node.receivers) {
                    const int r = f.next++;
                    split(held, list[r], r, owner, node.at, sc.vertex_merge, &refused);
                    if (*const_cast<volatile int*>(&b.count->taken) >= count && ++late >= LATE_SPLITS) {
                        // No more to take for the idle threads: the rest is shared out by the next launch.
                        if (f.n > 0) {
                            hand_on(b, f, held.node);
                        }
                        while (held.depth > 0) {
                            hand_on(b, held.pending[--held.depth], held.node);
                        }
                        f.n = 0;
                        if (loop == loops) {
                            break;
                        }
                        late = LATE_SPLITS - 1;
                    }
                    continue;
                }
                const int at = take(&b.count->done, 1, b.done_room, b.count, FULL_CHUNK);
                const int first = take(&b.count->vertices, f.n, b.vertex_room, b.count, FULL_CHUNK);
                if (at < 0 || first < 0) {
                    break;
                }
                for (int i = 0; i < f.n; ++i) {
                    b.vertices[first + i] = f.v[i];
                }
                Done& done = b.done[at];
                done.node = held.node;
                done.owner = f.owner < 0 ? -1 : node.receiver + f.owner;
                done.vertex = first;
                done.n = f.n;
                f.n = 0;
            }
            if (refused) {
                atomicOr(&b.count->refused, REFUSED_VERTICES);
            }
        }

    }  // namespace

    void split_fragments(const TableScene& scene, const Batch& batch, int n, bool handed, cudaStream_t s) {
        const int threads = n < SPLIT_THREADS ? n : SPLIT_THREADS;
        split_kernel<<<(threads + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n, handed ? 1 : 0);
    }

}  // namespace bolt::device_table
