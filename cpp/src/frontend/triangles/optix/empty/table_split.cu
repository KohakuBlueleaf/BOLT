// The pieces cut by the shadows of their nodes' receivers (backend/empty/table.cpp, land's fragments) on the device.
// What becomes of a fragment depends on its own owner and the receivers still to come alone. A warp follows one
// fragment, a vertex a thread: its threads look for the next receiver that takes a part of it side by side and cut it
// together, keep the parts cut off on a stack, and take the next node as soon as none is left.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        constexpr unsigned int ALL = 0xffffffffU;
        static_assert(FRAGMENT_ROOM <= 32, "a thread a vertex");

        __device__ __forceinline__ unsigned int below(int n) {
            return n >= 32 ? ALL : (1U << n) - 1U;
        }
        __device__ __forceinline__ V2 of_lane(V2 v, int lane) {
            return {__shfl_sync(ALL, v.x, lane), __shfl_sync(ALL, v.y, lane)};
        }
        __device__ __forceinline__ Real sum(Real v) {
            for (int k = 16; k > 0; k /= 2) {
                v += __shfl_xor_sync(ALL, v, k);
            }
            return v;
        }
        __device__ __forceinline__ Real least_of(Real v) {
            for (int k = 16; k > 0; k /= 2) {
                v = least(v, __shfl_xor_sync(ALL, v, k));
            }
            return v;
        }
        // The lane of the k-th bit of a mask, from 0.
        __device__ __forceinline__ int lane_of(unsigned int mask, int k) {
            return static_cast<int>(__fns(mask, 0, k + 1));
        }

        // A polygon held by a warp: thread i has vertex i.
        struct Loops {
            V2 v;
            int n;
        };
        // The vertices of `mask` moved down to the first threads.
        __device__ void pack(Loops& p, unsigned int mask, int lane) {
            p.n = __popc(mask);
            if (mask == below(p.n)) {
                return;
            }
            const int from = lane < p.n ? lane_of(mask, lane) : 0;
            p.v = of_lane(p.v, from);
        }
        __device__ V2 next_vertex(const Loops& p, int lane) {
            return of_lane(p.v, lane + 1 < p.n ? lane + 1 : 0);
        }
        __device__ Real warp_area(const Loops& p, int lane) {
            const V2 o = of_lane(p.v, 0), q = next_vertex(p, lane);
            return Real(0.5) * sum(lane < p.n ? cross(p.v - o, q - o) : Real(0));
        }
        __device__ void warp_bounds(const Loops& p, int lane, V2& lo, V2& hi) {
            const bool in = lane < p.n;
            lo = {least_of(in ? p.v.x : Real(INFINITY)), least_of(in ? p.v.y : Real(INFINITY))};
            hi = {-least_of(in ? -p.v.x : Real(INFINITY)), -least_of(in ? -p.v.y : Real(INFINITY))};
        }
        // geometry's tidy: a vertex close to the last one kept goes, and those at the end close to the first.
        __device__ void warp_tidy(Loops& p, int lane, Real merge) {
            if (p.n < 3) {
                p.n = 0;
                return;
            }
            V2 lo, hi;
            warp_bounds(p, lane, lo, hi);
            const Real tol = merge * most(hi.x - lo.x, hi.y - lo.y);
            const auto close = [tol](V2 a, V2 b) { return magnitude(a.x - b.x) <= tol && magnitude(a.y - b.y) <= tol; };
            const V2 before = of_lane(p.v, lane > 0 ? lane - 1 : p.n - 1);
            if (__ballot_sync(ALL, lane < p.n && close(before, p.v)) == 0) {
                return;
            }
            // Some are close: one after another, as the host does.
            unsigned int kept = 0;
            V2 last{0, 0};
            for (int i = 0; i < p.n; ++i) {
                const V2 q = of_lane(p.v, i);
                if (kept == 0 || !close(last, q)) {
                    kept |= 1U << i;
                    last = q;
                }
            }
            const V2 first = of_lane(p.v, 0);
            while (__popc(kept) > 1) {
                const int end = 31 - __clz(kept);
                if (!close(of_lane(p.v, end), first)) {
                    break;
                }
                kept &= ~(1U << end);
            }
            pack(p, kept, lane);
            if (p.n < 3) {
                p.n = 0;
            }
        }
        // geometry's clip: the part of p where `side * value` is at least 0, each thread its own new vertices.
        __device__ Loops warp_clip(const Loops& p, Real value, Real side, int lane, Real merge, bool* over) {
            const V2 b = next_vertex(p, lane);
            const Real fa = side * value, fb = side * __shfl_sync(ALL, value, lane + 1 < p.n ? lane + 1 : 0);
            const bool in = lane < p.n, keep = in && fa >= 0, cut = in && (fa >= 0) != (fb >= 0);
            const unsigned int keeps = __ballot_sync(ALL, keep), cuts = __ballot_sync(ALL, cut);
            const V2 crossed = cut ? p.v + (fa / (fa - fb)) * (b - p.v) : p.v;
            Loops out;
            out.n = __popc(keeps) + __popc(cuts);
            if (out.n > FRAGMENT_ROOM) {
                *over = true;
                out.n = 0;
                return out;
            }
            // Thread `lane` takes the new vertex `lane`: the source thread is the last with at most that many before
            // it.
            int source = 0, second = 0;
            for (int i = 0, at = 0; i < p.n; ++i) {
                const int k = static_cast<int>((keeps >> i) & 1U), c = static_cast<int>((cuts >> i) & 1U);
                if (lane >= at && lane < at + k + c) {
                    source = i;
                    second = lane - at == k ? 1 : 0;
                }
                at += k + c;
            }
            const V2 from_vertex = of_lane(p.v, source), from_cut = of_lane(crossed, source);
            out.v = second != 0 ? from_cut : from_vertex;
            warp_tidy(out, lane, merge);
            return out;
        }

        // A fragment as the stack holds it: a thread its vertex, all threads the rest.
        struct Pending {
            V2 v;
            std::uint8_t n;
            std::int16_t owner, next;
        };

        // A fragment handed on to the next launch.
        __device__ void hand_on(const Batch& b, int lane, int node, V2 v, int n, int owner, int next) {
            int i = 0;
            if (lane == 0) {
                i = take(&b.count->handed, 1, b.handed_room, b.count, FULL_CHUNK);
            }
            i = __shfl_sync(ALL, i, 0);
            if (i < 0) {
                return;
            }
            Handed& h = b.handed_next[i];
            if (lane < n) {
                h.f.v[lane] = v;
            }
            if (lane == 0) {
                h.f.n = n;
                h.f.owner = owner;
                h.f.next = next;
                h.node = node;
            }
        }

        // Whether receiver r takes a part of the fragment: their boxes meet and r is nearer than the owner somewhere on
        // the fragment's box (a fragment it is nearer on nowhere is cut by the plane where they meet, to nothing).
        __device__ bool takes(const Receiver& r, V2 lo, V2 hi, const Receiver* owner, V2 at) {
            if (!(lo.x <= r.hi.x && r.lo.x <= hi.x && lo.y <= r.hi.y && r.lo.y <= hi.y)) {
                return false;
            }
            if (!owner) {
                return true;
            }
            const V2 grad = owner->grad - r.grad;
            const V2 far{grad.x > 0 ? hi.x : lo.x, grad.y > 0 ? hi.y : lo.y};
            return owner->depth - r.depth + dot(grad, far - at) > 0;
        }

        __global__ void split_kernel(TableScene sc, Batch b, int count, int handed) {
            const int lane = threadIdx.x % 32;
            Pending pending[PENDING_ROOM];
            int depth = 0, node_at = -1, loop = 0, loops = 0, late = 0;
            Loops f{{0, 0}, 0};
            int owner = -1, next = 0;
            bool refused = false;
            const auto keep = [&](const Loops& p, int r) {
                if (depth == PENDING_ROOM) {
                    // No room: the oldest, with the most receivers to come, goes to another warp.
                    hand_on(b, lane, node_at, pending[0].v, pending[0].n, pending[0].owner, pending[0].next);
                    for (int i = 1; i < depth; ++i) {
                        pending[i - 1] = pending[i];
                    }
                    --depth;
                }
                pending[depth++] = {p.v, static_cast<std::uint8_t>(p.n), static_cast<std::int16_t>(owner),
                                    static_cast<std::int16_t>(r + 1)};
            };
            for (;;) {
                if (f.n == 0) {
                    if (depth > 0) {
                        const Pending& p = pending[--depth];
                        f = {p.v, p.n};
                        owner = p.owner;
                        next = p.next;
                    } else if (loop < loops) {
                        const Loop& poly = sc.polygons[loop++];
                        if (poly.vertices > FRAGMENT_ROOM) {
                            refused = true;
                            continue;
                        }
                        f.n = poly.vertices;
                        if (lane < f.n) {
                            f.v = sc.vertices[poly.vertex + lane];
                        }
                        warp_tidy(f, lane, sc.vertex_merge);
                        owner = -1;
                        next = 0;
                    } else {
                        int i = 0;
                        if (lane == 0) {
                            i = atomicAdd(&b.count->taken, 1);
                        }
                        i = __shfl_sync(ALL, i, 0);
                        if (i >= count) {
                            break;
                        }
                        if (handed) {
                            const Handed& h = b.handed[i];
                            node_at = h.node;
                            f.n = h.f.n;
                            if (lane < f.n) {
                                f.v = h.f.v[lane];
                            }
                            owner = h.f.owner;
                            next = h.f.next;
                        } else {
                            node_at = i;
                            const Piece& piece = sc.pieces[b.info[i].piece];
                            loop = piece.polygon;
                            loops = piece.polygon + piece.polygons;
                        }
                    }
                    if (f.n == 0) {
                        continue;
                    }
                }
                const NodeInfo node = b.info[node_at];
                const Receiver* list = b.receivers + node.receiver;
                const Receiver* held = owner < 0 ? nullptr : list + owner;
                V2 lo, hi;
                warp_bounds(f, lane, lo, hi);
                // The next receiver that takes a part: 32 looked at together.
                int r = node.receivers;
                for (; next < node.receivers; next += 32) {
                    const int k = next + lane;
                    const unsigned int mask =
                        __ballot_sync(ALL, k < node.receivers && takes(list[k], lo, hi, held, node.at));
                    if (mask != 0) {
                        r = next + __ffs(static_cast<int>(mask)) - 1;
                        break;
                    }
                }
                if (r >= node.receivers) {
                    int at = 0, first = 0;
                    if (lane == 0) {
                        at = take(&b.count->done, 1, b.done_room, b.count, FULL_CHUNK);
                        first = take(&b.count->vertices, f.n, b.vertex_room, b.count, FULL_CHUNK);
                    }
                    at = __shfl_sync(ALL, at, 0);
                    first = __shfl_sync(ALL, first, 0);
                    if (at < 0 || first < 0) {
                        break;
                    }
                    if (lane < f.n) {
                        b.vertices[first + lane] = f.v;
                    }
                    if (lane == 0) {
                        Done& done = b.done[at];
                        done.node = node_at;
                        done.owner = owner < 0 ? -1 : node.receiver + owner;
                        done.vertex = first;
                        done.n = f.n;
                    }
                    f.n = 0;
                    continue;
                }
                next = r + 1;
                // The fragment cut by r (table.cpp's split): the parts outside kept, the part inside r's.
                const Receiver& rv = list[r];
                HalfPlane h;
                const int sides = rv.n;
                // Where r is nearer than the owner: nowhere, it takes nothing.
                int nearer = 1;
                HalfPlane nearer_plane;
                if (held) {
                    const Real value = held->depth - rv.depth;
                    const V2 grad = held->grad - rv.grad;
                    nearer = positive(value, grad, node.at, &nearer_plane);
                    if (nearer == 0 && __ballot_sync(ALL, lane < f.n && value + dot(grad, f.v - node.at) > 0) == 0) {
                        nearer = -1;
                    }
                }
                if (nearer < 0) {
                    continue;
                }
                for (int k = 0; k < sides + 2 && f.n > 0; ++k) {
                    if (k < sides) {
                        h = left_of(rv.shadow[k], rv.shadow[k + 1 == sides ? 0 : k + 1]);
                    } else if (k == sides) {
                        if (positive(rv.depth, rv.grad, node.at, &h) != 0) {
                            continue;
                        }
                    } else {
                        if (nearer != 0) {
                            continue;
                        }
                        h = nearer_plane;
                    }
                    const Real value = h.value(f.v);
                    const unsigned int out = __ballot_sync(ALL, lane < f.n && value < 0);
                    if (out == 0) {
                        continue;
                    }
                    if (out == below(f.n)) {
                        // All of it outside: it goes on as it was.
                        keep(f, r);
                        f.n = 0;
                        break;
                    }
                    const Loops away = warp_clip(f, value, Real(-1), lane, sc.vertex_merge, &refused);
                    if (away.n > 0 && warp_area(away, lane) > 0) {
                        keep(away, r);
                    }
                    f = warp_clip(f, value, Real(1), lane, sc.vertex_merge, &refused);
                }
                if (f.n > 0 && !(warp_area(f, lane) > 0)) {
                    f.n = 0;
                }
                if (f.n > 0) {
                    owner = r;
                }
                int dry = 0;
                if (lane == 0) {
                    dry = *const_cast<volatile int*>(&b.count->taken) >= count ? 1 : 0;
                }
                if (__shfl_sync(ALL, dry, 0) != 0 && ++late >= LATE_SPLITS) {
                    // No more to take for the idle warps: the rest is shared out by the next launch.
                    if (f.n > 0) {
                        hand_on(b, lane, node_at, f.v, f.n, owner, next);
                    }
                    while (depth > 0) {
                        const Pending& p = pending[--depth];
                        hand_on(b, lane, node_at, p.v, p.n, p.owner, p.next);
                    }
                    f.n = 0;
                    late = LATE_SPLITS - 1;
                }
            }
            if (refused && lane == 0) {
                atomicOr(&b.count->refused, REFUSED_VERTICES);
            }
        }

    }  // namespace

    void split_fragments(const TableScene& scene, const Batch& batch, int n, bool handed, cudaStream_t s) {
        const int warps = n < SPLIT_WARPS ? n : SPLIT_WARPS;
        split_kernel<<<(warps * 32 + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n, handed ? 1 : 0);
    }

}  // namespace bolt::device_table
