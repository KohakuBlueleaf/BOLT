// The pieces cut by the shadows of their nodes' receivers (backend/empty/table.cpp, land's fragments) on the device.
// What becomes of a fragment depends on its own owner and the receivers still to come alone. A group of a warp's
// threads follows one fragment, a vertex a thread: its threads look for the next receiver that takes a part of it side
// by side and cut it together, keep the parts cut off on a stack, and take the next node as soon as none is left. Most
// fragments have four vertices or so: a warp follows four, a group of GROUP_VERTICES threads each, in step; those that
// outgrow a group have a warp each.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        constexpr unsigned int ALL = 0xffffffffU;
        static_assert(FRAGMENT_ROOM <= 32, "a thread a vertex");

        __device__ __forceinline__ bool any(bool v) {
            return __any_sync(ALL, v) != 0;
        }
        __device__ __forceinline__ unsigned int below(int n) {
            return n >= 32 ? ALL : (1U << n) - 1U;
        }

        // A polygon held by a group: thread i has vertex i.
        struct Loops {
            V2 v;
            int n;
        };

        // The threads [base, base + W) of the warp. All of a warp call each function together, the groups that have
        // nothing to do with an empty polygon.
        template <int W> struct Group {
            static constexpr int MOST = W < FRAGMENT_ROOM ? W : FRAGMENT_ROOM;
            int lane, base;

            __device__ V2 of(V2 v, int i) const {
                return {__shfl_sync(ALL, v.x, base + i), __shfl_sync(ALL, v.y, base + i)};
            }
            __device__ int first(int v) const { return __shfl_sync(ALL, v, base); }
            __device__ unsigned int votes(bool v) const { return (__ballot_sync(ALL, v) >> base) & below(W); }
            __device__ Real sum(Real v) const {
                for (int k = W / 2; k > 0; k /= 2) {
                    v += __shfl_xor_sync(ALL, v, k);
                }
                return v;
            }
            __device__ Real least_of(Real v) const {
                for (int k = W / 2; k > 0; k /= 2) {
                    v = least(v, __shfl_xor_sync(ALL, v, k));
                }
                return v;
            }
            __device__ unsigned int either(unsigned int v) const {
                for (int k = W / 2; k > 0; k /= 2) {
                    v |= __shfl_xor_sync(ALL, v, k);
                }
                return v;
            }
            __device__ V2 next_vertex(const Loops& p) const { return of(p.v, lane + 1 < p.n ? lane + 1 : 0); }
            __device__ Real area(const Loops& p) const {
                const V2 o = of(p.v, 0), q = next_vertex(p);
                return Real(0.5) * sum(lane < p.n ? cross(p.v - o, q - o) : Real(0));
            }
            __device__ void bounds_of(const Loops& p, V2& lo, V2& hi) const {
                const bool in = lane < p.n;
                lo = {least_of(in ? p.v.x : Real(INFINITY)), least_of(in ? p.v.y : Real(INFINITY))};
                hi = {-least_of(in ? -p.v.x : Real(INFINITY)), -least_of(in ? -p.v.y : Real(INFINITY))};
            }

            // geometry's tidy: a vertex close to the last one kept goes, and those at the end close to the first.
            __device__ void tidy(Loops& p, Real merge) const {
                if (p.n < 3) {
                    p.n = 0;
                }
                V2 lo, hi;
                bounds_of(p, lo, hi);
                const Real tol = merge * most(hi.x - lo.x, hi.y - lo.y);
                const auto close = [tol](V2 a, V2 b) {
                    return magnitude(a.x - b.x) <= tol && magnitude(a.y - b.y) <= tol;
                };
                const V2 before = of(p.v, lane > 0 ? lane - 1 : p.n > 0 ? p.n - 1 : 0);
                const bool some = votes(lane < p.n && close(before, p.v)) != 0;
                if (!any(some)) {
                    return;
                }
                // Some are close: one after another, as the host does.
                unsigned int kept = 0;
                V2 last{0, 0};
                for (int i = 0; i < MOST; ++i) {
                    const V2 q = of(p.v, i);
                    if (i < p.n && (!some || kept == 0 || !close(last, q))) {
                        kept |= 1U << i;
                        last = q;
                    }
                }
                const V2 start = of(p.v, 0);
                bool going = some && __popc(kept) > 1;
                while (any(going)) {
                    const int end = kept != 0 ? 31 - __clz(kept) : 0;
                    const V2 q = of(p.v, end);
                    if (going) {
                        if (close(q, start)) {
                            kept &= ~(1U << end);
                            going = __popc(kept) > 1;
                        } else {
                            going = false;
                        }
                    }
                }
                // The kept ones moved down to the first threads.
                int from = 0;
                for (int i = 0, at = 0; i < MOST; ++i) {
                    if (((kept >> i) & 1U) != 0 && at++ == lane) {
                        from = i;
                    }
                }
                p.v = of(p.v, from);
                p.n = __popc(kept);
                if (p.n < 3) {
                    p.n = 0;
                }
            }

            // geometry's clip: the part of p where `side * value` is at least 0, each thread its own new vertices;
            // `over` set, and nothing left, where they are more than the group's.
            __device__ Loops clip(const Loops& p, Real value, Real side, Real merge, bool* over) const {
                const V2 b = next_vertex(p);
                const Real fa = side * value,
                           fb = side * __shfl_sync(ALL, value, base + (lane + 1 < p.n ? lane + 1 : 0));
                const bool in = lane < p.n, keep = in && fa >= 0, cut = in && (fa >= 0) != (fb >= 0);
                const unsigned int keeps = votes(keep), cuts = votes(cut);
                const V2 crossed = cut ? p.v + (fa / (fa - fb)) * (b - p.v) : p.v;
                Loops out;
                out.n = __popc(keeps) + __popc(cuts);
                if (out.n > MOST) {
                    *over = true;
                    out.n = 0;
                }
                // Thread `lane` takes the new vertex `lane`: the source thread is the last with at most that many
                // before it.
                int source = 0, second = 0;
                for (int i = 0, at = 0; i < p.n; ++i) {
                    const int k = static_cast<int>((keeps >> i) & 1U), c = static_cast<int>((cuts >> i) & 1U);
                    if (lane >= at && lane < at + k + c) {
                        source = i;
                        second = lane - at == k ? 1 : 0;
                    }
                    at += k + c;
                }
                const V2 from_vertex = of(p.v, source), from_cut = of(crossed, source);
                out.v = second != 0 ? from_cut : from_vertex;
                tidy(out, merge);
                return out;
            }
        };

        // A fragment as the stack holds it: a thread its vertex, all threads of the group the rest.
        struct Pending {
            V2 v;
            std::uint8_t n;
            std::int16_t owner, next;
        };

        // A place for a fragment handed on to the next launch, for the groups that want one (-1: none).
        template <int W> __device__ Handed* hand_place(const Batch& b, const Group<W>& g, bool want, bool broad) {
            int i = -1;
            if (want && g.lane == 0) {
                i = take(broad ? &b.count->broad : &b.count->handed, 1, b.handed_room, b.count, FULL_CHUNK);
            }
            i = g.first(i);
            return i < 0 ? nullptr : b.handed_next + (broad ? b.handed_room - 1 - i : i);
        }
        template <int W>
        __device__ void hand_on(const Batch& b, const Group<W>& g, bool want, bool broad, int node, V2 v, int n,
                                int owner, int next) {
            Handed* h = hand_place(b, g, want, broad);
            if (!h) {
                return;
            }
            if (g.lane < n) {
                h->f.v[g.lane] = v;
            }
            if (g.lane == 0) {
                h->f.n = n;
                h->f.owner = owner;
                h->f.next = next;
                h->node = node;
            }
        }

        // Whether receiver r takes a part of the fragment: their boxes meet and r is nearer than the owner somewhere on
        // the fragment's box (a fragment it is nearer on nowhere is cut by the plane where they meet, to nothing).
        __device__ bool takes(const ReceiverBox& box, const ReceiverPlane& r, V2 lo, V2 hi, bool held,
                              const ReceiverPlane& owner, V2 at) {
            const ReceiverBox b = box;
            if (!(lo.x <= b.hi.x && b.lo.x <= hi.x && lo.y <= b.hi.y && b.lo.y <= hi.y)) {
                return false;
            }
            if (!held) {
                return true;
            }
            const ReceiverPlane p = r;
            const V2 grad = owner.grad - p.grad;
            const V2 far{grad.x > 0 ? hi.x : lo.x, grad.y > 0 ? hi.y : lo.y};
            return owner.depth - p.depth + dot(grad, far - at) > 0;
        }

        // Groups of W threads: the nodes (`handed` 0), the fragments handed on, or for W = 32 the broad ones.
        template <int W> __global__ void split_kernel(TableScene sc, Batch b, int count, int handed) {
            constexpr bool WARP = W == 32;
            const int in_warp = threadIdx.x % 32;
            const Group<W> g{in_warp % W, in_warp - in_warp % W};
            const int lane = g.lane;
            int* const taken = WARP ? &b.count->broad_taken : &b.count->taken;
            Pending pending[PENDING_ROOM];
            int depth = 0, node_at = 0, loop = 0, loops = 0, late = 0;
            Loops f{{0, 0}, 0};
            int owner = -1, next = 0;
            bool refused = false, ended = false;
            // The fragment p put on the stack by the groups that want to.
            const auto keep = [&](bool want, const Loops& p, int r) {
                const bool over = want && depth == PENDING_ROOM;
                if (any(over)) {
                    // No room: the oldest, with the most receivers to come, goes to another group.
                    hand_on(b, g, over, pending[0].n > GROUP_VERTICES, node_at, pending[0].v, pending[0].n,
                            pending[0].owner, pending[0].next);
                    if (over) {
                        for (int i = 1; i < depth; ++i) {
                            pending[i - 1] = pending[i];
                        }
                        --depth;
                    }
                }
                if (want) {
                    pending[depth++] = {p.v, static_cast<std::uint8_t>(p.n), static_cast<std::int16_t>(owner),
                                        static_cast<std::int16_t>(r + 1)};
                }
            };
            for (;;) {
                // A fragment for every group that has none: from its stack, its node's polygons, or the next node.
                while (any(f.n == 0 && !ended)) {
                    const bool idle = f.n == 0 && !ended, pop = idle && depth > 0, open = idle && !pop && loop < loops,
                               draw = idle && !pop && !open;
                    bool fresh = false;
                    if (pop) {
                        const Pending& p = pending[--depth];
                        f = {p.v, p.n};
                        owner = p.owner;
                        next = p.next;
                    }
                    if (any(open)) {
                        const Loop poly = open ? sc.polygons[loop++] : Loop{0, 0, 0};
                        const bool broad = poly.vertices > Group<W>::MOST && poly.vertices <= FRAGMENT_ROOM;
                        refused = refused || poly.vertices > FRAGMENT_ROOM;
                        if (poly.vertices <= Group<W>::MOST && open) {
                            f.n = poly.vertices;
                            if (lane < f.n) {
                                f.v = sc.vertices[poly.vertex + lane];
                            }
                            owner = -1;
                            next = 0;
                            fresh = true;
                        }
                        if (any(broad)) {
                            Handed* h = hand_place(b, g, broad, true);
                            if (h) {
                                for (int i = lane; i < poly.vertices; i += W) {
                                    h->f.v[i] = sc.vertices[poly.vertex + i];
                                }
                                if (lane == 0) {
                                    h->f.n = poly.vertices;
                                    h->f.owner = -1;
                                    h->f.next = 0;
                                    h->node = node_at;
                                }
                            }
                        }
                    }
                    if (any(draw)) {
                        int i = 0;
                        if (draw && lane == 0) {
                            i = atomicAdd(taken, 1);
                        }
                        i = g.first(i);
                        if (draw && i >= count) {
                            ended = true;
                        } else if (draw && handed) {
                            const Handed& h = b.handed[WARP ? b.handed_room - 1 - i : i];
                            node_at = h.node;
                            f.n = h.f.n;
                            if (lane < f.n) {
                                f.v = h.f.v[lane];
                            }
                            owner = h.f.owner;
                            next = h.f.next;
                            // A polygon as its piece has it.
                            fresh = owner < 0 && next == 0;
                        } else if (draw) {
                            node_at = i;
                            const Piece& piece = sc.pieces[b.info[i].piece];
                            loop = piece.polygon;
                            loops = piece.polygon + piece.polygons;
                        }
                    }
                    if (any(fresh)) {
                        Loops p = f;
                        p.n = fresh ? p.n : 0;
                        g.tidy(p, sc.vertex_merge);
                        if (fresh) {
                            f = p;
                        }
                    }
                }
                if (!any(!ended)) {
                    break;
                }
                const NodeInfo node = b.info[node_at];
                const ReceiverPlane* planes = b.planes + node.receiver;
                const bool held = owner >= 0;
                const ReceiverPlane owners = held ? planes[owner] : ReceiverPlane{{0, 0}, 0, 0};
                V2 lo, hi;
                g.bounds_of(f, lo, hi);
                // The next receiver that takes a part: W looked at together.
                int r = node.receivers;
                bool seek = !ended && next < node.receivers;
                while (any(seek)) {
                    const int k = next + lane;
                    const unsigned int mask =
                        g.votes(seek && k < node.receivers &&
                                takes(b.boxes[node.receiver + k], planes[k], lo, hi, held, owners, node.at));
                    if (seek) {
                        if (mask != 0) {
                            r = next + __ffs(static_cast<int>(mask)) - 1;
                            seek = false;
                        } else {
                            next += W;
                            seek = next < node.receivers;
                        }
                    }
                }
                const bool done_with = !ended && r >= node.receivers, cut = !ended && !done_with;
                if (any(done_with)) {
                    int at = 0, first = 0;
                    if (done_with && lane == 0) {
                        at = take(&b.count->done, 1, b.done_room, b.count, FULL_CHUNK);
                        first = take(&b.count->vertices, f.n, b.vertex_room, b.count, FULL_CHUNK);
                    }
                    at = g.first(at);
                    first = g.first(first);
                    if (done_with && (at < 0 || first < 0)) {
                        // The chunk is made again: no more of it.
                        ended = true;
                    } else if (done_with) {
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
                    }
                    if (done_with) {
                        f.n = 0;
                    }
                }
                if (!any(cut)) {
                    continue;
                }
                // The fragment cut by r (table.cpp's split): the parts outside kept, the part inside r's.
                const V2* shadow = b.receivers[node.receiver + (cut ? r : 0)].shadow;
                const ReceiverPlane rv = cut ? planes[r] : ReceiverPlane{{0, 0}, 0, 0};
                const int sides = rv.n;
                // Where r is nearer than the owner: nowhere, it takes nothing.
                int nearer = 1;
                HalfPlane nearer_plane{};
                Real ahead = 0;
                if (cut && held) {
                    const Real value = owners.depth - rv.depth;
                    const V2 grad = owners.grad - rv.grad;
                    nearer = positive(value, grad, node.at, &nearer_plane);
                    ahead = value + dot(grad, f.v - node.at);
                }
                if (g.votes(cut && nearer == 0 && lane < f.n && ahead > 0) == 0 && nearer == 0) {
                    nearer = -1;
                }
                HalfPlane front{};
                const int in_front = cut ? positive(rv.depth, rv.grad, node.at, &front) : 1;
                // The half-plane k of r: its shadow's sides, where it is ahead, where it is nearer than the owner.
                const auto half_plane = [&](int k) {
                    return k < sides    ? left_of(shadow[k], shadow[k + 1 == sides ? 0 : k + 1])
                           : k == sides ? front
                                        : nearer_plane;
                };
                // Those each vertex is outside of, put together once for the group: with all of the fragment outside of
                // one it goes on as it is; else only those that some of it is outside of can cut it.
                unsigned int outside_of = 0;
                if (cut && nearer >= 0 && lane < f.n) {
                    for (int k = 0; k < sides + 2; ++k) {
                        if ((k != sides || in_front == 0) && (k <= sides || nearer == 0) &&
                            half_plane(k).value(f.v) < 0) {
                            outside_of |= 1U << k;
                        }
                    }
                }
                const unsigned int seen = g.either(outside_of | (lane < f.n ? ~outside_of << 16 : 0U));
                const bool cuts = cut && nearer >= 0 && (~(seen >> 16) & seen & 0xffffU) == 0;
                unsigned int todo = cuts ? seen & 0xffffU : 0U;
                const Loops whole = f;
                // The groups' own polygon of this step; the others' is empty.
                Loops p{f.v, cuts ? f.n : 0};
                int kept = 0;
                bool over = false;
                while (any(todo != 0)) {
                    const bool by = todo != 0;
                    const HalfPlane h = by ? half_plane(__ffs(static_cast<int>(todo)) - 1) : HalfPlane{};
                    todo &= todo - 1;
                    const Real value = by ? h.value(p.v) : Real(0);
                    const unsigned int out = g.votes(by && lane < p.n && value < 0);
                    const bool all = out != 0 && out == below(p.n), part = out != 0 && !all;
                    // All of it outside: it goes on as it was.
                    Loops away{p.v, all ? p.n : 0};
                    if (any(part)) {
                        const Loops q{p.v, part ? p.n : 0};
                        const Loops outside = g.clip(q, value, Real(-1), sc.vertex_merge, &over);
                        const Loops inside = g.clip(q, value, Real(1), sc.vertex_merge, &over);
                        const Real area = g.area(outside);
                        if (part) {
                            away = {outside.v, outside.n > 0 && area > 0 ? outside.n : 0};
                            p = inside;
                        }
                    }
                    if (over) {
                        p.n = 0;
                        away.n = 0;
                    }
                    if (any(away.n > 0)) {
                        keep(away.n > 0, away, r);
                        kept += away.n > 0 ? 1 : 0;
                    }
                    if (all) {
                        p.n = 0;
                    }
                    if (p.n == 0) {
                        todo = 0;
                    }
                }
                const Real area = g.area(p);
                if (cut) {
                    next = r + 1;
                }
                if (cuts) {
                    f = {p.v, area > 0 ? p.n : 0};
                    if (f.n > 0) {
                        owner = r;
                    }
                }
                if (any(over)) {
                    if constexpr (WARP) {
                        refused = refused || over;
                    } else {
                        // More vertices than threads: the fragment as it came to r goes to a warp of its own.
                        depth -= over ? kept : 0;
                        hand_on(b, g, over, true, node_at, whole.v, whole.n, owner, r);
                    }
                }
                int dry = 0;
                if (in_warp == 0) {
                    dry = *const_cast<volatile int*>(taken) >= count ? 1 : 0;
                }
                dry = __shfl_sync(ALL, dry, 0);
                const bool leave = dry != 0 && cut && ++late >= LATE_SPLITS;
                if (any(leave)) {
                    // No more to take for the idle groups: the rest is shared out by the next launch.
                    hand_on(b, g, leave && f.n > 0, f.n > GROUP_VERTICES, node_at, f.v, f.n, owner, next);
                    while (any(leave && depth > 0)) {
                        const bool more = leave && depth > 0;
                        const Pending q = more ? pending[--depth] : Pending{{0, 0}, 0, 0, 0};
                        hand_on(b, g, more, q.n > GROUP_VERTICES, node_at, q.v, q.n, q.owner, q.next);
                    }
                    if (leave) {
                        f.n = 0;
                        late = LATE_SPLITS - 1;
                    }
                }
            }
            if (refused && lane == 0) {
                atomicOr(&b.count->refused, REFUSED_VERTICES);
            }
        }

        template <int W> void split(const TableScene& scene, const Batch& batch, int n, bool handed, cudaStream_t s) {
            constexpr int GROUPS = 32 / W;
            const int warps = (n + GROUPS - 1) / GROUPS < SPLIT_WARPS ? (n + GROUPS - 1) / GROUPS : SPLIT_WARPS;
            split_kernel<W><<<(warps * 32 + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n, handed ? 1 : 0);
        }

    }  // namespace

    void split_fragments(const TableScene& scene, const Batch& batch, int n, bool handed, cudaStream_t s) {
        split<GROUP_VERTICES>(scene, batch, n, handed, s);
    }
    void split_broad(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        split<32>(scene, batch, n, true, s);
    }

}  // namespace bolt::device_table
