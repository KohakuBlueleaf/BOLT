// The pieces cut by the shadows of their nodes' receivers (backend/empty/table.cpp, land's fragments) on the device.
// What becomes of a fragment depends on its own owner and the receivers still to come alone. A group of a warp's
// threads follows one fragment, a vertex a thread: its threads look for the next receiver that takes a part of it side
// by side and cut it together, keep the parts cut off on a stack, and take the next node as soon as none is left. Most
// fragments have four vertices or so: a warp follows four, a group of GROUP_VERTICES threads each, in step; those that
// outgrow a group have a warp each. Once the nodes are all taken, a group with none looks every turn for a part the
// others hand it, until every node and part is finished.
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

            // geometry's tidy: a vertex within `tol` of the last one kept goes, and those at the end close to the
            // first.
            __device__ void tidy(Loops& p, Real tol) const {
                if (p.n < 3) {
                    p.n = 0;
                }
                const auto close = [tol](V2 a, V2 b) {
                    return magnitude(a.x - b.x) <= tol && magnitude(a.y - b.y) <= tol;
                };
                const V2 before = of(p.v, lane > 0 ? lane - 1 : p.n > 0 ? p.n - 1 : 0);
                const unsigned int closes = votes(lane < p.n && close(before, p.v));
                const bool some = closes != 0;
                if (!any(some)) {
                    return;
                }
                // With no two close ones in a row those go, of the last and the first the last.
                const unsigned int last_one = p.n > 0 ? 1U << (p.n - 1) : 0U, first_one = closes & 1U;
                unsigned int kept = below(p.n) & ~(first_one != 0 ? (closes & ~1U) | last_one : closes);
                if (any((closes & ((closes >> 1) | (first_one != 0 ? last_one : 0U))) != 0)) {
                    kept = one_by_one(p, some, close);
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
            // The vertices tidy keeps, one after another, as the host does.
            template <class Close>
            __device__ unsigned int one_by_one(const Loops& p, bool some, const Close& close) const {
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
                return kept;
            }

            // geometry's clip: the part of p where `side * value` is at least 0, each thread its own new vertices;
            // `over` set, and nothing left, where they are more than the group's.
            __device__ Loops clip(const Loops& p, Real value, Real side, Real tol, bool* over) const {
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
                tidy(out, tol);
                return out;
            }
        };

        // A fragment as the stack holds it: a thread its vertex, all threads of the group the rest.
        struct Pending {
            V2 v;
            std::uint8_t n;
            std::int16_t owner, next;
        };

        // A place for a fragment handed on, for the groups that want one (-1: none). The broad ones, which a group of
        // the kernel of W threads cannot hold, go to the end of the list and wait for their own launch.
        template <int W> __device__ int hand_place(const Batch& b, const Group<W>& g, bool want, bool broad) {
            int i = -1;
            if (want && g.lane == 0) {
                i = take(broad ? &b.count->broad : &b.count->handed, 1, b.handed_room, b.count, FULL_CHUNK);
            }
            i = g.first(i);
            return i < 0 ? -1 : broad ? b.handed_room - 1 - i : i;
        }
        // Every thread's part is written before the fragment is ready.
        template <int W> __device__ void hand_over(const Batch& b, const Group<W>& g, int i) {
            __threadfence();
            __syncwarp();
            if (i >= 0 && g.lane == 0) {
                *const_cast<volatile int*>(b.ready + i) = b.number;
            }
        }
        template <int W>
        __device__ void hand_on(const Batch& b, const Group<W>& g, bool want, bool broad, int node, V2 v, int n,
                                int owner, int next) {
            const int i = hand_place(b, g, want, broad);
            if (i >= 0) {
                Handed& h = b.handed[i];
                if (g.lane < n) {
                    h.f.v[g.lane] = v;
                }
                if (g.lane == 0) {
                    h.f.n = n;
                    h.f.owner = owner;
                    h.f.next = next;
                    h.node = node;
                }
            }
            hand_over(b, g, i);
        }

        // What a group finds in the place it waits for.
        enum class Wait { Not, Ready, Over };
        __device__ Wait look(const Batch& b, int place, int count) {
            const volatile Counters* c = b.count;
            if (c->full != 0) {
                return Wait::Over;
            }
            if (place < b.handed_room && *const_cast<volatile int*>(b.ready + place) == b.number) {
                __threadfence();
                return Wait::Ready;
            }
            // `finished` is read first: equal to what there was later, nothing was left to hand on.
            const int finished = c->finished;
            __threadfence();
            return finished == count + c->handed ? Wait::Over : Wait::Not;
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

        // Groups of W threads: the nodes, or for W = 32 the broad fragments.
        template <int W> __global__ void split_kernel(TableScene sc, Batch b, int count) {
            constexpr bool WARP = W == 32;
            const int in_warp = threadIdx.x % 32;
            const Group<W> g{in_warp % W, in_warp - in_warp % W};
            const int lane = g.lane;
            Pending pending[PENDING_ROOM];
            int depth = 0, node_at = 0, loop = 0, loops = 0;
            // The place waited for, once there is nothing more to take (-1 before).
            int place = -1;
            Loops f{{0, 0}, 0};
            int owner = -1, next = 0;
            bool refused = false, ended = false, busy = false;
            // The fragment p put on the stack by the groups that want to.
            const auto keep = [&](bool want, const Loops& p, int r) {
                const bool over = want && depth == PENDING_ROOM;
                if (any(over)) {
                    // No room: the oldest, with the most receivers to come, goes to another group.
                    hand_on(b, g, over, false, node_at, pending[0].v, pending[0].n, pending[0].owner, pending[0].next);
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
            // A polygon of the node's piece handed on as it is.
            const auto hand_polygon = [&](bool want, bool broad, const Loop& poly) {
                if (!any(want)) {
                    return;
                }
                const int i = hand_place(b, g, want, broad);
                if (i >= 0) {
                    Handed& h = b.handed[i];
                    for (int k = lane; k < poly.vertices; k += W) {
                        h.f.v[k] = sc.vertices[poly.vertex + k];
                    }
                    if (lane == 0) {
                        h.f.n = poly.vertices;
                        h.f.owner = -1;
                        h.f.next = 0;
                        h.node = node_at;
                    }
                }
                hand_over(b, g, i);
            };
            for (;;) {
                // A fragment for every group that has none: from its stack, its node's polygons, the next node, or
                // once these are all taken the place it waits for, looked at once a turn.
                bool looked = false;
                while (any(f.n == 0 && !ended && !looked)) {
                    const bool idle = f.n == 0 && !ended && !looked, pop = idle && depth > 0,
                               open = idle && !pop && loop < loops, draw = idle && !pop && !open;
                    bool fresh = false;
                    if (pop) {
                        const Pending& p = pending[--depth];
                        f = {p.v, p.n};
                        owner = p.owner;
                        next = p.next;
                    }
                    if (any(open)) {
                        const Loop poly = open ? sc.polygons[loop++] : Loop{0, 0, 0};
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
                        hand_polygon(poly.vertices > Group<W>::MOST && poly.vertices <= FRAGMENT_ROOM, true, poly);
                    }
                    if (any(draw)) {
                        int i = -1, found = static_cast<int>(Wait::Not);
                        if (draw && lane == 0) {
                            if (busy) {
                                // The node or the fragment taken is finished, and all of it that was handed on counted.
                                __threadfence();
                                atomicAdd(&b.count->finished, 1);
                            }
                            if (place < 0) {
                                i = atomicAdd(&b.count->taken, 1);
                                if (i >= count) {
                                    i = -1;
                                    place = atomicAdd(&b.count->claimed, 1);
                                }
                            }
                            if (place >= 0) {
                                found = static_cast<int>(look(b, place, count));
                            }
                        }
                        i = g.first(i);
                        found = g.first(found);
                        const int at = g.first(place);
                        if (draw) {
                            place = at;
                            busy = i >= 0 || found == static_cast<int>(Wait::Ready);
                            ended = found == static_cast<int>(Wait::Over);
                            looked = !busy;
                        }
                        if (draw && busy && (WARP || i < 0)) {
                            const Handed& h = b.handed[i < 0 ? place : b.handed_room - 1 - i];
                            node_at = h.node;
                            f.n = h.f.n;
                            if (lane < f.n) {
                                f.v = h.f.v[lane];
                            }
                            owner = h.f.owner;
                            next = h.f.next;
                            loop = loops = 0;
                            // A polygon as its piece has it.
                            fresh = owner < 0 && next == 0;
                            if (i < 0) {
                                // The next time another place.
                                place = -1;
                            }
                        } else if (draw && busy) {
                            node_at = i;
                            const Piece& piece = sc.pieces[b.info[i].piece];
                            loop = piece.polygon;
                            loops = piece.polygon + piece.polygons;
                        }
                    }
                    if (any(fresh)) {
                        Loops p = f;
                        p.n = fresh ? p.n : 0;
                        V2 lo, hi;
                        g.bounds_of(p, lo, hi);
                        g.tidy(p, sc.vertex_merge * most(hi.x - lo.x, hi.y - lo.y));
                        if (fresh) {
                            f = p;
                        }
                    }
                }
                if (!any(!ended)) {
                    break;
                }
                const bool live = f.n > 0;
                if (!any(live)) {
                    continue;
                }
                const NodeInfo node = b.info[node_at];
                const ReceiverPlane* planes = b.planes + node.receiver;
                const bool held = owner >= 0;
                const ReceiverPlane owners = held ? planes[owner] : ReceiverPlane{{0, 0}, 0, 0};
                V2 lo, hi;
                g.bounds_of(f, lo, hi);
                // How close vertices of its parts become one: by its own size, not each part's.
                const Real tol = sc.vertex_merge * most(hi.x - lo.x, hi.y - lo.y);
                // The next receiver that takes a part: W looked at together.
                int r = node.receivers;
                bool seek = live && next < node.receivers;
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
                const bool done_with = live && r >= node.receivers, cut = live && !done_with;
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
                const Corner* shadow = b.receivers[node.receiver + (cut ? r : 0)].shadow;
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
                    return k < sides    ? left_of(shadow[k].v, shadow[k + 1 == sides ? 0 : k + 1].v)
                           : k == sides ? front
                                        : nearer_plane;
                };
                // Those each vertex is outside of, put together once for the group: with all of the fragment outside of
                // one it goes on as it is; else only those that some of it is outside of can cut it.
                unsigned int outside_of = 0;
                if (cut && nearer >= 0 && lane < f.n) {
                    V2 from = shadow[sides - 1].v;
                    for (int k = 0; k < sides; ++k) {
                        // The side that ends in corner k: each corner is read once.
                        const V2 to = shadow[k].v;
                        if (left_of(from, to).value(f.v) < 0) {
                            outside_of |= 1U << (k == 0 ? sides - 1 : k - 1);
                        }
                        from = to;
                    }
                    if (in_front == 0 && front.value(f.v) < 0) {
                        outside_of |= 1U << sides;
                    }
                    if (nearer == 0 && nearer_plane.value(f.v) < 0) {
                        outside_of |= 1U << (sides + 1);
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
                        const Loops outside = g.clip(q, value, Real(-1), tol, &over);
                        const Loops inside = g.clip(q, value, Real(1), tol, &over);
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
                if (cuts && p.n > 0 && area > 0) {
                    f = p;
                    owner = r;
                } else if (cuts) {
                    // r takes nothing: the fragment goes on whole, not in the parts cut off on the way to find that
                    // out.
                    depth -= kept;
                    f = {whole.v, over ? 0 : whole.n};
                    kept = 0;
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
                // A group waits: the oldest of the parts kept, with the most receivers to come, or the piece's next
                // polygon is its.
                const bool spare = live && !ended && (depth > 0 || loop < loops);
                if (!any(spare)) {
                    continue;
                }
                int waits = 0;
                if (in_warp == 0) {
                    const volatile Counters* c = b.count;
                    waits = c->claimed > c->handed ? 1 : 0;
                }
                if (__shfl_sync(ALL, waits, 0) == 0) {
                    continue;
                }
                const bool part = spare && depth > 0;
                hand_on(b, g, part, false, node_at, pending[0].v, pending[0].n, pending[0].owner, pending[0].next);
                if (part) {
                    for (int i = 1; i < depth; ++i) {
                        pending[i - 1] = pending[i];
                    }
                    --depth;
                }
                const bool polygon = spare && !part;
                if (any(polygon)) {
                    const Loop poly = polygon ? sc.polygons[loop++] : Loop{0, 0, 0};
                    refused = refused || poly.vertices > FRAGMENT_ROOM;
                    hand_polygon(polygon && poly.vertices <= FRAGMENT_ROOM, poly.vertices > Group<W>::MOST, poly);
                }
            }
            if (refused && lane == 0) {
                atomicOr(&b.count->refused, REFUSED_VERTICES);
            }
        }

    }  // namespace

    // As many warps as the device holds, whatever there is to begin with: those with nothing wait for a part.
    void split_fragments(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        split_kernel<GROUP_VERTICES><<<SPLIT_WARPS * 32 / THREADS, THREADS, 0, s>>>(scene, batch, n);
    }
    void split_broad(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        split_kernel<32><<<SPLIT_WARPS * 32 / THREADS, THREADS, 0, s>>>(scene, batch, n);
    }

}  // namespace bolt::device_table
