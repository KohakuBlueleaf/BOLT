// The landings of the fragments (backend/empty/table.cpp, land's second part and the sums of empty_table's loop) on
// the device: each fragment carried to the face of its owner, the weights of the squares of that face over the node's
// sub-directions, and the overlaps with the face's pieces added to the sums by entry; then what is summed by column.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        __device__ __forceinline__ unsigned long long mixed(unsigned long long k) {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ULL;
            return k ^ (k >> 33);
        }
        constexpr unsigned long long EMPTY = ~0ULL;
        // The places looked at before the hash table counts as full.
        constexpr int PROBES = 128;

        // Adds the five values of (column, entry).
        __device__ void add_entry(const Batch& b, int column, int entry, const Real* v) {
            const unsigned long long key =
                static_cast<unsigned long long>(column) << 32 | static_cast<unsigned int>(entry);
            unsigned int at = static_cast<unsigned int>(mixed(key)) & b.slot_mask;
            for (int i = 0; i < PROBES; ++i, at = (at + 1) & b.slot_mask) {
                Slot& slot = b.slots[at];
                unsigned long long held = *const_cast<volatile unsigned long long*>(&slot.key);
                if (held == EMPTY) {
                    held = atomicCAS(&slot.key, EMPTY, key);
                    if (held == EMPTY) {
                        atomicAdd(&b.count->used, 1);
                        held = key;
                    }
                }
                if (held == key) {
                    for (int k = 0; k < 5; ++k) {
                        atomicAdd(&slot.v[k], v[k]);
                    }
                    return;
                }
            }
            atomicOr(&b.count->full, FULL_SLOTS);
        }

        // atan(t) for t in [0, 1] and the square of a disc point away from the squares' borders (locate.cpp).
        __device__ Real atan_near(Real t) {
            const bool upper = t > Real(0.4142135623730951);
            const Real u = upper ? (1 - t) / (1 + t) : t;
            const Real u2 = u * u;
            const Real series =
                u *
                (1 + u2 * (Real(-1) / 3 +
                           u2 * (Real(1) / 5 + u2 * (Real(-1) / 7 + u2 * (Real(1) / 9 + u2 * (Real(-1) / 11 +
                                                                                              u2 * (Real(1) / 13)))))));
            return upper ? PI / 4 - series : series;
        }
        constexpr Real ATAN_CLEAR_OF_BOUNDARY = 1e-5;

        // Adds weight w (and w offset) to the squares of the face that hold the direction d (squares_holding_into).
        __device__ void add_squares(const TableScene& sc, const Face& f, int K, V3 d, Real w, V2 offset, Real* sums,
                                    unsigned long long* hit) {
            const auto add = [&](int q, Real part) {
                sums[3 * q] += part;
                sums[3 * q + 1] += part * offset.x;
                sums[3 * q + 2] += part * offset.y;
                *hit |= 1ULL << q;
            };
            const Real x = dot(d, f.t1), y = dot(d, f.t2);
            const Real ax = magnitude(x), ay = magnitude(y), r = sqrt(x * x + y * y);
            if (r > 0) {
                const Real minor = r * atan_near(least(ax, ay) / most(ax, ay)) / (PI / 4);
                const Real a = ax >= ay ? (x >= 0 ? r : -r) : (x >= 0 ? minor : -minor);
                const Real b = ax >= ay ? (y >= 0 ? minor : -minor) : (y >= 0 ? r : -r);
                const Real ua = Real(0.5) * (a + 1) * K, vb = Real(0.5) * (b + 1) * K;
                if (magnitude(ua - round(ua)) > ATAN_CLEAR_OF_BOUNDARY &&
                    magnitude(vb - round(vb)) > ATAN_CLEAR_OF_BOUNDARY) {
                    add(interval_of(Real(0.5) * (a + 1), K) + K * interval_of(Real(0.5) * (b + 1), K), w);
                    return;
                }
            }
            const V2 t = disc_to_square({x, y});
            const auto cells = [&](Real v, int* held) {
                const Real z = v * K, n = round(z);
                if (n > 0 && n < K && magnitude(z - n) <= sc.square_boundary * K) {
                    held[0] = static_cast<int>(n) - 1;
                    held[1] = static_cast<int>(n);
                    return 2;
                }
                held[0] = interval_of(v, K);
                return 1;
            };
            int us[2], vs[2];
            const int nu = cells(t.x, us), nv = cells(t.y, vs);
            for (int j = 0; j < nv; ++j) {
                for (int i = 0; i < nu; ++i) {
                    add(us[i] + K * vs[j], w * (Real(1) / static_cast<Real>(nu * nv)));
                }
            }
        }

        // The overlap of two polygons, its area and its moment about the origin their vertices are given from.
        struct Overlap {
            Real area;
            V2 moment;
        };
        // a / b to the last bits or so: for shares, which the sums then weigh.
        __device__ __forceinline__ Real share_of(Real a, Real b) {
            return __fdividef(a, b);
        }
        // The edge from a to b.
        __device__ __forceinline__ Edge edge_of(V2 a, V2 b) {
            const bool to_right = a.x < b.x;
            const V2 l = to_right ? a : b, r = to_right ? b : a;
            const Real wide = r.x - l.x;
            return {l, r.x, r.y - l.y, wide > 0 ? share_of(1, wide) : Real(0), to_right ? Real(1) : Real(-1)};
        }
        // Its height at x, between the ends' however close these are.
        __device__ __forceinline__ Real height(const Edge& e, Real x) {
            return e.left.y + least((x - e.left.x) * e.per, 1) * e.rise;
        }
        // The edge seen from o.
        __device__ __forceinline__ Edge seen_from(const Edge& e, V2 o) {
            return {e.left - o, e.right - o.x, e.rise, e.per, e.turn};
        }
        // What the edges p and q of the two polygons add. A polygon is the sum, by its edges and with their turns, of
        // what lies below each; so the overlap is that of what lies below p and below q, by the pairs. Of the lower of
        // the two only what it lies under q is kept: the rest, the same for all of p's polygon, adds up to nothing.
        // Every pair takes the same steps, and edges that (nearly) coincide need no decision: the sum is continuous.
        __device__ __forceinline__ void add_edges(const Edge& p, const Edge& q, Overlap& to) {
            const Real x0 = most(p.left.x, q.left.x), x1 = most(least(p.right, q.right), x0);
            const Real p0 = height(p, x0), p1 = height(p, x1), q0 = height(q, x0), q1 = height(q, x1);
            const Real d0 = p0 - q0, d1 = p1 - q1, apart = magnitude(d0) + magnitude(d1);
            // p is below q from the share `from` of the way on to the share `until`.
            const Real cross_at = apart > 0 ? share_of(magnitude(d0), apart) : Real(0);
            const Real from = d0 < 0 ? Real(0) : cross_at, until = d1 < 0 ? Real(1) : cross_at;
            const Real under0 = least(d0, 0), under1 = least(d1, 0);
            const Real w = p.turn * q.turn * (x1 - x0) * (until - from);
            const V2 start{x0, Real(0.5) * (p0 + q0)}, end{x1, Real(0.5) * (p1 + q1)};
            const V2 a = start + from * (end - start), b = start + until * (end - start);
            to.area += w * Real(0.5) * (under0 + under1);
            to.moment = to.moment + (w / Real(6)) * ((2 * under0 + under1) * a + (under0 + 2 * under1) * b);
        }
        __device__ int load(const V2* pool, const Done& f, V2* v) {
            for (int i = 0; i < f.n; ++i) {
                v[i] = pool[f.vertex + i];
            }
            return f.n;
        }

        // A landed fragment's box and the cells of the grid there that it lies over: `columns` of them in each of
        // `rows`.
        struct Over {
            V2 lo, hi;
            int cell, columns, rows, row_step;
        };
        // A fragment on the face it lands on and the map back; no rows when it lands on none.
        __device__ Over carry(const TableScene& sc, const Batch& b, Done& f) {
            Over over{};
            const NodeInfo& node = b.info[f.node];
            const Piece& piece = sc.pieces[node.piece];
            V2 v[FRAGMENT_ROOM], c;
            const int n = load(b.vertices, f, v);
            f.area = magnitude(signed_area(v, n));
            f.share = f.area / piece.polygon_area;
            area_centroid(v, n, {0, 0}, &c);
            f.moment = f.share * (c - piece.centroid);
            f.depth = -1;
            f.landed = 0;
            f.landed_moment = {0, 0};
            f.state = f.owner < 0 ? ALL_SUNK : f.share < sc.sliver ? ALL_LOST : LANDS;
            if (f.state != LANDS) {
                return over;
            }
            const Face& own = sc.faces[piece.face];
            Receiver& rv = b.receivers[f.owner];
            const ReceiverPlane plane = b.planes[f.owner];
            const Face& to = sc.faces[rv.face];
            V2 there[FRAGMENT_ROOM];
            Real mean = 0;
            for (int i = 0; i < n; ++i) {
                const Real depth = plane.depth + dot(plane.grad, v[i] - node.at);
                mean += depth;
                there[i] = coords(to, point(own, v[i]) + depth * node.d);
            }
            f.depth = mean / static_cast<Real>(n);
            // The map back from the receiving face, by the vertices that span the most area.
            int ia = 1, ib = 2;
            Real best = 0;
            for (int i = 1; i < n; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    const Real cr = magnitude(cross(v[i] - v[0], v[j] - v[0]));
                    if (cr > best) {
                        best = cr;
                        ia = i;
                        ib = j;
                    }
                }
            }
            f.x0 = v[0];
            f.xu = v[ia] - v[0];
            f.xv = v[ib] - v[0];
            f.y0 = there[0];
            f.yu = there[ia] - there[0];
            f.yv = there[ib] - there[0];
            f.det = cross(f.yu, f.yv);
            const Real signed_there = signed_area(there, n);
            f.there_area = magnitude(signed_there);
            if (!(f.there_area > 0) || !(best > 0) || f.det == 0) {
                f.state = ALL_LOST;
                return over;
            }
            for (int i = 0; i < n; ++i) {
                b.there[f.vertex + i] = there[signed_there < 0 ? n - 1 - i : i];
            }
            if (atomicCAS(&rv.weights, -1, -2) == -1) {
                const int w = take(&b.count->weights, 1, b.weight_room, b.count, FULL_CHUNK);
                if (w >= 0) {
                    b.weighed[2 * w] = f.owner;
                    b.weighed[2 * w + 1] = f.node;
                    rv.weights = w;
                }
            }
            bounds(there, n, over.lo, over.hi);
            const int u0 = interval_of(over.lo.x, to.nu), v0 = interval_of(over.lo.y, to.nv);
            over.cell = to.grid + to.nu * v0 + u0;
            over.columns = interval_of(over.hi.x, to.nu) - u0 + 1;
            over.rows = interval_of(over.hi.y, to.nv) - v0 + 1;
            over.row_step = to.nu;
            return over;
        }

        // The fragments carried, a thread a fragment, and the pieces there whose boxes they meet. A row of a grid's
        // cells is one stretch of the lists: those of a warp's fragments follow one another, and each step of the warp
        // looks at the next 32 pieces of them, whosever they are.
        __global__ void carry_kernel(TableScene sc, Batch b, int count) {
            constexpr unsigned int ALL = 0xffffffffU;
            constexpr int LANES = 32;
            const int at = blockIdx.x * THREADS + threadIdx.x, lane = threadIdx.x % LANES, base = at - lane;
            const Over over = at < count ? carry(sc, b, b.done[at]) : Over{};
            int place_few = 0, place_many = 0;
            for (const bool writes : {false, true}) {
                for (int row = 0; __any_sync(ALL, row < over.rows); ++row) {
                    int start = 0, length = 0;
                    if (row < over.rows) {
                        const int cell = over.cell + row * over.row_step;
                        start = sc.grid_first[cell];
                        length = sc.grid_first[cell + over.columns] - start;
                    }
                    int end = length;
                    for (int k = 1; k < LANES; k *= 2) {
                        const int other = __shfl_up_sync(ALL, end, k);
                        end += lane >= k ? other : 0;
                    }
                    const int total = __shfl_sync(ALL, end, LANES - 1), from = start - (end - length);
                    for (int item = lane; item - lane < total; item += LANES) {
                        // The fragment whose stretch holds the item: the first to end behind it.
                        int of = 0;
                        for (int k = LANES / 2; k > 0; k /= 2) {
                            of += __shfl_sync(ALL, end, of + k - 1) <= item ? k : 0;
                        }
                        const int place = __shfl_sync(ALL, from, of) + item;
                        const V2 lo{__shfl_sync(ALL, over.lo.x, of), __shfl_sync(ALL, over.lo.y, of)},
                            hi{__shfl_sync(ALL, over.hi.x, of), __shfl_sync(ALL, over.hi.y, of)};
                        int piece = 0;
                        bool few = false, many = false;
                        if (item < total) {
                            const GridPiece rp = sc.grid_pieces[place];
                            const bool met = !(rp.lo.x > hi.x || lo.x > rp.hi.x || rp.lo.y > hi.y || lo.y > rp.hi.y ||
                                               rp.edges == 0);
                            piece = rp.piece;
                            few = met && rp.edges <= FEW_EDGES;
                            many = met && !few;
                        }
                        const unsigned int fews = __ballot_sync(ALL, few), manys = __ballot_sync(ALL, many);
                        if (writes && (few || many)) {
                            const int k = few ? place_few + __popc(fews & ((1U << lane) - 1))
                                              : place_many + __popc(manys & ((1U << lane) - 1));
                            b.pairs[few ? k : b.pair_room - 1 - k] = {base + of, piece};
                        }
                        place_few += __popc(fews);
                        place_many += __popc(manys);
                    }
                }
                if (writes || (place_few | place_many) == 0) {
                    break;
                }
                if (lane == 0) {
                    place_few = place_few > 0 ? take(&b.count->pairs, place_few, b.pair_room, b.count, FULL_CHUNK) : 0;
                    place_many =
                        place_many > 0 ? take(&b.count->long_pairs, place_many, b.pair_room, b.count, FULL_CHUNK) : 0;
                }
                place_few = __shfl_sync(ALL, place_few, 0);
                place_many = __shfl_sync(ALL, place_many, 0);
                if (place_few < 0 || place_many < 0) {
                    break;
                }
            }
        }

        // The weights of the squares of a receiver's face over the node's sub-directions, each with its moment.
        __global__ void weigh_kernel(TableScene sc, Batch b, int count) {
            const int at = blockIdx.x * THREADS + threadIdx.x;
            if (at >= count) {
                return;
            }
            const Receiver& rv = b.receivers[b.weighed[2 * at]];
            const int i = b.weighed[2 * at + 1];
            const Leaf& leaf = b.leaves[b.first + i];
            const Face& own = sc.faces[sc.pieces[b.info[i].piece].face];
            const Face& f = sc.faces[rv.face];
            const int K = sc.regions[own.region].K, Kr = sc.regions[f.region].K,
                      q = sc.columns[leaf.node.column].square;
            const V2 centre{(q % K + Real(0.5)) / K, (q / K + Real(0.5)) / K};
            Real squares[3 * SQUARE_ROOM];
            unsigned long long hit = 0;
            for (int k = 0; k < 3 * Kr * Kr; ++k) {
                squares[k] = 0;
            }
            Rect rects[2];
            const int n = RectMeasure(leaf.node.x0, leaf.node.x1, leaf.node.y0, leaf.node.y1)
                              .part(leaf.node.lo, leaf.node.hi, rects);
            const Real keep = 1 - sc.count_tie;
            for (int k = 0; k < n; ++k) {
                const Rect& rc = rects[k];
                const int nx = clamped(static_cast<int>(ceil(sc.s * (rc.x1 - rc.x0) * K * keep)), 1, 1 << 20);
                const int ny = clamped(static_cast<int>(ceil(sc.s * (rc.y1 - rc.y0) * K * keep)), 1, 1 << 20);
                const Real w = rc.share / static_cast<Real>(nx * ny);
                for (int j = 0; j < nx * ny; ++j) {
                    const V2 u{rc.x0 + (rc.x1 - rc.x0) * (j % nx + Real(0.5)) / nx,
                               rc.y0 + (rc.y1 - rc.y0) * (j / nx + Real(0.5)) / ny};
                    add_squares(sc, f, Kr, direction_out(own, u), w, u - centre, squares, &hit);
                }
            }
            Real* to = b.weights + static_cast<std::size_t>(at) * 3 * b.square_count;
            for (unsigned long long bits = hit; bits != 0; bits &= bits - 1) {
                const int k = __ffsll(static_cast<long long>(bits)) - 1;
                for (int j = 0; j < 3; ++j) {
                    to[3 * k + j] = squares[3 * k + j];
                }
            }
            b.hits[at] = hit;
        }

        // The overlap of a fragment with a piece, added by entry.
        __device__ void add_overlap(const TableScene& sc, const Batch& b, Done& f, const Piece& rp, const Overlap& o) {
            const Real a = o.area;
            if (a <= sc.touch * least(rp.polygon_area, f.there_area)) {
                return;
            }
            const NodeInfo& node = b.info[f.node];
            const Leaf& leaf = b.leaves[b.first + f.node];
            const Real fraction = f.share * (a / f.there_area);
            // Its centroid on the sending face.
            const V2 y = (1 / a) * o.moment;
            const V2 offset = f.x0 + (cross(y, f.yv) / f.det) * f.xu + (cross(f.yu, y) / f.det) * f.xv -
                              sc.pieces[node.piece].centroid;
            atomicAdd(&f.landed, a);
            atomicAdd(&f.landed_moment.x, fraction * offset.x);
            atomicAdd(&f.landed_moment.y, fraction * offset.y);
            const int of = b.receivers[f.owner].weights;
            const Real* squares = b.weights + static_cast<std::size_t>(of) * 3 * b.square_count;
            const Real w = leaf.weight * fraction;
            for (unsigned long long bits = b.hits[of]; bits != 0; bits &= bits - 1) {
                const int q = __ffsll(static_cast<long long>(bits)) - 1;
                const Real v[5] = {w * squares[3 * q], w * squares[3 * q] * offset.x, w * squares[3 * q] * offset.y,
                                   w * squares[3 * q + 1], w * squares[3 * q + 2]};
                add_entry(b, leaf.node.column, rp.entry + q, v);
            }
        }

        // The pairs of few edges, a thread a pair.
        __global__ void overlap_kernel(TableScene sc, Batch b, int count) {
            const int at = blockIdx.x * THREADS + threadIdx.x;
            if (at >= count) {
                return;
            }
            Done& f = b.done[b.pairs[at].done];
            const Piece& rp = sc.pieces[b.pairs[at].piece];
            Overlap o{0, {0, 0}};
            for (int e = rp.edge; e < rp.edge + rp.edges; ++e) {
                const Edge q = seen_from(sc.edges[e], f.y0);
                V2 c = b.there[f.vertex + f.n - 1] - f.y0;
                for (int k = 0; k < f.n; ++k) {
                    const V2 d = b.there[f.vertex + k] - f.y0;
                    add_edges(edge_of(c, d), q, o);
                    c = d;
                }
            }
            add_overlap(sc, b, f, rp, o);
        }

        // Those of more, a warp a pair: the steps, an edge of the piece with one of the fragment each, every 32nd edge
        // to a thread, then the sum of the threads'.
        __global__ void wide_kernel(TableScene sc, Batch b, int count) {
            constexpr unsigned int ALL = 0xffffffffU;
            const int lane = threadIdx.x % 32, at = blockIdx.x * (THREADS / 32) + threadIdx.x / 32;
            if (at >= count) {
                return;
            }
            const Pair& pair = b.pairs[b.pair_room - 1 - at];
            Done& f = b.done[pair.done];
            const Piece& rp = sc.pieces[pair.piece];
            Overlap o{0, {0, 0}};
            for (int k = 0; k < f.n; ++k) {
                // The same edge of the fragment for all the threads.
                const Edge p =
                    edge_of(b.there[f.vertex + k] - f.y0, b.there[f.vertex + (k + 1 < f.n ? k + 1 : 0)] - f.y0);
                for (int e = rp.edge + lane; e < rp.edge + rp.edges; e += 32) {
                    add_edges(p, seen_from(sc.edges[e], f.y0), o);
                }
            }
            for (int k = 16; k > 0; k /= 2) {
                o.area += __shfl_xor_sync(ALL, o.area, k);
                o.moment = {o.moment.x + __shfl_xor_sync(ALL, o.moment.x, k),
                            o.moment.y + __shfl_xor_sync(ALL, o.moment.y, k)};
            }
            if (lane == 0) {
                add_overlap(sc, b, f, rp, o);
            }
        }

        // The means over an edge of the part of y above 0 and of that below, y going evenly from y0 to y1.
        struct Sides {
            Real above, below;
        };
        __device__ __forceinline__ Sides mean_sides(Real y0, Real y1) {
            const Real up = most(y0, 0) + most(y1, 0), down = -least(y0, 0) - least(y1, 0), whole = up + down;
            const Real scale = whole > 0 ? Real(0.5) / whole : Real(0);
            return {up * up * scale, -down * down * scale};
        }

        // The area of a fragment in each quarter of the piece (ray_share.cpp's quarter_area), as shares: by its edges,
        // each adding to all four by the same steps, with none of the cut polygons made. From the median, a quarter's
        // area is the integral along the outline, where x is on its side, of the part of y on its side.
        __device__ void quarter_shares(const Piece& piece, const V2* v, int n, Real* quarters) {
            const V2 first = v[0] - piece.median;
            V2 a = first;
            for (int i = 1; i <= n; ++i) {
                const V2 b = i < n ? v[i] - piece.median : first;
                // The edge's height where x is 0, of use where it passes there.
                const Real far = magnitude(a.x) + magnitude(b.x);
                const Real middle = far > 0 ? (a.y * magnitude(b.x) + b.y * magnitude(a.x)) / far : a.y;
                const Sides left = mean_sides(a.x < 0 ? a.y : middle, b.x < 0 ? b.y : middle),
                            right = mean_sides(a.x > 0 ? a.y : middle, b.x > 0 ? b.y : middle);
                const Real on_left = least(b.x, 0) - least(a.x, 0), on_right = most(b.x, 0) - most(a.x, 0);
                quarters[0] += on_left * left.below;
                quarters[1] += on_right * right.below;
                quarters[2] += on_left * left.above;
                quarters[3] += on_right * right.above;
                a = b;
            }
            for (int q = 0; q < 4; ++q) {
                quarters[q] = magnitude(quarters[q]) / piece.polygon_area;
            }
        }

        // What a fragment adds to its column besides the entries.
        __global__ void column_kernel(TableScene sc, Batch b, int count) {
            const int at = blockIdx.x * THREADS + threadIdx.x;
            if (at >= count) {
                return;
            }
            const Done& f = b.done[at];
            const NodeInfo& node = b.info[f.node];
            const Leaf& leaf = b.leaves[b.first + f.node];
            const int col = leaf.node.column;
            Real quarters[4] = {0, 0, 0, 0};
            quarter_shares(sc.pieces[node.piece], b.vertices + f.vertex, f.n, quarters);
            const int k = f.owner < 0 ? sc.meet_first[col + 1] - sc.meet_first[col] : b.receivers[f.owner].meet;
            Real* shares = b.classes + 4 * (static_cast<std::size_t>(sc.meet_first[col] - sc.meet_first[b.column]) +
                                            (col - b.column) + k);
            for (int q = 0; q < 4; ++q) {
                if (quarters[q] != 0) {
                    atomicAdd(shares + q, leaf.weight * quarters[q]);
                }
            }
            ColumnSums& to = b.sums[col - b.column];
            const bool sunk = f.state == ALL_SUNK;
            const Real part = f.state == LANDS ? f.share * (1 - f.landed / f.there_area) : f.share;
            const V2 moment = f.state == LANDS ? f.moment - f.landed_moment : f.moment;
            const Real w = leaf.weight;
            Real* m = sunk ? to.sink_moment : to.lost_moment;
            atomicAdd(sunk ? &to.sink : &to.lost, w * part);
            atomicAdd(m, w * moment.x);
            atomicAdd(m + 1, w * moment.y);
            atomicAdd(m + 2, w * part * node.mean.x);
            atomicAdd(m + 3, w * part * node.mean.y);
            if (f.depth >= 0) {
                atomicAdd(&to.landed, w * f.share);
                atomicAdd(&to.depth, w * f.share * f.depth);
            }
        }

    }  // namespace

    void carry_fragments(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        carry_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n);
    }
    void weigh_squares(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        weigh_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n);
    }
    void add_overlaps(const TableScene& scene, const Batch& batch, int n, int many, cudaStream_t s) {
        if (n > 0) {
            overlap_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n);
        }
        if (many > 0) {
            wide_kernel<<<(many + THREADS / 32 - 1) / (THREADS / 32), THREADS, 0, s>>>(scene, batch, many);
        }
    }
    void add_landings(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        column_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n);
    }

}  // namespace bolt::device_table
