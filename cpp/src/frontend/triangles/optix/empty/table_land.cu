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

        // table.cpp's overlap_crossing: a cut at an end is that end, an axis-aligned edge keeps its coordinate.
        __device__ V2 crossing(V2 a, V2 c, Real fa, Real fc, V2 u, V2 v) {
            if (fa == 0) {
                return a;
            }
            if (fc == 0) {
                return c;
            }
            V2 cut = magnitude(fc) < magnitude(fa) ? c + (fc / (fc - fa)) * (a - c) : a + (fa / (fa - fc)) * (c - a);
            if (u.x == v.x) {
                cut.x = u.x;
            }
            if (u.y == v.y) {
                cut.y = u.y;
            }
            return cut;
        }

        // The area of the convex `there` inside a receiving polygon, and its centroid: clipped once for both.
        __device__ Real overlap(const V2* vertices, const V2* there, int n, Real there_area, const Loop& poly,
                                V2* centroid, bool* refused) {
            const V2* v = vertices + poly.vertex;
            bool cuts = false;
            for (int i = 0; i < poly.vertices; ++i) {
                const HalfPlane h = left_of(v[i], v[i + 1 == poly.vertices ? 0 : i + 1]);
                Real lo = INFINITY, hi = -INFINITY;
                for (int k = 0; k < n; ++k) {
                    const Real f = h.value(there[k]);
                    lo = least(lo, f);
                    hi = most(hi, f);
                }
                if (hi < 0) {
                    return 0;
                }
                cuts = cuts || lo < 0;
            }
            if (!cuts) {
                area_centroid(there, n, there[0], centroid);
                return there_area;
            }
            V2 room_a[CLIP_ROOM], room_b[CLIP_ROOM];
            V2 *from = room_a, *into = room_b;
            for (int k = 0; k < n; ++k) {
                from[k] = there[k];
            }
            for (int i = 0; i < poly.vertices && n >= 3; ++i) {
                const V2 u = v[i], w = v[i + 1 == poly.vertices ? 0 : i + 1];
                const HalfPlane h = left_of(u, w);
                int m = 0;
                for (int k = 0; k < n; ++k) {
                    const V2 p = from[k], q = from[k + 1 == n ? 0 : k + 1];
                    const Real fp = h.value(p), fq = h.value(q);
                    if (m + 2 > CLIP_ROOM) {
                        *refused = true;
                        return 0;
                    }
                    if (fp >= 0) {
                        into[m++] = p;
                    }
                    if ((fp >= 0) != (fq >= 0)) {
                        into[m++] = crossing(p, q, fp, fq, u, w);
                    }
                }
                V2* t = from;
                from = into;
                into = t;
                n = m;
            }
            const Real area = n >= 3 ? signed_area(from, n) : Real(0);
            if (!(area > 0)) {
                return 0;
            }
            area_centroid(from, n, from[0], centroid);
            return area;
        }

        __device__ int load(const V2* pool, const Done& f, V2* v) {
            for (int i = 0; i < f.n; ++i) {
                v[i] = pool[f.vertex + i];
            }
            return f.n;
        }

        // A fragment on the face it lands on, the map back, and the pieces there whose box it meets.
        __global__ void carry_kernel(TableScene sc, Batch b, int count) {
            const int at = blockIdx.x * THREADS + threadIdx.x;
            if (at >= count) {
                return;
            }
            Done& f = b.done[at];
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
                return;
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
                return;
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
            V2 lo, hi;
            bounds(there, n, lo, hi);
            const int u0 = interval_of(lo.x, to.nu), u1 = interval_of(hi.x, to.nu);
            const int v0 = interval_of(lo.y, to.nv), v1 = interval_of(hi.y, to.nv);
            // The cells of a row follow one another in the lists; a piece a step.
            const auto each_met = [&](const auto& visit) {
                for (int iv = v0, i = 0, end = 0;;) {
                    if (i < end) {
                        const GridPiece rp = sc.grid_pieces[i++];
                        if (!(rp.lo.x > hi.x || lo.x > rp.hi.x || rp.lo.y > hi.y || lo.y > rp.hi.y ||
                              rp.polygons == 0)) {
                            visit(rp.piece, rp.polygons > WIDE_POLYGONS ? 1 : 0);
                        }
                    } else if (iv <= v1) {
                        const int row = to.grid + to.nu * iv++;
                        i = sc.grid_first[row + u0];
                        end = sc.grid_first[row + u1 + 1];
                    } else {
                        return;
                    }
                }
            };
            // Counted, then written into places taken at once.
            int met[2] = {0, 0}, place[2] = {0, 0};
            each_met([&](int, int wide) { ++met[wide]; });
            for (int wide = 0; wide < 2; ++wide) {
                if (met[wide] > 0) {
                    place[wide] =
                        take(wide != 0 ? &b.count->wide : &b.count->pairs, met[wide], b.pair_room, b.count, FULL_CHUNK);
                    if (place[wide] < 0) {
                        return;
                    }
                }
            }
            each_met([&](int piece, int wide) {
                const int k = place[wide]++;
                b.pairs[wide != 0 ? b.pair_room - 1 - k : k] = {at, piece};
            });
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

        // Adds to `a` the overlap of a fragment with the polygon q of a piece, to `over` its centroid on the sending
        // face times it.
        __device__ void add_polygon(const TableScene& sc, const Done& f, const V2* there, int n, int q, Real* a,
                                    V2* over, bool* refused) {
            V2 c;
            const Real part = overlap(sc.vertices, there, n, f.there_area, sc.polygons[q], &c, refused);
            if (part > 0) {
                *a += part;
                const V2 y = c - f.y0;
                *over = *over + part * (f.x0 + (cross(y, f.yv) / f.det) * f.xu + (cross(f.yu, y) / f.det) * f.xv);
            }
        }

        // The overlap `a` of a fragment with a piece, added by entry.
        __device__ void add_overlap(const TableScene& sc, const Batch& b, Done& f, const Piece& rp, Real a, V2 over) {
            if (a <= sc.touch * least(rp.polygon_area, f.there_area)) {
                return;
            }
            const NodeInfo& node = b.info[f.node];
            const Leaf& leaf = b.leaves[b.first + f.node];
            const Real fraction = f.share * (a / f.there_area);
            const V2 offset = (1 / a) * over - sc.pieces[node.piece].centroid;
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

        // The pairs of few polygons, a thread a pair.
        __global__ void overlap_kernel(TableScene sc, Batch b, int count) {
            const int at = blockIdx.x * THREADS + threadIdx.x;
            if (at >= count) {
                return;
            }
            Done& f = b.done[b.pairs[at].done];
            const Piece& rp = sc.pieces[b.pairs[at].piece];
            V2 there[FRAGMENT_ROOM];
            const int n = load(b.there, f, there);
            Real a = 0;
            V2 over{0, 0};
            bool refused = false;
            for (int q = rp.polygon; q < rp.polygon + rp.polygons; ++q) {
                add_polygon(sc, f, there, n, q, &a, &over, &refused);
            }
            if (refused) {
                atomicOr(&b.count->refused, REFUSED_VERTICES);
            }
            add_overlap(sc, b, f, rp, a, over);
        }

        // Those of many, a warp a pair: each of its threads every 32nd polygon, then the sum of the threads'.
        __global__ void wide_kernel(TableScene sc, Batch b, int count) {
            constexpr unsigned int ALL = 0xffffffffU;
            const int lane = threadIdx.x % 32, at = blockIdx.x * (THREADS / 32) + threadIdx.x / 32;
            if (at >= count) {
                return;
            }
            const Pair& pair = b.pairs[b.pair_room - 1 - at];
            Done& f = b.done[pair.done];
            const Piece& rp = sc.pieces[pair.piece];
            V2 there[FRAGMENT_ROOM];
            const int n = load(b.there, f, there);
            Real a = 0;
            V2 over{0, 0};
            bool refused = false;
            for (int q = rp.polygon + lane; q < rp.polygon + rp.polygons; q += 32) {
                add_polygon(sc, f, there, n, q, &a, &over, &refused);
            }
            if (refused) {
                atomicOr(&b.count->refused, REFUSED_VERTICES);
            }
            for (int k = 16; k > 0; k /= 2) {
                a += __shfl_xor_sync(ALL, a, k);
                over = {over.x + __shfl_xor_sync(ALL, over.x, k), over.y + __shfl_xor_sync(ALL, over.y, k)};
            }
            if (lane == 0) {
                add_overlap(sc, b, f, rp, a, over);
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
    void add_overlaps(const TableScene& scene, const Batch& batch, int n, int wide, cudaStream_t s) {
        constexpr int WARPS = THREADS / 32;
        if (n > 0) {
            overlap_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n);
        }
        if (wide > 0) {
            wide_kernel<<<(wide + WARPS - 1) / WARPS, THREADS, 0, s>>>(scene, batch, wide);
        }
    }
    void add_landings(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        column_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n);
    }

}  // namespace bolt::device_table
