// The landings of the nodes (backend/empty/table.cpp, land and the sums of empty_table's loop) on the device. A node's
// piece is cut by the shadows of the faces it can meet, one after another; what becomes of a fragment depends on its
// own owner and the receivers still to come alone, so a thread follows one fragment to its end, keeps the others it
// cuts off on a stack, and adds what lands to the sums at once. A thread that has worked long, or whose stack is full,
// hands its pending fragments on to the next launch, where each is a thread's own.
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

        // The half-plane where an affine function (value + grad . (st - at)) is at least 0; 1 everywhere, -1 nowhere.
        __device__ int positive(Real value, V2 grad, V2 at, HalfPlane* h) {
            const Real g2 = dot(grad, grad);
            if (g2 == 0) {
                return value > 0 ? 1 : -1;
            }
            *h = {grad, at - (value / g2) * grad};
            return 0;
        }

        // The room a thread works in: its receivers and its stack.
        struct Room {
            Receiver* receivers;
            Fragment* pending;
            int most_receivers, most_pending, steps;
            bool wide;
        };

        // A node being landed by one thread.
        struct Landing {
            const TableScene& sc;
            const Batch& b;
            const Leaf& leaf;
            const Room& room;
            int at_leaf;
            const Piece& piece;
            const Face& own;
            V3 d;
            V2 at;
            V3 at3;
            Real dne;
            int K, receivers = 0;
            V2 centre;
            // The squares of the face of the owner last landed on, and the quarters' shares not yet added.
            int squares_of = -1, quarters_of = -2;
            unsigned long long hit = 0;
            Real squares[3 * SQUARE_ROOM];
            Real quarters[4] = {0, 0, 0, 0};
            Rect rects[2];
            int rect_count;
            ColumnSums sums{};
            bool refused = false;

            __device__ Landing(const TableScene& scene, const Batch& batch, const Room& r, int l)
                : sc(scene), b(batch), leaf(batch.leaves[l]), room(r), at_leaf(l),
                  piece(scene.pieces[scene.senders[scene.columns[batch.leaves[l].node.column].sender].piece]),
                  own(scene.faces[piece.face]) {
                d = direction_out(own, leaf.point);
                at = sc.vertices[sc.polygons[piece.polygon].vertex];
                at3 = point(own, at);
                dne = dot(d, own.normal);
                K = sc.regions[own.region].K;
                const int k = sc.columns[leaf.node.column].square;
                centre = {(k % K + Real(0.5)) / K, (k / K + Real(0.5)) / K};
                const RectMeasure geo(leaf.node.x0, leaf.node.x1, leaf.node.y0, leaf.node.y1);
                rect_count = geo.part(leaf.node.lo, leaf.node.hi, rects);
            }

            // The receivers: the faces of the column's list that d enters, with a shadow that meets the piece. False
            // when the thread has no room for them.
            __device__ bool receive() {
                const int col = leaf.node.column;
                for (int i = sc.meet_first[col]; i < sc.meet_first[col + 1]; ++i) {
                    const Face& f = sc.faces[sc.meet_face[i]];
                    const Real dn = dot(d, f.normal);
                    if (!(dn < 0)) {
                        continue;
                    }
                    Receiver r;
                    Real ahead = -INFINITY;
                    for (int k = 0; k < f.vertices; ++k) {
                        const Real back = dot(f.vertex[k] - at3, own.normal) / dne;
                        ahead = most(ahead, back);
                        r.shadow[k] = coords(own, f.vertex[k] - back * d);
                    }
                    if (!(ahead > 0)) {
                        continue;
                    }
                    r.n = f.vertices;
                    bounds(r.shadow, r.n, r.lo, r.hi);
                    if (!(r.lo.x <= piece.hi.x && piece.lo.x <= r.hi.x && r.lo.y <= piece.hi.y &&
                          piece.lo.y <= r.hi.y)) {
                        continue;
                    }
                    if (signed_area(r.shadow, r.n) < 0) {
                        for (int k = 0; k < r.n / 2; ++k) {
                            const V2 t = r.shadow[k];
                            r.shadow[k] = r.shadow[r.n - 1 - k];
                            r.shadow[r.n - 1 - k] = t;
                        }
                    }
                    r.depth = dot(f.origin - at3, f.normal) / dn;
                    r.grad = {-dot(own.eu, f.normal) / dn, -dot(own.ev, f.normal) / dn};
                    HalfPlane h;
                    if (positive(r.depth, r.grad, at, &h) < 0) {
                        continue;
                    }
                    if (receivers == room.most_receivers) {
                        return false;
                    }
                    r.face = sc.meet_face[i];
                    r.meet = i - sc.meet_first[col];
                    room.receivers[receivers++] = r;
                }
                return true;
            }

            __device__ Real depth_at(const Receiver& r, V2 st) const { return r.depth + dot(r.grad, st - at); }

            // The quarters' shares of the owner last met, added to the column's.
            __device__ void flush() {
                if (quarters_of == -2) {
                    return;
                }
                const int col = leaf.node.column;
                const int meets = sc.meet_first[col + 1] - sc.meet_first[col];
                const int k = quarters_of < 0 ? meets : room.receivers[quarters_of].meet;
                Real* to = b.classes + 4 * (static_cast<std::size_t>(sc.meet_first[col] - sc.meet_first[b.column]) +
                                            (col - b.column) + k);
                for (int j = 0; j < 4; ++j) {
                    if (quarters[j] != 0) {
                        atomicAdd(to + j, leaf.weight * quarters[j]);
                        quarters[j] = 0;
                    }
                }
            }

            // The area of the fragment in each quarter of the piece (ray_share.cpp's quarter_area).
            __device__ void add_quarters(const Fragment& f, Real area) {
                if (f.owner != quarters_of) {
                    flush();
                    quarters_of = f.owner;
                }
                V2 lo, hi;
                bounds(f.v, f.n, lo, hi);
                const V2 m = piece.median;
                for (int q = 0; q < 4; ++q) {
                    const bool us = (q & 1) != 0, ut = (q & 2) != 0;
                    if ((us ? hi.x <= m.x : lo.x >= m.x) || (ut ? hi.y <= m.y : lo.y >= m.y)) {
                        continue;
                    }
                    const bool in_s = us ? lo.x >= m.x : hi.x <= m.x, in_t = ut ? lo.y >= m.y : hi.y <= m.y;
                    if (in_s && in_t) {
                        quarters[q] += area / piece.polygon_area;
                        continue;
                    }
                    V2 p[CLIP_ROOM], t[CLIP_ROOM];
                    const V2* from = f.v;
                    int n = f.n;
                    if (!in_s) {
                        n = clip(from, n, {{us ? Real(1) : Real(-1), 0}, {m.x, 0}}, false, p, CLIP_ROOM,
                                 sc.vertex_merge, &refused);
                        from = p;
                    }
                    if (n > 0 && !in_t) {
                        n = clip(from, n, {{0, ut ? Real(1) : Real(-1)}, {0, m.y}}, false, t, CLIP_ROOM,
                                 sc.vertex_merge, &refused);
                        from = t;
                    }
                    if (n > 0) {
                        quarters[q] += magnitude(signed_area(from, n)) / piece.polygon_area;
                    }
                }
            }

            // The weights of the squares of receiver r's face over the node's sub-directions.
            __device__ void weigh(int r) {
                if (squares_of == r) {
                    return;
                }
                squares_of = r;
                const Face& f = sc.faces[room.receivers[r].face];
                const int Kr = sc.regions[f.region].K;
                for (int q = 0; q < 3 * Kr * Kr; ++q) {
                    squares[q] = 0;
                }
                hit = 0;
                const Real keep = 1 - sc.count_tie;
                for (int k = 0; k < rect_count; ++k) {
                    const Rect& rc = rects[k];
                    const int nx = clamped(static_cast<int>(ceil(sc.s * (rc.x1 - rc.x0) * K * keep)), 1, 1 << 20);
                    const int ny = clamped(static_cast<int>(ceil(sc.s * (rc.y1 - rc.y0) * K * keep)), 1, 1 << 20);
                    const Real w = rc.share / static_cast<Real>(nx * ny);
                    for (int i = 0; i < nx * ny; ++i) {
                        const V2 u{rc.x0 + (rc.x1 - rc.x0) * (i % nx + Real(0.5)) / nx,
                                   rc.y0 + (rc.y1 - rc.y0) * (i / nx + Real(0.5)) / ny};
                        add_squares(sc, f, Kr, direction_out(own, u), w, u - centre, squares, &hit);
                    }
                }
            }

            // A fragment whose receivers are all behind it: carried to its owner's face and divided by its pieces.
            __device__ void carry(const Fragment& f) {
                const Real frag_area = magnitude(signed_area(f.v, f.n));
                add_quarters(f, frag_area);
                const Real share = frag_area / piece.polygon_area;
                V2 c;
                area_centroid(f.v, f.n, {0, 0}, &c);
                const V2 moment = share * (c - piece.centroid);
                const auto lose = [&](Real s, V2 m) {
                    sums.lost += s;
                    sums.lost_moment[0] += m.x;
                    sums.lost_moment[1] += m.y;
                };
                if (f.owner < 0) {
                    sums.sink += share;
                    sums.sink_moment[0] += moment.x;
                    sums.sink_moment[1] += moment.y;
                    return;
                }
                if (share < sc.sliver) {
                    lose(share, moment);
                    return;
                }
                const Receiver& rv = room.receivers[f.owner];
                const Face& to = sc.faces[rv.face];
                V2 there[FRAGMENT_ROOM];
                Real mean = 0;
                for (int i = 0; i < f.n; ++i) {
                    const Real depth = depth_at(rv, f.v[i]);
                    mean += depth;
                    there[i] = coords(to, point(own, f.v[i]) + depth * d);
                }
                sums.landed += share;
                sums.depth += share * (mean / static_cast<Real>(f.n));
                // The map back from the receiving face, by the vertices that span the most area.
                const V2 x0 = f.v[0], y0 = there[0];
                int ia = 1, ib = 2;
                Real best = 0;
                for (int i = 1; i < f.n; ++i) {
                    for (int j = i + 1; j < f.n; ++j) {
                        const Real cr = magnitude(cross(f.v[i] - x0, f.v[j] - x0));
                        if (cr > best) {
                            best = cr;
                            ia = i;
                            ib = j;
                        }
                    }
                }
                const V2 xu = f.v[ia] - x0, xv = f.v[ib] - x0, yu = there[ia] - y0, yv = there[ib] - y0;
                const Real det = cross(yu, yv);
                const Real signed_there = signed_area(there, f.n);
                const Real there_area = magnitude(signed_there);
                if (!(there_area > 0) || !(best > 0) || det == 0) {
                    lose(share, moment);
                    return;
                }
                if (signed_there < 0) {
                    for (int k = 0; k < f.n / 2; ++k) {
                        const V2 t = there[k];
                        there[k] = there[f.n - 1 - k];
                        there[f.n - 1 - k] = t;
                    }
                }
                const auto back = [&](V2 y) {
                    const V2 q = y - y0;
                    return x0 + (cross(q, yv) / det) * xu + (cross(yu, q) / det) * xv;
                };
                weigh(f.owner);
                V2 lo, hi, landed_moment{0, 0};
                bounds(there, f.n, lo, hi);
                const int u0 = interval_of(lo.x, to.nu), u1 = interval_of(hi.x, to.nu);
                const int v0 = interval_of(lo.y, to.nv), v1 = interval_of(hi.y, to.nv);
                Real landed = 0;
                for (int iv = v0; iv <= v1; ++iv) {
                    for (int iu = u0; iu <= u1; ++iu) {
                        const int cell = to.grid + iu + to.nu * iv;
                        for (int i = sc.grid_first[cell]; i < sc.grid_first[cell + 1]; ++i) {
                            const Piece& rp = sc.pieces[sc.grid_piece[i]];
                            if (rp.lo.x > hi.x || lo.x > rp.hi.x || rp.lo.y > hi.y || lo.y > rp.hi.y || rp.shared) {
                                continue;
                            }
                            Real a = 0;
                            V2 over{0, 0};
                            for (int q = rp.polygon; q < rp.polygon + rp.polygons; ++q) {
                                V2 cov;
                                const Real part = overlap(there, f.n, there_area, sc.polygons[q], &cov);
                                if (part > 0) {
                                    a += part;
                                    over = over + part * back(cov);
                                }
                            }
                            if (a <= sc.touch * least(rp.polygon_area, there_area)) {
                                continue;
                            }
                            landed += a;
                            const Real fraction = share * (a / there_area);
                            const V2 offset = (1 / a) * over - piece.centroid;
                            landed_moment = landed_moment + fraction * offset;
                            const Real w = leaf.weight * fraction;
                            for (unsigned long long bits = hit; bits != 0; bits &= bits - 1) {
                                const int q = __ffsll(static_cast<long long>(bits)) - 1;
                                const Real v[5] = {w * squares[3 * q], w * squares[3 * q] * offset.x,
                                                   w * squares[3 * q] * offset.y, w * squares[3 * q + 1],
                                                   w * squares[3 * q + 2]};
                                add_entry(b, leaf.node.column, rp.entry + q, v);
                            }
                        }
                    }
                }
                lose(share * (1 - landed / there_area), moment - landed_moment);
            }

            // The area of the convex `there` inside a receiving polygon, and its centroid: clipped once for both.
            __device__ Real overlap(const V2* there, int n, Real there_area, const Loop& poly, V2* centroid) {
                const V2* v = sc.vertices + poly.vertex;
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
                            refused = true;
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
            // table.cpp's overlap_crossing: a cut at an end is that end, an axis-aligned edge keeps its coordinate.
            __device__ static V2 crossing(V2 a, V2 c, Real fa, Real fc, V2 u, V2 v) {
                if (fa == 0) {
                    return a;
                }
                if (fc == 0) {
                    return c;
                }
                V2 cut =
                    magnitude(fc) < magnitude(fa) ? c + (fc / (fc - fa)) * (a - c) : a + (fa / (fa - fc)) * (c - a);
                if (u.x == v.x) {
                    cut.x = u.x;
                }
                if (u.y == v.y) {
                    cut.y = u.y;
                }
                return cut;
            }

            __device__ bool hand_on(const Fragment& f) {
                int* counter = room.wide ? &b.count->handed_wide : &b.count->handed;
                // The wide nodes' fragments fill the same buffer from its end.
                const int i = atomicAdd(counter, 1);
                const int others = *const_cast<volatile int*>(room.wide ? &b.count->handed : &b.count->handed_wide);
                if (i + others >= b.handed_room) {
                    atomicOr(&b.count->full, FULL_HANDED);
                    return false;
                }
                Handed& h = b.handed_next[room.wide ? b.handed_room - 1 - i : i];
                h.f = f;
                h.leaf = at_leaf;
                return true;
            }

            // The fragments from `depth` pending ones (the last on top) to their ends.
            __device__ void run(int depth) {
                int steps = 0;
                while (depth > 0) {
                    Fragment f = room.pending[--depth];
                    V2 lo, hi;
                    bounds(f.v, f.n, lo, hi);
                    while (f.n > 0 && f.next < receivers) {
                        if (++steps > room.steps) {
                            // Worked long: the rest is others'.
                            hand_on(f);
                            while (depth > 0) {
                                hand_on(room.pending[--depth]);
                            }
                            return;
                        }
                        const int r = f.next++;
                        const Receiver& rv = room.receivers[r];
                        if (!(lo.x <= rv.hi.x && rv.lo.x <= hi.x && lo.y <= rv.hi.y && rv.lo.y <= hi.y)) {
                            continue;
                        }
                        HalfPlane planes[FACE_ROOM + 2];
                        int count = 0;
                        if (f.owner >= 0) {
                            const Receiver& o = room.receivers[f.owner];
                            const Real value = o.depth - rv.depth;
                            const V2 grad = o.grad - rv.grad;
                            HalfPlane h;
                            const int s = positive(value, grad, at, &h);
                            bool nearer = s > 0;
                            for (int i = 0; s == 0 && i < f.n && !nearer; ++i) {
                                nearer = value + dot(grad, f.v[i] - at) > 0;
                            }
                            if (!nearer) {
                                continue;
                            }
                            if (s == 0) {
                                planes[FACE_ROOM + 1] = h;
                                count = 1;
                            }
                        }
                        const bool nearer_cut = count != 0;
                        count = rv.n;
                        for (int i = 0; i < rv.n; ++i) {
                            planes[i] = left_of(rv.shadow[i], rv.shadow[i + 1 == rv.n ? 0 : i + 1]);
                        }
                        HalfPlane front;
                        if (positive(rv.depth, rv.grad, at, &front) == 0) {
                            planes[count++] = front;
                        }
                        if (nearer_cut) {
                            planes[count++] = planes[FACE_ROOM + 1];
                        }
                        // table.cpp's split: what falls outside a plane is cut off and kept pending.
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
                                break_off(f, f.n, f.v, r, depth);
                                f.n = 0;
                                break;
                            }
                            V2 cut[FRAGMENT_ROOM];
                            int n = clip(f.v, f.n, planes[k], true, cut, FRAGMENT_ROOM, sc.vertex_merge, &refused);
                            if (n > 0 && signed_area(cut, n) > 0) {
                                break_off(f, n, cut, r, depth);
                            }
                            n = clip(f.v, f.n, planes[k], false, cut, FRAGMENT_ROOM, sc.vertex_merge, &refused);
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
                            bounds(f.v, f.n, lo, hi);
                        }
                    }
                    if (f.n > 0) {
                        carry(f);
                    }
                }
            }
            // A part of fragment f outside receiver r, with f's owner, for the receivers after r.
            __device__ void break_off(const Fragment& f, int n, const V2* v, int r, int& depth) {
                if (depth == room.most_pending) {
                    // No room: the oldest goes to another thread.
                    hand_on(room.pending[0]);
                    for (int i = 1; i < depth; ++i) {
                        room.pending[i - 1] = room.pending[i];
                    }
                    --depth;
                }
                Fragment& to = room.pending[depth++];
                for (int i = 0; i < n; ++i) {
                    to.v[i] = v[i];
                }
                to.n = n;
                to.owner = f.owner;
                to.next = r + 1;
            }

            // The node's own sums added to its column's.
            __device__ void finish() {
                flush();
                // The sub-directions' mean offset: that of the rectangles they stand in.
                V2 mean{0, 0};
                for (int k = 0; k < rect_count; ++k) {
                    const Rect& rc = rects[k];
                    mean = mean + rc.share * (V2{Real(0.5) * (rc.x0 + rc.x1), Real(0.5) * (rc.y0 + rc.y1)} - centre);
                }
                sums.sink_moment[2] = sums.sink * mean.x;
                sums.sink_moment[3] = sums.sink * mean.y;
                sums.lost_moment[2] = sums.lost * mean.x;
                sums.lost_moment[3] = sums.lost * mean.y;
                Real* to = &b.sums[leaf.node.column - b.column].sink;
                const Real* from = &sums.sink;
                for (int i = 0; i < static_cast<int>(sizeof(ColumnSums) / sizeof(Real)); ++i) {
                    if (from[i] != 0) {
                        atomicAdd(to + i, leaf.weight * from[i]);
                    }
                }
                if (refused) {
                    atomicOr(&b.count->refused, REFUSED_VERTICES);
                }
            }

            // The piece's polygons as the first fragments. False when there is no room for them.
            __device__ int start() {
                if (piece.polygons > room.most_pending) {
                    return -1;
                }
                int depth = 0;
                for (int q = piece.polygons - 1; q >= 0; --q) {
                    const Loop& poly = sc.polygons[piece.polygon + q];
                    Fragment& f = room.pending[depth];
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
                    depth += f.n > 0 ? 1 : 0;
                }
                return depth;
            }
        };

        __device__ void land_one(const TableScene& sc, const Batch& b, const Room& room, int l, const Fragment* f) {
            Landing landing(sc, b, room, l);
            const bool held = landing.receive();
            int depth = held ? 1 : -1;
            if (held && f) {
                room.pending[0] = *f;
            } else if (held) {
                depth = landing.start();
            }
            if (depth < 0) {
                if (room.wide) {
                    atomicOr(&b.count->refused, REFUSED_RECEIVERS);
                } else {
                    b.wide[atomicAdd(&b.count->wide, 1)] = l;
                }
                return;
            }
            landing.run(depth);
            landing.finish();
        }

        __global__ void own_kernel(TableScene sc, Batch b, int count, int handed) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= count) {
                return;
            }
            Receiver receivers[OWN_RECEIVERS];
            Fragment pending[OWN_PENDING];
            const Room room{receivers, pending, OWN_RECEIVERS, OWN_PENDING, OWN_STEPS, false};
            if (handed) {
                land_one(sc, b, room, b.handed[i].leaf, &b.handed[i].f);
            } else {
                land_one(sc, b, room, i, nullptr);
            }
        }
        __global__ void wide_kernel(TableScene sc, Batch b, int first, int count, int handed) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= count) {
                return;
            }
            const Room room{b.wide_receivers + static_cast<std::size_t>(i) * WIDE_RECEIVERS,
                            b.wide_pending + static_cast<std::size_t>(i) * WIDE_PENDING,
                            WIDE_RECEIVERS,
                            WIDE_PENDING,
                            WIDE_STEPS,
                            true};
            if (handed) {
                const Handed& h = b.handed[b.handed_room - 1 - first - i];
                land_one(sc, b, room, h.leaf, &h.f);
            } else {
                land_one(sc, b, room, b.wide[first + i], nullptr);
            }
        }

    }  // namespace

    void land_leaves(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        own_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n, 0);
    }
    void land_handed(const TableScene& scene, const Batch& batch, int n, cudaStream_t s) {
        own_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, n, 1);
    }
    void land_wide(const TableScene& scene, const Batch& batch, int first, int n, cudaStream_t s) {
        wide_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, first, n, 0);
    }
    void land_wide_handed(const TableScene& scene, const Batch& batch, int first, int n, cudaStream_t s) {
        wide_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, first, n, 1);
    }

}  // namespace bolt::device_table
