// The walks of a cell's in-entries on the device, one thread an in-entry: build_field.cpp's walk over
// triangle_region.cpp's answer (region_content.cpp's enter, leave and march, piece_tree.cpp's nearest,
// primitive.cpp's tests), the entry locator (unified/locate.cpp) and the lines of a Lambert surface, a mirror
// and a smooth dielectric, with or without the shading normal of vertex normals (surface_event.cpp,
// material/shading.cpp, material/dielectric.cpp), each written in the same operations in the same order, so
// that a line gives the same numbers as on the host. The literals keep their type: an expression the host
// evaluates in double precision (a Real against a double literal) is evaluated in double precision here, and
// rounded where the host rounds. The one exception is the cosine, sine and arc tangent of the direction maps
// and the exponential of a body's volume: the device's are evaluated in double precision and rounded, the
// host's are its C library's.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include "walk_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        constexpr Real PI_REAL = 3.14159265358979323846;
        constexpr Real REAL_EPSILON = std::numeric_limits<Real>::epsilon();
        constexpr Real REAL_INFINITY = std::numeric_limits<Real>::infinity();
        // The fixed point of a two-sided surface's barycentric coordinates (surface_event.cpp).
        constexpr Real FIXED_ONE = 2147483648.0;
        constexpr std::uint64_t PURPOSE_DIRECTION_U = 4, PURPOSE_DIRECTION_V = 5, PURPOSE_ONE_LINE = 15;

        // --- core/vec.hpp ---
        __device__ __forceinline__ V3 add(V3 a, V3 b) {
            return {a.x + b.x, a.y + b.y, a.z + b.z};
        }
        __device__ __forceinline__ V3 sub(V3 a, V3 b) {
            return {a.x - b.x, a.y - b.y, a.z - b.z};
        }
        __device__ __forceinline__ V3 mul(Real s, V3 a) {
            return {s * a.x, s * a.y, s * a.z};
        }
        __device__ __forceinline__ V3 times(V3 a, V3 b) {
            return {a.x * b.x, a.y * b.y, a.z * b.z};
        }
        __device__ __forceinline__ Real dot(V3 a, V3 b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }
        __device__ __forceinline__ V3 cross(V3 a, V3 b) {
            return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        }
        __device__ __forceinline__ Real length(V3 a) {
            return sqrtf(dot(a, a));
        }
        __device__ __forceinline__ Real component(V3 a, int i) {
            return i == 0 ? a.x : i == 1 ? a.y : a.z;
        }
        __device__ __forceinline__ V2 sub(V2 a, V2 b) {
            return {a.x - b.x, a.y - b.y};
        }
        __device__ __forceinline__ Real dot(V2 a, V2 b) {
            return a.x * b.x + a.y * b.y;
        }
        __device__ __forceinline__ Real cross(V2 a, V2 b) {
            return a.x * b.y - a.y * b.x;
        }
        // std::max and std::min of two Reals (the same operand on a tie and on a NaN).
        __device__ __forceinline__ Real real_max(Real a, Real b) {
            return a < b ? b : a;
        }
        __device__ __forceinline__ Real real_min(Real a, Real b) {
            return b < a ? b : a;
        }
        // build_field.cpp's largest: std::max of the three channels.
        __device__ __forceinline__ Real largest(V3 c) {
            return real_max(real_max(c.x, c.y), c.z);
        }

        // --- core/keyed.hpp ---
        __device__ __forceinline__ std::uint64_t mix64(std::uint64_t z) {
            z += 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }
        __device__ __forceinline__ Real keyed_uniform(std::uint64_t stream, std::uint64_t sample, std::uint64_t event,
                                                      std::uint64_t purpose) {
            std::uint64_t h = mix64(stream);
            h = mix64(h ^ sample);
            h = mix64(h ^ event);
            h = mix64(h ^ purpose);
            constexpr int bits = std::numeric_limits<Real>::digits;
            constexpr Real scale = Real(1) / static_cast<Real>(std::uint64_t(1) << bits);
            return static_cast<Real>(h >> (64 - bits)) * scale;
        }

        // The direction maps' functions (see the head of the file).
        __device__ __forceinline__ Real real_cos(Real x) {
            return static_cast<Real>(cos(static_cast<double>(x)));
        }
        __device__ __forceinline__ Real real_sin(Real x) {
            return static_cast<Real>(sin(static_cast<double>(x)));
        }
        __device__ __forceinline__ Real real_atan2(Real y, Real x) {
            return static_cast<Real>(atan2(static_cast<double>(y), static_cast<double>(x)));
        }
        __device__ __forceinline__ Real real_exp(Real x) {
            return static_cast<Real>(exp(static_cast<double>(x)));
        }

        // --- core/squares.hpp ---
        __device__ V2 square_to_disc(V2 s) {
            const Real a = 2.0 * s.x - 1.0, b = 2.0 * s.y - 1.0;
            if (a == 0.0 && b == 0.0) {
                return {0.0, 0.0};
            }
            Real r, phi;
            if (fabsf(a) > fabsf(b)) {
                r = a;
                phi = (PI_REAL / 4.0) * (b / a);
            } else {
                r = b;
                phi = PI_REAL / 2.0 - (PI_REAL / 4.0) * (a / b);
            }
            return {r * real_cos(phi), r * real_sin(phi)};
        }

        __device__ V2 disc_to_square(V2 d) {
            const Real r = sqrtf(d.x * d.x + d.y * d.y);
            if (r == 0.0) {
                return {0.5, 0.5};
            }
            Real phi = real_atan2(d.y, d.x);
            if (phi < -PI_REAL / 4.0) {
                phi += 2.0 * PI_REAL;
            }
            Real a, b;
            if (phi < PI_REAL / 4.0) {
                a = r;
                b = phi * a / (PI_REAL / 4.0);
            } else if (phi < 3.0 * PI_REAL / 4.0) {
                b = r;
                a = -(phi - PI_REAL / 2.0) * b / (PI_REAL / 4.0);
            } else if (phi < 5.0 * PI_REAL / 4.0) {
                a = -r;
                b = (phi - PI_REAL) * a / (PI_REAL / 4.0);
            } else {
                b = -r;
                a = -(phi - 3.0 * PI_REAL / 2.0) * b / (PI_REAL / 4.0);
            }
            return {Real(0.5 * (a + 1.0)), Real(0.5 * (b + 1.0))};
        }

        // square_direction about the frame (t1, t2, m).
        __device__ V3 square_direction(V3 t1, V3 t2, V3 m, V2 s) {
            const V2 d = square_to_disc(s);
            const Real z = sqrtf(real_max(Real(0.0), static_cast<Real>(1.0 - d.x * d.x - d.y * d.y)));
            return add(add(mul(d.x, t1), mul(d.y, t2)), mul(z, m));
        }

        __device__ __forceinline__ int interval_of(Real t, int n) {
            const int i = static_cast<int>(floorf(t * n));
            return i < 0 ? 0 : (n - 1 < i ? n - 1 : i);
        }

        __device__ int face_square_of(const Face& f, V3 w, int K) {
            const V2 s = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
            return interval_of(s.x, K) + K * interval_of(s.y, K);
        }

        // --- geometry/polygon.cpp ---
        __device__ __forceinline__ Real orient(V2 a, V2 b, V2 p) {
            const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
            if (forward) {
                return cross(sub(b, a), sub(p, a));
            }
            return -cross(sub(a, b), sub(p, b));
        }

        __device__ bool holds_half_open(const V2* v, int n, V2 p) {
            if (n < 3) {
                return false;
            }
            for (int i = 0; i < n; ++i) {
                const V2 a = v[i], b = v[(i + 1) % n];
                const V2 e = sub(b, a);
                if (e.x == 0.0 && e.y == 0.0) {
                    continue;
                }
                const Real o = orient(a, b, p);
                if (o > 0.0) {
                    continue;
                }
                if (o < 0.0) {
                    return false;
                }
                if (!(e.y < 0.0 || (e.y == 0.0 && e.x > 0.0))) {
                    return false;
                }
            }
            return true;
        }

        __device__ Real inside_margin(const V2* v, int n, V2 p) {
            Real m = REAL_INFINITY;
            for (int i = 0; i < n; ++i) {
                const V2 a = v[i], b = v[(i + 1) % n];
                const V2 e = sub(b, a);
                const Real len = sqrtf(dot(e, e));
                if (len == 0.0) {
                    continue;
                }
                m = real_min(m, orient(a, b, p) / len);
            }
            return m;
        }

        // --- unified/locate.cpp: EntryLocator::find ---
        __device__ int locate(const Cell& S, Real entry_settle, int face, V2 st, V3 w) {
            const Face& fc = S.faces[face];
            const Real wn = dot(w, fc.m);
            if (wn == 0.0 || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y)) {
                return -1;
            }
            const bool leaving = wn > 0.0;
            const int nu = fc.nu, nv = fc.nv;
            const int iu = interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
            const int iv = interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
            const int cell = fc.cell_first + iu + nu * iv;
            int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
            Real best = -REAL_INFINITY;
            for (int k = S.cell_start[cell]; k < S.cell_start[cell + 1]; ++k) {
                const int pid = S.cell_pieces[k];
                const EntryPiece& ep = S.entry_pieces[pid];
                Real margin = -REAL_INFINITY;
                bool half = false;
                for (int q = ep.polygon_first; q < ep.polygon_first + ep.polygon_count; ++q) {
                    const V2* v = S.vertices + S.polygon_start[q];
                    const int n = S.polygon_start[q + 1] - S.polygon_start[q];
                    margin = real_max(margin, inside_margin(v, n, st));
                    half = half || holds_half_open(v, n, st);
                }
                if (margin >= 0.0) {
                    closed += 1;
                    found = pid;
                }
                if (half) {
                    open += 1;
                    open_piece = pid;
                }
                if (margin > best) {
                    best = margin;
                    best_piece = pid;
                }
            }
            int piece = -1;
            if (closed == 1) {
                piece = found;
            } else if (closed > 1 && open == 1) {
                piece = open_piece;
            } else if (best_piece >= 0 && best >= -entry_settle / (nu < nv ? nv : nu)) {
                piece = best_piece;
            }
            if (piece < 0) {
                return -1;
            }
            const int square = face_square_of(fc, w, S.K);
            const EntryPiece& ep = S.entry_pieces[piece];
            return (leaving ? ep.out_first : ep.in_first) + square;
        }

        // --- unified/geometry: FaceGeometry and ray_exit ---
        __device__ __forceinline__ V3 face_point(const Face& f, V2 st) {
            return add(add(f.origin, mul(st.x, f.eu)), mul(st.y, f.ev));
        }
        __device__ __forceinline__ V2 face_coords(const Face& f, V3 x) {
            const V3 r = sub(x, f.origin);
            return {dot(r, f.eu) / dot(f.eu, f.eu), dot(r, f.ev) / dot(f.ev, f.ev)};
        }

        struct RayExit {
            Real distance;
            int face;
            V2 st;
            V3 point;
        };

        __device__ bool ray_exit(const Cell& S, V3 o, V3 d, RayExit& out) {
            bool found = false;
            Real best = REAL_INFINITY;
            for (int f = 0; f < S.face_count; ++f) {
                const Face& face = S.faces[f];
                const V3 m = face.normal;
                const Real dn = dot(d, m);
                if (!(dn > 0.0)) {
                    continue;
                }
                const Real t = dot(sub(face.origin, o), m) / dn;
                if (t < best) {
                    best = t;
                    out.distance = t;
                    out.face = f;
                    found = true;
                }
            }
            if (found) {
                const Face& face = S.faces[out.face];
                out.point = add(o, mul(out.distance, d));
                out.st = face_coords(face, out.point);
            }
            return found;
        }

        // --- frontend/triangles/primitive.cpp ---
        __device__ bool ray_triangle(V3 o, V3 d, const Piece& p, Real& t) {
            const V3 e1 = sub(p.p1, p.p0), e2 = sub(p.p2, p.p0);
            const V3 h = cross(d, e2);
            const Real det = dot(e1, h);
            if (det == 0.0) {
                return false;
            }
            const Real inv = 1.0 / det;
            const V3 s = sub(o, p.p0);
            const Real u = dot(s, h) * inv;
            if (u < 0.0 || u > 1.0) {
                return false;
            }
            const V3 q = cross(s, e1);
            const Real v = dot(d, q) * inv;
            if (v < 0.0 || u + v > 1.0) {
                return false;
            }
            t = dot(e2, q) * inv;
            return t > 0.0;
        }

        __device__ bool point_in_triangle_2d(V2 q, V2 c0, V2 c1, V2 c2) {
            const Real area = cross(sub(c1, c0), sub(c2, c0));
            const Real sign = area > 0.0 ? 1.0 : -1.0;
            const V2 c[3] = {c0, c1, c2};
            for (int k = 0; k < 3; ++k) {
                const V2 a = c[k], b = c[(k + 1) % 3];
                if (sign * cross(sub(b, a), sub(q, a)) < 0.0) {
                    return false;
                }
            }
            return area != 0.0;
        }

        // --- frontend/triangles/piece_tree.cpp ---
        __device__ Real box_entry(V3 o, V3 inv, V3 lo, V3 hi) {
            Real t0 = -REAL_INFINITY;
            Real t1 = REAL_INFINITY;
            for (int a = 0; a < 3; ++a) {
                Real ta = (component(lo, a) - component(o, a)) * component(inv, a),
                     tb = (component(hi, a) - component(o, a)) * component(inv, a);
                if (isnan(ta) || isnan(tb)) {
                    continue;
                }
                if (ta > tb) {
                    const Real swap = ta;
                    ta = tb;
                    tb = swap;
                }
                t0 = real_max(t0, ta);
                t1 = real_min(t1, tb);
            }
            return (t0 <= t1 && t1 >= 0.0) ? t0 : REAL_INFINITY;
        }

        // PieceTree::nearest with no candidate (the builder's lines lend none).
        __device__ int nearest(const Cell& S, V3 o, V3 d, int skip_a, int skip_b, Real* t, Real t_lo) {
            if (S.node_count == 0) {
                return -1;
            }
            const V3 inv{Real(1.0 / d.x), Real(1.0 / d.y), Real(1.0 / d.z)};
            const Real bound = *t;
            int hit = -1;
            int stack[TREE_STACK];
            int top = 0;
            stack[top++] = 0;
            while (top > 0) {
                const Node n = S.nodes[stack[--top]];
                if (box_entry(o, inv, n.lo, n.hi) > real_min(*t, bound)) {
                    continue;
                }
                if (n.count == 0) {
                    stack[top++] = n.first;
                    stack[top++] = n.second;
                    continue;
                }
                for (int k = n.first; k < n.first + n.count; ++k) {
                    const int i = S.members[k];
                    const Piece& pc = S.pieces[i];
                    if (pc.plane == skip_a || pc.plane == skip_b) {
                        continue;
                    }
                    Real ti = bound;
                    if (!ray_triangle(o, d, pc, ti)) {
                        continue;
                    }
                    if (ti > t_lo && (ti < *t || (ti == *t && i < hit))) {
                        *t = ti;
                        hit = i;
                    }
                }
            }
            return hit;
        }

        // --- frontend/triangles/region_content.cpp ---
        enum class Kind { SURFACE, EXIT, ABSORBED };

        struct Meeting {
            Kind kind;
            Real distance;
            int piece;
            bool back;
            int face;
            V2 st;
            V3 point;
        };

        __device__ __forceinline__ Meeting absorbed(Real distance) {
            Meeting m{};
            m.kind = Kind::ABSORBED;
            m.distance = distance;
            m.piece = -1;
            m.face = -1;
            return m;
        }

        __device__ Meeting march(const Cell& S, V3 o, V3 d, int skip_plane) {
            RayExit ex;
            if (!ray_exit(S, o, d, ex)) {
                return absorbed(0.0);
            }
            const Real to_exit = real_max(Real(0.0), ex.distance);
            Real best = to_exit;
            const Real past = 0.0;
            const int hit = nearest(S, o, d, skip_plane, -1, &best, past);
            if (hit >= 0) {
                const Piece& pc = S.pieces[hit];
                const bool back = dot(d, pc.m) > 0.0;
                if (back && !(pc.flags & TWO_SIDED)) {
                    return absorbed(best);
                }
                Meeting m{};
                m.kind = Kind::SURFACE;
                m.distance = best;
                m.piece = hit;
                m.back = back;
                m.face = -1;
                m.point = add(o, mul(best, d));
                return m;
            }
            // At the exit, a surface lying in that face is met from behind.
            for (int k = S.in_face_start[ex.face]; k < S.in_face_start[ex.face + 1]; ++k) {
                const int i = S.in_face[k];
                const Piece& pc = S.pieces[i];
                if (pc.flags & BACK_ACROSS) {
                    continue;
                }
                if (point_in_triangle_2d(ex.st, pc.s0, pc.s1, pc.s2)) {
                    if (!(pc.flags & TWO_SIDED)) {
                        return absorbed(to_exit);
                    }
                    Meeting m{};
                    m.kind = Kind::SURFACE;
                    m.distance = to_exit;
                    m.piece = i;
                    m.back = true;
                    m.face = ex.face;
                    m.st = ex.st;
                    m.point = ex.point;
                    return m;
                }
            }
            Meeting m{};
            m.kind = Kind::EXIT;
            m.distance = to_exit;
            m.piece = -1;
            m.face = ex.face;
            m.st = ex.st;
            m.point = ex.point;
            return m;
        }

        __device__ Meeting enter(const Cell& S, int face, V2 st, V3 d) {
            const V3 q = face_point(S.faces[face], st);
            for (int k = S.in_face_start[face]; k < S.in_face_start[face + 1]; ++k) {
                const int i = S.in_face[k];
                const Piece& pc = S.pieces[i];
                if (point_in_triangle_2d(st, pc.s0, pc.s1, pc.s2)) {
                    Meeting m{};
                    m.kind = Kind::SURFACE;
                    m.distance = 0.0;
                    m.piece = i;
                    m.back = false;
                    m.face = face;
                    m.st = st;
                    m.point = q;
                    return m;
                }
            }
            return march(S, q, d, -1);
        }

        __device__ Meeting leave(const Cell& S, int piece, V3 from, V3 d) {
            const Piece& pc = S.pieces[piece];
            if (pc.face >= 0) {
                const Face& fg = S.faces[pc.face];
                if (dot(d, fg.normal) > 0.0) {
                    Meeting m{};
                    m.kind = Kind::EXIT;
                    m.distance = 0.0;
                    m.piece = -1;
                    m.face = pc.face;
                    m.st = face_coords(fg, from);
                    m.point = from;
                    return m;
                }
                return (pc.flags & TWO_SIDED) ? march(S, from, d, pc.plane) : absorbed(0.0);
            }
            return march(S, from, d, pc.plane);
        }

        // --- frontend/common/triangle_barycentric.hpp ---
        __device__ V2 triangle_barycentric(V3 p0, V3 p1, V3 p2, V3 x) {
            const V3 e1 = sub(p1, p0), e2 = sub(p2, p0), r = sub(x, p0);
            const V3 n = cross(e1, e2);
            const Real nn = dot(n, n), d11 = dot(e1, e1), d22 = dot(e2, e2);
            const Real eps = REAL_EPSILON;
            if (nn > 36.0 * eps * eps * d11 * d22) {
                return {dot(cross(r, e2), n) / nn, dot(cross(e1, r), n) / nn};
            }
            if (d11 >= d22) {
                if (!(d11 > 0.0)) {
                    return {0.0, 0.0};
                }
                const Real t = dot(r, e1) / d11, lambda = dot(e2, e1) / d11, s = 1.0 / (1.0 + lambda * lambda);
                return {t * s, lambda * t * s};
            }
            const Real t = dot(r, e2) / d22, lambda = dot(e1, e2) / d22, s = 1.0 / (1.0 + lambda * lambda);
            return {lambda * t * s, t * s};
        }

        // --- core/vec.hpp, core/frame.hpp, material/shading.cpp ---
        struct Frame {
            V3 t1, t2, m;
        };
        __device__ __forceinline__ V3 normalize(V3 a) {
            return mul(1.0 / length(a), a);
        }
        __device__ __forceinline__ V3 square_direction(const Frame& f, V2 s) {
            return square_direction(f.t1, f.t2, f.m, s);
        }
        // gltf.hpp: side_frame.
        __device__ __forceinline__ Frame side_frame(const Frame& front, bool back) {
            return back ? Frame{front.t1, mul(-1.0, front.t2), mul(-1.0, front.m)} : front;
        }
        __device__ Frame frame_about_normal(V3 n) {
            const V3 helper = fabsf(n.x) < 0.5 ? V3{1.0, 0.0, 0.0} : V3{0.0, 1.0, 0.0};
            const V3 t1 = normalize(cross(helper, n));
            return {t1, cross(n, t1), n};
        }
        __device__ V3 raised_normal(const Run& R, V3 n_g, V3 n, V3 wo) {
            const Real iz = dot(wo, n_g);
            const Real t = real_min(R.raise_fraction * iz, R.raise_height);
            const V3 r = sub(mul(2.0 * dot(n, wo), n), wo);
            if (dot(r, n_g) >= t) {
                return n;
            }
            const V3 across = sub(n, mul(dot(n, n_g), n_g));
            const Real len = length(across);
            if (!(len > 0.0)) {
                return n;
            }
            const V3 x = mul(1.0 / len, across);
            const Real ix = dot(wo, x);
            const Real a = ix * ix + iz * iz, b = 2.0 * (a + iz * t), c = (iz + t) * (iz + t);
            const Real root = sqrtf(real_max(Real(0.0), static_cast<Real>(b * b - 4.0 * a * c)));
            const Real nz2 = ix >= 0.0 ? (b - root) / (4.0 * a) : (b + root) / (4.0 * a);
            const Real nz = sqrtf(real_max(Real(0.0), nz2));
            const Real nx = sqrtf(real_max(Real(0.0), static_cast<Real>(1.0 - nz2)));
            return normalize(add(mul(nx, x), mul(nz, n_g)));
        }
        // shading_normals: `diffuse` (glossy = false) or `glossy`.
        __device__ V3 shading_normal(const Run& R, V3 n_g, V3 n_s, V3 wo, bool glossy) {
            V3 n = dot(n_s, n_g) < 0.0 ? mul(-1.0, n_s) : n_s;
            const Real bend = R.bend_cosine;
            const Real cos_o = dot(wo, n);
            if (cos_o < 0.0) {
                const V3 q = normalize(sub(n, mul(cos_o, wo)));
                n = normalize(add(mul(bend, wo), mul(sqrt(1.0 - bend * bend), q)));
            }
            return glossy ? raised_normal(R, n_g, n, wo) : n;
        }
        __device__ __forceinline__ bool same_side(V3 n_g, V3 n_lobe, V3 w) {
            return (dot(w, n_g) > 0.0) == (dot(w, n_lobe) > 0.0);
        }

        // --- material/dielectric.cpp ---
        __device__ Real fresnel_dielectric(Real cos_i, Real n_i, Real n_t) {
            const Real sin_t2 = (1.0 - cos_i * cos_i) * (n_i * n_i) / (n_t * n_t);
            if (sin_t2 > 1.0) {
                return 1.0;
            }
            const Real cos_t = sqrt(1.0 - sin_t2);
            const Real rs = (n_i * cos_i - n_t * cos_t) / (n_i * cos_i + n_t * cos_t);
            const Real rp = (n_t * cos_i - n_i * cos_t) / (n_t * cos_i + n_i * cos_t);
            return 0.5 * (rs * rs + rp * rp);
        }
        struct Interface {
            Real fresnel;
            bool total;
            V3 reflected, refracted;
        };
        __device__ Interface dielectric_interface(V3 d, V3 n, Real n_i, Real n_t) {
            Interface out{1.0, false, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
            const Real cos_i = -dot(d, n);
            out.reflected = add(d, mul(2.0 * cos_i, n));
            const Real eta = n_t / n_i;
            const Real sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta);
            if (sin_t2 > 1.0) {
                out.total = true;
                out.fresnel = 1.0;
                return out;
            }
            const Real cos_t = sqrt(1.0 - sin_t2);
            out.fresnel = fresnel_dielectric(cos_i, n_i, n_t);
            out.refracted = normalize(add(mul(1.0 / eta, d), mul(cos_i / eta - cos_t, n)));
            return out;
        }
        // Beer-Lambert's exp(-sigma l) a channel (see the head of the file for exp).
        __device__ V3 volume_factor(const Material& m, Real length) {
            return {real_exp(-m.attenuation.x * length), real_exp(-m.attenuation.y * length),
                    real_exp(-m.attenuation.z * length)};
        }
        // refraction_weight for a line that carries flux (the builder's lines carry light, never radiance).
        __device__ V3 refraction_weight(const Material& m) {
            const Real k = 1.0;
            return {k * sqrtf(m.rho.x), k * sqrtf(m.rho.y), k * sqrtf(m.rho.z)};
        }

        // --- frontend/triangles/surface_event.cpp: the handle, met_surface, own_line, surface_line ---
        __device__ __forceinline__ Real quantised_barycentric(Real b) {
            const Real clamped = b < Real(-1.0) ? Real(-1.0) : (Real(2.0) < b ? Real(2.0) : b);
            const std::uint64_t q = static_cast<std::uint64_t>(llround((clamped + 1.0) / 3.0 * FIXED_ONE));
            return static_cast<Real>(q) / FIXED_ONE * 3.0 - 1.0;
        }
        // A component of the arrival on 32 bits and back (quantise, dequantise).
        __device__ __forceinline__ Real quantised_component(Real x) {
            const Real clamped = x < Real(-1.0) ? Real(-1.0) : (Real(1.0) < x ? Real(1.0) : x);
            const std::uint64_t q = static_cast<std::uint64_t>(llround((clamped + 1.0) * 0.5 * FIXED_ONE));
            return static_cast<Real>(q) / FIXED_ONE * 2.0 - 1.0;
        }

        // The surface an event met (MetSurface) as the device reads it.
        struct Met {
            const Material* material;
            V3 point, along;
            Frame front, side, law;
            Real cover, inside_length;
            bool back, shaded;
        };

        // met_surface of the handle pack_surface makes of a meeting at `point` of `piece` on side `back`, the
        // line having arrived along `along` after `distance` (a smooth dielectric's inside length).
        __device__ Met met_surface(const Run& R, const Cell& S, int piece, bool back, V3 point, V3 along,
                                   Real distance) {
            const Piece& pc = S.pieces[piece];
            Met s;
            s.material = &S.materials[pc.material];
            s.back = back;
            V2 b = triangle_barycentric(pc.p0, pc.p1, pc.p2, point);
            if (pc.flags & TWO_SIDED) {
                b = {quantised_barycentric(b.x), quantised_barycentric(b.y)};
                s.inside_length = distance;
            } else {
                s.inside_length = 0.0;
            }
            s.point = add(add(pc.p0, mul(b.x, sub(pc.p1, pc.p0))), mul(b.y, sub(pc.p2, pc.p0)));
            s.front = {pc.t1, pc.t2, pc.m};
            s.side = side_frame(s.front, back);
            const int kind = s.material->kind;
            // The arrival, read back from its two quantised components in the triangle's plane (a Lambert surface
            // with no shading normal does not read it).
            if (kind != LAMBERT || pc.shade >= 0) {
                const Real a = quantised_component(dot(along, pc.t1)), c = quantised_component(dot(along, pc.t2));
                const Real z = sqrtf(real_max(Real(0.0), static_cast<Real>(1.0 - a * a - c * c)));
                s.along = add(add(mul(a, pc.t1), mul(c, pc.t2)), mul(back ? z : -z, pc.m));
            }
            const bool dead = back && !(pc.flags & TRIANGLE_TWO_SIDED) && kind != GLASS;
            s.cover = dead ? 0.0 : 1.0;
            s.law = s.side;
            s.shaded = false;
            if (pc.shade >= 0) {
                // shading_normal_at: the vertex normals interpolated at the point's barycentrics in the scene's
                // triangle.
                const Shade& t = S.shades[pc.shade];
                const V2 bt = triangle_barycentric(t.p0, t.p1, t.p2, add(s.point, S.origin));
                const Real w0 = 1.0 - bt.x - bt.y;
                const V3 n = normalize(add(add(mul(w0, t.n0), mul(bt.x, t.n1)), mul(bt.y, t.n2)));
                if (n.x != pc.m.x || n.y != pc.m.y || n.z != pc.m.z) {
                    s.shaded = true;
                    s.law = frame_about_normal(shading_normal(R, s.side.m, n, mul(-1.0, s.along), kind != LAMBERT));
                }
            }
            return s;
        }

        struct Draw {
            V3 origin, direction, weight;
        };

        // The event's line i (i < lines a ray line, i = lines the field-law line) by the square point u:
        // own_line and surface_line for a surface with no texture, coat or coverage.
        __device__ Draw surface_line(const Met& s, int i, int lines, V2 u) {
            Draw d;
            d.origin = s.point;
            d.direction = {0.0, 0.0, 0.0};
            d.weight = {0.0, 0.0, 0.0};
            const Material& m = *s.material;
            const V3 n = s.law.m;
            const int line = i == lines ? (m.kind == LAMBERT ? 0 : m.kind == MIRROR ? 1 : 2) : i;
            if (m.kind == LAMBERT) {
                d.direction = s.shaded ? square_direction(s.law, u) : square_direction(side_frame(s.front, s.back), u);
                d.weight = m.rho;
            } else if (m.kind == MIRROR) {
                if (line == 0) {
                    d.direction = sub(s.along, mul(2.0 * dot(s.along, n), n));
                    d.weight = m.rho;
                } else {
                    // The field-law line: the cosine draw with weight 0 (its direction is not read).
                    return d;
                }
            } else {
                if (line == 2) {
                    return d;
                }
                const bool inside = s.back;
                const Real ior = m.ior;
                const Interface di = dielectric_interface(s.along, n, inside ? ior : 1.0, inside ? 1.0 : ior);
                const V3 volume = inside ? volume_factor(m, s.inside_length) : V3{1.0, 1.0, 1.0};
                if (line == 0) {
                    d.direction = di.reflected;
                    d.weight = mul(di.fresnel, volume);
                } else {
                    d.direction = di.total ? di.reflected : di.refracted;
                    if (!di.total) {
                        d.weight = times(mul(1.0 - di.fresnel, refraction_weight(m)), volume);
                    }
                }
            }
            Real scale = s.cover;
            if (s.shaded && !same_side(s.side.m, s.law.m, d.direction)) {
                scale = 0.0;
            }
            d.weight = mul(scale, d.weight);
            return d;
        }

        // The ray lines of an event (event_lines): a Lambert surface none, a mirror one, a smooth dielectric two.
        __device__ __forceinline__ int event_lines(int kind) {
            return kind == LAMBERT ? 0 : kind == MIRROR ? 1 : 2;
        }

        // --- unified/build_field.cpp: walk ---
        // The walk of in-entry e's lines with a stack of `room` pending lines; false (and nothing more written)
        // where a line's children outgrow it.
        __device__ __forceinline__ bool walk_entry(const Run& R, int e, Pending* stack, int room) {
            const Cell& S = R.cells[R.cell_of_entry[e]];
            Ledger L{};
            int exits = 0;
            V3 landed{0.0, 0.0, 0.0};
            Pending children[MAX_CHILDREN];
            for (int li = R.line_start[e]; li < R.line_start[e + 1]; ++li) {
                const StartLine start = R.lines[li];
                const V3 start_weight{start.weight, start.weight, start.weight};
                const Real floor = R.cut_weight * largest(start_weight);
                int top = 0;
                Pending first{};
                first.origin = start.origin;
                first.direction = start.direction;
                first.weight = start_weight;
                first.st = start.st;
                first.key = start.key;
                first.face = start.face;
                first.piece = -1;
                first.events = 0;
                first.chain = 0;
                first.enter = true;
                stack[top++] = first;
                while (top > 0) {
                    const Pending cur = stack[--top];
                    const Meeting m = cur.enter ? enter(S, cur.face, cur.st, cur.direction)
                                                : leave(S, cur.piece, cur.origin, cur.direction);
                    ++L.answers;
                    if (m.kind == Kind::EXIT) {
                        // PASS: the weight the line carries leaves by the face, a line inside a smooth dielectric
                        // (one that left its surface toward the back) taking the body's volume on its way.
                        V3 weight = cur.weight;
                        if (!cur.enter) {
                            const Piece& left = S.pieces[cur.piece];
                            const Material& body = S.materials[left.material];
                            if (body.kind == GLASS && dot(cur.direction, left.m) < 0.0) {
                                weight = times(weight, volume_factor(body, m.distance));
                            }
                        }
                        const int out = locate(S, R.entry_settle, m.face, m.st, cur.direction);
                        if (out < 0) {
                            L.lost = add(L.lost, weight);
                        } else {
                            const unsigned long long slot = atomicAdd(R.exit_count, 1ULL);
                            if (slot < R.exit_capacity) {
                                Exit x;
                                x.direction = cur.direction;
                                x.weight = weight;
                                x.st = m.st;
                                x.start = largest(start_weight);
                                x.reach = length(sub(m.point, start.origin));
                                x.key = cur.key;
                                x.entry = e;
                                x.seq = exits;
                                x.out = out;
                                x.face = m.face;
                                x.field_law = cur.mixed ? 1 : 0;
                                x.tier = R.tier;
                                R.exits[slot] = x;
                            }
                            ++exits;
                            landed = add(landed, weight);
                        }
                        L.absorbed = add(L.absorbed, sub(cur.weight, weight));
                        continue;
                    }
                    if (m.kind == Kind::ABSORBED) {
                        L.absorbed = add(L.absorbed, cur.weight);
                        continue;
                    }
                    const Piece& met = S.pieces[m.piece];
                    const int kind = S.materials[met.material].kind;
                    // The chain of a smooth dielectric's consecutive events: past its budget the line ends, its
                    // weight unresolved.
                    int chain = 0;
                    if (kind == GLASS) {
                        const int before = cur.enter ? 0 : cur.chain;
                        if (before >= R.chain_budget) {
                            const V3 unresolved = cur.weight;
                            if (unresolved.x > 0.0 || unresolved.y > 0.0 || unresolved.z > 0.0) {
                                L.unresolved = add(L.unresolved, unresolved);
                                L.absorbed = add(L.absorbed, sub(cur.weight, unresolved));
                            } else {
                                L.absorbed = add(L.absorbed, cur.weight);
                            }
                            continue;
                        }
                        chain = before + 1;
                    }
                    // EVENT: the surface's ray lines and its field-law line (i = lines).
                    ++L.events;
                    const Met s = met_surface(R, S, m.piece, m.back, m.point, cur.direction, m.distance);
                    const int lines = event_lines(kind);
                    int count = 0;
                    const std::uint64_t ev = static_cast<std::uint64_t>(cur.events);
                    for (int i = 0; i <= lines; ++i) {
                        const std::uint64_t key = mix64(cur.key ^ (ev << 20) ^ static_cast<std::uint64_t>(i));
                        ++L.draws;
                        const Draw d = surface_line(s, i, lines,
                                                    {keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_U),
                                                     keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_V)});
                        const V3 w = times(cur.weight, d.weight);
                        if (!(largest(w) > 0.0)) {
                            continue;
                        }
                        Pending next{};
                        next.origin = d.origin;
                        next.direction = d.direction;
                        next.weight = w;
                        next.key = key;
                        next.face = -1;
                        next.piece = m.piece;
                        next.back = m.back;
                        next.enter = false;
                        next.events = cur.events + 1;
                        next.chain = chain;
                        next.mixed = cur.mixed || i == lines;
                        children[count++] = next;
                    }
                    if (count > 1) {
                        if (cur.one_line) {
                            Real sum = 0.0;
                            for (int k = 0; k < count; ++k) {
                                sum += largest(children[k].weight);
                            }
                            Real u = sum * keyed_uniform(mix64(cur.key ^ (ev << 20)), 0, 0, PURPOSE_ONE_LINE);
                            int k = 0;
                            for (; k + 1 < count; ++k) {
                                if (u < largest(children[k].weight)) {
                                    break;
                                }
                                u -= largest(children[k].weight);
                            }
                            Pending one = children[k];
                            one.weight = mul(sum / largest(one.weight), one.weight);
                            one.one_line = true;
                            children[0] = one;
                            count = 1;
                        } else {
                            int heaviest = 0;
                            for (int k = 1; k < count; ++k) {
                                if (largest(children[k].weight) > largest(children[heaviest].weight)) {
                                    heaviest = k;
                                }
                            }
                            for (int k = 0; k < count; ++k) {
                                children[k].one_line = k != heaviest;
                            }
                        }
                    }
                    V3 carried{0.0, 0.0, 0.0};
                    for (int k = 0; k < count; ++k) {
                        const Pending& c = children[k];
                        carried = add(carried, c.weight);
                        if (largest(c.weight) <= floor || c.events >= R.max_events) {
                            L.cut = add(L.cut, c.weight);
                            continue;
                        }
                        if (top == room) {
                            return false;
                        }
                        stack[top++] = c;
                    }
                    L.absorbed = add(L.absorbed, sub(cur.weight, carried));
                }
                R.exits_after[li] = exits;
                R.landed_after[li] = landed;
            }
            L.exits = exits;
            R.ledgers[e] = L;
            return true;
        }

        // The first walk: every in-entry, a thread's own stack.
        __global__ void walk_entries(Run R) {
            const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (e >= R.entries) {
                return;
            }
            Pending stack[LOCAL_PENDING];
            if (!walk_entry(R, e, stack, LOCAL_PENDING)) {
                R.overflow[atomicAdd(R.overflowed, 1U)] = e;
            }
        }

        // A later walk: the listed in-entries again, each with `room` pending lines of the run's stacks.
        __global__ void walk_entries_again(Run R) {
            const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (k >= R.walked) {
                return;
            }
            const int e = R.list[k];
            if (!walk_entry(R, e, R.stacks + static_cast<std::size_t>(k) * static_cast<std::size_t>(R.room), R.room)) {
                R.overflow[atomicAdd(R.overflowed, 1U)] = e;
            }
        }

    }  // namespace

    constexpr int BLOCK = 128;

    Facts facts() {
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, device);
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, walk_entries);
        int blocks = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, walk_entries, BLOCK, 0);
        return {p.multiProcessorCount,
                p.maxThreadsPerMultiProcessor,
                p.regsPerMultiprocessor,
                p.warpSize,
                BLOCK,
                blocks,
                a.numRegs,
                static_cast<long>(a.localSizeBytes)};
    }

    void load_walks() {
        cudaFuncAttributes attributes;
        cudaFuncGetAttributes(&attributes, walk_entries);
        cudaFuncGetAttributes(&attributes, walk_entries_again);
    }

    void launch_walks(const Run& run, void* stream) {
        constexpr int threads = BLOCK;
        const int n = run.tier == 0 ? run.entries : run.walked;
        const int blocks = (n + threads - 1) / threads;
        if (blocks == 0) {
            return;
        }
        if (run.tier == 0) {
            walk_entries<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(run);
        } else {
            walk_entries_again<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(run);
        }
    }

}  // namespace bolt::device_walk
