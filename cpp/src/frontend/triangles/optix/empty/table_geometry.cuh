// The geometry the table's kernels share (private to frontend/triangles/optix): the host's vectors, direction squares
// (core/squares.hpp), polygons (geometry/polygon.cpp) and nodes' rectangles (backend/empty/table.cpp, RectMeasure) on
// the device, operation by operation.
#pragma once
#include "table_arrays.hpp"

namespace bolt::device_table {

    namespace {

        constexpr Real PI = 3.14159265358979323846;
        constexpr int THREADS = 128;

        __device__ __forceinline__ V2 operator+(V2 a, V2 b) {
            return {a.x + b.x, a.y + b.y};
        }
        __device__ __forceinline__ V2 operator-(V2 a, V2 b) {
            return {a.x - b.x, a.y - b.y};
        }
        __device__ __forceinline__ V2 operator*(Real s, V2 a) {
            return {s * a.x, s * a.y};
        }
        __device__ __forceinline__ Real dot(V2 a, V2 b) {
            return a.x * b.x + a.y * b.y;
        }
        __device__ __forceinline__ Real cross(V2 a, V2 b) {
            return a.x * b.y - a.y * b.x;
        }
        __device__ __forceinline__ V3 operator+(V3 a, V3 b) {
            return {a.x + b.x, a.y + b.y, a.z + b.z};
        }
        __device__ __forceinline__ V3 operator-(V3 a, V3 b) {
            return {a.x - b.x, a.y - b.y, a.z - b.z};
        }
        __device__ __forceinline__ V3 operator*(Real s, V3 a) {
            return {s * a.x, s * a.y, s * a.z};
        }
        __device__ __forceinline__ Real dot(V3 a, V3 b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }
        __device__ __forceinline__ V3 cross(V3 a, V3 b) {
            return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        }
        __device__ __forceinline__ Real length(V3 a) {
            return sqrt(dot(a, a));
        }
        __device__ __forceinline__ Real least(Real a, Real b) {
            return b < a ? b : a;
        }
        __device__ __forceinline__ Real most(Real a, Real b) {
            return a < b ? b : a;
        }
        __device__ __forceinline__ Real magnitude(Real a) {
            return a < 0 ? -a : a;
        }
        __device__ __forceinline__ int clamped(int v, int lo, int hi) {
            return v < lo ? lo : v > hi ? hi : v;
        }
        __device__ __forceinline__ int interval_of(Real t, int n) {
            return clamped(static_cast<int>(floor(t * n)), 0, n - 1);
        }

        __device__ V2 square_to_disc(V2 s) {
            const Real a = Real(2) * s.x - Real(1), b = Real(2) * s.y - Real(1);
            if (a == 0 && b == 0) {
                return {0, 0};
            }
            Real r, phi;
            if (magnitude(a) > magnitude(b)) {
                r = a;
                phi = (PI / Real(4)) * (b / a);
            } else {
                r = b;
                phi = PI / Real(2) - (PI / Real(4)) * (a / b);
            }
            return {r * cos(phi), r * sin(phi)};
        }
        __device__ V2 disc_to_square(V2 d) {
            const Real r = sqrt(d.x * d.x + d.y * d.y);
            if (r == 0) {
                return {Real(0.5), Real(0.5)};
            }
            constexpr Real Q = PI / Real(4);
            Real phi = atan2(d.y, d.x);
            if (phi < -Q) {
                phi += Real(2) * PI;
            }
            Real a, b;
            if (phi < Q) {
                a = r;
                b = phi * a / Q;
            } else if (phi < Real(3) * PI / Real(4)) {
                b = r;
                a = -(phi - PI / Real(2)) * b / Q;
            } else if (phi < Real(5) * PI / Real(4)) {
                a = -r;
                b = (phi - PI) * a / Q;
            } else {
                b = -r;
                a = -(phi - Real(3) * PI / Real(2)) * b / Q;
            }
            return {Real(0.5) * (a + Real(1)), Real(0.5) * (b + Real(1))};
        }
        // The direction out of a face at the square point s (face_square_direction).
        __device__ V3 direction_out(const Face& f, V2 s) {
            const V2 d = square_to_disc(s);
            const Real z = sqrt(most(0, Real(1) - d.x * d.x - d.y * d.y));
            return d.x * f.t1 + d.y * f.t2 + z * f.m;
        }

        // A face's coordinates (PlaneCoords).
        __device__ __forceinline__ V2 coords(const Face& f, V3 x) {
            const V3 r = x - f.origin;
            return {dot(r, f.eu) / dot(f.eu, f.eu), dot(r, f.ev) / dot(f.ev, f.ev)};
        }
        __device__ __forceinline__ V3 point(const Face& f, V2 st) {
            return f.origin + st.x * f.eu + st.y * f.ev;
        }

        // The half-plane n . (p - q) >= 0 (HalfPlane), and that on the left of a -> b.
        struct HalfPlane {
            V2 n, q;
            __device__ __forceinline__ Real value(V2 p) const { return dot(n, p - q); }
        };
        __device__ __forceinline__ HalfPlane left_of(V2 a, V2 b) {
            const V2 e = b - a;
            return {{-e.y, e.x}, a};
        }

        __device__ Real signed_area(const V2* p, int n) {
            if (n < 3) {
                return 0;
            }
            Real s = 0;
            const V2 o = p[0];
            for (int i = 1; i + 1 < n; ++i) {
                s += cross(p[i] - o, p[i + 1] - o);
            }
            return Real(0.5) * s;
        }
        __device__ void bounds(const V2* p, int n, V2& lo, V2& hi) {
            lo = hi = p[0];
            for (int i = 1; i < n; ++i) {
                lo = {least(lo.x, p[i].x), least(lo.y, p[i].y)};
                hi = {most(hi.x, p[i].x), most(hi.y, p[i].y)};
            }
        }
        // geometry's tidy, in place: the number of vertices left (0 under 3).
        __device__ int tidy(V2* p, int n, Real merge) {
            if (n < 3) {
                return 0;
            }
            V2 lo, hi;
            bounds(p, n, lo, hi);
            const Real tol = merge * most(hi.x - lo.x, hi.y - lo.y);
            const auto close = [tol](V2 a, V2 b) { return magnitude(a.x - b.x) <= tol && magnitude(a.y - b.y) <= tol; };
            int m = 0;
            for (int i = 0; i < n; ++i) {
                if (m == 0 || !close(p[m - 1], p[i])) {
                    p[m++] = p[i];
                }
            }
            while (m > 1 && close(p[m - 1], p[0])) {
                --m;
            }
            return m < 3 ? 0 : m;
        }
        // geometry's clip: the part of `p` inside h (the other side of it with `flip`), tidied; `room` too small sets
        // *over.
        __device__ int clip(const V2* p, int n, const HalfPlane& h, bool flip, V2* out, int room, Real merge,
                            bool* over) {
            int m = 0;
            const HalfPlane k = flip ? HalfPlane{Real(-1) * h.n, h.q} : h;
            for (int i = 0; i < n; ++i) {
                const V2 a = p[i], b = p[i + 1 == n ? 0 : i + 1];
                const Real fa = k.value(a), fb = k.value(b);
                if (m + 2 > room) {
                    *over = true;
                    return 0;
                }
                if (fa >= 0) {
                    out[m++] = a;
                }
                if ((fa >= 0) != (fb >= 0)) {
                    const Real t = fa / (fa - fb);
                    out[m++] = a + t * (b - a);
                }
            }
            return tidy(out, m, merge);
        }
        // table.cpp's polygon_area_centroid.
        __device__ Real area_centroid(const V2* p, int n, V2 origin, V2* centroid) {
            Real twice = 0;
            V2 m{0, 0};
            for (int i = 0; i < n; ++i) {
                const V2 u = p[i] - origin, v = p[i + 1 == n ? 0 : i + 1] - origin;
                const Real cr = u.x * v.y - v.x * u.y;
                twice += cr;
                m = m + cr * (u + v);
            }
            if (twice == 0) {
                *centroid = p[0];
                return 0;
            }
            *centroid = (Real(1) / (Real(3) * twice)) * m + origin;
            return magnitude(Real(0.5) * twice);
        }

        struct Rect {
            Real x0, x1, y0, y1, share;
        };

        // table.cpp's RectMeasure: a rectangle of the square's coordinates within one quadrant of the disc's, cut by a
        // band of rho.
        struct RectMeasure {
            Real sa, sb, alo, ahi, blo, bhi, wa, wb, rmin, rmax;
            __device__ RectMeasure(Real x0, Real x1, Real y0, Real y1) {
                const Real a0 = 2 * x0 - 1, a1 = 2 * x1 - 1;
                const Real b0 = 2 * y0 - 1, b1 = 2 * y1 - 1;
                sa = a0 + a1 < 0 ? Real(-1) : Real(1);
                sb = b0 + b1 < 0 ? Real(-1) : Real(1);
                alo = least(magnitude(a0), magnitude(a1));
                ahi = most(magnitude(a0), magnitude(a1));
                blo = least(magnitude(b0), magnitude(b1));
                bhi = most(magnitude(b0), magnitude(b1));
                wa = ahi - alo;
                wb = bhi - blo;
                rmin = most(alo, blo);
                rmax = most(ahi, bhi);
            }
            __device__ static Real clampw(Real v, Real hi) { return least(most(v, 0), hi); }
            __device__ Real A(Real r) const { return clampw(r - alo, wa) * clampw(r - blo, wb); }
            __device__ Real mass(Real lo, Real hi) const { return A(hi) - A(lo); }
            __device__ Real to_x(Real v) const { return Real(0.5) * (sa * v + 1); }
            __device__ Real to_y(Real v) const { return Real(0.5) * (sb * v + 1); }
            // The part with rho in [lo, hi] as at most two rectangles, with their shares.
            __device__ int part(Real lo, Real hi, Rect* out) const {
                const Real m = mass(lo, hi);
                const Real A1 = alo + clampw(lo - alo, wa), A2 = alo + clampw(hi - alo, wa);
                const Real B1 = blo + clampw(lo - blo, wb), B2 = blo + clampw(hi - blo, wb);
                const Real s1 = (A2 - A1) * (B2 - blo), s2 = (A1 - alo) * (B2 - B1);
                int n = 0;
                if (s1 > 0) {
                    out[n++] = rect(A1, A2, blo, B2, s1 / m);
                }
                if (s2 > 0) {
                    out[n++] = rect(alo, A1, B1, B2, s2 / m);
                }
                return n;
            }
            __device__ Rect rect(Real ua, Real va, Real ub, Real vb, Real share) const {
                return {least(to_x(ua), to_x(va)), most(to_x(ua), to_x(va)), least(to_y(ub), to_y(vb)),
                        most(to_y(ub), to_y(vb)), share};
            }
            __device__ static Real F1(Real r) { return Real(0.5) * (r * sqrt(most(0, 1 - r * r)) + asin(least(1, r))); }
            __device__ static Real F2(Real r) {
                const Real u = most(0, 1 - r * r);
                return -u * sqrt(u) / Real(3);
            }
            // The mean d_n over the part with rho in [lo, hi].
            __device__ Real mean_dn(Real lo, Real hi) const {
                Real cuts[6] = {lo, hi, hi, hi, hi, hi};
                int n = 0;
                const auto insert = [&](Real e) {
                    int i = n++;
                    for (; i > 0 && cuts[i - 1] > e; --i) {
                        cuts[i] = cuts[i - 1];
                    }
                    cuts[i] = e;
                };
                insert(lo);
                insert(hi);
                const Real ends[4] = {alo, ahi, blo, bhi};
                for (int i = 0; i < 4; ++i) {
                    if (ends[i] > lo && ends[i] < hi) {
                        insert(ends[i]);
                    }
                }
                const auto line = [](Real mid, Real low, Real w, Real* a, Real* b) {
                    *a = mid <= low ? Real(0) : mid >= low + w ? w : -low;
                    *b = mid <= low || mid >= low + w ? Real(0) : Real(1);
                };
                Real sum = 0;
                for (int i = 0; i + 1 < n; ++i) {
                    const Real u = cuts[i], v = cuts[i + 1];
                    if (!(v > u)) {
                        continue;
                    }
                    const Real mid = Real(0.5) * (u + v);
                    const Real fa = mid > alo && mid < ahi ? Real(1) : Real(0);
                    const Real fb = mid > blo && mid < bhi ? Real(1) : Real(0);
                    Real a0, a1, b0, b1;
                    line(mid, alo, wa, &a0, &a1);
                    line(mid, blo, wb, &b0, &b1);
                    const Real alpha = fa * b0 + fb * a0, beta = fa * b1 + fb * a1;
                    sum += alpha * (F1(v) - F1(u)) + beta * (F2(v) - F2(u));
                }
                return sum / mass(lo, hi);
            }
        };

        // The half-plane where an affine function (value + grad . (st - at)) is at least 0; 1 everywhere, -1 nowhere.
        __device__ int positive(Real value, V2 grad, V2 at, HalfPlane* h) {
            const Real g2 = dot(grad, grad);
            if (g2 == 0) {
                return value > 0 ? 1 : -1;
            }
            *h = {grad, at - (value / g2) * grad};
            return 0;
        }

        // A place of an array of `room` taken with the others of `n`, or -1 (the buffer full, marked).
        __device__ __forceinline__ int take(int* counter, int n, int room, Counters* count, int full) {
            const int at = atomicAdd(counter, n);
            if (at + n > room) {
                atomicOr(&count->full, full);
                return -1;
            }
            return at;
        }

    }  // namespace

}  // namespace bolt::device_table
