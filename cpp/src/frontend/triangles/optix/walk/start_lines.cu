// The starting lines on the device: build_field.cpp's entry_lines, stratum_point, triangle_map and squares.hpp's
// face_square_direction, one thread an in-entry, each operation as the host writes it and in its order (no fused
// multiply-adds: --fmad=false; a double constant's product rounded to a Real where the host's is).
#include "start_lines.hpp"

#include <cmath>

namespace bolt::device_walk {

    namespace {

        constexpr int THREADS = 256;
        // build_field.cpp's purposes of the jitter's numbers.
        constexpr std::uint64_t PURPOSE_POSITION_U = 11, PURPOSE_POSITION_V = 12;
        constexpr std::uint64_t PURPOSE_SQUARE_U = 13, PURPOSE_SQUARE_V = 14;
        constexpr Real PI_REAL = 3.14159265358979323846;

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
            constexpr int bits = 24;
            static_assert(sizeof(Real) == 4, "the device draws in single precision");
            constexpr Real scale = Real(1) / static_cast<Real>(std::uint64_t(1) << bits);
            return static_cast<Real>(h >> (64 - bits)) * scale;
        }

        __device__ __forceinline__ V2 add(V2 a, V2 b) {
            return {a.x + b.x, a.y + b.y};
        }
        __device__ __forceinline__ V2 sub(V2 a, V2 b) {
            return {a.x - b.x, a.y - b.y};
        }
        __device__ __forceinline__ V2 mul(Real s, V2 a) {
            return {s * a.x, s * a.y};
        }
        __device__ __forceinline__ V3 add(V3 a, V3 b) {
            return {a.x + b.x, a.y + b.y, a.z + b.z};
        }
        __device__ __forceinline__ V3 mul(Real s, V3 a) {
            return {s * a.x, s * a.y, s * a.z};
        }

        // The host's std::cos and std::sin of a single-precision Real, as the GNU C library (2.28 on) computes them:
        // below pi/4 a polynomial in double precision, else the argument reduced by pi/2 in double precision first
        // and the quadrant's polynomial; the double's value rounded once. The same numbers in the same order give the
        // host's value bit for bit (checked against the host's for every float of [-pi/4, 3 pi/4], square_to_disc's
        // angles); the double's cos rounded differs from it in about 1.3% of them.
        struct SinCosTable {
            double sign[4], hpi_inv, hpi, c0, c1, s1, c2, s2, c3, s3, c4;
        };
        __constant__ SinCosTable SIN_COS[2] = {{{1.0, -1.0, -1.0, 1.0},
                                                0x1.45f306dc9c883p+23,
                                                0x1.921fb54442d18p+0,
                                                0x1.0p+0,
                                                -0x1.ffffffd0c621cp-2,
                                                -0x1.555545995a603p-3,
                                                0x1.55553e1068f19p-5,
                                                0x1.1107605230bc4p-7,
                                                -0x1.6c087e89a359dp-10,
                                                -0x1.994eb3774cf24p-13,
                                                0x1.99343027bf8c3p-16},
                                               {{1.0, -1.0, -1.0, 1.0},
                                                0x1.45f306dc9c883p+23,
                                                0x1.921fb54442d18p+0,
                                                -0x1.0p+0,
                                                0x1.ffffffd0c621cp-2,
                                                -0x1.555545995a603p-3,
                                                -0x1.55553e1068f19p-5,
                                                0x1.1107605230bc4p-7,
                                                0x1.6c087e89a359dp-10,
                                                -0x1.994eb3774cf24p-13,
                                                -0x1.99343027bf8c3p-16}};

        // The polynomial of the sine (n even) or the cosine (n odd) of the reduced x (x2 = x^2).
        __device__ Real sin_cos_poly(double x, double x2, const SinCosTable& p, int n) {
            if ((n & 1) == 0) {
                const double x3 = x * x2;
                const double s1 = p.s2 + x2 * p.s3;
                const double x7 = x3 * x2;
                const double s = x + x3 * p.s1;
                return static_cast<Real>(s + x7 * s1);
            }
            const double x4 = x2 * x2;
            const double c2 = p.c3 + x2 * p.c4;
            const double c1 = p.c0 + x2 * p.c1;
            const double x6 = x4 * x2;
            const double c = c1 + x4 * p.c2;
            return static_cast<Real>(c + x6 * c2);
        }

        // The top 12 bits of a float's magnitude.
        __device__ __forceinline__ unsigned int top12(Real y) {
            return (__float_as_uint(y) >> 20) & 0x7ffU;
        }

        // cosine: 1, sine: 0. For |y| < 120 (square_to_disc's angles lie in [-pi/4, 3 pi/4]).
        __device__ Real host_sin_cos(Real y, int cosine) {
            double x = y;
            if (top12(y) < top12(0x1.921FB6p-1F)) {
                if (top12(y) < top12(0x1p-12F)) {
                    return cosine ? Real(1.0) : y;
                }
                return sin_cos_poly(x, x * x, SIN_COS[0], cosine);
            }
            const double r = x * SIN_COS[0].hpi_inv;
            const int n = (static_cast<int>(r) + 0x800000) >> 24;
            x = x - n * SIN_COS[0].hpi;
            const double s = SIN_COS[0].sign[n & 3];
            const SinCosTable& p = SIN_COS[(n & 2) ? 1 : 0];
            return sin_cos_poly(x * s, x * x, p, cosine ? (n ^ 1) : n);
        }

        // squares.hpp: square_to_disc and face_square_direction (into the cell).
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
            return {r * host_sin_cos(phi, 1), r * host_sin_cos(phi, 0)};
        }

        __device__ V3 square_direction_in(const LineFace& f, V2 s) {
            const V2 d = square_to_disc(s);
            const Real q = 1.0 - d.x * d.x - d.y * d.y;
            const Real z = sqrtf(q < Real(0.0) ? Real(0.0) : q);
            return add(add(mul(d.x, f.t1), mul(d.y, f.t2)), mul(-z, f.m));
        }

        // build_field.cpp: triangle_map and stratum_point.
        __device__ V2 triangle_map(V2 a, V2 b, V2 c, Real u, Real v) {
            const Real su = sqrtf(u);
            return add(add(mul(static_cast<Real>(1.0 - su), a), mul(static_cast<Real>(su * (1.0 - v)), b)),
                       mul(su * v, c));
        }

        __device__ V2 stratum_point(const LineStratum& t, const LineFan* fan, int fan_count, std::uint64_t stream,
                                    std::uint64_t ray) {
            const Real ju = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_U);
            const Real jv = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_V);
            if (t.k > 0) {
                return triangle_map(t.a, t.b, t.c, (t.x + ju) / t.k, (t.y + jv) / t.k);
            }
            const LineFan& last = fan[fan_count - 1];
            const Real total = last.before + last.area;
            const Real at = (t.s + ju) * (total / t.of);
            int i = 0;
            while (i + 1 < fan_count && at >= fan[i + 1].before) {
                ++i;
            }
            const LineFan& f = fan[i];
            const Real r = (at - f.before) / f.area;
            const Real above = Real(0.0) < r ? r : Real(0.0);
            const Real fraction = above < Real(1.0) ? above : Real(1.0);
            const V2 far = add(f.b, mul(fraction, sub(f.c, f.b)));
            return add(f.a, mul(sqrtf(jv), sub(far, f.a)));
        }

        __global__ void draw_lines(LineDraw d) {
            const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (t >= d.threads) {
                return;
            }
            int lo = 0, hi = d.piece_count;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                if (d.pieces[mid].thread_first <= t) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const LinePiece& pc = d.pieces[lo];
            const int k = t - pc.thread_first;
            const int K = pc.K, l_d = d.l_d;
            const std::uint64_t stream = mix64(pc.base ^ static_cast<std::uint64_t>(k));
            const LineFace& face = d.faces[pc.line_face];
            const LineFan* fan = d.fan + pc.fan_first;
            StartLine* out = d.lines + d.line_start[pc.in_first + k];
            std::uint64_t ray = 0;
            for (int i = 0; i < pc.strata_count; ++i) {
                const LineStratum wp = d.strata[pc.strata_first + i];
                for (int b = 0; b < l_d; ++b) {
                    for (int a = 0; a < l_d; ++a, ++ray) {
                        const V2 s{(k % K + (a + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_U)) / l_d) / K,
                                   (k / K + (b + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_V)) / l_d) / K};
                        StartLine line;
                        line.face = pc.face;
                        line.st = stratum_point(wp, fan, pc.fan_count, stream, ray);
                        line.origin = add(add(face.origin, mul(line.st.x, face.eu)), mul(line.st.y, face.ev));
                        line.direction = square_direction_in(face, s);
                        line.weight = wp.each;
                        line.key = mix64(stream ^ ray);
                        *out++ = line;
                    }
                }
            }
        }

    }  // namespace

    void draw_start_lines(const LineDraw& d, cudaStream_t stream) {
        if (d.threads > 0) {
            draw_lines<<<(d.threads + THREADS - 1) / THREADS, THREADS, 0, stream>>>(d);
        }
    }

}  // namespace bolt::device_walk
