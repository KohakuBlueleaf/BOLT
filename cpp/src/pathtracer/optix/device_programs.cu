// The device programs of the OptiX realisation of the reference tracer (docs/implementation.md 7, 11, 13, 2): the
// same estimator as pathtracer/control.cpp and pathtracer/estimator.hpp, in single precision, over the same scene, with
// the same keyed numbers. The nearest surface of a line comes from the hardware's traversal with an any-hit program
// that ignores the plane the line leaves (no ray offset, no epsilon); the surfaces of one plane at one point (the two
// depths of section 2) are resolved from the lists the host made.
//
// The design. The module is compiled in variants, each holding a set of features (below), and the host loads the
// smallest that holds the scene's. Two bodies of the raygen program exist:
//   - The lean body, for a module without the law, textures, sharp events, partial coverage and lamps (plane-mates may
//     be in): every line is one segment and every surface is Lambert, so a path is a straight-line loop, a thread's
//     state is plain locals (nothing is handed by reference), and what lives across a trace is a few registers.
//   - The general body, for the others: one segment of one line an iteration through ONE trace site (a walk line, the
//     connection to the emitter, the connection to a lamp are all iterations of the same loop), the path's state and
//     the event's connections in memory, touched once an event. It stays because the lanes of a warp must be at the
//     same trace site when lines differ in length: a body that follows each line in a loop of its own leaves most lanes
//     waiting for the longest line, and ran 1.1 to 3 times slower on the scenes with glass, mirrors and coverage.
// The launch: its threads (as many as the device holds at once) take (pixel, sample) work items from a counter,
// pixel-major, until none is left, so that a thread whose path ended early goes on and no sample waits for the slowest
// lane of its warp; a finished sample is added to its pixel's launch partials by atomic adds (single precision, as
// differences to the pixel's reference), and the host adds the partials of the launches with compensated sums
// (merge_partials.cu). What a variant does not use is not declared in it.
#include <optix.h>

#include "bolt/pathtracer/optix/device_scene.h"
#include "device_math.cuh"

using namespace bolt::optix_control;

extern "C" {
__constant__ LaunchParams params;
}

// The features this module holds. A scene that does not use a feature renders the same picture in a module without it
// (the code that never ran is gone); the host loads the smallest module that holds the scene's features.
//   LAW    surfaces with a law of their own: smooth-shaded normals, the rough laws, the clear coat
//   TEX    textures (base colour, normal map, coat and opacity textures)
//   SHARP  mirrors and smooth dielectrics: the chain of sharp events with its branches and stop
//   COVER  partial coverage (mask, blend): a line passes a surface by its coverage
//   LAMPS  the lamps with no geometry (point, spot, directional) and the sky
//   MATES  plane-mates: two surfaces in one plane that a line can meet
#ifdef BOLT_NO_LAW
[[maybe_unused]] constexpr bool F_LAW = false;
#else
[[maybe_unused]] constexpr bool F_LAW = true;
#endif
#ifdef BOLT_NO_TEX
[[maybe_unused]] constexpr bool F_TEX = false;
#else
[[maybe_unused]] constexpr bool F_TEX = true;
#endif
#ifdef BOLT_NO_SHARP
[[maybe_unused]] constexpr bool F_SHARP = false;
#else
[[maybe_unused]] constexpr bool F_SHARP = true;
#endif
#ifdef BOLT_NO_COVER
[[maybe_unused]] constexpr bool F_COVER = false;
#else
[[maybe_unused]] constexpr bool F_COVER = true;
#endif
#ifdef BOLT_NO_LAMPS
[[maybe_unused]] constexpr bool F_LAMPS = false;
#else
[[maybe_unused]] constexpr bool F_LAMPS = true;
#endif
#ifdef BOLT_NO_MATES
[[maybe_unused]] constexpr bool F_MATES = false;
#else
[[maybe_unused]] constexpr bool F_MATES = true;
#endif

// The lean body is used by a module with none of the features but plane-mates; what only the general body uses is not
// declared in it.
#if defined(BOLT_NO_LAW) && defined(BOLT_NO_TEX) && defined(BOLT_NO_SHARP) && defined(BOLT_NO_COVER) &&                \
    defined(BOLT_NO_LAMPS)
#define BOLT_LEAN_BODY 1
#endif

namespace {

    constexpr float INFINITE = 3.0e38f;

    // ---- the scene's data ---------------------------------------------------------------------------------------
    __device__ __forceinline__ float3 corner(int i, int k) {
        return f3(params.scene.corners[3 * i + k]);
    }
    __device__ __forceinline__ Frame3 frame_of(int i) {
        return {f3(params.scene.frames[3 * i + 1]), f3(params.scene.frames[3 * i + 2]), f3(params.scene.frames[3 * i])};
    }
    __device__ __forceinline__ float3 normal_m(int i) {
        return f3(params.scene.frames[3 * i]);
    }
    __device__ __forceinline__ bool two_sided(int i) {
        return (params.scene.flags[i] & 1) != 0;
    }
#ifndef BOLT_LEAN_BODY
    __device__ __forceinline__ bool smooth(int i) {
        return (params.scene.flags[i] & 2) != 0;
    }
#endif
    __device__ __forceinline__ const DevMaterial& material_of(int i) {
        return params.scene.materials[params.scene.material[i]];
    }
    __device__ __forceinline__ int plane_of(int i) {
        return params.scene.plane[i];
    }

    // The barycentric weights of the point x of triangle i (formula/formula_geometry.cpp's barycentric).
    __device__ float3 barycentric(int i, float3 x) {
        const float3 p0 = corner(i, 0), e1 = corner(i, 1) - p0, e2 = corner(i, 2) - p0, r = x - p0;
        // In the cross product's form: d11 d22 - d12^2 in single precision loses all its digits (it can be 0 or
        // negative) for a long thin triangle; |e1 x e2|^2 is that determinant without the cancellation.
        const float3 c = cross(e1, e2);
        const float det = dot(c, c);
        const float b1 = dot(cross(r, e2), c) / det, b2 = dot(cross(e1, r), c) / det;
        return make_float3(1.0f - b1 - b2, b1, b2);
    }

    __device__ __forceinline__ float2 uv_at(int i, float3 w) {
        const float2 a = params.scene.uvs[3 * i], b = params.scene.uvs[3 * i + 1], c = params.scene.uvs[3 * i + 2];
        return make_float2(w.x * a.x + w.y * b.x + w.z * c.x, w.x * a.y + w.y * b.y + w.z * c.y);
    }

    // The closed 2D test of the point x in triangle k (frontend/triangles/primitive.cpp's point_in_triangle_2d in the
    // triangle's own frame).
    // A cheap necessary condition for in_triangle: x within the triangle's bounding box, widened by far more than the
    // test's own rounding (the test is in the triangle's plane; the point lies in it to a rounding).
    __device__ __forceinline__ bool in_box(int k, float3 x) {
        const float4 lo = params.scene.tri_box[2 * k], hi = params.scene.tri_box[2 * k + 1];
        const float m = 1.0e-4f * (1.0f + fmaxf(fabsf(x.x), fmaxf(fabsf(x.y), fabsf(x.z))));
        return x.x >= lo.x - m && x.x <= hi.x + m && x.y >= lo.y - m && x.y <= hi.y + m && x.z >= lo.z - m &&
               x.z <= hi.z + m;
    }

    // One axis of the 4 x 4 x 4 cells of a triangle's box (the host marks the cells by the same rule, with margins).
    __device__ __forceinline__ int cell_of(float v, float lo, float hi, int cells = 4) {
        const float ext = hi - lo;
        if (!(ext > 0.0f)) {
            return 0;
        }
        return min(cells - 1, max(0, static_cast<int>(floorf((v - lo) / ext * static_cast<float>(cells)))));
    }

    // False where no plane-mate of triangle `tri` can contain x: the cell of x in the triangle's box is not reached by
    // any mate's (widened) box; the loops over the mates are skipped then, with the result they would have had.
    __device__ __forceinline__ bool maybe_mate(int tri, float3 x) {
        const unsigned long long mask = params.scene.mate_mask[tri];
        if (mask == 0ull) {
            return false;
        }
        const float4 lo = params.scene.tri_box[2 * tri], hi = params.scene.tri_box[2 * tri + 1];
        const int c = cell_of(x.x, lo.x, hi.x) + 4 * cell_of(x.y, lo.y, hi.y) + 16 * cell_of(x.z, lo.z, hi.z);
        return (mask >> c) & 1ull;
    }

    // The plane-mates of triangle `tri` that can contain x: s..e of `list`. A triangle with a long list has a grid of
    // 16^3 cells over its box, each with the mates whose widened box reaches it; the others have the 4^3 map and the
    // whole list.
    __device__ __forceinline__ void mate_range(int tri, float3 x, int& s, int& e, const int*& list) {
        if (!F_MATES) {
            s = e = 0;
            list = params.scene.mates;
            return;
        }
        const int base = params.scene.big_base[tri];
        if (base >= 0) {
            const float4 lo = params.scene.tri_box[2 * tri], hi = params.scene.tri_box[2 * tri + 1];
            const int c =
                cell_of(x.x, lo.x, hi.x, 16) + 16 * cell_of(x.y, lo.y, hi.y, 16) + 256 * cell_of(x.z, lo.z, hi.z, 16);
            s = params.scene.cell_off[base + c];
            e = params.scene.cell_off[base + c + 1];
            list = params.scene.cell_list;
            return;
        }
        list = params.scene.mates;
        if (maybe_mate(tri, x)) {
            s = params.scene.mate_start[tri];
            e = params.scene.mate_start[tri + 1];
        } else {
            s = e = 0;
        }
    }

    __device__ bool in_triangle(int k, float3 x) {
        const float3 p0 = corner(k, 0), p1 = corner(k, 1), p2 = corner(k, 2);
        const Frame3 f = frame_of(k);
        const float2 c1 = make_float2(dot(p1 - p0, f.t1), dot(p1 - p0, f.t2));
        const float2 c2 = make_float2(dot(p2 - p0, f.t1), dot(p2 - p0, f.t2));
        const float2 q = make_float2(dot(x - p0, f.t1), dot(x - p0, f.t2));
        const float area = c1.x * c2.y - c1.y * c2.x;
        const float sign = area > 0.0f ? 1.0f : -1.0f;
        const float2 e[3][2] = {{make_float2(0, 0), c1}, {c1, c2}, {c2, make_float2(0, 0)}};
        for (int s = 0; s < 3; ++s) {
            const float2 a = e[s][0], b = e[s][1];
            if (sign * ((b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x)) < 0.0f) {
                return false;
            }
        }
        return area != 0.0f;
    }

    // ---- textures (scene/texture.cpp, pathtracer/point_data.cpp) -----------------------------------------------
    // One wrap of one coordinate, in 32-bit arithmetic (the coordinate is a float's floor: far inside int).
    __device__ __forceinline__ int wrapped(int i, int n, int mode) {
        if (mode == 1) {
            return i < 0 ? 0 : i >= n ? n - 1 : i;
        }
        if (mode == 2) {
            int m = i % (2 * n);
            m = m < 0 ? m + 2 * n : m;
            return m < n ? m : 2 * n - 1 - m;
        }
        const int m = i % n;
        return m < 0 ? m + n : m;
    }

    // The bytes of texel (i, j) as c / 255 (alpha 1 where there is none) and, with `linear`, the colour decoded. A
    // texel is one 32-bit word (the host pads every texture to RGBA8: grey replicated, alpha 255 where there is none).
    __device__ __forceinline__ float4 texel(const DevTexture& t, int i, int j, bool linear) {
        const int x = wrapped(i, t.width, t.wrap_u);
        const int y = wrapped(j, t.height, t.wrap_v);
        const unsigned w = params.scene.texels[t.offset + static_cast<std::int64_t>(y) * t.width + x];
        const int b0 = static_cast<int>(w & 255u), b1 = static_cast<int>((w >> 8) & 255u),
                  b2 = static_cast<int>((w >> 16) & 255u), b3 = static_cast<int>(w >> 24);
        const float a = t.channels == 4 ? static_cast<float>(b3) / 255.0f
                                        : (t.channels == 2 ? static_cast<float>(b1) / 255.0f : 1.0f);
        if (t.channels < 3) {
            const float g = linear ? params.scene.srgb[b0] : static_cast<float>(b0) / 255.0f;
            return make_float4(g, g, g, a);
        }
        if (linear) {
            return make_float4(params.scene.srgb[b0], params.scene.srgb[b1], params.scene.srgb[b2], a);
        }
        return make_float4(static_cast<float>(b0) / 255.0f, static_cast<float>(b1) / 255.0f,
                           static_cast<float>(b2) / 255.0f, a);
    }

    // The texture at uv by its own filter; `linear`: the colour channels sRGB-decoded before the filter (alpha never).
    __device__ __noinline__ float4 texture_at(int index, float2 uv, bool linear) {
        const DevTexture& t = params.scene.textures[index];
        const float x = uv.x * static_cast<float>(t.width), y = uv.y * static_cast<float>(t.height);
        if (t.nearest) {
            return texel(t, static_cast<int>(floorf(x)), static_cast<int>(floorf(y)), linear);
        }
        const float fx = x - 0.5f, fy = y - 0.5f;
        const int i = static_cast<int>(floorf(fx)), j = static_cast<int>(floorf(fy));
        const float ax = fx - static_cast<float>(i), ay = fy - static_cast<float>(j);
        const float4 a = texel(t, i, j, linear), b = texel(t, i + 1, j, linear), c = texel(t, i, j + 1, linear),
                     d = texel(t, i + 1, j + 1, linear);
        const float wa = (1.0f - ay) * (1.0f - ax), wb = (1.0f - ay) * ax, wc = ay * (1.0f - ax), wd = ay * ax;
        return make_float4(wa * a.x + wb * b.x + wc * c.x + wd * d.x, wa * a.y + wb * b.y + wc * c.y + wd * d.y,
                           wa * a.z + wb * b.z + wc * c.z + wd * d.z, wa * a.w + wb * b.w + wc * c.w + wd * d.w);
    }

#ifndef BOLT_LEAN_BODY
    // scene/base_colour.cpp
    __device__ __noinline__ float3 base_colour(int i, float3 w) {
        const DevMaterial& m = material_of(i);
        if (m.base_texture < 0) {
            return m.rho;
        }
        const float4 c = texture_at(m.base_texture, uv_at(i, w), true);
        return m.rho * make_float3(c.x, c.y, c.z);
    }
#endif

    // The coverage of triangle i at the point p (13.5; pathtracer/point_data.cpp point_coverage).
    __device__ __forceinline__ float coverage(int i, float3 p) {
        const DevMaterial& m = material_of(i);
        if (!F_COVER || m.opacity_mode == 0) {
            return 1.0f;
        }
        const float ta =
            m.opacity_texture < 0 ? 1.0f : texture_at(m.opacity_texture, uv_at(i, barycentric(i, p)), false).w;
        const float alpha = m.opacity_factor * ta;
        if (m.opacity_mode == 1) {
            return alpha >= m.opacity_cutoff ? 1.0f : 0.0f;
        }
        return fminf(1.0f, fmaxf(0.0f, alpha));
    }

    // ---- shading normals (13.4; material/shading.cpp) -------------------------------------------------------------
    struct ShadingNormals {
        float3 diffuse, glossy;
    };

#ifndef BOLT_LEAN_BODY
    __device__ float3 raised_normal(float3 n_g, float3 n, float3 wo) {
        const float iz = dot(wo, n_g);
        const float t = fminf(params.raise_fraction * iz, params.raise_height);
        const float3 r = (2.0f * dot(n, wo)) * n - wo;
        if (dot(r, n_g) >= t) {
            return n;
        }
        const float3 across = n - dot(n, n_g) * n_g;
        const float len = length(across);
        if (!(len > 0.0f)) {
            return n;
        }
        const float3 x = (1.0f / len) * across;
        const float ix = dot(wo, x);
        const float a = ix * ix + iz * iz, b = 2.0f * (a + iz * t), c = (iz + t) * (iz + t);
        const float root = sqrtf(fmaxf(0.0f, b * b - 4.0f * a * c));
        const float nz2 = ix >= 0.0f ? (b - root) / (4.0f * a) : (b + root) / (4.0f * a);
        const float nz = sqrtf(fmaxf(0.0f, nz2));
        const float nx = sqrtf(fmaxf(0.0f, 1.0f - nz2));
        return normalize(nx * x + nz * n_g);
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ ShadingNormals shading_normals(float3 n_g, float3 n_s, float3 wo) {
        float3 n = dot(n_s, n_g) < 0.0f ? -n_s : n_s;
        const float bend = params.bend_cosine;
        const float cos_o = dot(wo, n);
        if (cos_o < 0.0f) {
            const float3 q = normalize(n - cos_o * wo);
            n = normalize(bend * wo + sqrtf(1.0f - bend * bend) * q);
        }
        return {n, raised_normal(n_g, n, wo)};
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ bool same_side(float3 n_g, float3 n_lobe, float3 w) {
        return (dot(w, n_g) > 0.0f) == (dot(w, n_lobe) > 0.0f);
    }
#endif

    // The tangent frame of the triangle at a point (material/normal_map.cpp tangent_frame) and the mapped normal.
    struct TangentFrame {
        float3 t, b, n;
        bool valid;
    };

#ifndef BOLT_LEAN_BODY
    __device__ TangentFrame tangent_frame(int i, float3 n, float3 tangent, float sign) {
        TangentFrame f;
        f.n = n;
        f.valid = false;
        float3 t;
        float handed = 1.0f;
        if (dot(tangent, tangent) > 0.0f) {
            t = tangent;
            handed = sign < 0.0f ? -1.0f : 1.0f;
        } else {
            const float3 p0 = corner(i, 0), e1 = corner(i, 1) - p0, e2 = corner(i, 2) - p0;
            const float2 u0 = params.scene.uvs[3 * i], u1 = params.scene.uvs[3 * i + 1],
                         u2 = params.scene.uvs[3 * i + 2];
            const float2 d1 = make_float2(u1.x - u0.x, u1.y - u0.y), d2 = make_float2(u2.x - u0.x, u2.y - u0.y);
            const float det = d1.x * d2.y - d2.x * d1.y;
            if (det == 0.0f) {
                return f;
            }
            t = (1.0f / det) * (d2.y * e1 - d1.y * e2);
            const float3 up = (-1.0f / det) * (-d2.x * e1 + d1.x * e2);
            const float3 across = cross(n, t - dot(n, t) * n);
            handed = dot(across, up) < 0.0f ? -1.0f : 1.0f;
        }
        const float3 along = t - dot(n, t) * n;
        const float l2 = dot(along, along);
        if (!(l2 > 0.0f)) {
            return f;
        }
        f.t = (1.0f / sqrtf(l2)) * along;
        f.b = handed * cross(n, f.t);
        f.valid = true;
        return f;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float3 mapped_normal(const TangentFrame& f, float3 texel, float scale) {
        if (!f.valid) {
            return f.n;
        }
        const float x = (2.0f * texel.x - 1.0f) * scale, y = (2.0f * texel.y - 1.0f) * scale, z = 2.0f * texel.z - 1.0f;
        if (x == 0.0f && y == 0.0f) {
            return z > 0.0f ? f.n : z < 0.0f ? -f.n : f.n;
        }
        const float3 v = x * f.t + y * f.b + z * f.n;
        const float l2 = dot(v, v);
        return l2 > 0.0f ? (1.0f / sqrtf(l2)) * v : f.n;
    }
#endif

#ifndef BOLT_LEAN_BODY
    // The lobes' normals of triangle i at the point p seen along the viewer's wo, on the side of `facing`
    // (pathtracer/control.cpp normals_at, point_data.cpp point_shading_normal).
    __device__ __noinline__ ShadingNormals normals_at(int i, float3 facing, float3 p, float3 wo) {
        const float3 w = barycentric(i, p);
        float3 n = normal_m(i);
        if (smooth(i)) {
            n = normalize(w.x * f3(params.scene.normals[3 * i]) + w.y * f3(params.scene.normals[3 * i + 1]) +
                          w.z * f3(params.scene.normals[3 * i + 2]));
        }
        const DevMaterial& m = material_of(i);
        if (F_TEX && m.normal_texture >= 0) {
            float3 tangent = make_float3(0, 0, 0);
            float sign = 1.0f;
            if (params.scene.tangent_flag[i] & 1) {
                const float4 a = params.scene.tangents[3 * i], b = params.scene.tangents[3 * i + 1],
                             c = params.scene.tangents[3 * i + 2];
                tangent = w.x * f3(a) + w.y * f3(b) + w.z * f3(c);
                sign = w.x * a.w + w.y * b.w + w.z * c.w;
            }
            const TangentFrame frame = tangent_frame(i, n, tangent, sign);
            const float4 c = texture_at(m.normal_texture, uv_at(i, w), false);
            n = mapped_normal(frame, make_float3(c.x, c.y, c.z), m.normal_scale);
        }
        return shading_normals(facing, n, wo);
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ Frame3 frame_about(float3 n) {
        const float3 a = fabsf(n.x) < 0.9f ? make_float3(1, 0, 0) : make_float3(0, 1, 0);
        const float3 t1 = normalize(cross(a, n));
        return {t1, cross(n, t1), n};
    }
#endif

    // ---- the concentric map (core/squares.hpp) and the Lambert direction ----------------------------------------
    __device__ float3 square_direction(const Frame3& f, float2 s) {
        const float a = 2.0f * s.x - 1.0f, b = 2.0f * s.y - 1.0f;
        float dx = 0.0f, dy = 0.0f;
        if (!(a == 0.0f && b == 0.0f)) {
            float r, phi;
            if (fabsf(a) > fabsf(b)) {
                r = a;
                phi = (PI_F / 4.0f) * (b / a);
            } else {
                r = b;
                phi = PI_F / 2.0f - (PI_F / 4.0f) * (a / b);
            }
            dx = r * cosf(phi);
            dy = r * sinf(phi);
        }
        const float z = sqrtf(fmaxf(0.0f, 1.0f - dx * dx - dy * dy));
        return dx * f.t1 + dy * f.t2 + z * f.m;
    }

    __device__ float3 lambert_direction(const Frame3& f, bool back, float2 u) {
        return square_direction(back ? Frame3{f.t1, -f.t2, -f.m} : f, u);
    }

    // ---- events and passages ----------------------------------------------------------------------------------
    struct Resume {
        int plane = -1;
        int past = -1;
    };

    // The state of a path's roulette (estimator.hpp's Roulette) and its survival probability (roulette_survival).
    struct Roulette {
        int from = 0, events = 0;
        float reference = 1.0f;
    };

#ifndef BOLT_LEAN_BODY
    __device__ float kuni(std::uint64_t stream, std::uint64_t sample, std::uint64_t event, std::uint64_t purpose) {
        return keyed_uniform(stream, sample, event, purpose);
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float roulette_survival(Roulette& r, float w) {
        r.events += 1;
        if (!(w > 0.0f)) {
            return 0.0f;
        }
        if (r.events < r.from) {
            return 1.0f;
        }
        if (r.events == r.from) {
            r.reference = w;
            return 1.0f;
        }
        return w >= r.reference ? 1.0f : w / r.reference;
    }
#endif

    struct Passage {
        float3 weight = make_float3(1, 1, 1);
        int sharp = 0;
        float3 emitted = make_float3(0, 0, 0);
    };

    enum Kind { SURFACE = 0, ABSORBED = 1, SINK = 2 };

    struct Event {
        int kind = SINK;
        float3 point, normal, rho, emitted;
        int piece = -1;
        bool back = false, lambert = true;
        Passage passage;
        float3 along = make_float3(0, 0, 0);
        float cut = 0.0f;
    };

    struct Ctx {
        std::uint64_t stream, sample, path;  // path: the hash of the path's own key rounds (key_path)
        float dropped = 0.0f;
        float capped = 0.0f;  // the weight the cap of events cut
    };

    // The sample's value L of a pixel is added to the launch's partial sums as its difference to the pixel's reference
    // (the host sets the reference to the mean of the first launch, so the differences are of the size of the noise and
    // their squares do not cancel). Threads of one launch may finish samples of one pixel at once: the partials are
    // atomic adds.
    __device__ __forceinline__ void book_sample(std::size_t pixel, float3 L) {
        const float dx = L.x - params.ref[3 * pixel], dy = L.y - params.ref[3 * pixel + 1],
                    dz = L.z - params.ref[3 * pixel + 2];
        atomicAdd(params.part_d + 3 * pixel, dx);
        atomicAdd(params.part_d + 3 * pixel + 1, dy);
        atomicAdd(params.part_d + 3 * pixel + 2, dz);
        atomicAdd(params.part_d2 + 3 * pixel, dx * dx);
        atomicAdd(params.part_d2 + 3 * pixel + 1, dy * dy);
        atomicAdd(params.part_d2 + 3 * pixel + 2, dz * dz);
    }

    // The next (pixel, sample) of the launch's work, by a counter: pixel-major, so that the threads of a warp that take
    // work together are on one pixel (the same camera ray, the same first surfaces) and its samples. False where none
    // is left. Every item is given to one thread once.
    __device__ __forceinline__ bool next_work(unsigned& pixel, unsigned& sample) {
        const unsigned item = atomicAdd(params.work, 1u);
        if (item >= params.work_total) {
            return false;
        }
        pixel = item / params.work_samples;
        sample = item - pixel * params.work_samples;
        return true;
    }

#ifndef BOLT_LEAN_BODY
    // The surface event of triangle i met at p (pathtracer/control.cpp event()).
    __device__ Event surface_event(int i, float3 p, bool back) {
        Event e;
        if (back && !two_sided(i)) {
            e.kind = ABSORBED;
            return e;
        }
        const DevMaterial& m = material_of(i);
        e.kind = SURFACE;
        e.point = p;
        const float3 mm = normal_m(i);
        e.normal = back ? -mm : mm;
        e.rho = (!F_TEX || m.base_texture < 0) ? m.rho : base_colour(i, barycentric(i, p));
        e.emitted = m.emitted;
        e.piece = i;
        e.back = back;
        e.lambert = !F_LAW || (!smooth(i) && !m.rough_law && !(m.coat_factor > 0.0f || m.coat_factor_texture >= 0) &&
                               m.normal_texture < 0);
        return e;
    }
#endif

    // ---- the nearest surface of a line ------------------------------------------------------------------------
    __device__ __forceinline__ int nearest(float3 o, float3 d, const Resume& from, float& t, bool& back) {
        int hit = -1;
        bool hit_back = false;
        t = INFINITE;
        if (from.past >= 0) {
            // A line that goes on from `past` toward the side it faces meets, at its origin, the surfaces of the plane
            // that face the other way and hold the origin (section 2).
            int s, e;
            const int* list;
            mate_range(from.past, o, s, e, list);
            for (; s < e; ++s) {
                const int k = list[s];
                if (!in_box(k, o) || !in_triangle(k, o)) {
                    continue;
                }
                const bool bk = dot(d, normal_m(k)) > 0.0f;
                if (hit < 0 || (bk && !hit_back) || (bk == hit_back && k < hit)) {
                    hit = k;
                    hit_back = bk;
                    t = 0.0f;
                }
            }
            if (hit >= 0) {
                back = hit_back;
                return hit;
            }
        }
        unsigned p0 = __float_as_uint(INFINITE), p1 = 0xffffffffu, p2 = static_cast<unsigned>(from.plane);
        optixTrace(params.handle, o, d, 0.0f, 1.0e30f, 0.0f, OptixVisibilityMask(255),
                   from.plane >= 0 ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0, p1, p2);
        if (p1 == 0xffffffffu) {
            back = false;
            return -1;
        }
        hit = static_cast<int>(p1);
        t = __uint_as_float(p0);
        hit_back = dot(d, normal_m(hit)) > 0.0f;
        // The surfaces of the plane at the point: of those the line meets there, the one met from behind first.
        const float3 x = o + t * d;
        int s, e;
        const int* list;
        mate_range(hit, x, s, e, list);
        for (; s < e; ++s) {
            const int k = list[s];
            if (!in_box(k, x) || !in_triangle(k, x)) {
                continue;
            }
            const bool bk = dot(d, normal_m(k)) > 0.0f;
            if ((bk && !hit_back) || (bk == hit_back && k < hit)) {
                hit = k;
                hit_back = bk;
            }
        }
        back = hit_back;
        return hit;
    }

    __device__ Resume resume_after(int i, float3 d_out) {
        Resume r;
        r.plane = plane_of(i);
        r.past = dot(d_out, normal_m(i)) > 0.0f ? i : -1;
        return r;
    }

#ifndef BOLT_LEAN_BODY
    __device__ Resume resume_from(const Event& from, float3 d) {
        if (from.piece < 0) {
            return Resume();
        }
        return resume_after(from.piece, d);
    }
#endif

#ifndef BOLT_LEAN_BODY
    // ---- mirrors and glass (11, 13.2) -------------------------------------------------------------------------------
    __device__ bool is_sharp_triangle(int i) {
        return material_of(i).mirror != 0 || material_of(i).smooth_glass != 0;
    }

    __device__ __forceinline__ float3 mirror_branch(int i, float3 point, float3 facing, float3 d, bool* dropped) {
        *dropped = false;
        if (!smooth(i)) {
            return d - (2.0f * dot(d, facing)) * facing;
        }
        const float3 n = normals_at(i, facing, point, -d).glossy;
        const float3 out = d - (2.0f * dot(d, n)) * n;
        *dropped = !same_side(facing, n, out);
        return out;
    }

    __device__ float fresnel_dielectric(float cos_i, float n_i, float n_t) {
        const float sin_t2 = (1.0f - cos_i * cos_i) * (n_i * n_i) / (n_t * n_t);
        if (sin_t2 > 1.0f) {
            return 1.0f;
        }
        const float cos_t = sqrtf(1.0f - sin_t2);
        const float rs = (n_i * cos_i - n_t * cos_t) / (n_i * cos_i + n_t * cos_t);
        const float rp = (n_t * cos_i - n_i * cos_t) / (n_t * cos_i + n_i * cos_t);
        return 0.5f * (rs * rs + rp * rp);
    }

    struct GlassBranch {
        float3 direction, weight;
        bool inside, dropped;
    };

    __device__ __forceinline__ GlassBranch glass_branch(int i, bool back, float3 d, float u, float3 point) {
        const DevMaterial& m = material_of(i);
        const float3 mm = normal_m(i);
        const float3 facing = back ? -mm : mm;
        const float3 n = smooth(i) ? normals_at(i, facing, point, -d).glossy : facing;
        const float n_i = back ? m.ior : 1.0f, n_t = back ? 1.0f : m.ior;
        // dielectric_interface(d, n, n_i, n_t)
        const float cos_i = -dot(d, n);
        const float3 reflected = d + (2.0f * cos_i) * n;
        const float eta = n_t / n_i;
        const float sin_t2 = (1.0f - cos_i * cos_i) / (eta * eta);
        float fresnel = 1.0f;
        float3 refracted = make_float3(0, 0, 0);
        if (!(sin_t2 > 1.0f)) {
            const float cos_t = sqrtf(1.0f - sin_t2);
            fresnel = fresnel_dielectric(cos_i, n_i, n_t);
            refracted = normalize((1.0f / eta) * d + (cos_i / eta - cos_t) * n);
        }
        GlassBranch out;
        if (u < fresnel) {
            out.direction = reflected;
            out.weight = make_float3(1, 1, 1);
            out.inside = back;
        } else {
            out.direction = refracted;
            const float k = (n_i / n_t) * (n_i / n_t);  // the radiance form
            out.weight = make_float3(k * sqrtf(m.rho.x), k * sqrtf(m.rho.y), k * sqrtf(m.rho.z));
            out.inside = !back;
        }
        out.dropped = smooth(i) && !same_side(facing, n, out.direction);
        return out;
    }

    __device__ float3 volume_factor(const DevMaterial& m, float length) {
        return make_float3(expf(-m.attenuation.x * length), expf(-m.attenuation.y * length),
                           expf(-m.attenuation.z * length));
    }
#endif

#ifndef BOLT_LEAN_BODY
    // ---- the line, one trace a step (pathtracer/control.cpp trace_ray and unoccluded; the loop is in raygen)
    // ---------
    __device__ __forceinline__ float branch_number(float branch, int& drawn) {
        const float u = drawn == 0 ? branch
                                   : kuni(static_cast<std::uint64_t>(branch * 16777216.0f),
                                          static_cast<std::uint64_t>(drawn), 0, PURPOSE_BRANCH);
        ++drawn;
        return u;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ __forceinline__ bool ends_by_roulette(Roulette* roulette, float carried, float branch, Passage& pass,
                                                     int& rouletted) {
        if (!(carried > 0.0f) || roulette == nullptr) {
            return false;
        }
        const float w = carried * maxc(pass.weight);
        const float q = roulette_survival(*roulette, w);
        if (q >= 1.0f) {
            return false;
        }
        const float u = kuni(static_cast<std::uint64_t>(branch * 16777216.0f),
                             static_cast<std::uint64_t>(1 + rouletted++), 0, PURPOSE_ROULETTE);
        if (!(u < q)) {
            return true;
        }
        pass.weight = (1.0f / q) * pass.weight;
        return false;
    }
#endif

    // ---- next-event estimation toward the emitters (pathtracer/control.cpp light, light_pdf; primitive.cpp)
    // ---------- The solid angle of the triangle (a, b, c) seen from x and a point of it uniform in that angle, Arvo's
    // map; false where x is not strictly in front of the triangle's front side.
    __device__ __forceinline__ bool triangle_point_seen(float3 p0, float3 p1, float3 p2, float3 x, float2 u,
                                                        float3* point, float* omega, float3* direction) {
        *omega = 0.0f;
        const float3 n = cross(p1 - p0, p2 - p0);
        const float h = dot(n, x - p0);
        if (!(h > 0.0f)) {
            return false;
        }
        // Arvo's map written in differences (the host's double needs none): a far or small triangle has its three
        // directions within 1e-2 of each other, and in single precision 1 - A.B, the triple product and the
        // projection of C on A keep no digit there; the triple is h over the three lengths, the rest are the
        // differences B - A, C - A, c_hat - B, built from half-angle sines.
        const float3 e[3] = {p0 - x, p1 - x, p2 - x};
        const float len[3] = {sqrtf(dot(e[0], e[0])), sqrtf(dot(e[1], e[1])), sqrtf(dot(e[2], e[2]))};
        float3 v[3] = {(1.0f / len[0]) * e[0], (1.0f / len[1]) * e[1], (1.0f / len[2]) * e[2]};
        int k = 0;
        float least = dot(v[1], v[2]);
        for (int i = 1; i < 3; ++i) {
            const float dd = dot(v[(i + 1) % 3], v[(i + 2) % 3]);
            if (dd < least) {
                least = dd;
                k = i;
            }
        }
        const float3 A = v[k];
        float3 B = v[(k + 1) % 3], C = v[(k + 2) % 3];
        if (dot(A, cross(B, C)) < 0.0f) {
            const float3 tmp = B;
            B = C;
            C = tmp;
        }
        const float triple = h / (len[0] * len[1] * len[2]);
        auto one_plus = [](float3 X, float3 Y) { return 0.5f * dot(X + Y, X + Y); };
        const float area = 2.0f * atan2f(triple, one_plus(A, B) + one_plus(B, C) + one_plus(C, A) - 2.0f);
        if (!(area > 0.0f)) {
            return false;
        }
        const float3 BA = B - A, CA = C - A;
        const float3 along_c = CA - dot(CA, A) * A;
        const float3 T = normalize(along_c);
        const float half = 0.5f * u.x * area;
        const float sh = sinf(half), ch = cosf(half);
        const float theta = 2.0f * atan2f(sh * one_plus(A, B), ch * dot(A, cross(BA, T)) - sh * dot(BA, T));
        const float sth = sinf(0.5f * theta);
        const float3 dc = (-2.0f * sth * sth) * A + sinf(theta) * T - BA;  // c_hat - B
        const float one_minus_z = u.y * 0.5f * dot(dc, dc);
        const float z = 1.0f - one_minus_z;
        const float3 bperp = normalize(dc - dot(dc, B) * B);
        const float3 dir = z * B + sqrtf(fmaxf(0.0f, one_minus_z * (1.0f + z))) * bperp;
        const float along = -dot(n, dir);
        if (!(along > 0.0f)) {
            return false;
        }
        *point = x + (h / along) * dir;
        *omega = area;
        if (direction != nullptr) {
            *direction = dir;
        }
        return true;
    }

    // The emitter, by area, the point seen from x and its weight (a two-sided emitter is seen from its back too).
    struct LightPoint {
        int piece = -1;
        float3 point, direction, emitted;
        float weight = 0.0f;
    };

    __device__ int choose_by_area(const float* cdf, int n, float u) {
        const float x = u * cdf[n - 1];
        int lo = 0, hi = n;  // upper_bound
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (x < cdf[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return min(lo, n - 1);
    }

    __device__ __forceinline__ LightPoint light(float u, float2 uv, float3 x) {
        LightPoint lp;
        const int ci = choose_by_area(params.scene.light_cdf, params.scene.light_count, u);
        const int i = params.scene.lights[ci];
        lp.piece = i;
        float omega = 0.0f;
        const float3 p0 = corner(i, 0), p1 = corner(i, 1), p2 = corner(i, 2);
        if (!triangle_point_seen(p0, p1, p2, x, uv, &lp.point, &omega, &lp.direction)) {
            if (!two_sided(i) || !triangle_point_seen(p0, p2, p1, x, uv, &lp.point, &omega, &lp.direction)) {
                return lp;
            }
        }
        lp.emitted = coverage(i, lp.point) * material_of(i).emitted;
        const float below = ci > 0 ? params.scene.light_cdf[ci - 1] : 0.0f;
        const float chosen =
            (params.scene.light_cdf[ci] - below) / params.scene.light_cdf[params.scene.light_count - 1];
        lp.weight = omega / chosen;
        return lp;
    }

#ifndef BOLT_LEAN_BODY
    // The density with which light() draws the emitter a hit lies on, from x (0 if it is none or not seen).
    __device__ __forceinline__ float light_pdf(const Event& hit, float3 x) {
        if (hit.kind != SURFACE || params.scene.light_count == 0) {
            return 0.0f;
        }
        const int c = params.scene.light_of[hit.piece];
        if (c < 0) {
            return 0.0f;
        }
        const int i = hit.piece;
        float3 point, direction;
        float omega = 0.0f;
        const float3 p0 = corner(i, 0), p1 = corner(i, 1), p2 = corner(i, 2);
        const bool seen =
            hit.back ? two_sided(i) &&
                           triangle_point_seen(p0, p2, p1, x, make_float2(0.5f, 0.5f), &point, &omega, &direction)
                     : triangle_point_seen(p0, p1, p2, x, make_float2(0.5f, 0.5f), &point, &omega, &direction);
        if (!seen || !(omega > 0.0f)) {
            return 0.0f;
        }
        const float below = c > 0 ? params.scene.light_cdf[c - 1] : 0.0f;
        const float chosen = (params.scene.light_cdf[c] - below) / params.scene.light_cdf[params.scene.light_count - 1];
        return chosen / omega;
    }
#endif

#ifndef BOLT_LEAN_BODY
    // ---- the lamps with no geometry and the sky (pathtracer/lamp_light.cpp) ---------------------------------------
    __device__ float3 about(float3 n, float cc, float phi) {
        const float3 h = fabsf(n.x) < 0.5f ? make_float3(1, 0, 0) : make_float3(0, 1, 0);
        const float3 a = normalize(h - dot(h, n) * n);
        const float3 b = cross(n, a);
        const float s = sqrtf(fmaxf(0.0f, 1.0f - cc * cc));
        return normalize((s * cosf(phi)) * a + (s * sinf(phi)) * b + cc * n);
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float spot_law(const DevSpot& l, float cc) {
        const float ci = cosf(l.inner_angle), co = cosf(l.outer_angle);
        if (cc >= ci) {
            return 1.0f;
        }
        if (!(ci > co)) {
            return 0.0f;
        }
        const float s = fminf(1.0f, fmaxf(0.0f, (cc - co) / (ci - co)));
        return s * s;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float cap(const DevDirectional& l) {
        return 2.0f * PI_F * (1.0f - cosf(l.half_angle));
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ int lamp_count() {
        if (!F_LAMPS) {
            return 0;
        }
        return params.scene.point_count + params.scene.spot_count + params.scene.directional_count +
               (params.scene.sky_width > 0 ? 1 : 0);
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ bool lamp_delta(int l) {
        const int pn = params.scene.point_count, sn = params.scene.spot_count, dn = params.scene.directional_count;
        if (l < pn + sn) {
            return true;
        }
        if (l < pn + sn + dn) {
            return !(params.scene.directionals[l - pn - sn].half_angle > 0.0f);
        }
        return false;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float3 sky_colour(int pixel) {
        return make_float3(params.scene.sky_rgb[3 * pixel], params.scene.sky_rgb[3 * pixel + 1],
                           params.scene.sky_rgb[3 * pixel + 2]);
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ int sky_pixel(float3 d) {
        const int w = params.scene.sky_width, h = params.scene.sky_height;
        const float theta = acosf(fminf(1.0f, fmaxf(-1.0f, d.y)));
        float phi = atan2f(d.z, d.x);
        if (phi < 0.0f) {
            phi += 2.0f * PI_F;
        }
        const int j = min(max(static_cast<int>(theta / PI_F * h), 0), h - 1);
        const int i = min(max(static_cast<int>(phi / (2.0f * PI_F) * w), 0), w - 1);
        return j * w + i;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float3 sky_draw(float2 u, int* pixel) {
        const int w = params.scene.sky_width, h = params.scene.sky_height;
        const float* cdf = params.scene.sky_cdf;
        const float x = u.x * cdf[w * h - 1];
        int lo = 0, hi = w * h;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (x < cdf[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        const int p = min(lo, w * h - 1);
        const float below = p > 0 ? cdf[p - 1] : 0.0f;
        const float width = cdf[p] - below;
        const float a = width > 0.0f ? fminf(1.0f, fmaxf(0.0f, (x - below) / width)) : 0.5f;
        const int j = p / w, i = p % w;
        const float c0 = cosf(PI_F * j / h), c1 = cosf(PI_F * (j + 1) / h);
        const float cc = c0 + u.y * (c1 - c0), s = sqrtf(fmaxf(0.0f, 1.0f - cc * cc));
        const float phi = 2.0f * PI_F * (i + a) / w;
        *pixel = p;
        return normalize(make_float3(s * cosf(phi), cc, s * sinf(phi)));
    }
#endif

    struct LampDraw {
        float3 direction = make_float3(0, 0, 0);
        float distance = INFINITE;
        float3 value = make_float3(0, 0, 0);
        float pdf = 0.0f;
    };

#ifndef BOLT_LEAN_BODY
    __device__ __forceinline__ LampDraw lamp_toward(int l, float3 x, float2 u) {
        LampDraw out;
        const int pn = params.scene.point_count, sn = params.scene.spot_count, dn = params.scene.directional_count;
        if (l < pn + sn) {
            const bool point = l < pn;
            const float3 place = point ? params.scene.points[l].position : params.scene.spots[l - pn].position;
            const float r = length(place - x);
            if (!(r > 0.0f)) {
                return out;
            }
            out.direction = (1.0f / r) * (place - x);
            out.distance = r;
            if (point) {
                out.value = (1.0f / (r * r)) * params.scene.points[l].intensity;
            } else {
                const DevSpot& s = params.scene.spots[l - pn];
                out.value = (spot_law(s, -dot(s.axis, out.direction)) / (r * r)) * s.intensity;
            }
            return out;
        }
        if (l < pn + sn + dn) {
            const DevDirectional& d = params.scene.directionals[l - pn - sn];
            if (!(d.half_angle > 0.0f)) {
                out.direction = -d.direction;
                out.value = d.irradiance;
                return out;
            }
            out.direction = about(-d.direction, 1.0f - u.x * (1.0f - cosf(d.half_angle)), 2.0f * PI_F * u.y);
            out.value = d.irradiance;
            out.pdf = 1.0f / cap(d);
            return out;
        }
        int p = 0;
        out.direction = sky_draw(u, &p);
        const float3 cc = sky_colour(p);
        const float q = sum3(cc) / params.scene.sky_cdf[params.scene.sky_width * params.scene.sky_height - 1];
        if (q > 0.0f) {
            out.value = (1.0f / q) * cc;
            out.pdf = q;
        }
        return out;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ __forceinline__ float lamp_pdf(int l, float3 d) {
        const int pn = params.scene.point_count, sn = params.scene.spot_count, dn = params.scene.directional_count;
        if (l < pn + sn) {
            return 0.0f;
        }
        if (l < pn + sn + dn) {
            const DevDirectional& s = params.scene.directionals[l - pn - sn];
            return s.half_angle > 0.0f && -dot(d, s.direction) >= cosf(s.half_angle) ? 1.0f / cap(s) : 0.0f;
        }
        return sum3(sky_colour(sky_pixel(d))) /
               params.scene.sky_cdf[params.scene.sky_width * params.scene.sky_height - 1];
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ __forceinline__ float3 lamp_radiance(int l, float3 d) {
        const int pn = params.scene.point_count, sn = params.scene.spot_count, dn = params.scene.directional_count;
        if (l < pn + sn) {
            return make_float3(0, 0, 0);
        }
        if (l < pn + sn + dn) {
            const DevDirectional& s = params.scene.directionals[l - pn - sn];
            return s.half_angle > 0.0f && -dot(d, s.direction) >= cosf(s.half_angle) ? (1.0f / cap(s)) * s.irradiance
                                                                                     : make_float3(0, 0, 0);
        }
        return sky_colour(sky_pixel(d));
    }
#endif

    // ---- the laws of a smoothing event the albedo alone does not answer (docs/implementation.md 13.1, 13.4, 13.6)
    // -------- Written from the same paragraphs as material/gltf.cpp, ggx.hpp and clearcoat.cpp, over the tables the
    // host copies (rough_table_data); a host program compares the two (the largest relative difference is in the
    // hand-in).
#ifndef BOLT_LEAN_BODY
    constexpr int NODES = 48;
#endif
#ifndef BOLT_LEAN_BODY
    constexpr float F0_DIELECTRIC = 0.04f;
#endif

    struct Scatter {
        float3 direction = make_float3(0, 0, 0), weight = make_float3(0, 0, 0);
        float pdf = 0.0f;
    };

    struct Response {
        float3 f = make_float3(0, 0, 0);
        float pdf = 0.0f, cosine = 0.0f;
    };

#ifndef BOLT_LEAN_BODY
    __device__ float alpha_of(float roughness) {
        return fmaxf(roughness * roughness, params.rough_alpha_min);
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float ggx_d(float c, float a2) {
        const float q = c * c * (a2 - 1.0f) + 1.0f;
        return a2 / (PI_F * q * q);
    }
#endif
#ifndef BOLT_LEAN_BODY
    // The same distribution with sin^2 of the half vector's angle taken from the vector itself (q = sin^2 + cos^2 a2):
    // in single precision 1 - c^2 loses all its digits where the half vector lies near the normal and a2 is 1e-8.
    __device__ float ggx_d_vec(float3 n, float3 h, float a2) {
        const float c = dot(n, h);
        const float3 t = h - c * n;
        const float q = dot(t, t) + c * c * a2;
        return a2 / (PI_F * q * q);
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float smith_g1(float c, float a2) {
        return 2.0f * c / (c + sqrtf(a2 + (1.0f - a2) * c * c));
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float smith_v(float co, float ci, float a2) {
        const float a = ci * sqrtf(co * co * (1.0f - a2) + a2);
        const float b = co * sqrtf(ci * ci * (1.0f - a2) + a2);
        return 0.5f / (a + b);
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float3 to_world(const Frame3& f, float3 v) {
        return v.x * f.t1 + v.y * f.t2 + v.z * f.m;
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float3 to_local(const Frame3& f, float3 v) {
        return make_float3(dot(v, f.t1), dot(v, f.t2), dot(v, f.m));
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float3 visible_normal(float alpha, float3 v, float2 u) {
        const float3 vh = normalize(make_float3(alpha * v.x, alpha * v.y, v.z));
        const float len2 = vh.x * vh.x + vh.y * vh.y;
        const float3 a = len2 > 0.0f ? (1.0f / sqrtf(len2)) * make_float3(-vh.y, vh.x, 0.0f) : make_float3(1, 0, 0);
        const float3 b = cross(vh, a);
        const float r = sqrtf(u.x), phi = 2.0f * PI_F * u.y;
        const float t1 = r * cosf(phi);
        const float s = 0.5f * (1.0f + vh.z);
        const float t2 = (1.0f - s) * sqrtf(fmaxf(0.0f, 1.0f - t1 * t1)) + s * r * sinf(phi);
        const float3 nh = t1 * a + t2 * b + sqrtf(fmaxf(0.0f, 1.0f - t1 * t1 - t2 * t2)) * vh;
        return normalize(make_float3(alpha * nh.x, alpha * nh.y, fmaxf(0.0f, nh.z)));
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float axis(float value) {
        return (NODES - 1) * sqrtf(fminf(1.0f, fmaxf(0.0f, value)));
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float bilinear(const float* t, float x, float y) {
        const int i = min(NODES - 2, static_cast<int>(x)), j = min(NODES - 2, static_cast<int>(y));
        const float fx = x - i, fy = y - j;
        auto at = [&](int a, int b) { return t[b * NODES + a]; };
        return (1.0f - fy) * ((1.0f - fx) * at(i, j) + fx * at(i + 1, j)) +
               fy * ((1.0f - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float linear_table(const float* t, float y) {
        const int j = min(NODES - 2, static_cast<int>(y));
        const float fy = y - j;
        return (1.0f - fy) * t[j] + fy * t[j + 1];
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float2 layer_albedo(float cos_o, float roughness) {
        const float x = axis(cos_o), y = axis(roughness);
        return make_float2(bilinear(params.scene.rough_a1, x, y), bilinear(params.scene.rough_a5, x, y));
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float2 layer_mean(float roughness) {
        const float y = axis(roughness);
        return make_float2(linear_table(params.scene.rough_mean1, y), linear_table(params.scene.rough_mean5, y));
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float3 schlick(float3 f0, float c) {
        const float x = fmaxf(0.0f, 1.0f - c);
        const float x5 = x * x * x * x * x;
        return f0 + x5 * (make_float3(1, 1, 1) - f0);
    }
#endif

    struct Layers {
        float metallic;
        float3 base, f0_dielectric;
        float roughness, a2;
        float2 mean;
        float3 fms_metal, fms_dielectric;
    };

#ifndef BOLT_LEAN_BODY
    __device__ float3 multiple_scattering_weight(float3 f, float e1_avg) {
        auto one = [&](float v) { return v * v * e1_avg / (1.0f - v * (1.0f - e1_avg)); };
        return make_float3(one(f.x), one(f.y), one(f.z));
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ Layers layers_of(const DevMaterial& m, float3 rho) {
        Layers l;
        l.metallic = m.metallic;
        l.base = rho;
        l.f0_dielectric = make_float3(F0_DIELECTRIC, F0_DIELECTRIC, F0_DIELECTRIC);
        l.roughness = m.roughness;
        const float alpha = alpha_of(m.roughness);
        l.a2 = alpha * alpha;
        l.mean = layer_mean(m.roughness);
        const float3 one = make_float3(1, 1, 1);
        l.fms_metal = multiple_scattering_weight(rho + (1.0f / 21.0f) * (one - rho), l.mean.x);
        l.fms_dielectric =
            multiple_scattering_weight(l.f0_dielectric + (1.0f / 21.0f) * (one - l.f0_dielectric), l.mean.x);
        return l;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float3 layer_e(const Layers& l, float2 a) {
        return (a.x - a.y) * l.f0_dielectric + make_float3(a.y, a.y, a.y) + (1.0f - a.x) * l.fms_dielectric;
    }
#endif

    struct TermAlbedos {
        float3 specular, scatter, diffuse;
    };

#ifndef BOLT_LEAN_BODY
    __device__ TermAlbedos term_albedos(const Layers& l, float2 a) {
        const float3 e = layer_e(l, a);
        const float3 metal_ss = (a.x - a.y) * l.base + make_float3(a.y, a.y, a.y);
        const float3 dielectric_ss = (a.x - a.y) * l.f0_dielectric + make_float3(a.y, a.y, a.y);
        const float3 one = make_float3(1, 1, 1);
        TermAlbedos t;
        t.specular = l.metallic * metal_ss + (1.0f - l.metallic) * dielectric_ss;
        t.scatter = (1.0f - a.x) * (l.metallic * l.fms_metal + (1.0f - l.metallic) * l.fms_dielectric);
        t.diffuse = (1.0f - l.metallic) * (l.base * (one - e));
        return t;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float scatter_total(float roughness) {
        return linear_table(params.scene.rough_total, axis(roughness));
    }
#endif

    struct Shares {
        float specular = 1.0f, scatter = 0.0f, diffuse = 0.0f;
    };

#ifndef BOLT_LEAN_BODY
    __device__ float mean3f(float3 c) {
        return (c.x + c.y + c.z) / 3.0f;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ Shares shares_of(const Layers& l, float co) {
        const TermAlbedos t = term_albedos(l, layer_albedo(co, l.roughness));
        const bool scatters = l.mean.x < 1.0f && scatter_total(l.roughness) > 0.0f;
        const float s = mean3f(t.specular), m = scatters ? mean3f(t.scatter) : 0.0f, d = mean3f(t.diffuse);
        Shares out;
        if (s + m + d > 0.0f) {
            out.specular = s / (s + m + d);
            out.scatter = m / (s + m + d);
            out.diffuse = d / (s + m + d);
        }
        return out;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float scatter_density(float roughness, float ci) {
        const float total = scatter_total(roughness);
        if (!(total > 0.0f)) {
            return 0.0f;
        }
        const float2 a = layer_albedo(ci, roughness);
        return fmaxf(0.0f, 1.0f - a.x) * ci / (PI_F * total);
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float blend_row(const float* a, int j, float fy, int i) {
        return (1.0f - fy) * a[j * NODES + i] + fy * a[(j + 1) * NODES + i];
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float scatter_cosine(float roughness, float u) {
        const float y = axis(roughness);
        const int j = min(NODES - 2, static_cast<int>(y));
        const float fy = y - j;
        const float* cum = params.scene.rough_cumulative;
        const float* a1 = params.scene.rough_a1;
        const float target = u * blend_row(cum, j, fy, NODES - 1);
        int lo = 0, hi = NODES - 1;
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            (blend_row(cum, j, fy, mid) <= target ? lo : hi) = mid;
        }
        const float s0 = static_cast<float>(lo) / (NODES - 1), s1 = static_cast<float>(lo + 1) / (NODES - 1);
        const float g0 = 1.0f - blend_row(a1, j, fy, lo), g1 = 1.0f - blend_row(a1, j, fy, lo + 1);
        const float q = (g1 - g0) / (s1 - s0), p = g0 - q * s0;
        const float rest = target - blend_row(cum, j, fy, lo);
        const float s04 = s0 * s0 * s0 * s0, s05 = s04 * s0;
        float a = s0, b = s1, s = 0.5f * (s0 + s1);
        for (int it = 0; it < 64; ++it) {
            const float s2 = s * s, s4 = s2 * s2;
            const float f = p * (s4 - s04) + 0.8f * q * (s4 * s - s05) - rest;
            (f > 0.0f ? b : a) = s;
            const float df = 4.0f * fmaxf(0.0f, p + q * s) * s * s * s;
            float next = df > 0.0f ? s - f / df : 0.5f * (a + b);
            if (!(next > a && next < b)) {
                next = 0.5f * (a + b);
            }
            if (next == s || next == a || next == b) {
                s = next;
                break;
            }
            s = next;
        }
        return s * s;
    }
#endif

    struct LawResponse {
        float3 f = make_float3(0, 0, 0);
        float pdf = 0.0f;
    };

#ifndef BOLT_LEAN_BODY
    __device__ LawResponse rough_response(const DevMaterial& m, float3 rho, const Frame3& side, float3 wo, float3 wi) {
        LawResponse r;
        const float co = dot(side.m, wo), ci = dot(side.m, wi);
        if (!(co > 0.0f) || !(ci > 0.0f)) {
            return r;
        }
        const Layers l = layers_of(m, rho);
        const float3 h = normalize(wo + wi);
        const float ch = fmaxf(0.0f, dot(side.m, h)), oh = dot(wo, h);
        const float D = ch > 0.0f ? ggx_d_vec(side.m, h, l.a2) : ggx_d(ch, l.a2), V = smith_v(co, ci, l.a2);
        const float3 fresnel = l.metallic * schlick(l.base, oh) + (1.0f - l.metallic) * schlick(l.f0_dielectric, oh);
        const float2 ao = layer_albedo(co, l.roughness), ai = layer_albedo(ci, l.roughness);
        const float denominator = 1.0f - l.mean.x;
        const float k = denominator > 0.0f ? (1.0f - ao.x) * (1.0f - ai.x) / (PI_F * denominator) : 0.0f;
        const float3 ms = k * (l.metallic * l.fms_metal + (1.0f - l.metallic) * l.fms_dielectric);
        const float3 eo = layer_e(l, ao), ei = layer_e(l, ai), e_mean = layer_e(l, l.mean);
        auto base_of = [&](float c, float o, float i, float mean_e) {
            const float den = 1.0f - mean_e;
            return den > 0.0f ? (1.0f - l.metallic) * c * (1.0f - o) * (1.0f - i) / (PI_F * den) : 0.0f;
        };
        const float3 diffuse =
            make_float3(base_of(l.base.x, eo.x, ei.x, e_mean.x), base_of(l.base.y, eo.y, ei.y, e_mean.y),
                        base_of(l.base.z, eo.z, ei.z, e_mean.z));
        r.f = (D * V) * fresnel + ms + diffuse;
        const Shares share = shares_of(l, co);
        r.pdf = share.specular * smith_g1(co, l.a2) * D / (4.0f * co) +
                share.scatter * scatter_density(l.roughness, ci) + share.diffuse * ci / PI_F;
        return r;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ float3 rough_sample_direction(const DevMaterial& m, float3 rho, const Frame3& side, float3 wo,
                                             float u_lobe, float2 u) {
        const Layers l = layers_of(m, rho);
        const Shares share = shares_of(l, dot(side.m, wo));
        float3 wi;
        if (u_lobe < share.specular) {
            const float3 h = to_world(side, visible_normal(alpha_of(m.roughness), to_local(side, wo), u));
            wi = (2.0f * dot(wo, h)) * h - wo;
        } else {
            const bool scat = u_lobe < share.specular + share.scatter;
            const float z = scat ? scatter_cosine(l.roughness, u.x) : sqrtf(fmaxf(0.0f, 1.0f - u.x));
            const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z)), phi = 2.0f * PI_F * u.y;
            wi = to_world(side, make_float3(r * cosf(phi), r * sinf(phi), z));
        }
        return wi;
    }
#endif

    // The clear coat (13.6).
    struct Coat {
        float factor, roughness;
    };

#ifndef BOLT_LEAN_BODY
    __device__ float coat_fresnel(float x) {
        const float m = 1.0f - fminf(1.0f, fmaxf(0.0f, x));
        const float m2 = m * m;
        return 0.04f + 0.96f * m2 * m2 * m;
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float coat_lobe_albedo(float roughness, float mu) {
        const float2 a = layer_albedo(mu, roughness);
        return 0.04f * a.x + 0.96f * a.y;
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ float coat_attenuation(const Coat& c, float cos_o, float cos_i) {
        return 1.0f - c.factor * fmaxf(coat_lobe_albedo(c.roughness, cos_o), coat_lobe_albedo(c.roughness, cos_i));
    }
#endif
#ifndef BOLT_LEAN_BODY
    __device__ LawResponse coat_lobe(const Coat& coat, const Frame3& side, float3 wo, float3 wi) {
        LawResponse r;
        const float co = dot(side.m, wo), ci = dot(side.m, wi);
        if (!(co > 0.0f) || !(ci > 0.0f) || !(coat.factor > 0.0f)) {
            return r;
        }
        const float alpha = alpha_of(coat.roughness);
        const float a2 = powf(alpha, 2.0f);
        const float3 h = normalize(wo + wi);
        const float ch = fmaxf(0.0f, dot(side.m, h)), oh = dot(wo, h);
        const float D = ch > 0.0f ? ggx_d_vec(side.m, h, a2) : ggx_d(ch, a2);
        const float f = coat.factor * coat_fresnel(oh) * D * smith_v(co, ci, a2);
        r.f = make_float3(f, f, f);
        r.pdf = smith_g1(co, a2) * D / (4.0f * co);
        return r;
    }
#endif

    // The law at a point (control.cpp law_at): the base, its coat, the geometric normal and the frame the law is taken
    // in.
    struct PointLaw {
        const DevMaterial* base;
        float3 rho;
        Coat coat;
        bool coated, shaded;
        float3 n_g;
        Frame3 shading;
    };

#ifndef BOLT_LEAN_BODY
    __device__ PointLaw law_at(const Event& at, float3 wo) {
        const int i = at.piece;
        PointLaw law;
        law.base = &material_of(i);
        law.rho = at.rho;
        law.n_g = at.normal;
        law.coat = Coat{0.0f, 0.0f};
        law.coated = false;
        const DevMaterial& m = *law.base;
        if (m.coat_factor > 0.0f || m.coat_factor_texture >= 0) {
            const float3 w = barycentric(i, at.point);
            law.coat.factor = m.coat_factor;
            law.coat.roughness = m.coat_roughness;
            if (F_TEX && m.coat_factor_texture >= 0) {
                law.coat.factor *= texture_at(m.coat_factor_texture, uv_at(i, w), false).x;
            }
            if (F_TEX && m.coat_roughness_texture >= 0) {
                law.coat.roughness *= texture_at(m.coat_roughness_texture, uv_at(i, w), false).y;
            }
            law.coated = law.coat.factor > 0.0f;
        }
        law.shaded = smooth(i) || m.normal_texture >= 0;
        if (!law.shaded) {
            const Frame3 f = frame_of(i);
            law.shading = at.back ? Frame3{f.t1, -f.t2, -f.m} : f;
            return law;
        }
        const ShadingNormals sn = normals_at(i, law.n_g, at.point, wo);
        law.shading = frame_about((!m.rough_law && !law.coated) ? sn.diffuse : sn.glossy);
        return law;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ __noinline__ Scatter scatter(const PointLaw& law, float3 wo, float lobe, float2 u) {
        Scatter out;
        float3 wi;
        float pdf = 0.0f;
        float3 weight = make_float3(0, 0, 0);
        if (law.coated) {
            // coated_sample: the technique by a keyed number of the lobe's, the coat lobe or the base's draw.
            const float u_technique = kuni(static_cast<std::uint64_t>(lobe * 16777216.0f), 2, 0, PURPOSE_LOBE);
            const float share = 0.5f * law.coat.factor;
            if (u_technique < share) {
                const float3 h =
                    to_world(law.shading, visible_normal(alpha_of(law.coat.roughness), to_local(law.shading, wo), u));
                wi = (2.0f * dot(wo, h)) * h - wo;
            } else if (law.base->rough_law) {
                wi = rough_sample_direction(*law.base, law.rho, law.shading, wo, lobe, u);
            } else {
                wi = square_direction(law.shading, u);
            }
            if (dot(law.shading.m, wo) > 0.0f) {
                const LawResponse c = coat_lobe(law.coat, law.shading, wo, wi);
                float3 base_f;
                float base_pdf;
                if (law.base->rough_law) {
                    const LawResponse b = rough_response(*law.base, law.rho, law.shading, wo, wi);
                    base_f = b.f;
                    base_pdf = b.pdf;
                } else {
                    const bool ok = dot(law.shading.m, wo) > 0.0f && dot(law.shading.m, wi) > 0.0f;
                    base_f = ok ? (1.0f / PI_F) * law.rho : make_float3(0, 0, 0);
                    base_pdf = dot(law.shading.m, wo) > 0.0f && dot(law.shading.m, wi) > 0.0f
                                   ? dot(law.shading.m, wi) / PI_F
                                   : 0.0f;
                }
                const float co = dot(law.shading.m, wo), ci = dot(law.shading.m, wi);
                if (co > 0.0f && ci > 0.0f) {
                    const float3 f = coat_attenuation(law.coat, co, ci) * base_f + c.f;
                    pdf = share * c.pdf + (1.0f - share) * base_pdf;
                    if (pdf > 0.0f) {
                        weight = (ci / pdf) * f;
                    }
                }
            }
        } else if (law.base->rough_law) {
            if (dot(law.shading.m, wo) > 0.0f) {
                wi = rough_sample_direction(*law.base, law.rho, law.shading, wo, lobe, u);
                const LawResponse r = rough_response(*law.base, law.rho, law.shading, wo, wi);
                pdf = r.pdf;
                if (r.pdf > 0.0f) {
                    weight = (dot(law.shading.m, wi) / r.pdf) * r.f;
                }
            } else {
                return out;
            }
        } else {
            wi = lambert_direction(law.shading, false, u);
            pdf = dot(law.shading.m, wi) / PI_F;
            weight = law.rho;
        }
        out.direction = wi;
        out.pdf = pdf;
        out.weight = weight;
        if (law.shaded && out.pdf > 0.0f && !same_side(law.n_g, law.shading.m, out.direction)) {
            return Scatter();
        }
        return out;
    }
#endif

#ifndef BOLT_LEAN_BODY
    __device__ __noinline__ Response respond(const PointLaw& law, float3 wo, float3 wi) {
        LawResponse r;
        if (law.coated) {
            const float co = dot(law.shading.m, wo), ci = dot(law.shading.m, wi);
            if (co > 0.0f && ci > 0.0f) {
                const LawResponse c = coat_lobe(law.coat, law.shading, wo, wi);
                float3 base_f;
                float base_pdf;
                if (law.base->rough_law) {
                    const LawResponse b = rough_response(*law.base, law.rho, law.shading, wo, wi);
                    base_f = b.f;
                    base_pdf = b.pdf;
                } else {
                    base_f = (1.0f / PI_F) * law.rho;
                    base_pdf = ci / PI_F;
                }
                r.f = coat_attenuation(law.coat, co, ci) * base_f + c.f;
                const float share = 0.5f * law.coat.factor;
                r.pdf = share * c.pdf + (1.0f - share) * base_pdf;
            }
        } else if (law.base->rough_law) {
            r = rough_response(*law.base, law.rho, law.shading, wo, wi);
        } else if (dot(law.shading.m, wo) > 0.0f && dot(law.shading.m, wi) > 0.0f) {
            r.f = (1.0f / PI_F) * law.rho;
            r.pdf = dot(law.shading.m, wi) / PI_F;
        }
        Response out;
        out.f = r.f;
        out.pdf = r.pdf;
        out.cosine = fabsf(dot(law.shading.m, wi));
        return out;
    }
#endif

    // ---- one event of a path (pathtracer/estimator.hpp estimate_path, Direct::NEXT_EVENT, Count::ALL)
    // ------------------ The state of a path between its lines; it lives in memory and is touched once an event, never
    // across a trace.
    struct PathState {
        float3 L, weight;
        Roulette roulette;
        bool combined;
        float walk_pdf;
        float3 from_point;
        int left_piece;
        int k;
    };

    constexpr int MAX_LAMPS = 8;

    // What an event leaves for the lines that follow it: its connections' contributions and where their lines go, then
    // the next line of the walk.
    struct Conn {
        float3 pend;
        bool has_shadow;
        float3 shadow_dir;
        int shadow_piece;
        int lamps_used;
        float3 lamp_add[MAX_LAMPS], lamp_dir[MAX_LAMPS];
        float lamp_dist[MAX_LAMPS];
        float3 point;
        int piece;
        bool ended;
        float3 d;
        Resume next_resume;
        float next_branch_u;
        float carried;
    };

    // The end of a line, as the loop of raygen leaves it: what the event after it needs to be built, and the line's
    // passage.
    struct LineEnd {
        int kind;
        int piece;
        bool back;
        float3 point;
        Passage passage;
        float3 along;
        float cut;
    };

#ifndef BOLT_LEAN_BODY
    __device__ bool lights_is_piece(const LineEnd& e, int light_piece) {
        return e.kind == SURFACE && e.passage.sharp == 0 && (!e.back || e.piece == light_piece) && e.piece >= 0 &&
               plane_of(e.piece) == plane_of(light_piece);
    }
#endif

#ifndef BOLT_LEAN_BODY
    // The event at the end of a walk line: books its emission, draws its connections and its direction. False where the
    // path ends here (st.L is then its value); true with `cn` set where the connections' lines and the next line
    // follow.
    __device__ __noinline__ bool process_event(Ctx& c, PathState& st, const LineEnd& le, Conn& cn) {
        Event ev;
        if (le.kind == SURFACE) {
            ev = surface_event(le.piece, le.point, le.back);
        } else {
            ev.kind = le.kind;
        }
        ev.passage = le.passage;
        ev.along = le.along;
        ev.cut = le.cut;
        const int k = st.k;
        if (params.max_events > 0 && k >= params.max_events) {
            // The line that left the last event, followed for its straight hit of an emitter, the sky or a disc only,
            // weighted against the connection's density (13.1): the cap ends the events, not the pair. Nothing else of
            // it counts.
            if (le.passage.sharp == 0 && st.combined) {
                if (le.kind == SURFACE) {
                    const Event hit = surface_event(le.piece, le.point, le.back);
                    if (hit.kind == SURFACE) {
                        const float pl = light_pdf(hit, st.from_point);
                        const float cw = st.walk_pdf * st.walk_pdf / (st.walk_pdf * st.walk_pdf + pl * pl);
                        st.L = st.L + (cw * st.weight) * hit.emitted;
                    }
                } else if (le.kind == SINK) {
                    for (int l = 0; l < lamp_count(); ++l) {
                        if (lamp_delta(l)) {
                            continue;
                        }
                        const float pl = lamp_pdf(l, le.along);
                        const float w = st.walk_pdf * st.walk_pdf / (st.walk_pdf * st.walk_pdf + pl * pl);
                        st.L = st.L + (w * st.weight) * lamp_radiance(l, le.along);
                    }
                }
            }
            return false;
        }
        // The keyed numbers of this event: the path's rounds were made once at the sample's start, the event's round
        // once here, then one round a number (the same values as keyed_uniform(stream, sample, k, purpose), bit for
        // bit).
        const std::uint64_t he = key_event(c.path, static_cast<std::uint64_t>(k));
        auto u = [&](std::uint64_t purpose) { return key_number(he, purpose); };
        const float3 from_point = st.from_point;
        const int left_piece = st.left_piece;
        const float area = params.scene.light_count > 0 ? params.scene.light_cdf[params.scene.light_count - 1] : 0.0f;
        // the weight a chain of sharp events was stopped with is booked
        if (ev.cut > 0.0f) {
            atomicAdd(params.cut, ev.cut);
        }
        const Passage& ps = ev.passage;
        st.L = st.L + st.weight * ps.emitted;
        st.weight = st.weight * ps.weight;
        if (ev.kind != SURFACE) {
            if (ev.kind == SINK) {
                st.L = st.L + st.weight * params.scene.environment;
                const bool whole = k == 0 || ps.sharp > 0;
                for (int l = 0; l < lamp_count(); ++l) {
                    if (lamp_delta(l) || (!whole && !st.combined)) {
                        continue;
                    }
                    float w = 1.0f;
                    if (!whole) {
                        const float pl = lamp_pdf(l, ev.along);
                        w = st.walk_pdf * st.walk_pdf / (st.walk_pdf * st.walk_pdf + pl * pl);
                    }
                    st.L = st.L + (w * st.weight) * lamp_radiance(l, ev.along);
                }
            }
            return false;
        }
        // A surface in the plane of the event the line left, facing the other way: the walk's own hit (docs 2).
        const bool gap = k > 0 && ps.sharp == 0 && left_piece >= 0 && plane_of(left_piece) == plane_of(ev.piece);
        if (k == 0 || ps.sharp > 0 || gap) {
            st.L = st.L + st.weight * ev.emitted;
        } else if (st.combined && ps.sharp == 0) {
            const float pl = light_pdf(ev, from_point);
            const float cw = st.walk_pdf * st.walk_pdf / (st.walk_pdf * st.walk_pdf + pl * pl);
            st.L = st.L + (cw * st.weight) * ev.emitted;
        }
        const bool lambert = !F_LAW || ev.lambert;
        const float3 wo = -ev.along;
        PointLaw law;  // the law at this event, built once for the connection, the lamps and the direction
        if (!lambert) {
            law = law_at(ev, wo);
        }
        // 1. What the event's connections would add if nothing stood in the way, and where their lines go: nothing
        // of the event is live across a trace (only these small records), the traces come last.
        float3 pend =
            make_float3(0, 0, 0);  // the emitter's connection: its contribution before the line's passage st.weight
        bool has_shadow = false;
        float3 shadow_dir = make_float3(0, 0, 0);
        int shadow_piece = -1;
        if (area > 0.0f) {
            const LightPoint lp =
                light(u(PURPOSE_EMITTER), make_float2(u(PURPOSE_EMITTER_U), u(PURPOSE_EMITTER_V)), ev.point);
            if (lp.weight > 0.0f) {
                const float3 wn = lp.direction;
                float cos_p = 0.0f;
                Response r;
                if (lambert) {
                    cos_p = dot(ev.normal, wn);
                } else {
                    r = respond(law, wo, wn);
                    cos_p = r.pdf > 0.0f ? r.cosine : 0.0f;
                }
                if (cos_p > 0.0f) {
                    has_shadow = true;
                    shadow_dir = wn;
                    shadow_piece = lp.piece;
                    if (lambert) {
                        pend = (cos_p * lp.weight / PI_F * 1.0f) * (st.weight * (ev.rho * lp.emitted));
                    } else {
                        const float pl = 1.0f / lp.weight;
                        const float w = pl * pl / (pl * pl + r.pdf * r.pdf);
                        pend = (cos_p * lp.weight * w) * (st.weight * (r.f * lp.emitted));
                    }
                }
            }
        }
        int lamps_used = 0;
        for (int l = 0; l < lamp_count(); ++l) {
            const bool delta = lamp_delta(l);
            const std::uint64_t slot = (static_cast<std::uint64_t>(l + 1) << 32) | static_cast<std::uint64_t>(k);
            const std::uint64_t hs = key_event(c.path, slot);
            const LampDraw ld = lamp_toward(
                l, ev.point, make_float2(key_number(hs, PURPOSE_EMITTER_U), key_number(hs, PURPOSE_EMITTER_V)));
            if (!(ld.value.x > 0.0f || ld.value.y > 0.0f || ld.value.z > 0.0f)) {
                continue;
            }
            float cos_p = 0.0f;
            Response r;
            if (lambert) {
                cos_p = dot(ev.normal, ld.direction);
            } else {
                r = respond(law, wo, ld.direction);
                cos_p = r.pdf > 0.0f ? r.cosine : 0.0f;
            }
            if (!(cos_p > 0.0f)) {
                continue;
            }
            if (lambert) {
                cn.lamp_add[lamps_used] = (cos_p / PI_F) * (st.weight * (ev.rho * ld.value));
            } else {
                const float w = !delta ? ld.pdf * ld.pdf / (ld.pdf * ld.pdf + r.pdf * r.pdf) : 1.0f;
                cn.lamp_add[lamps_used] = (cos_p * w) * (st.weight * (r.f * ld.value));
            }
            cn.lamp_dir[lamps_used] = ld.direction;
            cn.lamp_dist[lamps_used] = ld.distance;
            ++lamps_used;
        }
        // 2. The continuation: the direction, the st.roulette, the next line's start.
        const float3 point = ev.point;
        const int piece = ev.piece;
        const bool back = ev.back;
        float3 d = make_float3(0, 0, 0);
        float next_pdf = 0.0f;
        bool ended = false;
        if (lambert) {
            st.weight = st.weight * ev.rho;
        } else {
            const Scatter sc =
                scatter(law, wo, u(PURPOSE_LOBE), make_float2(u(PURPOSE_DIRECTION_U), u(PURPOSE_DIRECTION_V)));
            if (!(sc.pdf > 0.0f)) {
                ended = true;
            } else {
                st.weight = st.weight * sc.weight;
                d = sc.direction;
                next_pdf = sc.pdf;
            }
        }
        if (!ended) {
            const float q = roulette_survival(st.roulette, maxc(st.weight));
            if (q < 1.0f) {
                if (!(u(PURPOSE_ROULETTE) < q)) {
                    ended = true;
                } else {
                    st.weight = (1.0f / q) * st.weight;
                }
            }
        }
        if (!ended && params.max_events > 0 && k == params.max_events - 1) {
            // The last event: it has taken its direct light. A Lambert path stops here; a path of the law goes on for
            // one line (above).
            c.capped += maxc(st.weight);
            ended = lambert;
        }
        Resume next_resume;
        float next_branch_u = 0.0f;
        if (!ended) {
            if (lambert) {
                const Frame3 f = frame_of(piece);
                d = lambert_direction(f, back, make_float2(u(PURPOSE_DIRECTION_U), u(PURPOSE_DIRECTION_V)));
                st.combined = false;
            } else {
                st.combined = true;
                st.from_point = point;
                st.walk_pdf = next_pdf;
            }
            next_resume = resume_from(ev, d);
            next_branch_u = key_number(key_event(c.path, static_cast<std::uint64_t>(k + 1)), PURPOSE_BRANCH);
        }
        cn.pend = pend;
        cn.has_shadow = has_shadow;
        cn.shadow_dir = shadow_dir;
        cn.shadow_piece = shadow_piece;
        cn.lamps_used = lamps_used;
        cn.point = point;
        cn.piece = piece;
        cn.ended = ended;
        cn.d = d;
        cn.next_resume = next_resume;
        cn.next_branch_u = next_branch_u;
        cn.carried = maxc(st.weight);
        if (!ended) {
            st.left_piece = piece;
        }
        return true;
    }
#endif

}  // namespace

#if defined(BOLT_NO_LAW) && defined(BOLT_NO_TEX) && defined(BOLT_NO_SHARP) && defined(BOLT_NO_COVER) &&                \
    defined(BOLT_NO_LAMPS)
// The lean body (no law, no textures, no sharp events, no partial coverage, no lamps without geometry): every line is
// one segment and every surface is Lambert, so an event is straight code: the walk line's hit, the connection to the
// emitter (one more trace), the direction. The path's state is plain locals, nothing is handed by reference, and what
// lives across a trace is kept to what the trace's answer needs (the hand-in lists it): what can be read again after
// the trace (the material, the frame, the pixel's key, the sample's number) is read again, and the direction waits for
// the connection's answer. The same estimator and the same keyed numbers as the general body, in the same order.
#define LEAN_SAMPLE() static_cast<std::uint64_t>(params.first_sample + sample_index)
extern "C" __global__ void __raygen__control() {
    unsigned segments = 0;
    unsigned long long finished = 0;
    float capped = 0.0f;                   // the weight the cap of events cut
    unsigned pixel = 0, sample_index = 0;  // the work item the thread is on
    const float area = params.scene.light_count > 0 ? params.scene.light_cdf[params.scene.light_count - 1] : 0.0f;

    float3 L = make_float3(0, 0, 0), weight = make_float3(1, 1, 1);
    float roulette_reference = 1.0f;
    int k = -1, left_piece = -1;  // k < 0: the next sample starts
    float3 o = make_float3(0, 0, 0), d = make_float3(0, 0, 1);
    Resume from;
    while (true) {
        // What is read again after a trace comes from the work item's two numbers (pixel, sample), not from registers
        // kept.
        if (k < 0) {
            if (!next_work(pixel, sample_index)) {
                break;
            }
            L = make_float3(0, 0, 0);
            weight = make_float3(1, 1, 1);
            roulette_reference = params.roulette_from == 0 ? 1.0f : 0.0f;
            k = 0;
            left_piece = -1;
            const DevCamera& cam = params.camera;
            const int pj = static_cast<int>(pixel) / cam.width, pi = static_cast<int>(pixel) - pj * cam.width;
            const float xx = (2.0f * (pi + 0.5f) / cam.width - 1.0f) * cam.tan_half_x;
            const float yy = (2.0f * (pj + 0.5f) / cam.height - 1.0f) * cam.tan_half_y;
            o = cam.eye;
            d = normalize(cam.forward + xx * cam.right - yy * cam.up);
            from = Resume();
        }
        // The walk line.
        float t;
        bool back = false;
        const int i = nearest(o, d, from, t, back);
        ++segments;
        bool path_ended = false;
        if (i < 0) {
            L = L + weight * params.scene.environment;
            path_ended = true;
        } else if (back && !two_sided(i)) {
            path_ended = true;
        } else {
            const float3 point = o + t * d;
            // The keyed numbers of this event: the rounds over the stream and the sample, then over the event, once; a
            // number is then one round (the same values as keyed_uniform(stream, sample, k, purpose), bit for bit).
            const std::uint64_t he =
                key_event(key_path(static_cast<std::uint64_t>(pixel), LEAN_SAMPLE()), static_cast<std::uint64_t>(k));
            // A surface in the plane of the event the line left, facing the other way: the walk's own hit (docs 2).
            const bool gap = k > 0 && left_piece >= 0 && plane_of(left_piece) == plane_of(i);
            if (k == 0 || gap) {
                L = L + weight * material_of(i).emitted;
            }
            // The connection to the emitter: what it adds if nothing is in the way, and its line.
            float3 pend = make_float3(0, 0, 0);
            bool has_shadow = false;
            float3 shadow_dir = make_float3(0, 0, 0);
            int shadow_piece = -1;
            if (area > 0.0f) {
                const LightPoint lp =
                    light(key_number(he, PURPOSE_EMITTER),
                          make_float2(key_number(he, PURPOSE_EMITTER_U), key_number(he, PURPOSE_EMITTER_V)), point);
                if (lp.weight > 0.0f) {
                    const float3 wn = lp.direction;
                    const float3 mm = normal_m(i);
                    const float cos_p = dot(back ? -1.0f * mm : mm, wn);
                    if (cos_p > 0.0f) {
                        has_shadow = true;
                        shadow_dir = wn;
                        shadow_piece = lp.piece;
                        pend = (cos_p * lp.weight / PI_F * 1.0f) * (weight * (material_of(i).rho * lp.emitted));
                    }
                }
            }
            // The connection's line: one segment, reached where the first surface is the emitter's plane (its front, or
            // the emitter's own piece from behind).
            if (has_shadow) {
                float t2;
                bool back2 = false;
                const int j = nearest(point, shadow_dir, resume_after(i, shadow_dir), t2, back2);
                ++segments;
                if (j >= 0 && !(back2 && !two_sided(j)) && (!back2 || j == shadow_piece) &&
                    plane_of(j) == plane_of(shadow_piece)) {
                    L = L + pend;
                }
            }
            // The direction: the weight, the roulette, the next line (after the connection's answer).
            weight = weight * material_of(i).rho;
            bool ended = false;
            {
                const int events = k + 1;
                const float w = maxc(weight);
                float q;
                if (!(w > 0.0f)) {
                    q = 0.0f;
                } else if (events < params.roulette_from) {
                    q = 1.0f;
                } else if (events == params.roulette_from) {
                    roulette_reference = w;
                    q = 1.0f;
                } else {
                    q = w >= roulette_reference ? 1.0f : w / roulette_reference;
                }
                if (q < 1.0f) {
                    if (!(key_number(he, PURPOSE_ROULETTE) < q)) {
                        ended = true;
                    } else {
                        weight = (1.0f / q) * weight;
                    }
                }
            }
            if (!ended && params.max_events > 0 && k == params.max_events - 1) {
                // The last event has taken its direct light: the path stops here.
                capped += maxc(weight);
                ended = true;
            }
            if (ended) {
                path_ended = true;
            } else {
                d = lambert_direction(
                    frame_of(i), back,
                    make_float2(key_number(he, PURPOSE_DIRECTION_U), key_number(he, PURPOSE_DIRECTION_V)));
                from = resume_after(i, d);
                left_piece = i;
                k += 1;
                o = point;
            }
        }
        if (path_ended) {
            book_sample(pixel, L);
            ++finished;
            k = -1;
        }
    }
    atomicAdd(params.segments, static_cast<unsigned long long>(segments));
    atomicAdd(params.paths, finished);
    if (capped != 0.0f) {
        atomicAdd(params.cut, capped);
    }
}

#else
extern "C" __global__ void __raygen__control() {
    unsigned pixel = 0, sample_index = 0;  // the work item the thread is on
    Ctx c;
    unsigned long long segments = 0, finished = 0;

    const DevCamera& cam = params.camera;

    // ONE loop and ONE trace site for the whole pixel: every iteration traces one segment of one line, whatever the
    // line is (the walk's, the connection to an emitter, the connection to a lamp), and a path that ends starts the
    // thread's next sample at once, so the threads of a warp are at the same site together. What lives across the trace
    // is the line's own state (below); the path's state and the event's connections live in memory and are touched once
    // an event.
    enum { PH_WALK = 0, PH_AREA = 1, PH_LAMP = 2 };
    PathState st;
    Conn cn;
    LineEnd res;
    int phase = PH_WALK;
    float3 o = make_float3(0, 0, 0), d = make_float3(0, 0, 1);
    Resume from;
    float branch = 0.0f, carried = 0.0f;
    int target = -1, target_piece = -1;
    Passage pass;
    bool inside = false;
    int drawn = 0, rouletted = 0;
    float run = 0.0f, keep = 1.0f, left = 0.0f;
    int lamp_m = 0;
    bool new_sample = true;
    while (true) {
        if (new_sample) {
            if (!next_work(pixel, sample_index)) {
                break;
            }
            const int pj = static_cast<int>(pixel) / cam.width, pi = static_cast<int>(pixel) - pj * cam.width;
            c.stream = pixel;
            c.sample = static_cast<std::uint64_t>(params.first_sample + sample_index);
            c.path = key_path(c.stream, c.sample);
            st.L = make_float3(0, 0, 0);
            st.weight = make_float3(1, 1, 1);
            st.roulette = Roulette();
            st.roulette.from = params.roulette_from;
            st.roulette.reference = st.roulette.from == 0 ? 1.0f : 0.0f;
            st.combined = false;
            st.walk_pdf = 0.0f;
            st.from_point = make_float3(0, 0, 0);
            st.left_piece = -1;
            st.k = 0;
            phase = PH_WALK;
            o = cam.eye;
            {
                const float xx = (2.0f * (pi + 0.5f) / cam.width - 1.0f) * cam.tan_half_x;
                const float yy = (2.0f * (pj + 0.5f) / cam.height - 1.0f) * cam.tan_half_y;
                d = normalize(cam.forward + xx * cam.right - yy * cam.up);
            }
            from = Resume();
            branch = key_number(key_event(c.path, 0), PURPOSE_BRANCH);
            carried = 1.0f;
            target = -1;
            target_piece = -1;
            pass = Passage();
            inside = false;
            drawn = 0;
            rouletted = 0;
            run = 0.0f;
            new_sample = false;
        }
        float t;
        bool back = false;
        const int i = nearest(o, d, from, t, back);
        ++segments;
        bool done = false;
        if (phase == PH_LAMP) {
            // unoccluded: 0 where a surface stands in the way, else 1 - a of every partly covered surface crossed
            if (i < 0 || !(t < left)) {
                done = true;
            } else {
                const float a = coverage(i, o + t * d);
                if (!(a < 1.0f)) {
                    keep = 0.0f;
                    done = true;
                } else {
                    keep *= 1.0f - a;
                    left -= t;
                    o = o + t * d;
                    from = resume_after(i, d);
                }
            }
        } else {
            const bool shadow = phase == PH_AREA;
            Roulette* rptr = phase == PH_WALK ? &st.roulette : nullptr;
            do {
                if (i < 0) {
                    res.kind = SINK;
                    res.passage = pass;
                    res.along = d;
                    res.cut = 0.0f;
                    done = true;
                    break;
                }
                const float a = coverage(i, o + t * d);
                if (a < 1.0f) {
                    bool passes;
                    if (shadow) {
                        passes = !(plane_of(i) == target && (!back || i == target_piece));
                        if (passes) {
                            pass.weight = (1.0f - a) * pass.weight;
                        }
                    } else {
                        passes = !(branch_number(branch, drawn) < a);
                    }
                    if (passes) {
                        run += t;
                        o = o + t * d;
                        from = resume_after(i, d);
                        break;
                    }
                }
                const float segment = run + t;
                if (F_SHARP && material_of(i).smooth_glass) {
                    if (pass.sharp >= params.sharp_cut) {
                        res.kind = ABSORBED;
                        res.passage = pass;
                        res.cut = carried * maxc(pass.weight);
                        done = true;
                        break;
                    }
                    if (inside) {
                        pass.weight = pass.weight * volume_factor(material_of(i), segment);
                    }
                    const float ub = branch_number(branch, drawn);
                    const GlassBranch b = glass_branch(i, back, d, ub, o + t * d);
                    if (b.dropped) {
                        c.dropped += carried * maxc(pass.weight);
                        res.kind = ABSORBED;
                        res.passage = pass;
                        res.cut = 0.0f;
                        done = true;
                        break;
                    }
                    pass.weight = pass.weight * b.weight;
                    pass.sharp += 1;
                    inside = b.inside;
                    if (ends_by_roulette(rptr, carried, branch, pass, rouletted)) {
                        res.kind = ABSORBED;
                        res.passage = pass;
                        res.cut = 0.0f;
                        done = true;
                        break;
                    }
                    o = o + t * d;
                    from = resume_after(i, b.direction);
                    d = b.direction;
                    run = 0.0f;
                    break;
                }
                if (!F_SHARP || !is_sharp_triangle(i)) {
                    // The line ends at this surface: the event is built after the line, from its piece, point and side.
                    res.kind = (back && !two_sided(i)) ? ABSORBED : SURFACE;
                    res.piece = i;
                    res.back = back;
                    res.point = o + t * d;
                    res.passage = pass;
                    res.along = d;
                    res.cut = 0.0f;
                    done = true;
                    break;
                }
                Event e = surface_event(i, o + t * d, back);
                if (e.kind != SURFACE) {
                    res.kind = e.kind;
                    res.passage = pass;
                    res.along = d;
                    res.cut = 0.0f;
                    done = true;
                    break;
                }
                if (pass.sharp >= params.sharp_cut) {
                    res.kind = ABSORBED;
                    res.passage = pass;
                    res.cut = carried * maxc(pass.weight);
                    done = true;
                    break;
                }
                pass.emitted = pass.emitted + pass.weight * e.emitted;
                pass.weight = pass.weight * e.rho;
                pass.sharp += 1;
                if (ends_by_roulette(rptr, carried, branch, pass, rouletted)) {
                    res.kind = ABSORBED;
                    res.passage = pass;
                    res.cut = 0.0f;
                    done = true;
                    break;
                }
                o = e.point;
                bool dropped = false;
                d = mirror_branch(i, o, e.normal, d, &dropped);
                if (dropped) {
                    c.dropped += carried * maxc(pass.weight);
                    res.kind = ABSORBED;
                    res.passage = pass;
                    res.cut = 0.0f;
                    done = true;
                    break;
                }
                from = resume_after(i, d);
                run = 0.0f;
            } while (false);
        }
        if (!done) {
            continue;
        }
        // The line is finished: what it was for, then the next line (or the end of the path).
        bool path_ended = false, start_area = false;
        int lamp_next = 0;
        if (phase == PH_WALK) {
            if (!process_event(c, st, res, cn)) {
                path_ended = true;
            } else if (cn.has_shadow) {
                start_area = true;
            }
        } else if (phase == PH_AREA) {
            if (lights_is_piece(res, cn.shadow_piece)) {
                st.L = st.L + cn.pend * res.passage.weight;
            }
        } else {
            if (keep > 0.0f) {
                st.L = st.L + cn.lamp_add[lamp_m] * make_float3(keep, keep, keep);
            }
            lamp_next = lamp_m + 1;
        }
        if (!path_ended) {
            if (start_area) {
                phase = PH_AREA;
                o = cn.point;
                d = cn.shadow_dir;
                from = resume_after(cn.piece, d);
                branch = 0.0f;
                carried = 0.0f;
                target = plane_of(cn.shadow_piece);
                target_piece = cn.shadow_piece;
                pass = Passage();
                inside = false;
                drawn = 0;
                rouletted = 0;
                run = 0.0f;
            } else if (lamp_next < cn.lamps_used) {
                phase = PH_LAMP;
                lamp_m = lamp_next;
                o = cn.point;
                d = cn.lamp_dir[lamp_m];
                from = resume_after(cn.piece, d);
                keep = 1.0f;
                left = cn.lamp_dist[lamp_m];
            } else if (cn.ended) {
                path_ended = true;
            } else {
                phase = PH_WALK;
                st.k += 1;
                o = cn.point;
                d = cn.d;
                from = cn.next_resume;
                branch = cn.next_branch_u;
                carried = cn.carried;
                target = -1;
                target_piece = -1;
                pass = Passage();
                inside = false;
                drawn = 0;
                rouletted = 0;
                run = 0.0f;
            }
        }
        if (path_ended) {
            const float3 v = st.L;
            book_sample(pixel, v);
            ++finished;
            new_sample = true;
        }
    }
    atomicAdd(params.segments, segments);
    atomicAdd(params.paths, finished);
    if (c.dropped != 0.0f) {
        atomicAdd(params.dropped, c.dropped);
    }
    if (c.capped != 0.0f) {
        atomicAdd(params.cut, c.capped);
    }
}

#endif

extern "C" __global__ void __anyhit__skip_plane() {
    if (params.scene.plane[optixGetPrimitiveIndex()] == static_cast<int>(optixGetPayload_2())) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __closesthit__nearest() {
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
}

extern "C" __global__ void __miss__none() {
    optixSetPayload_1(0xffffffffu);
}
