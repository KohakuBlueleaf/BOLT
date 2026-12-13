// The device programs of the OptiX realisation of the reference tracer (docs/implementation.md 7, 11, 13, 2): the
// same estimator as pathtracer/control.cpp and pathtracer/estimator.hpp, in single precision, over the same scene.
// One thread walks one sample of one pixel, iteratively. The nearest surface of a line comes from the hardware's
// traversal with an any-hit program that ignores the plane the line leaves (no ray offset, no epsilon); the surfaces
// of one plane at one point (the two depths of section 2) are resolved from the lists the host made.
#include <optix.h>

#include "bolt/pathtracer/optix/device_scene.h"
#include "device_math.cuh"

using namespace bolt::optix_control;

extern "C" {
__constant__ LaunchParams params;
}

#ifdef BOLT_LADDER_INLINE
#define BOLT_NEAREST_ATTR
#else
#define BOLT_NEAREST_ATTR __noinline__
#endif

// P2 switches (measurement only): params.ladder bits 16 no connection at all, 32 connection not traced, 64 every
// surface Lambert, 128 no texture and no normal map, 256 the keyed numbers by a cheap 32-bit hash, 512 no roulette (a
// path ends after ladder_lines events), 1024 print the sizes once.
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
    __device__ __forceinline__ bool smooth(int i) {
        return (params.scene.flags[i] & 2) != 0;
    }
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

    // scene/base_colour.cpp
    __device__ __noinline__ float3 base_colour(int i, float3 w) {
        const DevMaterial& m = material_of(i);
        if (m.base_texture < 0) {
            return m.rho;
        }
        const float4 c = texture_at(m.base_texture, uv_at(i, w), true);
        return m.rho * make_float3(c.x, c.y, c.z);
    }

    // The coverage of triangle i at the point p (13.5; pathtracer/point_data.cpp point_coverage).
    __device__ __noinline__ float coverage(int i, float3 p) {
        const DevMaterial& m = material_of(i);
        if (m.opacity_mode == 0 || (params.ladder & 128)) {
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

    __device__ bool same_side(float3 n_g, float3 n_lobe, float3 w) {
        return (dot(w, n_g) > 0.0f) == (dot(w, n_lobe) > 0.0f);
    }

    // The tangent frame of the triangle at a point (material/normal_map.cpp tangent_frame) and the mapped normal.
    struct TangentFrame {
        float3 t, b, n;
        bool valid;
    };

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
        if (m.normal_texture >= 0 && !(params.ladder & 128)) {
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

    __device__ Frame3 frame_about(float3 n) {
        const float3 a = fabsf(n.x) < 0.9f ? make_float3(1, 0, 0) : make_float3(0, 1, 0);
        const float3 t1 = normalize(cross(a, n));
        return {t1, cross(n, t1), n};
    }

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

    __device__ float kuni(std::uint64_t stream, std::uint64_t sample, std::uint64_t event, std::uint64_t purpose) {
        if (params.ladder & 256) {
            unsigned h = static_cast<unsigned>(stream) * 0x9e3779b1u ^ static_cast<unsigned>(sample) * 0x85ebca6bu ^
                         static_cast<unsigned>(event) * 0xc2b2ae35u ^ static_cast<unsigned>(purpose) * 0x27d4eb2fu;
            h ^= h >> 15;
            h *= 0x2c1b3c6du;
            h ^= h >> 12;
            h *= 0x297a2d39u;
            h ^= h >> 15;
            return static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
        }
        return keyed_uniform(stream, sample, event, purpose);
    }

    __device__ float roulette_survival(Roulette& r, float w) {
        if (params.ladder & 512) {
            return 1.0f;
        }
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
        std::uint64_t stream, sample;
        unsigned long long segments = 0;
        double dropped = 0.0;
    };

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
        e.rho = (m.base_texture < 0 || (params.ladder & 128)) ? m.rho : base_colour(i, barycentric(i, p));
        e.emitted = m.emitted;
        e.piece = i;
        e.back = back;
        e.lambert = (params.ladder & 64) || !smooth(i) && !m.rough_law &&
                                                !(m.coat_factor > 0.0f || m.coat_factor_texture >= 0) &&
                                                m.normal_texture < 0;
        return e;
    }

    // ---- the nearest surface of a line ------------------------------------------------------------------------
    __device__ BOLT_NEAREST_ATTR int nearest(Ctx& c, float3 o, float3 d, const Resume& from, float& t, bool& back) {
        c.segments += 1;
        int hit = -1;
        bool hit_back = false;
        t = INFINITE;
        if (from.past >= 0) {
            // A line that goes on from `past` toward the side it faces meets, at its origin, the surfaces of the plane
            // that face the other way and hold the origin (section 2).
            for (int s = params.scene.mate_start[from.past]; s < params.scene.mate_start[from.past + 1]; ++s) {
                const int k = params.scene.mates[s];
                if (!in_triangle(k, o)) {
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
                   (from.plane >= 0 && !(params.ladder & 2)) ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0,
                   1, 0, p0, p1, p2);
        if (p1 == 0xffffffffu) {
            back = false;
            return -1;
        }
        hit = static_cast<int>(p1);
        t = __uint_as_float(p0);
        hit_back = dot(d, normal_m(hit)) > 0.0f;
        // The surfaces of the plane at the point: of those the line meets there, the one met from behind first.
        const float3 x = o + t * d;
        const int mates_end = params.scene.mate_start[hit + 1];
        for (int s = params.scene.mate_start[hit]; s < mates_end; ++s) {
            const int k = params.scene.mates[s];
            if (!in_triangle(k, x)) {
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

    __device__ Resume resume_from(const Event& from, float3 d) {
        if (from.piece < 0) {
            return Resume();
        }
        return resume_after(from.piece, d);
    }

    // ---- mirrors and glass (11, 13.2) -------------------------------------------------------------------------------
    __device__ bool is_sharp_triangle(int i) {
        return material_of(i).mirror != 0 || material_of(i).smooth_glass != 0;
    }

    __device__ __noinline__ float3 mirror_branch(int i, float3 point, float3 facing, float3 d, bool* dropped) {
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

    __device__ __noinline__ GlassBranch glass_branch(int i, bool back, float3 d, float u, float3 point) {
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

    // ---- the line (pathtracer/control.cpp trace_ray) ----------------------------------------------------------------
    __device__ BOLT_NEAREST_ATTR void trace_ray(Ctx& c, Event& out, float3 o, float3 d, Resume from, float branch,
                                                int target, float carried, int target_piece, Roulette* roulette) {
        Passage pass;
        bool inside = false;
        int drawn = 0, rouletted = 0;
        float run = 0.0f;
        const bool shadow = target >= 0;
        auto next_branch = [&]() {
            const float u = drawn == 0 ? branch
                                       : kuni(static_cast<std::uint64_t>(branch * 16777216.0f),
                                              static_cast<std::uint64_t>(drawn), 0, PURPOSE_BRANCH);
            ++drawn;
            return u;
        };
        auto ends_by_roulette = [&]() {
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
        };
        auto stopped = [&]() {
            Event e;
            e.kind = ABSORBED;
            e.passage = pass;
            e.cut = carried * maxc(pass.weight);
            return e;
        };
        auto absorbed = [&]() {
            Event e;
            e.kind = ABSORBED;
            e.passage = pass;
            return e;
        };
        while (true) {
            float t;
            bool back = false;
            const int i = nearest(c, o, d, from, t, back);
            if (i < 0) {
                Event e;
                e.passage = pass;
                e.along = d;
                {
                    out = e;
                    return;
                }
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
                    passes = !(next_branch() < a);
                }
                if (passes) {
                    run += t;
                    o = o + t * d;
                    from = resume_after(i, d);
                    continue;
                }
            }
            const float segment = run + t;
            if (material_of(i).smooth_glass) {
                if (pass.sharp >= params.sharp_cut) {
                    {
                        out = stopped();
                        return;
                    }
                }
                if (inside) {
                    pass.weight = pass.weight * volume_factor(material_of(i), segment);
                }
                const float u = next_branch();
                const GlassBranch b = glass_branch(i, back, d, u, o + t * d);
                if (b.dropped) {
                    c.dropped += carried * maxc(pass.weight);
                    {
                        out = absorbed();
                        return;
                    }
                }
                pass.weight = pass.weight * b.weight;
                pass.sharp += 1;
                inside = b.inside;
                if (ends_by_roulette()) {
                    {
                        out = absorbed();
                        return;
                    }
                }
                o = o + t * d;
                from = resume_after(i, b.direction);
                d = b.direction;
                run = 0.0f;
                continue;
            }
            if (shadow && !is_sharp_triangle(i)) {
                // A shadow line ends at the first surface that is not passed: only its piece, side and passage are
                // read.
                Event e;
                e.kind = (back && !two_sided(i)) ? ABSORBED : SURFACE;
                e.piece = i;
                e.back = back;
                e.passage = pass;
                e.along = d;
                {
                    out = e;
                    return;
                }
            }
            Event e = surface_event(i, o + t * d, back);
            if (e.kind != SURFACE || !is_sharp_triangle(i)) {
                e.passage = pass;
                e.along = d;
                {
                    out = e;
                    return;
                }
            }
            if (pass.sharp >= params.sharp_cut) {
                {
                    out = stopped();
                    return;
                }
            }
            pass.emitted = pass.emitted + pass.weight * e.emitted;
            pass.weight = pass.weight * e.rho;
            pass.sharp += 1;
            if (ends_by_roulette()) {
                {
                    out = absorbed();
                    return;
                }
            }
            o = e.point;
            bool dropped = false;
            d = mirror_branch(i, o, e.normal, d, &dropped);
            if (dropped) {
                c.dropped += carried * maxc(pass.weight);
                {
                    out = absorbed();
                    return;
                }
            }
            from = resume_after(i, d);
            run = 0.0f;
        }
    }

    // A connection from the event along d over t_max: 0 where a surface stands in the way, else 1 - a of every partly
    // covered surface crossed (the control's unoccluded, no media).
    __device__ __noinline__ float3 unoccluded(Ctx& c, float3 point, int piece, float3 d, float t_max) {
        float3 o = point;
        Resume resume = piece < 0 ? Resume() : resume_after(piece, d);
        float keep = 1.0f, left = t_max;
        while (true) {
            float t;
            bool back = false;
            const int i = nearest(c, o, d, resume, t, back);
            if (i < 0 || !(t < left)) {
                break;
            }
            const float a = coverage(i, o + t * d);
            if (!(a < 1.0f)) {
                return make_float3(0, 0, 0);
            }
            keep *= 1.0f - a;
            left -= t;
            o = o + t * d;
            resume = resume_after(i, d);
        }
        return make_float3(keep, keep, keep);
    }

    // ---- next-event estimation toward the emitters (pathtracer/control.cpp light, light_pdf; primitive.cpp)
    // ---------- The solid angle of the triangle (a, b, c) seen from x and a point of it uniform in that angle, Arvo's
    // map; false where x is not strictly in front of the triangle's front side.
    __device__ __noinline__ bool triangle_point_seen(float3 p0, float3 p1, float3 p2, float3 x, float2 u, float3* point,
                                                     float* omega, float3* direction) {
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

    __device__ __noinline__ LightPoint light(float u, float2 uv, float3 x) {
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

    // The density with which light() draws the emitter a hit lies on, from x (0 if it is none or not seen).
    __device__ __noinline__ float light_pdf(const Event& hit, float3 x) {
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

    // ---- the lamps with no geometry and the sky (pathtracer/lamp_light.cpp) ---------------------------------------
    __device__ float3 about(float3 n, float cc, float phi) {
        const float3 h = fabsf(n.x) < 0.5f ? make_float3(1, 0, 0) : make_float3(0, 1, 0);
        const float3 a = normalize(h - dot(h, n) * n);
        const float3 b = cross(n, a);
        const float s = sqrtf(fmaxf(0.0f, 1.0f - cc * cc));
        return normalize((s * cosf(phi)) * a + (s * sinf(phi)) * b + cc * n);
    }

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

    __device__ float cap(const DevDirectional& l) {
        return 2.0f * PI_F * (1.0f - cosf(l.half_angle));
    }

    __device__ int lamp_count() {
        return params.scene.point_count + params.scene.spot_count + params.scene.directional_count +
               (params.scene.sky_width > 0 ? 1 : 0);
    }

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

    __device__ float3 sky_colour(int pixel) {
        return make_float3(params.scene.sky_rgb[3 * pixel], params.scene.sky_rgb[3 * pixel + 1],
                           params.scene.sky_rgb[3 * pixel + 2]);
    }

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

    struct LampDraw {
        float3 direction = make_float3(0, 0, 0);
        float distance = INFINITE;
        float3 value = make_float3(0, 0, 0);
        float pdf = 0.0f;
    };

    __device__ __noinline__ LampDraw lamp_toward(int l, float3 x, float2 u) {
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

    __device__ __noinline__ float lamp_pdf(int l, float3 d) {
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

    __device__ __noinline__ float3 lamp_radiance(int l, float3 d) {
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

    // ---- the laws of a smoothing event the albedo alone does not answer (docs/implementation.md 13.1, 13.4, 13.6)
    // -------- Written from the same paragraphs as material/gltf.cpp, ggx.hpp and clearcoat.cpp, over the tables the
    // host copies (rough_table_data); a host program compares the two (the largest relative difference is in the
    // hand-in).
    constexpr int NODES = 48;
    constexpr float F0_DIELECTRIC = 0.04f;

    struct Scatter {
        float3 direction = make_float3(0, 0, 0), weight = make_float3(0, 0, 0);
        float pdf = 0.0f;
    };

    struct Response {
        float3 f = make_float3(0, 0, 0);
        float pdf = 0.0f, cosine = 0.0f;
    };

    __device__ float alpha_of(float roughness) {
        return fmaxf(roughness * roughness, params.rough_alpha_min);
    }
    __device__ float ggx_d(float c, float a2) {
        const float q = c * c * (a2 - 1.0f) + 1.0f;
        return a2 / (PI_F * q * q);
    }
    // The same distribution with sin^2 of the half vector's angle taken from the vector itself (q = sin^2 + cos^2 a2):
    // in single precision 1 - c^2 loses all its digits where the half vector lies near the normal and a2 is 1e-8.
    __device__ float ggx_d_vec(float3 n, float3 h, float a2) {
        const float c = dot(n, h);
        const float3 t = h - c * n;
        const float q = dot(t, t) + c * c * a2;
        return a2 / (PI_F * q * q);
    }
    __device__ float smith_g1(float c, float a2) {
        return 2.0f * c / (c + sqrtf(a2 + (1.0f - a2) * c * c));
    }
    __device__ float smith_v(float co, float ci, float a2) {
        const float a = ci * sqrtf(co * co * (1.0f - a2) + a2);
        const float b = co * sqrtf(ci * ci * (1.0f - a2) + a2);
        return 0.5f / (a + b);
    }
    __device__ float3 to_world(const Frame3& f, float3 v) {
        return v.x * f.t1 + v.y * f.t2 + v.z * f.m;
    }
    __device__ float3 to_local(const Frame3& f, float3 v) {
        return make_float3(dot(v, f.t1), dot(v, f.t2), dot(v, f.m));
    }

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

    __device__ float axis(float value) {
        return (NODES - 1) * sqrtf(fminf(1.0f, fmaxf(0.0f, value)));
    }
    __device__ float bilinear(const float* t, float x, float y) {
        const int i = min(NODES - 2, static_cast<int>(x)), j = min(NODES - 2, static_cast<int>(y));
        const float fx = x - i, fy = y - j;
        auto at = [&](int a, int b) { return t[b * NODES + a]; };
        return (1.0f - fy) * ((1.0f - fx) * at(i, j) + fx * at(i + 1, j)) +
               fy * ((1.0f - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
    }
    __device__ float linear_table(const float* t, float y) {
        const int j = min(NODES - 2, static_cast<int>(y));
        const float fy = y - j;
        return (1.0f - fy) * t[j] + fy * t[j + 1];
    }
    __device__ float2 layer_albedo(float cos_o, float roughness) {
        const float x = axis(cos_o), y = axis(roughness);
        return make_float2(bilinear(params.scene.rough_a1, x, y), bilinear(params.scene.rough_a5, x, y));
    }
    __device__ float2 layer_mean(float roughness) {
        const float y = axis(roughness);
        return make_float2(linear_table(params.scene.rough_mean1, y), linear_table(params.scene.rough_mean5, y));
    }

    __device__ float3 schlick(float3 f0, float c) {
        const float x = fmaxf(0.0f, 1.0f - c);
        const float x5 = x * x * x * x * x;
        return f0 + x5 * (make_float3(1, 1, 1) - f0);
    }

    struct Layers {
        float metallic;
        float3 base, f0_dielectric;
        float roughness, a2;
        float2 mean;
        float3 fms_metal, fms_dielectric;
    };

    __device__ float3 multiple_scattering_weight(float3 f, float e1_avg) {
        auto one = [&](float v) { return v * v * e1_avg / (1.0f - v * (1.0f - e1_avg)); };
        return make_float3(one(f.x), one(f.y), one(f.z));
    }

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

    __device__ float3 layer_e(const Layers& l, float2 a) {
        return (a.x - a.y) * l.f0_dielectric + make_float3(a.y, a.y, a.y) + (1.0f - a.x) * l.fms_dielectric;
    }

    struct TermAlbedos {
        float3 specular, scatter, diffuse;
    };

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

    __device__ float scatter_total(float roughness) {
        return linear_table(params.scene.rough_total, axis(roughness));
    }

    struct Shares {
        float specular = 1.0f, scatter = 0.0f, diffuse = 0.0f;
    };

    __device__ float mean3f(float3 c) {
        return (c.x + c.y + c.z) / 3.0f;
    }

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

    __device__ float scatter_density(float roughness, float ci) {
        const float total = scatter_total(roughness);
        if (!(total > 0.0f)) {
            return 0.0f;
        }
        const float2 a = layer_albedo(ci, roughness);
        return fmaxf(0.0f, 1.0f - a.x) * ci / (PI_F * total);
    }

    __device__ float blend_row(const float* a, int j, float fy, int i) {
        return (1.0f - fy) * a[j * NODES + i] + fy * a[(j + 1) * NODES + i];
    }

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

    struct LawResponse {
        float3 f = make_float3(0, 0, 0);
        float pdf = 0.0f;
    };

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

    // The clear coat (13.6).
    struct Coat {
        float factor, roughness;
    };

    __device__ float coat_fresnel(float x) {
        const float m = 1.0f - fminf(1.0f, fmaxf(0.0f, x));
        const float m2 = m * m;
        return 0.04f + 0.96f * m2 * m2 * m;
    }
    __device__ float coat_lobe_albedo(float roughness, float mu) {
        const float2 a = layer_albedo(mu, roughness);
        return 0.04f * a.x + 0.96f * a.y;
    }
    __device__ float coat_attenuation(const Coat& c, float cos_o, float cos_i) {
        return 1.0f - c.factor * fmaxf(coat_lobe_albedo(c.roughness, cos_o), coat_lobe_albedo(c.roughness, cos_i));
    }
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
            if (m.coat_factor_texture >= 0 && !(params.ladder & 128)) {
                law.coat.factor *= texture_at(m.coat_factor_texture, uv_at(i, w), false).x;
            }
            if (m.coat_roughness_texture >= 0 && !(params.ladder & 128)) {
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

    // ---- one path (pathtracer/estimator.hpp estimate_path, Direct::NEXT_EVENT, Count::ALL) -------------------------
    __device__ bool lights_is_piece(const Event& e, int light_piece) {
        return e.kind == SURFACE && e.passage.sharp == 0 && (!e.back || e.piece == light_piece) && e.piece >= 0 &&
               plane_of(e.piece) == plane_of(light_piece);
    }

    __device__ float3 estimate_path(Ctx& c, int pi, int pj) {
        const DevCamera& cam = params.camera;
        float3 L = make_float3(0, 0, 0), weight = make_float3(1, 1, 1);
        auto u = [&](int event, std::uint64_t purpose) {
            return kuni(c.stream, c.sample, static_cast<std::uint64_t>(event), purpose);
        };
        bool combined = false;
        float walk_pdf = 0.0f;
        float3 from_point = make_float3(0, 0, 0);
        int left_piece = -1;
        const float xx = (2.0f * (pi + 0.5f) / cam.width - 1.0f) * cam.tan_half_x;
        const float yy = (2.0f * (pj + 0.5f) / cam.height - 1.0f) * cam.tan_half_y;
        const float3 d0 = normalize(cam.forward + xx * cam.right - yy * cam.up);
        Roulette roulette;
        roulette.from = params.roulette_from;
        roulette.reference = roulette.from == 0 ? 1.0f : 0.0f;
        Event ev;
        trace_ray(c, ev, cam.eye, d0, Resume(), u(0, PURPOSE_BRANCH), -1, 1.0f, -1, &roulette);
        const float area = params.scene.light_count > 0 ? params.scene.light_cdf[params.scene.light_count - 1] : 0.0f;
        for (int k = 0;; ++k) {
            c.dropped += 0.0;
            if ((params.ladder & 512) && k >= params.ladder_lines) {
                return L;
            }
            // the weight a chain of sharp events was stopped with is booked
            if (ev.cut > 0.0f) {
                atomicAdd(params.cut, static_cast<double>(ev.cut));
            }
            const Passage& ps = ev.passage;
            L = L + weight * ps.emitted;
            weight = weight * ps.weight;
            if (ev.kind != SURFACE) {
                if (ev.kind == SINK) {
                    L = L + weight * params.scene.environment;
                    const bool whole = k == 0 || ps.sharp > 0;
                    for (int l = 0; l < lamp_count(); ++l) {
                        if (lamp_delta(l) || (!whole && !combined)) {
                            continue;
                        }
                        float w = 1.0f;
                        if (!whole) {
                            const float pl = lamp_pdf(l, ev.along);
                            w = walk_pdf * walk_pdf / (walk_pdf * walk_pdf + pl * pl);
                        }
                        L = L + (w * weight) * lamp_radiance(l, ev.along);
                    }
                }
                return L;
            }
            // A surface in the plane of the event the line left, facing the other way: the walk's own hit (docs 2).
            const bool gap = k > 0 && ps.sharp == 0 && left_piece >= 0 && plane_of(left_piece) == plane_of(ev.piece);
            if (k == 0 || ps.sharp > 0 || gap) {
                L = L + weight * ev.emitted;
            } else if (combined && ps.sharp == 0) {
                const float pl = light_pdf(ev, from_point);
                const float cw = walk_pdf * walk_pdf / (walk_pdf * walk_pdf + pl * pl);
                L = L + (cw * weight) * ev.emitted;
            }
            const bool lambert = ev.lambert;
            const float3 wo = -ev.along;
            PointLaw law;  // the law at this event, built once for the connection, the lamps and the direction
            if (!lambert) {
                law = law_at(ev, wo);
            }
            // 1. What the event's connections would add if nothing stood in the way, and where their lines go: nothing
            // of the event is live across a trace (only these small records), the traces come last.
            float3 pend =
                make_float3(0, 0, 0);  // the emitter's connection: its contribution before the line's passage weight
            bool has_shadow = false;
            float3 shadow_dir = make_float3(0, 0, 0);
            int shadow_piece = -1;
            if (area > 0.0f && !(params.ladder & 16)) {
                const LightPoint lp = light(u(k, PURPOSE_EMITTER),
                                            make_float2(u(k, PURPOSE_EMITTER_U), u(k, PURPOSE_EMITTER_V)), ev.point);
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
                            pend = (cos_p * lp.weight / PI_F * 1.0f) * (weight * (ev.rho * lp.emitted));
                        } else {
                            const float pl = 1.0f / lp.weight;
                            const float w = pl * pl / (pl * pl + r.pdf * r.pdf);
                            pend = (cos_p * lp.weight * w) * (weight * (r.f * lp.emitted));
                        }
                    }
                }
            }
            constexpr int MAX_LAMPS = 8;
            float3 lamp_add[MAX_LAMPS], lamp_dir[MAX_LAMPS];
            float lamp_dist[MAX_LAMPS];
            int lamps_used = 0;
            for (int l = 0; l < ((params.ladder & 16) ? 0 : lamp_count()); ++l) {
                const bool delta = lamp_delta(l);
                const std::uint64_t slot = (static_cast<std::uint64_t>(l + 1) << 32) | static_cast<std::uint64_t>(k);
                const LampDraw ld = lamp_toward(l, ev.point,
                                                make_float2(kuni(c.stream, c.sample, slot, PURPOSE_EMITTER_U),
                                                            kuni(c.stream, c.sample, slot, PURPOSE_EMITTER_V)));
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
                    lamp_add[lamps_used] = (cos_p / PI_F) * (weight * (ev.rho * ld.value));
                } else {
                    const float w = !delta ? ld.pdf * ld.pdf / (ld.pdf * ld.pdf + r.pdf * r.pdf) : 1.0f;
                    lamp_add[lamps_used] = (cos_p * w) * (weight * (r.f * ld.value));
                }
                lamp_dir[lamps_used] = ld.direction;
                lamp_dist[lamps_used] = ld.distance;
                ++lamps_used;
            }
            // 2. The continuation: the direction, the roulette, the next line's start.
            const float3 point = ev.point;
            const int piece = ev.piece;
            const bool back = ev.back;
            float3 d = make_float3(0, 0, 0);
            float next_pdf = 0.0f;
            bool ended = false;
            if (lambert) {
                weight = weight * ev.rho;
            } else {
                const Scatter sc = scatter(law, wo, u(k, PURPOSE_LOBE),
                                           make_float2(u(k, PURPOSE_DIRECTION_U), u(k, PURPOSE_DIRECTION_V)));
                if (!(sc.pdf > 0.0f)) {
                    ended = true;
                } else {
                    weight = weight * sc.weight;
                    d = sc.direction;
                    next_pdf = sc.pdf;
                }
            }
            if (!ended) {
                const float q = roulette_survival(roulette, maxc(weight));
                if (q < 1.0f) {
                    if (!(u(k, PURPOSE_ROULETTE) < q)) {
                        ended = true;
                    } else {
                        weight = (1.0f / q) * weight;
                    }
                }
            }
            Resume next_resume;
            float next_branch_u = 0.0f;
            if (!ended) {
                if (lambert) {
                    const Frame3 f = frame_of(piece);
                    d = lambert_direction(f, back, make_float2(u(k, PURPOSE_DIRECTION_U), u(k, PURPOSE_DIRECTION_V)));
                    combined = false;
                } else {
                    combined = true;
                    from_point = point;
                    walk_pdf = next_pdf;
                }
                next_resume = resume_from(ev, d);
                next_branch_u = u(k + 1, PURPOSE_BRANCH);
            }
            // 3. The connections' lines (the event is needed only for the line's origin and its side).
            if (has_shadow) {
                Event shadow;
                bool reached;
                if (params.ladder & 32) {
                    reached = true;
                } else {
                    trace_ray(c, shadow, point, shadow_dir, resume_after(piece, shadow_dir), 0.0f,
                              plane_of(shadow_piece), 0.0f, shadow_piece, nullptr);
                    reached = lights_is_piece(shadow, shadow_piece);
                }
                if (reached) {
                    L = L + pend * shadow.passage.weight;
                }
            }
            for (int m = 0; m < lamps_used; ++m) {
                const float3 seen = (params.ladder & 32) ? make_float3(1, 1, 1)
                                                         : unoccluded(c, point, piece, lamp_dir[m], lamp_dist[m]);
                if (!(seen.x > 0.0f)) {
                    continue;
                }
                L = L + lamp_add[m] * seen;
            }
            if (ended) {
                return L;
            }
            left_piece = piece;
            trace_ray(c, ev, point, d, next_resume, next_branch_u, -1, maxc(weight), -1, &roulette);
        }
    }

}  // namespace

extern "C" __global__ void __raygen__control() {
    const uint3 idx = optixGetLaunchIndex();
    const int pi = static_cast<int>(idx.x), pj = static_cast<int>(idx.y);
    if (pi >= params.camera.width || pj >= params.camera.height) {
        return;
    }
    const std::size_t pixel = static_cast<std::size_t>(pj) * params.camera.width + pi;
    const std::uint64_t stream = static_cast<std::uint64_t>(pj) * static_cast<std::uint64_t>(params.camera.width) +
                                 static_cast<std::uint64_t>(pi);
    if ((params.ladder & 1024) && pi == 0 && pj == 0) {
        printf("SIZES Event %d Passage %d Ctx %d Resume %d LightPoint %d Response %d Scatter %d DevMaterial %d\n",
               (int)sizeof(Event), (int)sizeof(Passage), (int)sizeof(Ctx), (int)sizeof(Resume), (int)sizeof(LightPoint),
               (int)sizeof(Response), (int)sizeof(Scatter), (int)sizeof(DevMaterial));
    }
    Ctx c;
    c.stream = stream;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, q0 = 0.0, q1 = 0.0, q2 = 0.0;
    if (params.ladder & 1) {
        // The traversal ceiling (measurement only): the camera's lines and ladder_lines bounces a path by closest-hit
        // alone, directions about the normal by the keyed hash; no law, no connection.
        for (int s = 0; s < params.samples; ++s) {
            c.sample = static_cast<std::uint64_t>(params.first_sample + s);
            const DevCamera& cam = params.camera;
            const float xx = (2.0f * (pi + 0.5f) / cam.width - 1.0f) * cam.tan_half_x;
            const float yy = (2.0f * (pj + 0.5f) / cam.height - 1.0f) * cam.tan_half_y;
            float3 o = cam.eye, d = normalize(cam.forward + xx * cam.right - yy * cam.up);
            for (int k = 0; k < params.ladder_lines; ++k) {
                unsigned p0 = __float_as_uint(INFINITE), p1 = 0xffffffffu, p2 = 0xffffffffu;
                optixTrace(params.handle, o, d, 1.0e-4f, 1.0e30f, 0.0f, OptixVisibilityMask(255),
                           OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0, p1, p2);
                c.segments += 1;
                if (p1 == 0xffffffffu) {
                    break;
                }
                const int hit = static_cast<int>(p1);
                const float3 x = o + __uint_as_float(p0) * d;
                float3 n = normal_m(hit);
                if (dot(n, d) > 0.0f) {
                    n = -1.0f * n;
                }
                const float3 f = frame_of(hit).t1;
                d = lambert_direction(Frame3{f, cross(n, f), n}, false,
                                      make_float2(kuni(stream, c.sample, k, PURPOSE_DIRECTION_U),
                                                  kuni(stream, c.sample, k, PURPOSE_DIRECTION_V)));
                o = x;
            }
        }
        atomicAdd(params.segments, c.segments);
        atomicAdd(params.paths, static_cast<unsigned long long>(params.samples));
        return;
    }
    for (int s = 0; s < params.samples; ++s) {
        c.sample = static_cast<std::uint64_t>(params.first_sample + s);
        const float3 v = estimate_path(c, pi, pj);
        s0 += v.x;
        s1 += v.y;
        s2 += v.z;
        q0 += static_cast<double>(v.x) * v.x;
        q1 += static_cast<double>(v.y) * v.y;
        q2 += static_cast<double>(v.z) * v.z;
    }
    params.sum[3 * pixel] += s0;
    params.sum[3 * pixel + 1] += s1;
    params.sum[3 * pixel + 2] += s2;
    params.sumsq[3 * pixel] += q0;
    params.sumsq[3 * pixel + 1] += q1;
    params.sumsq[3 * pixel + 2] += q2;
    atomicAdd(params.segments, c.segments);
    atomicAdd(params.paths, static_cast<unsigned long long>(params.samples));
    if (c.dropped != 0.0) {
        atomicAdd(params.dropped, c.dropped);
    }
}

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
