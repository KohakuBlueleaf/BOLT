#include "bolt/pathtracer/optix/optix_control.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/surface_law.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/optix/device_scene.h"
#include "bolt/pathtracer/optix/merge_partials.h"
#include "bolt/scene/texture.hpp"

namespace bolt {

    using namespace optix_control;

    namespace {

        // The reference of the sums (merge_partials.h) is the mean of the first launch, and again the mean of the
        // samples when their count first reaches this: an early sample can be far from the mean, and the sums of
        // squared differences to it would then hold its square many times.
        constexpr int REFERENCE_SAMPLES = 8;

        // The features a scene can hold, the bits of the module variants (device_programs.cu F_*).
        constexpr int FEATURE_LAW = 1, FEATURE_TEX = 2, FEATURE_SHARP = 4, FEATURE_COVER = 8, FEATURE_LAMPS = 16,
                      FEATURE_MATES = 32;

        void check_cuda(cudaError_t e, const char* what) {
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
            }
        }

        void check_optix(OptixResult r, const char* what) {
            if (r != OPTIX_SUCCESS) {
                throw std::runtime_error(std::string(what) + ": " + optixGetErrorName(r));
            }
        }

        template <class T> T* upload(const std::vector<T>& v, const char* what) {
            T* d = nullptr;
            const std::size_t bytes = std::max<std::size_t>(v.size(), 1) * sizeof(T);
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&d), bytes), what);
            if (!v.empty()) {
                check_cuda(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), what);
            }
            return d;
        }

        float3 to3(Vec3 v) {
            return make_float3(static_cast<Real>(v.x), static_cast<Real>(v.y), static_cast<Real>(v.z));
        }
        float4 to4(Vec3 v) {
            return make_float4(static_cast<Real>(v.x), static_cast<Real>(v.y), static_cast<Real>(v.z), 0.0f);
        }

        // The triangles of the scene's materials that are used.
        std::vector<char> used_materials(const Scene& s) {
            std::vector<char> used(s.materials.size(), 0);
            for (const Triangle& t : s.triangles) {
                used[static_cast<std::size_t>(t.material)] = 1;
            }
            return used;
        }

        // The closed footprints of two triangles of one plane meet: a corner of one in the other or two edges cross,
        // in the frame of the first.
        bool footprints_meet(const Triangle& a, const Triangle& b, const Frame& f) {
            auto flat = [&](Vec3 p) { return Vec2{dot(p - a.p[0], f.t1), dot(p - a.p[0], f.t2)}; };
            const std::array<Vec2, 3> ca{flat(a.p[0]), flat(a.p[1]), flat(a.p[2])},
                cb{flat(b.p[0]), flat(b.p[1]), flat(b.p[2])};
            auto inside = [](Vec2 q, const std::array<Vec2, 3>& c) {
                const Real area = cross(c[1] - c[0], c[2] - c[0]);
                const Real sign = area > 0.0 ? 1.0 : -1.0;
                for (int k = 0; k < 3; ++k) {
                    if (sign * cross(c[(k + 1) % 3] - c[k], q - c[k]) < 0.0) {
                        return false;
                    }
                }
                return area != 0.0;
            };
            for (const Vec2& q : ca) {
                if (inside(q, cb)) {
                    return true;
                }
            }
            for (const Vec2& q : cb) {
                if (inside(q, ca)) {
                    return true;
                }
            }
            auto crosses = [](Vec2 p, Vec2 q, Vec2 r, Vec2 s) {
                const Real d1 = cross(q - p, r - p), d2 = cross(q - p, s - p), d3 = cross(s - r, p - r),
                           d4 = cross(s - r, q - r);
                return ((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0)) && d1 != 0 && d2 != 0 && d3 != 0 && d4 != 0;
            };
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    if (crosses(ca[static_cast<std::size_t>(i)], ca[static_cast<std::size_t>((i + 1) % 3)],
                                cb[static_cast<std::size_t>(j)], cb[static_cast<std::size_t>((j + 1) % 3)])) {
                        return true;
                    }
                }
            }
            return false;
        }

        std::string read_file(const std::string& path) {
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                throw std::runtime_error("cannot read the device programs " + path);
            }
            std::ostringstream s;
            s << in.rdbuf();
            return s.str();
        }

        template <class T> struct Record {
            alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
            T data;
        };
        struct Empty {};

    }  // namespace

    std::string unread_by_optix_control(const Scene& scene) {
        if (!scene.media.empty()) {
            return "scene " + scene.name + ": a participating medium: the device side has no medium";
        }
        if (scene.points.size() + scene.spots.size() + scene.directionals.size() + 1 > 8) {
            return "scene " + scene.name + ": more than 8 lamps without geometry: the device side holds 8 a connection";
        }
        const std::vector<char> used = used_materials(scene);
        for (std::size_t m = 0; m < scene.materials.size(); ++m) {
            if (!used[m]) {
                continue;
            }
            const Material& x = scene.materials[m];
            if (x.gltf && x.transmission > 0.0 && !is_smooth_dielectric(x)) {
                return "scene " + scene.name + ": material " + std::to_string(m) +
                       " is a frosted dielectric (a transmitting surface other than the smooth one): the device side "
                       "has none";
            }
        }
        return "";
    }

    struct OptixControl::Impl {
        int width = 0, height = 0;
        OptixDeviceContext context = nullptr;
        OptixModule module = nullptr;
        OptixPipeline pipeline = nullptr;
        OptixProgramGroup raygen = nullptr, miss = nullptr, hit = nullptr;
        OptixShaderBindingTable sbt{};
        CUdeviceptr gas_buffer = 0;
        OptixTraversableHandle handle = 0;
        std::vector<void*> allocations;
        LaunchParams params{};
        // Per pixel and channel (3 a pixel): the reference, this launch's partial sums, and the totals (two singles
        // each).
        Real *d_ref = nullptr, *d_part_d = nullptr, *d_part_d2 = nullptr;
        Real *d_total_d_hi = nullptr, *d_total_d_lo = nullptr, *d_total_d2_hi = nullptr, *d_total_d2_lo = nullptr;
        Real *d_cut = nullptr, *d_dropped = nullptr;  // this launch's
        unsigned long long* d_paths = nullptr;
        unsigned* d_work = nullptr;  // the launch's work counter
        unsigned threads = 0;        // the threads of a launch: as many as the device holds at once
        unsigned long long* d_segments = nullptr;
        CUdeviceptr d_params = 0;
        long samples = 0;
        Real seconds = 0.0;
        Real per_sample_seconds = 0.0;
        Real steady_seconds = 0.0;
        Real cut_hi = 0.0, cut_lo = 0.0, dropped_hi = 0.0, dropped_lo = 0.0;  // the launches' stops, a compensated sum
        unsigned long long steady_segments = 0, segments_before = 0;
        int launches = 0;
        int features = 0;
        int variant = 0;

        template <class T> T* keep(const std::vector<T>& v, const char* what) {
            T* d = upload(v, what);
            allocations.push_back(d);
            return d;
        }
    };

    OptixControl::OptixControl(const Scene& scene, int device) : impl_(std::make_unique<Impl>()) {
        const std::string unread = unread_by_optix_control(scene);
        if (!unread.empty()) {
            throw std::invalid_argument(unread);
        }
        Impl& im = *impl_;
        im.width = scene.camera.width;
        im.height = scene.camera.height;
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        check_cuda(cudaFree(nullptr), "cudaFree");
        check_optix(optixInit(), "optixInit");
        OptixDeviceContextOptions options{};
        check_optix(optixDeviceContextCreate(nullptr, &options, &im.context), "optixDeviceContextCreate");

        // The tracer's own data: frames, plane groups, the emitters and their cumulative areas, the cut of the chains.
        const ControlTracer tracer(scene);
        const std::size_t n = scene.triangles.size();
        DevScene& ds = im.params.scene;
        ds.triangle_count = static_cast<int>(n);
        std::vector<float4> corners(3 * n), frames(3 * n), normals(3 * n, make_float4(0, 0, 0, 0));
        std::vector<float4> tri_box(2 * n);
        std::vector<float2> uvs(3 * n);
        std::vector<float4> tangents(3 * n, make_float4(0, 0, 0, 0));
        std::vector<unsigned char> tangent_flag(n, 0);
        std::vector<int> material(n), plane(n);
        std::vector<unsigned char> flags(n);
        for (std::size_t i = 0; i < n; ++i) {
            const Triangle& t = scene.triangles[i];
            for (std::size_t k = 0; k < 3; ++k) {
                corners[3 * i + k] = to4(t.p[k]);
                uvs[3 * i + k] = make_float2(static_cast<Real>(t.uv[k].x), static_cast<Real>(t.uv[k].y));
                if (t.smooth()) {
                    normals[3 * i + k] = to4(t.normal[k]);
                }
                if (t.has_tangent()) {
                    tangents[3 * i + k] =
                        make_float4(static_cast<Real>(t.tangent[k].x), static_cast<Real>(t.tangent[k].y),
                                    static_cast<Real>(t.tangent[k].z), static_cast<Real>(t.tangent_w[k]));
                    tangent_flag[i] = 1;
                }
            }
            const Frame& f = tracer.frames()[i];
            frames[3 * i] = to4(f.m);
            frames[3 * i + 1] = to4(f.t1);
            frames[3 * i + 2] = to4(f.t2);
            material[i] = t.material;
            plane[i] = tracer.planes()[i];
            flags[i] = static_cast<unsigned char>((t.two_sided ? 1 : 0) | (t.smooth() ? 2 : 0));
        }
        // The other-facing triangles of each plane group whose footprint meets a triangle's (the two depths of
        // docs/implementation.md 2): usually none.
        std::vector<std::vector<int>> mates(n);
        {
            std::map<int, std::vector<int>> groups;
            for (std::size_t i = 0; i < n; ++i) {
                groups[plane[i]].push_back(static_cast<int>(i));
            }
            for (const auto& [id, members] : groups) {
                static_cast<void>(id);
                if (members.size() < 2) {
                    continue;
                }
                const Vec3 ref = tracer.frames()[static_cast<std::size_t>(members[0])].m;
                std::vector<int> front, back;
                for (int i : members) {
                    (dot(tracer.frames()[static_cast<std::size_t>(i)].m, ref) >= 0.0 ? front : back).push_back(i);
                }
                if (front.empty() || back.empty()) {
                    continue;
                }
                auto box = [&](int i) {
                    const Triangle& t = scene.triangles[static_cast<std::size_t>(i)];
                    std::array<Vec3, 2> b{t.p[0], t.p[0]};
                    for (const Vec3& p : t.p) {
                        b[0] = {std::min(b[0].x, p.x), std::min(b[0].y, p.y), std::min(b[0].z, p.z)};
                        b[1] = {std::max(b[1].x, p.x), std::max(b[1].y, p.y), std::max(b[1].z, p.z)};
                    }
                    return b;
                };
                for (int a : front) {
                    const auto ba = box(a);
                    for (int b : back) {
                        const auto bb = box(b);
                        if (ba[0].x > bb[1].x || bb[0].x > ba[1].x || ba[0].y > bb[1].y || bb[0].y > ba[1].y ||
                            ba[0].z > bb[1].z || bb[0].z > ba[1].z) {
                            continue;
                        }
                        if (footprints_meet(scene.triangles[static_cast<std::size_t>(a)],
                                            scene.triangles[static_cast<std::size_t>(b)],
                                            tracer.frames()[static_cast<std::size_t>(a)])) {
                            mates[static_cast<std::size_t>(a)].push_back(b);
                            mates[static_cast<std::size_t>(b)].push_back(a);
                        }
                    }
                }
            }
        }
        std::vector<int> mate_start(n + 1, 0), mate_list;
        for (std::size_t i = 0; i < n; ++i) {
            std::sort(mates[i].begin(), mates[i].end());
            mate_start[i + 1] = mate_start[i] + static_cast<int>(mates[i].size());
            mate_list.insert(mate_list.end(), mates[i].begin(), mates[i].end());
        }
        // Materials and textures.
        std::vector<DevMaterial> mats(scene.materials.size());
        for (std::size_t m = 0; m < mats.size(); ++m) {
            const Material& x = scene.materials[m];
            DevMaterial& d = mats[m];
            d.rho = to3(x.rho);
            d.emitted = to3(x.emitted);
            d.attenuation = to3(x.attenuation);
            d.ior = static_cast<Real>(x.ior);
            d.opacity_cutoff = static_cast<Real>(x.opacity.cutoff);
            d.opacity_factor = static_cast<Real>(x.opacity.factor);
            d.opacity_mode = x.opacity.mode == AlphaMode::MASK ? 1 : x.opacity.mode == AlphaMode::BLEND ? 2 : 0;
            d.opacity_texture = x.opacity.texture;
            d.base_texture = x.base_texture;
            d.mirror = is_sharp(x) ? 1 : 0;
            d.smooth_glass = is_smooth_dielectric(x) ? 1 : 0;
            d.rough_law = x.gltf && !is_smooth_dielectric(x) ? 1 : 0;
            d.metallic = static_cast<Real>(x.metallic);
            d.roughness = static_cast<Real>(x.roughness);
            d.coat_factor = static_cast<Real>(x.coat.factor);
            d.coat_roughness = static_cast<Real>(x.coat.roughness);
            d.coat_factor_texture = x.coat.factor_texture;
            d.coat_roughness_texture = x.coat.roughness_texture;
            d.normal_texture = x.normal.present() ? x.normal.texture : -1;
            d.normal_scale = static_cast<Real>(x.normal.scale);
        }
        std::vector<DevTexture> texs(scene.textures.size());
        std::vector<unsigned> texels;  // one RGBA8 word a texel (grey replicated, alpha 255 where the image has none)
        for (std::size_t t = 0; t < texs.size(); ++t) {
            const Texture& x = scene.textures[t];
            DevTexture& d = texs[t];
            d.offset = static_cast<std::int64_t>(texels.size());  // in words
            d.width = x.image.width;
            d.height = x.image.height;
            d.channels = x.image.channels;
            d.wrap_u = x.wrap_u == Wrap::CLAMP ? 1 : x.wrap_u == Wrap::MIRROR ? 2 : 0;
            d.wrap_v = x.wrap_v == Wrap::CLAMP ? 1 : x.wrap_v == Wrap::MIRROR ? 2 : 0;
            d.nearest = x.nearest ? 1 : 0;
            const std::size_t count = static_cast<std::size_t>(d.width) * static_cast<std::size_t>(d.height);
            const std::size_t ch = static_cast<std::size_t>(d.channels);
            for (std::size_t p = 0; p < count; ++p) {
                const unsigned char* b = &x.image.bytes[p * ch];
                unsigned r = b[0], g = ch >= 3 ? b[1] : b[0], bl = ch >= 3 ? b[2] : b[0], a = 255u;
                if (ch == 2) {
                    a = b[1];
                } else if (ch == 4) {
                    a = b[3];
                }
                texels.push_back(r | (g << 8) | (bl << 16) | (a << 24));
            }
        }
        std::vector<Real> srgb(256);
        for (int k = 0; k < 256; ++k) {
            srgb[static_cast<std::size_t>(k)] = static_cast<Real>(srgb_to_linear(k));
        }
        // The emitters of the connection.
        std::vector<Real> light_cdf;
        for (Real c : tracer.light_cdf()) {
            light_cdf.push_back(static_cast<Real>(c));
        }
        ds.light_count = static_cast<int>(tracer.light_triangles().size());
        // The lamps with no geometry.
        std::vector<DevPoint> points;
        for (const PointLamp& p : scene.points) {
            points.push_back({to3(p.position), to3(p.intensity)});
        }
        std::vector<DevSpot> spots;
        for (const SpotLamp& s : scene.spots) {
            spots.push_back({to3(s.position), to3(s.axis), to3(s.intensity), static_cast<Real>(s.inner_angle),
                             static_cast<Real>(s.outer_angle)});
        }
        std::vector<DevDirectional> dirs;
        for (const DirectionalLamp& d : scene.directionals) {
            dirs.push_back({to3(d.direction), to3(d.irradiance), static_cast<Real>(d.half_angle)});
        }
        std::vector<Real> sky_rgb, sky_cdf;
        for (Real v : scene.sky.rgb) {
            sky_rgb.push_back(static_cast<Real>(v));
        }
        for (Real v : tracer.lamps().sky_cdf()) {
            sky_cdf.push_back(static_cast<Real>(v));
        }
        for (std::size_t i = 0; i < n; ++i) {
            float3 lo = make_float3(corners[3 * i].x, corners[3 * i].y, corners[3 * i].z), hi = lo;
            for (int k = 1; k < 3; ++k) {
                const float4 c = corners[3 * i + k];
                lo = make_float3(std::min(lo.x, c.x), std::min(lo.y, c.y), std::min(lo.z, c.z));
                hi = make_float3(std::max(hi.x, c.x), std::max(hi.y, c.y), std::max(hi.z, c.z));
            }
            tri_box[2 * i] = make_float4(lo.x, lo.y, lo.z, 0.0f);
            tri_box[2 * i + 1] = make_float4(hi.x, hi.y, hi.z, 0.0f);
        }
        ds.tri_box = im.keep(tri_box, "tri_box");
        // The plane-mates' map: for each triangle, which of 4 x 4 x 4 cells of its box are reached by the box of any of
        // its mates, each widened by 2e-4 (1 + the largest coordinate), the margin that covers the device's rounding.
        std::vector<unsigned long long> mate_mask(n, 0ull);
        for (std::size_t i = 0; i < n; ++i) {
            if (mates[i].empty()) {
                continue;
            }
            const Real lo[3] = {tri_box[2 * i].x, tri_box[2 * i].y, tri_box[2 * i].z};
            const Real hi[3] = {tri_box[2 * i + 1].x, tri_box[2 * i + 1].y, tri_box[2 * i + 1].z};
            unsigned long long mask = 0ull;
            for (int k : mates[i]) {
                const Real mlo[3] = {tri_box[2 * k].x, tri_box[2 * k].y, tri_box[2 * k].z};
                const Real mhi[3] = {tri_box[2 * k + 1].x, tri_box[2 * k + 1].y, tri_box[2 * k + 1].z};
                Real big = 0.0;
                for (int a = 0; a < 3; ++a) {
                    big = std::max({big, std::abs(lo[a]), std::abs(hi[a]), std::abs(mlo[a]), std::abs(mhi[a])});
                }
                const Real margin = 2.0e-4 * (1.0 + big);
                int c0[3], c1[3];
                for (int a = 0; a < 3; ++a) {
                    const Real ext = hi[a] - lo[a];
                    if (!(ext > 0.0)) {
                        c0[a] = c1[a] = 0;
                        continue;
                    }
                    auto cell = [&](Real v) {
                        return std::min(3, std::max(0, static_cast<int>(std::floor((v - lo[a]) / ext * 4.0))));
                    };
                    c0[a] = cell(mlo[a] - margin);
                    c1[a] = cell(mhi[a] + margin);
                }
                for (int z = c0[2]; z <= c1[2]; ++z) {
                    for (int y = c0[1]; y <= c1[1]; ++y) {
                        for (int x = c0[0]; x <= c1[0]; ++x) {
                            mask |= 1ull << (x + 4 * y + 16 * z);
                        }
                    }
                }
            }
            mate_mask[i] = mask;
        }
        ds.mate_mask = im.keep(mate_mask, "mate_mask");
        // A triangle with more than 16 plane-mates gets 16 x 16 x 16 cells, each with the mates whose widened box
        // reaches it.
        std::vector<int> big_base(n, -1), cell_off, cell_list;
        for (std::size_t i = 0; i < n; ++i) {
            if (mates[i].size() <= 16) {
                continue;
            }
            constexpr int G = 16;
            const Real lo[3] = {tri_box[2 * i].x, tri_box[2 * i].y, tri_box[2 * i].z};
            const Real hi[3] = {tri_box[2 * i + 1].x, tri_box[2 * i + 1].y, tri_box[2 * i + 1].z};
            std::vector<std::vector<int>> cells(static_cast<std::size_t>(G) * G * G);
            for (int k : mates[i]) {  // ascending
                const Real mlo[3] = {tri_box[2 * k].x, tri_box[2 * k].y, tri_box[2 * k].z};
                const Real mhi[3] = {tri_box[2 * k + 1].x, tri_box[2 * k + 1].y, tri_box[2 * k + 1].z};
                Real big = 0.0;
                for (int a = 0; a < 3; ++a) {
                    big = std::max({big, std::abs(lo[a]), std::abs(hi[a]), std::abs(mlo[a]), std::abs(mhi[a])});
                }
                const Real margin = 2.0e-4 * (1.0 + big);
                int c0[3], c1[3];
                for (int a = 0; a < 3; ++a) {
                    const Real ext = hi[a] - lo[a];
                    if (!(ext > 0.0)) {
                        c0[a] = c1[a] = 0;
                        continue;
                    }
                    auto cell = [&](Real v) {
                        return std::min(G - 1, std::max(0, static_cast<int>(std::floor((v - lo[a]) / ext * G))));
                    };
                    c0[a] = cell(mlo[a] - margin);
                    c1[a] = cell(mhi[a] + margin);
                }
                for (int z = c0[2]; z <= c1[2]; ++z) {
                    for (int y = c0[1]; y <= c1[1]; ++y) {
                        for (int x = c0[0]; x <= c1[0]; ++x) {
                            cells[static_cast<std::size_t>(x + G * y + G * G * z)].push_back(k);
                        }
                    }
                }
            }
            big_base[i] = static_cast<int>(cell_off.size());
            for (const auto& c : cells) {
                cell_off.push_back(static_cast<int>(cell_list.size()));
                cell_list.insert(cell_list.end(), c.begin(), c.end());
            }
            cell_off.push_back(static_cast<int>(cell_list.size()));
        }
        if (cell_off.empty()) {
            cell_off.push_back(0);
        }
        if (cell_list.empty()) {
            cell_list.push_back(0);
        }
        ds.big_base = im.keep(big_base, "big_base");
        ds.cell_off = im.keep(cell_off, "cell_off");
        ds.cell_list = im.keep(cell_list, "cell_list");
        ds.corners = im.keep(corners, "corners");
        ds.frames = im.keep(frames, "frames");
        ds.normals = im.keep(normals, "normals");
        ds.uvs = im.keep(uvs, "uvs");
        ds.tangents = im.keep(tangents, "tangents");
        ds.tangent_flag = im.keep(tangent_flag, "tangent flags");
        {
            const RoughTableData rt = rough_table_data();
            auto table = [&](const Real* p, std::size_t count) {
                std::vector<Real> v(count);
                for (std::size_t k = 0; k < count; ++k) {
                    v[k] = static_cast<Real>(p[k]);
                }
                return v;
            };
            const std::size_t nn = static_cast<std::size_t>(rt.nodes) * static_cast<std::size_t>(rt.nodes);
            ds.rough_a1 = im.keep(table(rt.a1, nn), "a1");
            ds.rough_a5 = im.keep(table(rt.a5, nn), "a5");
            ds.rough_cumulative = im.keep(table(rt.cumulative, nn), "cumulative");
            ds.rough_mean1 = im.keep(table(rt.mean1, static_cast<std::size_t>(rt.nodes)), "mean1");
            ds.rough_mean5 = im.keep(table(rt.mean5, static_cast<std::size_t>(rt.nodes)), "mean5");
            ds.rough_total = im.keep(table(rt.total, static_cast<std::size_t>(rt.nodes)), "total");
        }
        ds.material = im.keep(material, "material");
        ds.plane = im.keep(plane, "plane");
        ds.flags = im.keep(flags, "flags");
        ds.mate_start = im.keep(mate_start, "mate_start");
        ds.mates = im.keep(mate_list, "mates");
        ds.materials = im.keep(mats, "materials");
        ds.textures = im.keep(texs, "textures");
        ds.texels = im.keep(texels, "texels");
        ds.srgb = im.keep(srgb, "srgb");
        ds.lights = im.keep(tracer.light_triangles(), "lights");
        ds.light_cdf = im.keep(light_cdf, "light_cdf");
        ds.light_of = im.keep(tracer.light_index(), "light_of");
        ds.point_count = static_cast<int>(points.size());
        ds.spot_count = static_cast<int>(spots.size());
        ds.directional_count = static_cast<int>(dirs.size());
        ds.points = im.keep(points, "points");
        ds.spots = im.keep(spots, "spots");
        ds.directionals = im.keep(dirs, "directionals");
        // The features the scene holds (the module variants of the device programs are named by them).
        im.features = 0;
        {
            const std::vector<char> in_use = used_materials(scene);
            for (std::size_t m = 0; m < mats.size(); ++m) {
                if (!in_use[m]) {
                    continue;
                }
                const DevMaterial& d = mats[m];
                if (d.rough_law || d.coat_factor > 0.0f || d.coat_factor_texture >= 0 || d.normal_texture >= 0) {
                    im.features |= FEATURE_LAW;
                }
                if (d.base_texture >= 0 || d.opacity_texture >= 0 || d.normal_texture >= 0 ||
                    d.coat_factor_texture >= 0 || d.coat_roughness_texture >= 0) {
                    im.features |= FEATURE_TEX;
                }
                if (d.mirror || d.smooth_glass) {
                    im.features |= FEATURE_SHARP;
                }
                if (d.opacity_mode != 0) {
                    im.features |= FEATURE_COVER;
                }
            }
            for (const Triangle& t : scene.triangles) {
                if (t.smooth()) {
                    im.features |= FEATURE_LAW;
                    break;
                }
            }
            if (!points.empty() || !spots.empty() || !dirs.empty() || !scene.sky.empty()) {
                im.features |= FEATURE_LAMPS;
            }
            if (!mate_list.empty()) {
                im.features |= FEATURE_MATES;
            }
        }
        ds.sky_width = scene.sky.empty() ? 0 : scene.sky.width;
        ds.sky_height = scene.sky.empty() ? 0 : scene.sky.height;
        ds.sky_rgb = im.keep(sky_rgb, "sky");
        ds.sky_cdf = im.keep(sky_cdf, "sky cdf");
        ds.environment = to3(scene.environment);
        DevCamera& cam = im.params.camera;
        cam.eye = to3(scene.camera.eye);
        cam.forward = to3(scene.camera.forward);
        cam.right = to3(scene.camera.right);
        cam.up = to3(scene.camera.up);
        cam.tan_half_x = static_cast<Real>(scene.camera.tan_half_x);
        cam.tan_half_y = static_cast<Real>(scene.camera.tan_half_y);
        cam.width = scene.camera.width;
        cam.height = scene.camera.height;
        im.params.sharp_cut = tracer.sharp_cut();
        im.params.roulette_from = ROULETTE_FROM_DEFAULT;
        im.params.max_events = EVENTS_DEFAULT;
        im.params.rough_alpha_min = static_cast<Real>(numerics().rough_alpha_min);
        im.params.bend_cosine = static_cast<Real>(numerics().shading_bend_cosine);
        im.params.raise_fraction = static_cast<Real>(numerics().shading_raise_fraction);
        im.params.raise_height = static_cast<Real>(numerics().shading_raise_height);

        // The acceleration structure over the triangles.
        CUdeviceptr vertices = reinterpret_cast<CUdeviceptr>(ds.corners);
        OptixBuildInput input{};
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = sizeof(float4);
        input.triangleArray.numVertices = static_cast<unsigned>(3 * n);
        input.triangleArray.vertexBuffers = &vertices;
        const unsigned geometry_flags = OPTIX_GEOMETRY_FLAG_NONE;
        input.triangleArray.flags = &geometry_flags;
        input.triangleArray.numSbtRecords = 1;
        OptixAccelBuildOptions build{};
        build.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        build.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};
        check_optix(optixAccelComputeMemoryUsage(im.context, &build, &input, 1, &sizes),
                    "optixAccelComputeMemoryUsage");
        CUdeviceptr temp = 0;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&temp), sizes.tempSizeInBytes), "gas temp");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&im.gas_buffer), sizes.outputSizeInBytes), "gas");
        check_optix(optixAccelBuild(im.context, nullptr, &build, &input, 1, temp, sizes.tempSizeInBytes, im.gas_buffer,
                                    sizes.outputSizeInBytes, &im.handle, nullptr, 0),
                    "optixAccelBuild");
        check_cuda(cudaDeviceSynchronize(), "gas build");
        cudaFree(reinterpret_cast<void*>(temp));
        im.params.handle = im.handle;

        // The pipeline.
        OptixModuleCompileOptions module_options{};
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions pipeline_options{};
        pipeline_options.usesMotionBlur = 0;
        pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_options.numPayloadValues = 3;
        pipeline_options.numAttributeValues = 2;
        pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_options.pipelineLaunchParamsVariableName = "params";
        pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        // The module: the smallest variant that holds the scene's features (BOLT_OPTIX_PTX_FILE overrides).
        std::string ptx_path;
        {
            const std::string variants = BOLT_OPTIX_VARIANTS;
            std::size_t at = 0;
            while (at < variants.size() && ptx_path.empty()) {
                const std::size_t end = variants.find('|', at);
                const std::string item = variants.substr(at, end == std::string::npos ? std::string::npos : end - at);
                at = end == std::string::npos ? variants.size() : end + 1;
                const std::size_t colon = item.find(':');
                if (colon == std::string::npos) {
                    continue;
                }
                const int held = std::atoi(item.substr(0, colon).c_str());
                if ((im.features & ~held) == 0) {
                    ptx_path = item.substr(colon + 1);
                    im.variant = held;
                    // A module of the same variant beside the program wins (a folder with a program and its modules).
                    char self[4096];
                    const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
                    if (n > 0) {
                        std::string dir(self, static_cast<std::size_t>(n));
                        dir = dir.substr(0, dir.find_last_of('/') + 1);
                        const std::string beside = dir + "device_programs_" + std::to_string(held) + ".ptx";
                        if (std::ifstream(beside).good()) {
                            ptx_path = beside;
                        }
                    }
                }
            }
            if (const char* forced = std::getenv("BOLT_OPTIX_PTX_FILE")) {
                ptx_path = forced;
                im.variant = -1;
            }
            if (ptx_path.empty()) {
                throw std::invalid_argument("scene " + scene.name + ": no module variant holds its features");
            }
            static const char* names[6] = {"law",   "textures",   "sharp events", "partial coverage",
                                           "lamps", "plane-mates"};
            std::string held_names, scene_names;
            for (int b = 0; b < 6; ++b) {
                if (im.variant >= 0 && (im.variant >> b) & 1) {
                    held_names += std::string(held_names.empty() ? "" : ", ") + names[b];
                }
                if ((im.features >> b) & 1) {
                    scene_names += std::string(scene_names.empty() ? "" : ", ") + names[b];
                }
            }
            std::printf("module variant %d (%s); the scene holds: %s\n", im.variant,
                        im.variant < 0 ? "forced by BOLT_OPTIX_PTX_FILE"
                                       : (held_names.empty() ? "no feature" : held_names.c_str()),
                        scene_names.empty() ? "no feature" : scene_names.c_str());
        }
        const std::string ptx = read_file(ptx_path);
        char log[4096];
        std::size_t log_size = sizeof log;
        check_optix(optixModuleCreate(im.context, &module_options, &pipeline_options, ptx.c_str(), ptx.size(), log,
                                      &log_size, &im.module),
                    (std::string("optixModuleCreate: ") + log).c_str());
        OptixProgramGroupOptions group_options{};
        auto make_group = [&](OptixProgramGroupDesc desc, OptixProgramGroup* out) {
            log_size = sizeof log;
            check_optix(optixProgramGroupCreate(im.context, &desc, 1, &group_options, log, &log_size, out),
                        (std::string("optixProgramGroupCreate: ") + log).c_str());
        };
        OptixProgramGroupDesc desc{};
        desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc.raygen.module = im.module;
        desc.raygen.entryFunctionName = "__raygen__control";
        make_group(desc, &im.raygen);
        desc = {};
        desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc.miss.module = im.module;
        desc.miss.entryFunctionName = "__miss__none";
        make_group(desc, &im.miss);
        desc = {};
        desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc.hitgroup.moduleCH = im.module;
        desc.hitgroup.entryFunctionNameCH = "__closesthit__nearest";
        desc.hitgroup.moduleAH = im.module;
        desc.hitgroup.entryFunctionNameAH = "__anyhit__skip_plane";
        make_group(desc, &im.hit);
        OptixProgramGroup groups[3] = {im.raygen, im.miss, im.hit};
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
        log_size = sizeof log;
        check_optix(optixPipelineCreate(im.context, &pipeline_options, &link, groups, 3, log, &log_size, &im.pipeline),
                    (std::string("optixPipelineCreate: ") + log).c_str());
        OptixStackSizes stack{};
        for (OptixProgramGroup g : groups) {
            check_optix(optixUtilAccumulateStackSizes(g, &stack, im.pipeline), "optixUtilAccumulateStackSizes");
        }
        unsigned dc_traversal = 0, dc_state = 0, continuation = 0;
        check_optix(optixUtilComputeStackSizes(&stack, 1, 0, 0, &dc_traversal, &dc_state, &continuation),
                    "optixUtilComputeStackSizes");
        check_optix(optixPipelineSetStackSize(im.pipeline, dc_traversal, dc_state, continuation, 1),
                    "optixPipelineSetStackSize");
        Record<Empty> rg, ms, hg;
        check_optix(optixSbtRecordPackHeader(im.raygen, &rg), "pack raygen");
        check_optix(optixSbtRecordPackHeader(im.miss, &ms), "pack miss");
        check_optix(optixSbtRecordPackHeader(im.hit, &hg), "pack hit");
        auto put = [&](const void* p, std::size_t bytes) {
            void* d = nullptr;
            check_cuda(cudaMalloc(&d, bytes), "sbt");
            check_cuda(cudaMemcpy(d, p, bytes, cudaMemcpyHostToDevice), "sbt");
            im.allocations.push_back(d);
            return reinterpret_cast<CUdeviceptr>(d);
        };
        im.sbt.raygenRecord = put(&rg, sizeof rg);
        im.sbt.missRecordBase = put(&ms, sizeof ms);
        im.sbt.missRecordStrideInBytes = sizeof ms;
        im.sbt.missRecordCount = 1;
        im.sbt.hitgroupRecordBase = put(&hg, sizeof hg);
        im.sbt.hitgroupRecordStrideInBytes = sizeof hg;
        im.sbt.hitgroupRecordCount = 1;

        // The sums.
        const std::size_t pixels = static_cast<std::size_t>(im.width) * static_cast<std::size_t>(im.height);
        const std::size_t values = 3 * pixels;
        for (Real** buffer : {&im.d_ref, &im.d_part_d, &im.d_part_d2, &im.d_total_d_hi, &im.d_total_d_lo,
                              &im.d_total_d2_hi, &im.d_total_d2_lo}) {
            check_cuda(cudaMalloc(reinterpret_cast<void**>(buffer), values * sizeof(Real)), "sums");
            check_cuda(cudaMemset(*buffer, 0, values * sizeof(Real)), "sums");
        }
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&im.d_work), sizeof(unsigned)), "work");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&im.d_cut), sizeof(Real)), "cut");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&im.d_dropped), sizeof(Real)), "dropped");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&im.d_paths), sizeof(unsigned long long)), "paths");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&im.d_segments), sizeof(unsigned long long)), "segments");
        check_cuda(cudaMemset(im.d_cut, 0, sizeof(Real)), "cut");
        check_cuda(cudaMemset(im.d_dropped, 0, sizeof(Real)), "dropped");
        check_cuda(cudaMemset(im.d_paths, 0, sizeof(unsigned long long)), "paths");
        check_cuda(cudaMemset(im.d_segments, 0, sizeof(unsigned long long)), "segments");
        im.params.work = im.d_work;
        {
            // The threads of a launch take work until none is left: enough to fill the device, however many it holds at
            // once.
            int sms = 0, per_sm = 0;
            check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
            check_cuda(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device), "threads");
            im.threads = static_cast<unsigned>(sms) * static_cast<unsigned>(per_sm);
        }
        im.params.ref = im.d_ref;
        im.params.part_d = im.d_part_d;
        im.params.part_d2 = im.d_part_d2;
        im.params.cut = im.d_cut;
        im.params.dropped = im.d_dropped;
        im.params.paths = im.d_paths;
        im.params.segments = im.d_segments;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&im.d_params), sizeof(LaunchParams)), "params");
    }

    OptixControl::~OptixControl() {
        if (!impl_) {
            return;
        }
        Impl& im = *impl_;
        for (void* p : im.allocations) {
            cudaFree(p);
        }
        for (Real* buffer : {im.d_ref, im.d_part_d, im.d_part_d2, im.d_total_d_hi, im.d_total_d_lo, im.d_total_d2_hi,
                             im.d_total_d2_lo}) {
            cudaFree(buffer);
        }
        cudaFree(im.d_cut);
        cudaFree(im.d_dropped);
        cudaFree(im.d_paths);
        cudaFree(im.d_work);
        cudaFree(im.d_segments);
        cudaFree(reinterpret_cast<void*>(im.d_params));
        cudaFree(reinterpret_cast<void*>(im.gas_buffer));
        if (im.pipeline) {
            optixPipelineDestroy(im.pipeline);
        }
        if (im.raygen) {
            optixProgramGroupDestroy(im.raygen);
        }
        if (im.miss) {
            optixProgramGroupDestroy(im.miss);
        }
        if (im.hit) {
            optixProgramGroupDestroy(im.hit);
        }
        if (im.module) {
            optixModuleDestroy(im.module);
        }
        if (im.context) {
            optixDeviceContextDestroy(im.context);
        }
    }

    void OptixControl::set_roulette_from(int n) {
        impl_->params.roulette_from = n;
    }

    void OptixControl::set_max_events(int n) {
        impl_->params.max_events = n;
    }

    namespace {

        // A compensated sum of singles (Neumaier): `hi` the sum, `lo` what the additions' roundings left out.
        void add_compensated(Real& hi, Real& lo, Real x) {
            const Real t = hi + x;
            lo += std::abs(hi) >= std::abs(x) ? (hi - t) + x : (x - t) + hi;
            hi = t;
        }

    }  // namespace

    void OptixControl::render(int first_sample, int samples, Real launch_seconds) {
        Impl& im = *impl_;
        const std::size_t pixels = static_cast<std::size_t>(im.width) * static_cast<std::size_t>(im.height);
        int done = 0;
        while (done < samples) {
            int batch = 1;
            if (im.per_sample_seconds > 0.0) {
                batch = std::max(1, static_cast<int>(launch_seconds / im.per_sample_seconds));
            }
            batch = std::min(batch, samples - done);
            // The work counter is an unsigned: a launch holds at most the samples whose items (and the threads' last,
            // failed takes) fit.
            const unsigned long long limit =
                (0xFFFFFFFFull - 2ull * im.threads) / static_cast<unsigned long long>(pixels);
            batch = static_cast<int>(std::min<unsigned long long>(static_cast<unsigned long long>(batch), limit));
            im.params.first_sample = first_sample + done;
            im.params.work_samples = static_cast<unsigned>(batch);
            im.params.work_total = static_cast<unsigned>(pixels) * static_cast<unsigned>(batch);
            check_cuda(cudaMemcpy(reinterpret_cast<void*>(im.d_params), &im.params, sizeof(LaunchParams),
                                  cudaMemcpyHostToDevice),
                       "params");
            check_cuda(cudaMemset(im.d_work, 0, sizeof(unsigned)), "work");
            check_cuda(cudaMemset(im.d_cut, 0, sizeof(Real)), "cut");
            check_cuda(cudaMemset(im.d_dropped, 0, sizeof(Real)), "dropped");
            unsigned long long paths_before = 0;
            check_cuda(cudaMemcpy(&paths_before, im.d_paths, sizeof(paths_before), cudaMemcpyDeviceToHost), "paths");
            const auto t0 = std::chrono::steady_clock::now();
            check_optix(optixLaunch(im.pipeline, nullptr, im.d_params, sizeof(LaunchParams), &im.sbt, im.threads, 1, 1),
                        "optixLaunch");
            merge_partials(3 * pixels,
                           im.samples == 0 ||
                               (im.samples < REFERENCE_SAMPLES && im.samples + batch >= REFERENCE_SAMPLES),
                           static_cast<Real>(im.samples + batch), im.d_ref, im.d_part_d, im.d_part_d2, im.d_total_d_hi,
                           im.d_total_d_lo, im.d_total_d2_hi, im.d_total_d2_lo);
            check_cuda(cudaDeviceSynchronize(), "launch");
            const Real secs = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
            im.seconds += secs;
            unsigned long long seg_now = 0, paths_now = 0;
            Real cut = 0.0, dropped = 0.0;
            check_cuda(cudaMemcpy(&seg_now, im.d_segments, sizeof(seg_now), cudaMemcpyDeviceToHost), "segments");
            check_cuda(cudaMemcpy(&paths_now, im.d_paths, sizeof(paths_now), cudaMemcpyDeviceToHost), "paths");
            check_cuda(cudaMemcpy(&cut, im.d_cut, sizeof(cut), cudaMemcpyDeviceToHost), "cut");
            check_cuda(cudaMemcpy(&dropped, im.d_dropped, sizeof(dropped), cudaMemcpyDeviceToHost), "dropped");
            if (paths_now - paths_before !=
                static_cast<unsigned long long>(pixels) * static_cast<unsigned long long>(batch)) {
                throw std::runtime_error("a launch finished " + std::to_string(paths_now - paths_before) +
                                         " paths, not " + std::to_string(pixels * static_cast<std::size_t>(batch)));
            }
            add_compensated(im.cut_hi, im.cut_lo, cut);
            add_compensated(im.dropped_hi, im.dropped_lo, dropped);
            if (im.launches > 0) {
                im.steady_seconds += secs;
                im.steady_segments += seg_now - im.segments_before;
            }
            im.segments_before = seg_now;
            ++im.launches;
            im.per_sample_seconds = secs / static_cast<Real>(batch);
            done += batch;
            im.samples += batch;
        }
    }

    OptixSums OptixControl::sums() const {
        const Impl& im = *impl_;
        OptixSums out;
        out.width = im.width;
        out.height = im.height;
        out.samples = im.samples;
        const std::size_t count = 3 * static_cast<std::size_t>(im.width) * static_cast<std::size_t>(im.height);
        std::vector<Real> ref(count), d_hi(count), d_lo(count), d2_hi(count), d2_lo(count);
        auto fetch = [&](std::vector<Real>& to, const Real* from, const char* what) {
            check_cuda(cudaMemcpy(to.data(), from, count * sizeof(Real), cudaMemcpyDeviceToHost), what);
        };
        fetch(ref, im.d_ref, "ref");
        fetch(d_hi, im.d_total_d_hi, "totals");
        fetch(d_lo, im.d_total_d_lo, "totals");
        fetch(d2_hi, im.d_total_d2_hi, "totals");
        fetch(d2_lo, im.d_total_d2_lo, "totals");
        // The samples' mean is the reference plus the mean difference; the sum of the squared differences to the mean
        // is the sum of the squares of the differences to the reference less n times the square of their mean.
        const Real n = static_cast<Real>(im.samples);
        out.mean.resize(count);
        out.m2.resize(count);
        for (std::size_t k = 0; k < count; ++k) {
            const Real sd = d_hi[k] + d_lo[k], sd2 = d2_hi[k] + d2_lo[k];
            out.mean[k] = ref[k] + sd / n;
            out.m2[k] = sd2 - sd * sd / n;
        }
        out.cut = im.cut_hi + im.cut_lo;
        out.dropped = im.dropped_hi + im.dropped_lo;
        check_cuda(cudaMemcpy(&out.paths, im.d_paths, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "paths");
        check_cuda(cudaMemcpy(&out.segments, im.d_segments, sizeof(unsigned long long), cudaMemcpyDeviceToHost),
                   "segments");
        out.seconds = im.seconds;
        out.steady_seconds = im.steady_seconds;
        out.steady_segments = im.steady_segments;
        out.launches = im.launches;
        return out;
    }

}  // namespace bolt
