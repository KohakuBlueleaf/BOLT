// The scene as the OptiX realisation of the reference tracer reads it: plain structures of single-precision
// numbers and indices, the same for the host that fills them and the device that reads them (no containers, no
// host-only types). Written from the scene the control reads (scene/types.hpp), nothing exported.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace bolt::optix_control {

    // A material as the device reads it.
    struct DevMaterial {
        float3 rho;
        float3 emitted;
        float3 attenuation;
        float ior;
        float opacity_cutoff, opacity_factor;
        int opacity_mode;     // 0 opaque, 1 mask, 2 blend
        int opacity_texture;  // -1 none
        int base_texture;     // -1 none
        int mirror;           // is_sharp: a mirror
        int smooth_glass;     // is_smooth_dielectric
        int rough_law;        // the glTF law of a rough surface (gltf, not the smooth dielectric)
        float metallic, roughness;
        float coat_factor, coat_roughness;
        int coat_factor_texture, coat_roughness_texture;  // -1 none
        int normal_texture;                               // -1: no normal map
        float normal_scale;
    };

    struct DevTexture {
        std::int64_t offset;  // into the word array
        int width, height, channels;
        int wrap_u, wrap_v;  // 0 repeat, 1 clamp, 2 mirror
        int nearest;
    };

    struct DevSpot {
        float3 position, axis, intensity;
        float inner_angle, outer_angle;
    };
    struct DevPoint {
        float3 position, intensity;
    };
    struct DevDirectional {
        float3 direction, irradiance;
        float half_angle;
    };

    // Everything the programs read, in device memory (pointers are device pointers).
    struct DevScene {
        int triangle_count;
        // Per triangle: three corners (float4, w unused), the frame (m, t1, t2 as float4), the corners' normals
        // (float4 x 3, all 0 for a flat triangle), the texture coordinates (float2 x 3).
        const float4* corners;
        const int* big_base;  // a triangle with a long list of plane-mates: where its 16^3 cells' offsets start in
                              // cell_off, else -1
        const int *cell_off,
            *cell_list;  // per cell, the mates (triangle numbers, ascending) whose widened box reaches it
        const unsigned long long*
            mate_mask;  // a triangle: which of 4x4x4 cells of its box its plane-mates' boxes reach
        const float4*
            tri_box;  // two a triangle: the corners' minimum and maximum (a prefilter for the plane-mates' test)
        const float4* frames;
        const float4* normals;
        const float2* uvs;
        const float4*
            tangents;  // per triangle three corners' tangents (xyz, w the handedness), all 0 where the file gave none
        const int* material;         // per triangle
        const int* plane;            // the plane group of the triangle
        const unsigned char* flags;  // bit 0 two-sided, bit 1 smooth
        // The triangles of the plane group that face the other way and whose footprint meets the triangle's: CSR.
        const int* mate_start;
        const int* mates;
        const unsigned char* tangent_flag;  // bit 0: the triangle has tangents
        const DevMaterial* materials;
        // The rough law's tables (material/gltf.hpp rough_table_data), 48 nodes.
        const float *rough_a1, *rough_a5, *rough_mean1, *rough_mean5, *rough_cumulative, *rough_total;
        const DevTexture* textures;
        const unsigned* texels;  // one RGBA8 word a texel
        const float* srgb;       // 256 entries
        // The emitters next-event estimation draws (smoothing emitters), by area: the triangles and their cumulative
        // areas.
        int light_count;
        const int* lights;
        const float* light_cdf;
        const int* light_of;  // per triangle: its index among the lights, or -1
        // The lamps with no geometry.
        int point_count, spot_count, directional_count;
        const DevPoint* points;
        const DevSpot* spots;
        const DevDirectional* directionals;
        int sky_width, sky_height;
        const float* sky_rgb;
        const float* sky_cdf;
        float3 environment;
    };

    struct DevCamera {
        float3 eye, forward, right, up;
        float tan_half_x, tan_half_y;
        int width, height;
    };

    struct LaunchParams {
        DevScene scene;
        DevCamera camera;
        std::uint64_t handle;  // the traversable
        int first_sample;  // the launch's work items are (pixel, sample) for the samples first_sample, first_sample +
                           // 1, ...
        unsigned* work;    // one: the next work item to give (pixel-major: item = pixel * work_samples + sample)
        unsigned work_samples;  // the samples of this launch
        unsigned work_total;    // the count of work items of this launch
        int roulette_from;      // the roulette's N: the first N events of a path never end by it
        int max_events;  // the most events a path has: the last takes its direct light, nothing goes on from it (0: no
                         // cap)
        int sharp_cut;   // sharp_cut_: the count of sharp events a passage may hold
        float bend_cosine, raise_fraction, raise_height;  // numerics' shading members
        float rough_alpha_min;
        const float* ref;  // per pixel and channel: the value the samples' differences are taken from (set after the
                           // first launch)
        float* part_d;     // per pixel and channel: this launch's sum of (sample - ref), in single precision
        float* part_d2;    // per pixel and channel: this launch's sum of (sample - ref)^2
        float* cut;        // one: this launch's weight the stop of the sharp chains absorbed
        float* dropped;    // one: this launch's weight of the branches dropped at smooth normals
        unsigned long long* paths;     // one: the paths finished
        unsigned long long* segments;  // one: the segments traced
    };

}  // namespace bolt::optix_control
