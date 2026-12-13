// Single-precision vector arithmetic and the keyed numbers for the device programs of the OptiX realisation of the
// reference tracer. The keyed numbers are core/keyed.hpp's: integer arithmetic, so the device draws the same numbers.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace bolt::optix_control {

    __device__ constexpr float PI_F = 3.14159265358979323846f;

    __device__ __forceinline__ float3 operator+(float3 a, float3 b) {
        return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
    }
    __device__ __forceinline__ float3 operator-(float3 a, float3 b) {
        return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
    }
    __device__ __forceinline__ float3 operator-(float3 a) {
        return make_float3(-a.x, -a.y, -a.z);
    }
    __device__ __forceinline__ float3 operator*(float s, float3 a) {
        return make_float3(s * a.x, s * a.y, s * a.z);
    }
    __device__ __forceinline__ float3 operator*(float3 a, float3 b) {
        return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
    }
    __device__ __forceinline__ float dot(float3 a, float3 b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }
    __device__ __forceinline__ float3 cross(float3 a, float3 b) {
        return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
    }
    __device__ __forceinline__ float length(float3 a) {
        return sqrtf(dot(a, a));
    }
    __device__ __forceinline__ float3 normalize(float3 a) {
        return (1.0f / length(a)) * a;
    }
    __device__ __forceinline__ float3 f3(float4 a) {
        return make_float3(a.x, a.y, a.z);
    }
    __device__ __forceinline__ float maxc(float3 a) {
        return fmaxf(a.x, fmaxf(a.y, a.z));
    }
    __device__ __forceinline__ float sum3(float3 a) {
        return a.x + a.y + a.z;
    }

    // core/keyed.hpp: the finaliser of splitmix64 and the uniform number of a key (the top 24 bits: Real is float).
    __device__ __forceinline__ std::uint64_t mix64(std::uint64_t z) {
        z += 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    __device__ __forceinline__ float keyed_uniform(std::uint64_t stream, std::uint64_t sample, std::uint64_t event,
                                                   std::uint64_t purpose) {
        std::uint64_t h = mix64(stream);
        h = mix64(h ^ sample);
        h = mix64(h ^ event);
        h = mix64(h ^ purpose);
        return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
    }

    // The same number with its first rounds shared: the hash of the path (the rounds over the stream and the sample),
    // of an event of it (one round), then one round a number: keyed_uniform(s, p, e, k) equals
    // key_number(key_event(key_path(s, p), e), k) bit for bit.
    __device__ __forceinline__ std::uint64_t key_path(std::uint64_t stream, std::uint64_t sample) {
        return mix64(mix64(stream) ^ sample);
    }
    __device__ __forceinline__ std::uint64_t key_event(std::uint64_t path, std::uint64_t event) {
        return mix64(path ^ event);
    }
    __device__ __forceinline__ float key_number(std::uint64_t event_hash, std::uint64_t purpose) {
        return static_cast<float>(mix64(event_hash ^ purpose) >> 40) * (1.0f / 16777216.0f);
    }

    // The purposes of core/keyed.hpp, and the roulette's.
    enum : std::uint64_t {
        PURPOSE_EMITTER = 1,
        PURPOSE_EMITTER_U = 2,
        PURPOSE_EMITTER_V = 3,
        PURPOSE_DIRECTION_U = 4,
        PURPOSE_DIRECTION_V = 5,
        PURPOSE_FLIGHT = 6,
        PURPOSE_LOBE = 7,
        PURPOSE_BRANCH = 8,
        PURPOSE_ROULETTE = 11
    };

    struct Frame3 {
        float3 t1, t2, m;
    };

}  // namespace bolt::optix_control
