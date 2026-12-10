// Arrays and pictures written to files and read back: numpy .npy (little-endian reals
// of the element's own size, "<f8" or "<f4", and int32, C order) and an 8-bit .ppm for
// a quick look.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "bolt/core/real.hpp"

namespace bolt {

    namespace npy_detail {
        // Writes count elements of `size` bytes from data under the numpy type descr.
        void write_bytes(const std::string& path, const void* data, std::size_t count,
                         std::size_t size, const char* descr,
                         const std::vector<std::size_t>& shape);
        // The numpy type of a real of `size` bytes ("<f8", "<f4"); throws for others.
        const char* real_descr(std::size_t size);
    }  // namespace npy_detail

    // Writes data, of the given shape, as a .npy file of its own real type (or int32).
    // Throws on failure.
    template <class T>
    void write_npy(const std::string& path, const std::vector<T>& data,
                   const std::vector<std::size_t>& shape) {
        static_assert(std::is_floating_point_v<T> || std::is_same_v<T, std::int32_t>);
        const char* descr =
            std::is_same_v<T, std::int32_t> ? "<i4" : npy_detail::real_descr(sizeof(T));
        npy_detail::write_bytes(path, data.data(), data.size(), sizeof(T), descr,
                                shape);
    }

    // One-dimensional arrays.
    template <class T>
    void write_npy(const std::string& path, const std::vector<T>& data) {
        write_npy(path, data, {data.size()});
    }

    // Reads a .npy file of reals of Real's own size / of int32, written as above,
    // flattened in C order (the type must match; throws otherwise). (read_npy_f8 keeps
    // its name.)
    std::vector<Real> read_npy_f8(const std::string& path);
    std::vector<std::int32_t> read_npy_i4(const std::string& path);

    // Writes a linear picture (height x width x 3, row-major from the top) as base.npy
    // and, displayed with gamma 2.2 and clipped to [0, 1], as base.ppm; its header, the
    // type and the numerical thresholds in force (numerics_text), as base.numerics.
    void write_picture(const std::string& base, int width, int height,
                       const std::vector<Real>& rgb);

}  // namespace bolt
