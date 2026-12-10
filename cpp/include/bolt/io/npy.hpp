// Arrays and pictures written to files and read back: numpy .npy (little-endian float64 and
// int32, C order) and an 8-bit .ppm for a quick look.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bolt {

    // Writes data, of the given shape, as a .npy file of float64. Throws on failure.
    void write_npy(const std::string& path, const std::vector<double>& data,
                   const std::vector<std::size_t>& shape);

    // The same for int32 (index arrays).
    void write_npy(const std::string& path, const std::vector<std::int32_t>& data,
                   const std::vector<std::size_t>& shape);
    // One-dimensional arrays of either type.
    void write_npy(const std::string& path, const std::vector<double>& data);
    void write_npy(const std::string& path, const std::vector<std::int32_t>& data);

    // Reads a .npy file of float64 / int32 written as above, flattened in C order (the type
    // must match; throws otherwise).
    std::vector<double> read_npy_f8(const std::string& path);
    std::vector<std::int32_t> read_npy_i4(const std::string& path);

    // Writes a linear picture (height x width x 3, row-major from the top) as base.npy
    // and, displayed with gamma 2.2 and clipped to [0, 1], as base.ppm.
    void write_picture(const std::string& base, int width, int height,
                       const std::vector<double>& rgb);

}  // namespace bolt
