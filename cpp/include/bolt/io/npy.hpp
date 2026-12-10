// Arrays and pictures written to files: numpy .npy (little-endian doubles, C order) and
// an 8-bit .ppm for a quick look.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace bolt {

    // Writes data, of the given shape, as a .npy file of float64. Throws on failure.
    void write_npy(const std::string& path, const std::vector<double>& data,
                   const std::vector<std::size_t>& shape);

    // Writes a linear picture (height x width x 3, row-major from the top) as base.npy
    // and, displayed with gamma 2.2 and clipped to [0, 1], as base.ppm.
    void write_picture(const std::string& base, int width, int height,
                       const std::vector<double>& rgb);

}  // namespace bolt
