// A numpy .npy writer and reader of float64 and int32 (little-endian, C order) for the
// interface's and the empty table's index arrays and their read-back; io's write_npy holds
// float64 only and reads nothing.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bolt::npy {

    // Write a float64 / int32 array of the given shape (the product of the shape is the size).
    void write(const std::string& path, const std::vector<double>& data,
               const std::vector<long>& shape);
    void write(const std::string& path, const std::vector<int32_t>& data,
               const std::vector<long>& shape);
    inline void write(const std::string& path, const std::vector<double>& data) {
        write(path, data, {static_cast<long>(data.size())});
    }
    inline void write(const std::string& path, const std::vector<int32_t>& data) {
        write(path, data, {static_cast<long>(data.size())});
    }

    // Read an array written by write (the type must match; throws otherwise).
    std::vector<double> read_f8(const std::string& path);
    std::vector<int32_t> read_i4(const std::string& path);

}  // namespace bolt::npy
