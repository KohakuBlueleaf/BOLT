#include "bolt/io/npy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace bolt {

    namespace {

        template <class T>
        void write_any(const std::string& path, const std::vector<T>& data,
                       const std::vector<std::size_t>& shape, const char* descr) {
            std::size_t count = 1;
            std::string dims;
            for (std::size_t n : shape) {
                count *= n;
                dims += std::to_string(n) + ", ";
            }
            if (count != data.size()) {
                throw std::invalid_argument("write_npy: shape does not match the data");
            }
            if (shape.size() == 1) {
                dims.pop_back();
            } else {
                dims.resize(dims.size() - 2);
            }
            std::string header = std::string("{'descr': '") + descr +
                                 "', 'fortran_order': False, 'shape': (" + dims + "), }";
            // Magic (6) + version (2) + length (2) + header + newline: a multiple of 64.
            const std::size_t total = 10 + header.size() + 1;
            header.append((64 - total % 64) % 64, ' ');
            header.push_back('\n');
            std::ofstream out(path, std::ios::binary);
            if (!out) {
                throw std::runtime_error("write_npy: cannot open " + path);
            }
            const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
            out.write(magic, 8);
            const std::uint16_t len = static_cast<std::uint16_t>(header.size());
            const char len_bytes[2] = {static_cast<char>(len & 0xff),
                                       static_cast<char>(len >> 8)};
            out.write(len_bytes, 2);
            out.write(header.data(), static_cast<std::streamsize>(header.size()));
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size() * sizeof(T)));
            if (!out) {
                throw std::runtime_error("write_npy: cannot write " + path);
            }
        }

        template <class T>
        std::vector<T> read_any(const std::string& path, const char* descr) {
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                throw std::runtime_error("read_npy: cannot open " + path);
            }
            char magic[8];
            in.read(magic, 8);
            unsigned char len_bytes[2];
            in.read(reinterpret_cast<char*>(len_bytes), 2);
            std::string header(len_bytes[0] | (len_bytes[1] << 8), ' ');
            in.read(header.data(), static_cast<std::streamsize>(header.size()));
            if (!in || header.find(descr) == std::string::npos) {
                throw std::runtime_error("read_npy: " + path + " is not " + descr);
            }
            const std::size_t at = header.find("'shape': (") + 10;
            const std::string dims = header.substr(at, header.find(')', at) - at);
            std::size_t count = 1, pos = 0;
            while (pos < dims.size()) {
                const std::size_t next = dims.find(',', pos);
                const std::string d = dims.substr(pos, next - pos);
                if (d.find_first_not_of(' ') != std::string::npos) {
                    count *= std::stoul(d);
                }
                if (next == std::string::npos) {
                    break;
                }
                pos = next + 1;
            }
            std::vector<T> data(count);
            in.read(reinterpret_cast<char*>(data.data()),
                    static_cast<std::streamsize>(data.size() * sizeof(T)));
            if (!in) {
                throw std::runtime_error("read_npy: " + path + " is short");
            }
            return data;
        }

    }  // namespace

    void write_npy(const std::string& path, const std::vector<double>& data,
                   const std::vector<std::size_t>& shape) {
        write_any(path, data, shape, "<f8");
    }

    void write_npy(const std::string& path, const std::vector<std::int32_t>& data,
                   const std::vector<std::size_t>& shape) {
        write_any(path, data, shape, "<i4");
    }

    void write_npy(const std::string& path, const std::vector<double>& data) {
        write_any(path, data, {data.size()}, "<f8");
    }

    void write_npy(const std::string& path, const std::vector<std::int32_t>& data) {
        write_any(path, data, {data.size()}, "<i4");
    }

    std::vector<double> read_npy_f8(const std::string& path) {
        return read_any<double>(path, "<f8");
    }

    std::vector<std::int32_t> read_npy_i4(const std::string& path) {
        return read_any<std::int32_t>(path, "<i4");
    }

    void write_picture(const std::string& base, int width, int height,
                       const std::vector<double>& rgb) {
        write_npy(
            base + ".npy", rgb,
            {static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3});
        std::ofstream out(base + ".ppm", std::ios::binary);
        if (!out) {
            throw std::runtime_error("write_picture: cannot open " + base + ".ppm");
        }
        out << "P6\n" << width << " " << height << "\n255\n";
        for (double v : rgb) {
            const double g = std::pow(std::clamp(v, 0.0, 1.0), 1.0 / 2.2);
            out.put(static_cast<char>(static_cast<int>(std::lround(255.0 * g))));
        }
    }

}  // namespace bolt
