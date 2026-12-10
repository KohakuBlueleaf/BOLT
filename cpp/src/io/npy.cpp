#include "bolt/io/npy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace npy_detail {

        const char* real_descr(std::size_t size) {
            if (size == 8) {
                return "<f8";
            }
            if (size == 4) {
                return "<f4";
            }
            throw std::invalid_argument("write_npy: no numpy type for a real of " +
                                        std::to_string(size) + " bytes");
        }

        void write_bytes(const std::string& path, const void* data,
                         std::size_t elements, std::size_t size, const char* descr,
                         const std::vector<std::size_t>& shape) {
            std::size_t count = 1;
            std::string dims;
            for (std::size_t n : shape) {
                count *= n;
                dims += std::to_string(n) + ", ";
            }
            if (count != elements) {
                throw std::invalid_argument("write_npy: shape does not match the data");
            }
            if (shape.size() == 1) {
                dims.pop_back();
            } else {
                dims.resize(dims.size() - 2);
            }
            std::string header = std::string("{'descr': '") + descr +
                                 "', 'fortran_order': False, 'shape': (" + dims +
                                 "), }";
            // Magic (6) + version (2) + length (2) + header + newline: a multiple
            // of 64.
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
            out.write(static_cast<const char*>(data),
                      static_cast<std::streamsize>(elements * size));
            if (!out) {
                throw std::runtime_error("write_npy: cannot write " + path);
            }
        }

    }  // namespace npy_detail

    namespace {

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

    std::vector<Real> read_npy_f8(const std::string& path) {
        return read_any<Real>(path, npy_detail::real_descr(sizeof(Real)));
    }

    std::vector<std::int32_t> read_npy_i4(const std::string& path) {
        return read_any<std::int32_t>(path, "<i4");
    }

    void write_picture(const std::string& base, int width, int height,
                       const std::vector<Real>& rgb) {
        write_npy(
            base + ".npy", rgb,
            {static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3});
        // The header: the numerical thresholds in force (docs/implementation.md 0.1),
        // in the loader's own format.
        std::ofstream header(base + ".numerics");
        header << "dtype = " << real_type_name() << "\n" << numerics_text();
        if (!header) {
            throw std::runtime_error("write_picture: cannot write " + base +
                                     ".numerics");
        }
        std::ofstream out(base + ".ppm", std::ios::binary);
        if (!out) {
            throw std::runtime_error("write_picture: cannot open " + base + ".ppm");
        }
        out << "P6\n" << width << " " << height << "\n255\n";
        for (Real v : rgb) {
            const Real g = std::pow(std::clamp<Real>(v, 0.0, 1.0), Real(1) / Real(2.2));
            out.put(static_cast<char>(static_cast<int>(std::lround(255.0 * g))));
        }
    }

}  // namespace bolt
