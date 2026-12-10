#include "bolt/interface/npy.hpp"

#include <fstream>
#include <stdexcept>

namespace bolt::npy {

    namespace {

        template <class T>
        void write_any(const std::string& path, const std::vector<T>& data,
                       const std::vector<long>& shape, const char* descr) {
            std::string dims;
            for (const long s : shape) {
                dims += std::to_string(s) + ",";
            }
            if (shape.size() > 1) {
                dims.pop_back();
            }
            std::string header = std::string("{'descr': '") + descr +
                                 "', 'fortran_order': False, 'shape': (" + dims + "), }";
            const size_t total = 10 + header.size() + 1;
            header.append((64 - total % 64) % 64, ' ');
            header += '\n';
            std::ofstream out(path, std::ios::binary);
            if (!out) {
                throw std::runtime_error("cannot write " + path);
            }
            const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
            out.write(magic, 8);
            const uint16_t len = static_cast<uint16_t>(header.size());
            const char l[2] = {static_cast<char>(len & 0xff), static_cast<char>(len >> 8)};
            out.write(l, 2);
            out.write(header.data(), static_cast<std::streamsize>(header.size()));
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size() * sizeof(T)));
        }

        template <class T>
        std::vector<T> read_any(const std::string& path, const char* descr) {
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                throw std::runtime_error("cannot read " + path);
            }
            char magic[8];
            in.read(magic, 8);
            unsigned char l[2];
            in.read(reinterpret_cast<char*>(l), 2);
            std::string header(l[0] | (l[1] << 8), ' ');
            in.read(header.data(), static_cast<std::streamsize>(header.size()));
            if (header.find(descr) == std::string::npos) {
                throw std::runtime_error(path + ": not " + descr);
            }
            const auto at = header.find("'shape': (") + 10;
            const std::string dims = header.substr(at, header.find(')', at) - at);
            long size = 1;
            size_t pos = 0;
            while (pos < dims.size()) {
                const size_t next = dims.find(',', pos);
                const std::string d = dims.substr(pos, next - pos);
                if (d.find_first_not_of(' ') != std::string::npos) {
                    size *= std::stol(d);
                }
                if (next == std::string::npos) {
                    break;
                }
                pos = next + 1;
            }
            std::vector<T> data(size);
            in.read(reinterpret_cast<char*>(data.data()),
                    static_cast<std::streamsize>(data.size() * sizeof(T)));
            return data;
        }

    }  // namespace

    void write(const std::string& path, const std::vector<double>& data,
               const std::vector<long>& shape) {
        write_any(path, data, shape, "<f8");
    }

    void write(const std::string& path, const std::vector<int32_t>& data,
               const std::vector<long>& shape) {
        write_any(path, data, shape, "<i4");
    }

    std::vector<double> read_f8(const std::string& path) { return read_any<double>(path, "<f8"); }

    std::vector<int32_t> read_i4(const std::string& path) {
        return read_any<int32_t>(path, "<i4");
    }

}  // namespace bolt::npy
