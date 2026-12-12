// A PNG writer: no filter, the pixel data in stored deflate blocks.
#include <algorithm>
#include <stdexcept>

#include "bolt/scene/image.hpp"

namespace bolt {

    namespace {

        std::uint32_t crc32(const std::string& s) {
            std::uint32_t c = 0xFFFFFFFFu;
            for (const char ch : s) {
                c ^= static_cast<unsigned char>(ch);
                for (int k = 0; k < 8; ++k) {
                    c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
                }
            }
            return ~c;
        }

        void put32(std::string& s, std::uint32_t v) {
            for (int k = 3; k >= 0; --k) {
                s += static_cast<char>((v >> (8 * k)) & 0xFF);
            }
        }

        std::string chunk(const std::string& type, const std::string& body) {
            std::string out;
            put32(out, static_cast<std::uint32_t>(body.size()));
            out += type + body;
            put32(out, crc32(type + body));
            return out;
        }

    }  // namespace

    std::string encode_png(const Image& im) {
        static const int colour_type[5] = {-1, 0, 4, 2, 6};
        if (im.channels < 1 || im.channels > 4 || im.width < 1 || im.height < 1 ||
            im.bytes.size() != static_cast<std::size_t>(im.width) *
                                   static_cast<std::size_t>(im.height) *
                                   static_cast<std::size_t>(im.channels)) {
            throw std::invalid_argument("encode_png: a picture of 1 to 4 channels whose array fits");
        }
        std::string raw;
        const std::size_t row = static_cast<std::size_t>(im.width * im.channels);
        for (int y = 0; y < im.height; ++y) {
            raw += '\0';
            raw.append(reinterpret_cast<const char*>(&im.bytes[static_cast<std::size_t>(y) * row]), row);
        }
        std::string z = "\x78\x01";
        std::size_t at = 0;
        do {
            const std::size_t n = std::min<std::size_t>(65535, raw.size() - at);
            z += static_cast<char>(at + n >= raw.size() ? 1 : 0);
            z += static_cast<char>(n & 0xFF);
            z += static_cast<char>(n >> 8);
            z += static_cast<char>(~n & 0xFF);
            z += static_cast<char>((~n >> 8) & 0xFF);
            z.append(raw, at, n);
            at += n;
        } while (at < raw.size());
        std::uint32_t a = 1, b = 0;
        for (const char c : raw) {
            a = (a + static_cast<unsigned char>(c)) % 65521u;
            b = (b + a) % 65521u;
        }
        put32(z, (b << 16) | a);
        std::string header;
        put32(header, static_cast<std::uint32_t>(im.width));
        put32(header, static_cast<std::uint32_t>(im.height));
        header += static_cast<char>(8);
        header += static_cast<char>(colour_type[im.channels]);
        header += std::string(3, '\0');
        return std::string("\x89PNG\r\n\x1a\n", 8) + chunk("IHDR", header) + chunk("IDAT", z) +
               chunk("IEND", "");
    }

}  // namespace bolt
