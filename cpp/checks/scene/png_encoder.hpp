// A tiny PNG encoder for checks: filters 0 to 4 on successive rows, the pixel data in
// stored (uncompressed) deflate blocks, chunks with their CRC.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace bolt_check {

    inline std::uint32_t crc32(const std::string& s) {
        std::uint32_t c = 0xFFFFFFFFu;
        for (const char ch : s) {
            c ^= static_cast<unsigned char>(ch);
            for (int k = 0; k < 8; ++k) {
                c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
            }
        }
        return ~c;
    }

    inline void put32(std::string& s, std::uint32_t v) {
        for (int k = 3; k >= 0; --k) {
            s += static_cast<char>((v >> (8 * k)) & 0xFF);
        }
    }

    inline std::string chunk(const std::string& type, const std::string& body) {
        std::string out;
        put32(out, static_cast<std::uint32_t>(body.size()));
        out += type + body;
        put32(out, crc32(type + body));
        return out;
    }

    // The zlib stream of `data` in stored blocks.
    inline std::string zlib_stored(const std::string& data) {
        std::string out = "\x78\x01";
        std::size_t at = 0;
        do {
            const std::size_t n = std::min<std::size_t>(65535, data.size() - at);
            out += static_cast<char>(at + n >= data.size() ? 1 : 0);
            out += static_cast<char>(n & 0xFF);
            out += static_cast<char>(n >> 8);
            out += static_cast<char>(~n & 0xFF);
            out += static_cast<char>((~n >> 8) & 0xFF);
            out.append(data, at, n);
            at += n;
        } while (at < data.size());
        std::uint32_t a = 1, b = 0;
        for (const char c : data) {
            a = (a + static_cast<unsigned char>(c)) % 65521u;
            b = (b + a) % 65521u;
        }
        put32(out, (b << 16) | a);
        return out;
    }

    // A PNG of `colour` type (0, 2, 3, 4, 6), 8 bits, `samples` bytes a pixel in `pix`
    // (rows from the top), row r filtered by type r % 5, an optional PLTE.
    inline std::string png(int width, int height, int colour, int samples,
                           const std::vector<std::uint8_t>& pix,
                           const std::string& palette = "", int depth = 8,
                           int interlace = 0) {
        const std::size_t row = static_cast<std::size_t>(width * samples);
        std::string raw;
        auto at = [&](int y, std::size_t k) -> int {
            return y < 0 ? 0 : pix[static_cast<std::size_t>(y) * row + k];
        };
        for (int y = 0; y < height; ++y) {
            const int f = y % 5;
            raw += static_cast<char>(f);
            for (std::size_t k = 0; k < row; ++k) {
                const int x = at(y, k);
                const int a = k >= static_cast<std::size_t>(samples)
                                  ? at(y, k - static_cast<std::size_t>(samples)) : 0;
                const int b = at(y - 1, k);
                const int c = k >= static_cast<std::size_t>(samples)
                                  ? at(y - 1, k - static_cast<std::size_t>(samples)) : 0;
                int pred = 0;
                if (f == 1) pred = a;
                if (f == 2) pred = b;
                if (f == 3) pred = (a + b) / 2;
                if (f == 4) {
                    const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b),
                              pc = std::abs(p - c);
                    pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
                }
                raw += static_cast<char>((x - pred) & 0xFF);
            }
        }
        std::string header;
        put32(header, static_cast<std::uint32_t>(width));
        put32(header, static_cast<std::uint32_t>(height));
        header += static_cast<char>(depth);
        header += static_cast<char>(colour);
        header += static_cast<char>(0);
        header += static_cast<char>(0);
        header += static_cast<char>(interlace);
        std::string out = "\x89PNG\r\n\x1a\n";
        out += chunk("IHDR", header);
        if (!palette.empty()) {
            out += chunk("PLTE", palette);
        }
        out += chunk("IDAT", zlib_stored(raw));
        out += chunk("IEND", "");
        return out;
    }

}  // namespace bolt_check
