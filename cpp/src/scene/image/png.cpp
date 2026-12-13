// PNG (the specification's chunks IHDR, PLTE, tRNS, IDAT, IEND; the five filters).
#include <cstdlib>
#include <stdexcept>

#include "bolt/scene/image.hpp"

namespace bolt {

    namespace {

        [[noreturn]] void fail(const std::string& what) {
            throw std::invalid_argument("PNG: " + what);
        }

        std::uint32_t be32(const std::string& s, std::size_t at) {
            return (static_cast<std::uint32_t>(static_cast<unsigned char>(s[at])) << 24) |
                   (static_cast<std::uint32_t>(static_cast<unsigned char>(s[at + 1])) << 16) |
                   (static_cast<std::uint32_t>(static_cast<unsigned char>(s[at + 2])) << 8) |
                   static_cast<unsigned char>(s[at + 3]);
        }

        int paeth(int a, int b, int c) {
            const int p = a + b - c;
            const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
            return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        }

    }  // namespace

    Image decode_png(const std::string& s) {
        static const char signature[8] = {'\x89', 'P', 'N', 'G', '\r', '\n', '\x1a', '\n'};
        if (s.size() < 8 || s.compare(0, 8, std::string(signature, 8)) != 0) {
            fail("no PNG signature");
        }
        int width = 0, height = 0, depth = 0, colour = -1;
        bool seen_header = false;
        std::string data, palette, transparency;
        for (std::size_t at = 8; at + 8 <= s.size();) {
            const std::size_t len = be32(s, at);
            const std::string type = s.substr(at + 4, 4);
            if (at + 12 + len > s.size()) {
                fail("a chunk is cut");
            }
            const std::size_t body = at + 8;
            if (type == "IHDR") {
                if (len != 13) {
                    fail("a bad IHDR");
                }
                width = static_cast<int>(be32(s, body));
                height = static_cast<int>(be32(s, body + 4));
                depth = static_cast<unsigned char>(s[body + 8]);
                colour = static_cast<unsigned char>(s[body + 9]);
                if (s[body + 10] != 0 || s[body + 11] != 0) {
                    fail("a compression or filter method other than 0");
                }
                if (s[body + 12] != 0) {
                    fail("interlaced (Adam7) images are not read");
                }
                seen_header = true;
            } else if (type == "PLTE") {
                palette = s.substr(body, len);
            } else if (type == "tRNS") {
                transparency = s.substr(body, len);
            } else if (type == "IDAT") {
                data.append(s, body, len);
            } else if (type == "IEND") {
                break;
            }
            at += 12 + len;
        }
        if (!seen_header || width <= 0 || height <= 0) {
            fail("no IHDR or an empty picture");
        }
        if (depth != 8) {
            fail("bit depth " + std::to_string(depth) + " is not read (8 only)");
        }
        int samples;
        switch (colour) {
            case 0:
                samples = 1;
                break;
            case 2:
                samples = 3;
                break;
            case 3:
                samples = 1;
                break;
            case 4:
                samples = 2;
                break;
            case 6:
                samples = 4;
                break;
            default:
                fail("colour type " + std::to_string(colour));
        }
        if (colour == 3 && (palette.empty() || palette.size() % 3 != 0)) {
            fail("a palette image without a palette");
        }
        const std::string raw = inflate_zlib(data);
        const std::size_t row = static_cast<std::size_t>(width) * static_cast<std::size_t>(samples);
        if (raw.size() != (row + 1) * static_cast<std::size_t>(height)) {
            fail("the pixel data has the wrong size");
        }
        std::vector<std::uint8_t> pix(row * static_cast<std::size_t>(height));
        for (int y = 0; y < height; ++y) {
            const std::size_t line = static_cast<std::size_t>(y) * (row + 1);
            const int filter = static_cast<unsigned char>(raw[line]);
            std::uint8_t* cur = &pix[static_cast<std::size_t>(y) * row];
            const std::uint8_t* up = y > 0 ? cur - row : nullptr;
            for (std::size_t k = 0; k < row; ++k) {
                const int x = static_cast<unsigned char>(raw[line + 1 + k]);
                const int a = k >= static_cast<std::size_t>(samples) ? cur[k - static_cast<std::size_t>(samples)] : 0;
                const int b = up != nullptr ? up[k] : 0;
                const int c = up != nullptr && k >= static_cast<std::size_t>(samples)
                                  ? up[k - static_cast<std::size_t>(samples)]
                                  : 0;
                int v;
                switch (filter) {
                    case 0:
                        v = x;
                        break;
                    case 1:
                        v = x + a;
                        break;
                    case 2:
                        v = x + b;
                        break;
                    case 3:
                        v = x + (a + b) / 2;
                        break;
                    case 4:
                        v = x + paeth(a, b, c);
                        break;
                    default:
                        fail("filter type " + std::to_string(filter));
                }
                cur[k] = static_cast<std::uint8_t>(v & 0xFF);
            }
        }
        Image im;
        im.width = width;
        im.height = height;
        if (colour != 3) {
            im.channels = samples;
            im.bytes = std::move(pix);
            return im;
        }
        // A palette image becomes RGB, or RGBA where tRNS gives alphas.
        im.channels = transparency.empty() ? 3 : 4;
        im.bytes.resize(pix.size() * static_cast<std::size_t>(im.channels));
        for (std::size_t k = 0; k < pix.size(); ++k) {
            const std::size_t p = pix[k];
            if (p * 3 + 2 >= palette.size()) {
                fail("a palette index past the palette");
            }
            for (std::size_t c = 0; c < 3; ++c) {
                im.bytes[k * static_cast<std::size_t>(im.channels) + c] = static_cast<std::uint8_t>(palette[p * 3 + c]);
            }
            if (im.channels == 4) {
                im.bytes[k * 4 + 3] = p < transparency.size() ? static_cast<std::uint8_t>(transparency[p]) : 255;
            }
        }
        return im;
    }

}  // namespace bolt
