// Pictures read from files by the repository's own decoders (the standard library only):
// PNG (every filter, 8 bits a channel, grey, grey with alpha, RGB, RGBA and palette, no
// interlace) and baseline sequential JPEG (8 bits, grey or YCbCr, any sampling, restart
// intervals). Anything else is refused by name.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bolt {

    // An 8-bit picture, rows from the top, `channels` interleaved: 1 grey, 2 grey and
    // alpha, 3 RGB, 4 RGBA.
    struct Image {
        int width = 0, height = 0, channels = 0;
        std::vector<std::uint8_t> bytes;
        std::uint8_t at(int x, int y, int c) const {
            return bytes[(static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                          static_cast<std::size_t>(x)) *
                             static_cast<std::size_t>(channels) +
                         static_cast<std::size_t>(c)];
        }
    };

    // The bytes of a zlib stream (RFC 1950) inflated (RFC 1951: stored, fixed and dynamic
    // blocks); throws std::invalid_argument on a fault. The Adler checksum is verified.
    std::string inflate_zlib(const std::string& stream);

    // The picture in the bytes of a PNG / of a baseline JPEG / of either (by its
    // signature). Throws std::invalid_argument naming what is not read (a bit depth, a
    // progressive scan, ...) or what is wrong.
    // The bytes of a PNG of the picture (8 bits, the colour type of its channels, no filter,
    // stored deflate blocks): what a program that writes a glTF file puts in its images.
    std::string encode_png(const Image& image);

    Image decode_png(const std::string& bytes);
    Image decode_jpeg(const std::string& bytes);
    Image decode_image(const std::string& bytes);

}  // namespace bolt
