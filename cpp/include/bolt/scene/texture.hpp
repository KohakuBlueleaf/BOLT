// A texture of a scene: a decoded picture with the sampler's wrap modes and filter, and
// the look-up of its colour at a texture coordinate.
#pragma once

#include "bolt/core/colour.hpp"
#include "bolt/core/vec.hpp"
#include "bolt/scene/image.hpp"

namespace bolt {

    enum class Wrap { REPEAT, CLAMP, MIRROR };

    // `image` holds sRGB-encoded 8-bit colour (grey, grey and alpha, RGB or RGBA; the
    // alpha is not used). nearest: the texel under the coordinate; else bilinear between
    // the four texels around it (no mip levels: a coordinate is always read at the
    // image's own resolution).
    struct Texture {
        Image image;
        Wrap wrap_u = Wrap::REPEAT, wrap_v = Wrap::REPEAT;
        bool nearest = false;
    };

    // The linear colour of the texture at uv. Texel (i, j) covers [i, i + 1) / width x
    // [j, j + 1) / height, its centre at (i + 0.5) / width, rows from the top (v down). A
    // texel's sRGB value is decoded to linear BEFORE the filter; at a texel's centre the
    // result is that texel's colour, between centres the bilinear mean of the four.
    Colour texture_colour(const Texture& texture, Vec2 uv);

    // The sRGB transfer function's inverse: 8-bit code to linear.
    Real srgb_to_linear(int code);

}  // namespace bolt
