// One channel of a scene's texture at a texture coordinate, as a linear number in [0, 1]
// (private to frontend/triangles): the alpha of a base colour (13.5), the clear coat's factor
// (the red channel) and roughness (the green channel) (13.6), the three channels of a normal
// texture (13.7). The bytes are read as they are
// (these channels are not sRGB-encoded), filtered and wrapped as the texture says (the
// colour's look-up in scene/texture.hpp does the same for the colour).
#pragma once

#include "bolt/scene/texture.hpp"

namespace bolt {

    namespace detail {

        // The channels of a texture the kind reads.
        enum class Channel { RED, GREEN, BLUE, ALPHA };

        // The channel at uv; 1 where the image has no such channel (a picture with no alpha is
        // opaque; a grey picture's red and green are its grey).
        Real texture_channel(const Texture& texture, Vec2 uv, Channel channel);

    }  // namespace detail

}  // namespace bolt
