#include "bolt/scene/texture.hpp"

#include <array>
#include <cmath>

namespace bolt {

    namespace {

        // The texel index for a position i on the axis of n texels.
        long wrapped(long i, long n, Wrap mode) {
            switch (mode) {
                case Wrap::CLAMP: return i < 0 ? 0 : i >= n ? n - 1 : i;
                case Wrap::MIRROR: {
                    const long m = ((i % (2 * n)) + 2 * n) % (2 * n);
                    return m < n ? m : 2 * n - 1 - m;
                }
                default: return ((i % n) + n) % n;
            }
        }

        // The texel (i, j), wrapped, as a linear colour.
        Colour texel(const Texture& t, long i, long j) {
            const Image& im = t.image;
            const int x = static_cast<int>(wrapped(i, im.width, t.wrap_u));
            const int y = static_cast<int>(wrapped(j, im.height, t.wrap_v));
            const bool grey = im.channels < 3;
            const Real r = srgb_to_linear(im.at(x, y, 0));
            return grey ? Colour{r, r, r}
                        : Colour{r, srgb_to_linear(im.at(x, y, 1)),
                                 srgb_to_linear(im.at(x, y, 2))};
        }

    }  // namespace

    Real srgb_to_linear(int code) {
        static const std::array<Real, 256> table = [] {
            std::array<Real, 256> t{};
            for (int k = 0; k < 256; ++k) {
                const Real c = static_cast<Real>(k) / 255.0;
                t[static_cast<std::size_t>(k)] =
                    c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
            }
            return t;
        }();
        return table[static_cast<std::size_t>(code)];
    }

    Colour texture_colour(const Texture& t, Vec2 uv) {
        const Real x = uv.x * static_cast<Real>(t.image.width),
                   y = uv.y * static_cast<Real>(t.image.height);
        if (t.nearest) {
            return texel(t, static_cast<long>(std::floor(x)), static_cast<long>(std::floor(y)));
        }
        const Real fx = x - 0.5, fy = y - 0.5;
        const long i = static_cast<long>(std::floor(fx)), j = static_cast<long>(std::floor(fy));
        const Real ax = fx - static_cast<Real>(i), ay = fy - static_cast<Real>(j);
        const Colour a = texel(t, i, j), b = texel(t, i + 1, j), c = texel(t, i, j + 1),
                     d = texel(t, i + 1, j + 1);
        return ((1.0 - ay) * (1.0 - ax)) * a + ((1.0 - ay) * ax) * b +
               (ay * (1.0 - ax)) * c + (ay * ax) * d;
    }

}  // namespace bolt
