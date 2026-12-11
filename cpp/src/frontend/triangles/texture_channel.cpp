#include "texture_channel.hpp"

#include <cmath>

namespace bolt {

    namespace detail {

        namespace {

            long wrapped(long i, long n, Wrap mode) {
                switch (mode) {
                    case Wrap::CLAMP:
                        return i < 0 ? 0 : i >= n ? n - 1 : i;
                    case Wrap::MIRROR: {
                        const long m = ((i % (2 * n)) + 2 * n) % (2 * n);
                        return m < n ? m : 2 * n - 1 - m;
                    }
                    default:
                        return ((i % n) + n) % n;
                }
            }

            // The channel's index in the image, or -1 for none.
            int index_of(const Image& im, Channel c) {
                switch (c) {
                    case Channel::RED:
                        return 0;
                    case Channel::GREEN:
                        return im.channels >= 3 ? 1 : 0;
                    case Channel::BLUE:
                        return im.channels >= 3 ? 2 : 0;
                    case Channel::ALPHA:
                        return im.channels == 4 ? 3 : im.channels == 2 ? 1 : -1;
                }
                return -1;
            }

            Real texel(const Texture& t, long i, long j, int c) {
                const Image& im = t.image;
                const int x = static_cast<int>(wrapped(i, im.width, t.wrap_u));
                const int y = static_cast<int>(wrapped(j, im.height, t.wrap_v));
                return static_cast<Real>(im.at(x, y, c)) / 255.0;
            }

        }  // namespace

        Real texture_channel(const Texture& t, Vec2 uv, Channel channel) {
            const int c = index_of(t.image, channel);
            if (c < 0) {
                return 1.0;
            }
            const Real x = uv.x * static_cast<Real>(t.image.width),
                       y = uv.y * static_cast<Real>(t.image.height);
            if (t.nearest) {
                return texel(t, static_cast<long>(std::floor(x)), static_cast<long>(std::floor(y)), c);
            }
            const Real fx = x - 0.5, fy = y - 0.5;
            const long i = static_cast<long>(std::floor(fx)), j = static_cast<long>(std::floor(fy));
            const Real ax = fx - static_cast<Real>(i), ay = fy - static_cast<Real>(j);
            return (1.0 - ay) * ((1.0 - ax) * texel(t, i, j, c) + ax * texel(t, i + 1, j, c)) +
                   ay * ((1.0 - ax) * texel(t, i, j + 1, c) + ax * texel(t, i + 1, j + 1, c));
        }

    }  // namespace detail

}  // namespace bolt
