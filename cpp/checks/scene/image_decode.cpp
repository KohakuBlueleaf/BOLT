// Check: the repository's own image decoders and the texture look-up.
//  - inflate: a zlib stream of dynamic Huffman blocks and one of fixed blocks (made by a
//    reference compressor) give the bytes of their formula.
//  - PNG: pictures the check encodes itself (the five colour types, every filter) decode
//    to the pixels they were made from, exactly; 16 bits and interlace are refused by name.
//  - JPEG: pictures made by a reference encoder (4:4:4, 4:2:2, 4:2:0, grey, restart
//    intervals) decode to the reference decoder's pixels within JPEG_CODES codes (the two
//    implementations round their inverse DCT and colour conversion differently); a
//    progressive file is refused by name.
//  - the look-up: at a texel's centre the texel's linear colour, between centres the
//    bilinear mean, nearest, the wrap modes, grey images; base_colour.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/scene/image.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/scene/texture.hpp"
#include "image_data.hpp"
#include "png_encoder.hpp"

using namespace bolt;

namespace {

    // The largest difference of 8-bit codes the two JPEG decoders may show (a count of
    // codes: rounding of the inverse DCT and the colour conversion, not a tolerance on a
    // real).
    constexpr int JPEG_CODES = 2;

    int failures = 0;

    void verdict(const std::string& what, bool ok) {
        std::printf("%-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }

    bool refused_with(const std::string& bytes, const std::string& part, bool jpeg) {
        try {
            (void)(jpeg ? decode_jpeg(bytes) : decode_png(bytes));
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).find(part) != std::string::npos;
        }
        return false;
    }

    Real distance(Colour a, Colour b) {
        return std::max({std::fabs(a.x - b.x), std::fabs(a.y - b.y), std::fabs(a.z - b.z)});
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);

    // inflate
    {
        std::string want;
        for (int k = 0; k < 3000; ++k) {
            want += static_cast<char>((k * 7 + (k / 5) * 3) % 251);
        }
        const std::string dyn = inflate_zlib(std::string(
            bolt_check_data::zlib_dynamic, sizeof bolt_check_data::zlib_dynamic - 1));
        verdict("inflate: dynamic Huffman blocks", dyn == want);
        const std::string fixed = inflate_zlib(std::string(
            bolt_check_data::zlib_fixed, sizeof bolt_check_data::zlib_fixed - 1));
        verdict("inflate: fixed Huffman block", fixed == "abracadabra abracadabra");
        std::string cut(bolt_check_data::zlib_dynamic, sizeof bolt_check_data::zlib_dynamic - 1);
        cut[40] = static_cast<char>(cut[40] ^ 0x55);
        bool refused = false;
        try {
            (void)inflate_zlib(cut);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        verdict("inflate: a damaged stream is refused", refused);
    }

    // PNG: every colour type, every filter (rows 0 to 6 use filters 0 to 4, 0, 1).
    {
        const int W = 7, H = 7;
        for (const int colour : {0, 2, 3, 4, 6}) {
            const int samples = colour == 0 || colour == 3 ? 1 : colour == 2 ? 3 : colour == 4 ? 2 : 4;
            std::vector<std::uint8_t> pix;
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    for (int c = 0; c < samples; ++c) {
                        pix.push_back(static_cast<std::uint8_t>(
                            colour == 3 ? (x + y) % 4 : (x * 37 + y * 91 + c * 53 + x * y) % 256));
                    }
                }
            }
            std::string palette;
            if (colour == 3) {
                for (int k = 0; k < 4; ++k) {
                    palette += static_cast<char>(k * 80);
                    palette += static_cast<char>(255 - k * 60);
                    palette += static_cast<char>(k * 20 + 5);
                }
            }
            const Image im = decode_png(bolt_check::png(W, H, colour, samples, pix, palette));
            bool same = im.width == W && im.height == H;
            if (colour == 3) {
                same = same && im.channels == 3;
                for (int y = 0; y < H && same; ++y) {
                    for (int x = 0; x < W; ++x) {
                        const int p = pix[static_cast<std::size_t>(y * W + x)];
                        for (int c = 0; c < 3; ++c) {
                            same = same && im.at(x, y, c) ==
                                               static_cast<std::uint8_t>(palette[static_cast<std::size_t>(p * 3 + c)]);
                        }
                    }
                }
            } else {
                same = same && im.channels == samples && im.bytes == pix;
            }
            verdict("PNG colour type " + std::to_string(colour) + ", filters 0 to 4, exact", same);
        }
        verdict("PNG: 16 bits refused by name",
                refused_with(bolt_check::png(2, 2, 2, 6, std::vector<std::uint8_t>(24), "", 16),
                             "bit depth 16", false));
        verdict("PNG: interlace refused by name",
                refused_with(bolt_check::png(2, 2, 0, 1, std::vector<std::uint8_t>(4), "", 8, 1),
                             "interlaced", false));
    }

    // JPEG against the reference decoder.
    {
        const int W = 20, H = 13;
        struct Case {
            const char* name;
            const char* jpeg;
            unsigned size;
            const char* pixels;
            unsigned pixel_size;
            int channels;
        };
        using namespace bolt_check_data;
        const Case cases[] = {
            {"4:4:4", j444_jpeg, j444_jpeg_size, j444_pixels, sizeof j444_pixels - 1, 3},
            {"4:2:2", j422_jpeg, j422_jpeg_size, j422_pixels, sizeof j422_pixels - 1, 3},
            {"4:2:0", j420_jpeg, j420_jpeg_size, j420_pixels, sizeof j420_pixels - 1, 3},
            {"grey", jgrey_jpeg, jgrey_jpeg_size, jgrey_pixels, sizeof jgrey_pixels - 1, 1},
            {"restart intervals", jrst_jpeg, jrst_jpeg_size, jrst_pixels,
             sizeof jrst_pixels - 1, 3}};
        for (const Case& c : cases) {
            const Image im = decode_jpeg(std::string(c.jpeg, c.size));
            int worst = 0;
            bool shape = im.width == W && im.height == H && im.channels == c.channels &&
                         im.bytes.size() == c.pixel_size;
            for (std::size_t k = 0; shape && k < im.bytes.size(); ++k) {
                worst = std::max(worst, std::abs(static_cast<int>(im.bytes[k]) -
                                                 static_cast<int>(static_cast<unsigned char>(c.pixels[k]))));
            }
            std::printf("JPEG %-18s largest code difference %d (limit %d)\n", c.name, worst,
                        JPEG_CODES);
            verdict(std::string("JPEG ") + c.name + " against the reference decoder",
                    shape && worst <= JPEG_CODES);
        }
        verdict("JPEG: progressive refused by name",
                refused_with(std::string(bolt_check_data::jprog_jpeg, bolt_check_data::jprog_jpeg_size),
                             "progressive", true));
        bool other = false;
        try {
            (void)decode_image("GIF89a");
        } catch (const std::invalid_argument&) {
            other = true;
        }
        verdict("another format is refused", other);
    }

    // The look-up: a 4 x 2 RGB image of known codes.
    {
        Texture t;
        t.image.width = 4;
        t.image.height = 2;
        t.image.channels = 3;
        for (int k = 0; k < 8; ++k) {
            t.image.bytes.push_back(static_cast<std::uint8_t>(20 * k + 10));
            t.image.bytes.push_back(static_cast<std::uint8_t>(255 - 25 * k));
            t.image.bytes.push_back(static_cast<std::uint8_t>(k * k * 4));
        }
        auto texel = [&](int i, int j) {
            return Colour{srgb_to_linear(t.image.at(i, j, 0)), srgb_to_linear(t.image.at(i, j, 1)),
                          srgb_to_linear(t.image.at(i, j, 2))};
        };
        const Real tol = numerics().check_texture_lookup;
        Real worst_centre = 0.0, worst_mid = 0.0, worst_wrap = 0.0;
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 4; ++i) {
                const Vec2 centre{(i + 0.5) / 4.0, (j + 0.5) / 2.0};
                worst_centre = std::max(worst_centre, distance(texture_colour(t, centre), texel(i, j)));
                // Repeated by whole images: the same colour.
                worst_wrap = std::max(worst_wrap, distance(texture_colour(t, {centre.x + 3.0, centre.y - 2.0}), texel(i, j)));
            }
        }
        // Between the centres of (1, 0) and (2, 0): at their middle and a quarter along.
        const Colour a = texel(1, 0), b = texel(2, 0);
        worst_mid = std::max(worst_mid, distance(texture_colour(t, {0.5, 0.25}), 0.5 * a + 0.5 * b));
        worst_mid = std::max(worst_mid, distance(texture_colour(t, {(1.5 + 0.25) / 4.0, 0.25}), 0.75 * a + 0.25 * b));
        // The middle of four texels (1, 0), (2, 0), (1, 1), (2, 1).
        worst_mid = std::max(worst_mid, distance(texture_colour(t, {0.5, 0.5}),
                                                 0.25 * (a + b + texel(1, 1) + texel(2, 1))));
        std::printf("look-up: centres %.2e, between %.2e, repeat %.2e (limit %.1e)\n",
                    worst_centre, worst_mid, worst_wrap, tol);
        verdict("look-up at texel centres", worst_centre <= tol);
        verdict("look-up between centres (bilinear)", worst_mid <= tol);
        verdict("look-up REPEAT", worst_wrap <= tol);
        // Clamp and mirror past the left edge: left of the first centre.
        Texture clamp = t;
        clamp.wrap_u = Wrap::CLAMP;
        verdict("look-up CLAMP: past the edge the edge texel",
                distance(texture_colour(clamp, {-0.3, 0.25}), texel(0, 0)) <= tol &&
                    distance(texture_colour(clamp, {1.3, 0.25}), texel(3, 0)) <= tol);
        Texture mirror = t;
        mirror.wrap_u = Wrap::MIRROR;
        // Mirrored: u in [1, 2) runs backwards; the centre of texel 0 reflected is at u = 2 - 0.125.
        verdict("look-up MIRROR",
                distance(texture_colour(mirror, {2.0 - 0.125, 0.25}), texel(0, 0)) <= tol &&
                    distance(texture_colour(mirror, {1.0 + 0.125, 0.25}), texel(3, 0)) <= tol);
        Texture nearest = t;
        nearest.nearest = true;
        verdict("look-up NEAREST: the texel under the coordinate",
                distance(texture_colour(nearest, {0.62, 0.7}), texel(2, 1)) <= tol &&
                    distance(texture_colour(nearest, {0.01, 0.2}), texel(0, 0)) <= tol);
        Texture grey;
        grey.image.width = 2;
        grey.image.height = 1;
        grey.image.channels = 1;
        grey.image.bytes = {100, 200};
        const Real g0 = srgb_to_linear(100), g1 = srgb_to_linear(200);
        verdict("look-up of a grey image",
                distance(texture_colour(grey, {0.25, 0.5}), {g0, g0, g0}) <= tol &&
                    distance(texture_colour(grey, {0.5, 0.5}), {0.5 * (g0 + g1), 0.5 * (g0 + g1), 0.5 * (g0 + g1)}) <= tol);
        verdict("sRGB: 0 -> 0, 255 -> 1, 128 -> 0.2158605",
                srgb_to_linear(0) == 0.0 && std::fabs(srgb_to_linear(255) - 1.0) <= tol &&
                    std::fabs(srgb_to_linear(128) - 0.21586050011389926) <= tol);

        // base_colour: the factor times the texel; the factor alone with no texture.
        Scene scene;
        scene.textures.push_back(t);
        scene.materials.push_back({{0.5, 0.25, 0.75}, {}, false, 0});
        scene.materials.push_back({{0.3, 0.4, 0.5}, {}, false, -1});
        Triangle tri;
        tri.p = {Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{0, 1, 0}};
        tri.material = 0;
        tri.uv = {Vec2{0.125, 0.25}, Vec2{0.625, 0.25}, Vec2{0.125, 0.75}};
        scene.triangles.push_back(tri);
        tri.material = 1;
        scene.triangles.push_back(tri);
        const Vec3 w{0.2, 0.5, 0.3};
        const Vec2 uv = w.x * tri.uv[0] + w.y * tri.uv[1] + w.z * tri.uv[2];
        const Colour tc = texture_colour(t, uv);
        const Colour got = base_colour(scene, 0, w);
        verdict("base_colour: factor x texel at the weighted uv",
                distance(got, {0.5 * tc.x, 0.25 * tc.y, 0.75 * tc.z}) <= tol);
        verdict("base_colour: the factor where there is no texture",
                distance(base_colour(scene, 1, w), {0.3, 0.4, 0.5}) == 0.0);
        verdict("base_colour at a corner's weights = the corner's texel",
                distance(base_colour(scene, 0, {1, 0, 0}),
                         {0.5 * texel(0, 0).x, 0.25 * texel(0, 0).y, 0.75 * texel(0, 0).z}) <= tol);
    }
    (void)argc;
    (void)argv;
    return failures == 0 ? 0 : 1;
}
