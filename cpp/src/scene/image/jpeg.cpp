// Baseline sequential JPEG (ITU T.81 sections F and A): Huffman coded, 8 bits, one scan
// or several, interleaved or not, grey or three components (YCbCr, or RGB when an Adobe
// marker or the component ids say so), any sampling factors up to 4, restart intervals.
// Chroma is upsampled by replication (no triangle filter). Progressive, lossless,
// hierarchical, arithmetic and four-component files are refused by name.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "bolt/core/real.hpp"
#include "bolt/scene/image.hpp"

namespace bolt {

    namespace {

        [[noreturn]] void fail(const std::string& what) {
            throw std::invalid_argument("JPEG: " + what);
        }

        constexpr int ZIGZAG[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18,
                                    11, 4,  5,  12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
                                    13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43,
                                    36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45,
                                    38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

        struct HuffmanTable {
            bool present = false;
            // Annex F: the smallest and largest code of each length and the index of the
            // first symbol of each length.
            std::array<int, 18> mincode{}, maxcode{}, valptr{};
            std::vector<std::uint8_t> values;
        };

        struct Component {
            int id = 0, h = 1, v = 1, quant = 0;
            int dc_table = 0, ac_table = 0;
            int blocks_x = 0, blocks_y = 0;  // the plane's size in blocks (MCU padded)
            std::vector<std::uint8_t> plane;  // blocks_x * 8 by blocks_y * 8
            int dc_pred = 0;
        };

        class Decoder {
        public:
            explicit Decoder(const std::string& s) : s_(s) {}
            Image run();

        private:
            const std::string& s_;
            std::size_t at_ = 0;
            std::array<std::array<int, 64>, 4> quant_{};
            std::array<HuffmanTable, 4> dc_{}, ac_{};
            std::vector<Component> comp_;
            int width_ = 0, height_ = 0, hmax_ = 1, vmax_ = 1, restart_ = 0;
            int adobe_transform_ = -1;
            // The bit reader of the entropy-coded data.
            unsigned bitbuf_ = 0;
            int bitcount_ = 0;
            bool hit_marker_ = false;

            int byte() {
                if (at_ >= s_.size()) {
                    fail("the file ends early");
                }
                return static_cast<unsigned char>(s_[at_++]);
            }
            int word() {
                const int hi = byte();
                return (hi << 8) | byte();
            }
            void frame(int length, int marker);
            void tables_huffman(int length);
            void tables_quant(int length);
            void scan();
            int bit();
            int bits(int n);
            int decode(const HuffmanTable& t);
            void block(Component& c, int bx, int by);
            void restart();
        };

        int Decoder::bit() {
            if (bitcount_ == 0) {
                int b = 0;
                if (!hit_marker_ && at_ < s_.size()) {
                    b = static_cast<unsigned char>(s_[at_]);
                    if (b == 0xFF) {
                        const int next = at_ + 1 < s_.size()
                                             ? static_cast<unsigned char>(s_[at_ + 1]) : 0xD9;
                        if (next == 0) {
                            at_ += 2;
                        } else {
                            hit_marker_ = true;  // a marker: zeros from here on
                            b = 0;
                        }
                    } else {
                        ++at_;
                    }
                }
                bitbuf_ = static_cast<unsigned>(b);
                bitcount_ = 8;
            }
            --bitcount_;
            return static_cast<int>((bitbuf_ >> bitcount_) & 1u);
        }

        int Decoder::bits(int n) {
            int v = 0;
            for (int k = 0; k < n; ++k) {
                v = (v << 1) | bit();
            }
            return v;
        }

        int Decoder::decode(const HuffmanTable& t) {
            int code = 0;
            for (int len = 1; len <= 16; ++len) {
                code = (code << 1) | bit();
                if (t.maxcode[static_cast<std::size_t>(len)] >= 0 &&
                    code <= t.maxcode[static_cast<std::size_t>(len)] &&
                    code >= t.mincode[static_cast<std::size_t>(len)]) {
                    const int index = t.valptr[static_cast<std::size_t>(len)] + code -
                                      t.mincode[static_cast<std::size_t>(len)];
                    return t.values.at(static_cast<std::size_t>(index));
                }
            }
            fail("a bad Huffman code");
        }

        void Decoder::tables_huffman(int length) {
            int left = length - 2;
            while (left > 0) {
                const int tc_th = byte();
                const int tc = tc_th >> 4, th = tc_th & 15;
                if (tc > 1 || th > 3) {
                    fail("a Huffman table of class " + std::to_string(tc) + " number " +
                         std::to_string(th));
                }
                HuffmanTable& t = (tc == 0 ? dc_ : ac_)[static_cast<std::size_t>(th)];
                std::array<int, 17> count{};
                int total = 0;
                for (int len = 1; len <= 16; ++len) {
                    count[static_cast<std::size_t>(len)] = byte();
                    total += count[static_cast<std::size_t>(len)];
                }
                t.values.clear();
                for (int k = 0; k < total; ++k) {
                    t.values.push_back(static_cast<std::uint8_t>(byte()));
                }
                int code = 0, index = 0;
                for (int len = 1; len <= 16; ++len) {
                    const std::size_t l = static_cast<std::size_t>(len);
                    t.valptr[l] = index;
                    t.mincode[l] = code;
                    code += count[l];
                    index += count[l];
                    t.maxcode[l] = count[l] > 0 ? code - 1 : -1;
                    code <<= 1;
                }
                t.present = true;
                left -= 17 + total;
            }
        }

        void Decoder::tables_quant(int length) {
            int left = length - 2;
            while (left > 0) {
                const int pq_tq = byte();
                const int pq = pq_tq >> 4, tq = pq_tq & 15;
                if (tq > 3 || pq > 1) {
                    fail("a quantisation table of precision " + std::to_string(pq));
                }
                for (int k = 0; k < 64; ++k) {
                    quant_[static_cast<std::size_t>(tq)][static_cast<std::size_t>(ZIGZAG[k])] =
                        pq == 0 ? byte() : word();
                }
                left -= 1 + 64 * (pq + 1);
            }
        }

        void Decoder::frame(int length, int marker) {
            if (marker != 0xC0 && marker != 0xC1) {
                const char* what = marker == 0xC2   ? "progressive"
                                   : marker == 0xC3 ? "lossless"
                                   : marker >= 0xC9 ? "arithmetic-coded"
                                                    : "hierarchical or differential";
                fail(std::string(what) + " JPEG (SOF" + std::to_string(marker - 0xC0) +
                     ") is not read: baseline sequential only");
            }
            if (byte() != 8) {
                fail("a sample precision other than 8");
            }
            height_ = word();
            width_ = word();
            const int n = byte();
            if (width_ <= 0 || height_ <= 0) {
                fail("an empty picture (a height given by DNL is not read)");
            }
            if (n != 1 && n != 3) {
                fail(std::to_string(n) + " components are not read (1 or 3)");
            }
            if (length != 8 + 3 * n) {
                fail("a bad frame header");
            }
            for (int k = 0; k < n; ++k) {
                Component c;
                c.id = byte();
                const int hv = byte();
                c.h = hv >> 4;
                c.v = hv & 15;
                c.quant = byte();
                if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4 || c.quant > 3) {
                    fail("bad sampling factors or quantisation table number");
                }
                hmax_ = std::max(hmax_, c.h);
                vmax_ = std::max(vmax_, c.v);
                comp_.push_back(c);
            }
            const int mcus_x = (width_ + 8 * hmax_ - 1) / (8 * hmax_);
            const int mcus_y = (height_ + 8 * vmax_ - 1) / (8 * vmax_);
            for (Component& c : comp_) {
                c.blocks_x = mcus_x * c.h;
                c.blocks_y = mcus_y * c.v;
                c.plane.assign(static_cast<std::size_t>(c.blocks_x) * 8 *
                                   static_cast<std::size_t>(c.blocks_y) * 8,
                               0);
            }
        }

        // The 8 x 8 inverse DCT of the coefficients (dequantised, natural order) into
        // the plane at block (bx, by).
        void Decoder::block(Component& c, int bx, int by) {
            static const std::array<std::array<Real, 8>, 8> basis = [] {
                std::array<std::array<Real, 8>, 8> t{};
                const Real pi = 3.14159265358979323846;
                for (int x = 0; x < 8; ++x) {
                    for (int u = 0; u < 8; ++u) {
                        t[static_cast<std::size_t>(x)][static_cast<std::size_t>(u)] =
                            (u == 0 ? Real(0.5) * std::sqrt(Real(0.5)) : Real(0.5)) *
                            std::cos((2 * x + 1) * u * pi / 16);
                    }
                }
                return t;
            }();
            std::array<int, 64> coef{};
            const std::array<int, 64>& q = quant_[static_cast<std::size_t>(c.quant)];
            // The DC difference.
            const int s = decode(dc_[static_cast<std::size_t>(c.dc_table)]);
            int diff = 0;
            if (s > 0) {
                diff = bits(s);
                if (diff < (1 << (s - 1))) {
                    diff -= (1 << s) - 1;
                }
            }
            c.dc_pred += diff;
            coef[0] = c.dc_pred * q[0];
            for (int k = 1; k < 64;) {
                const int rs = decode(ac_[static_cast<std::size_t>(c.ac_table)]);
                const int run = rs >> 4, size = rs & 15;
                if (size == 0) {
                    if (run == 15) {
                        k += 16;
                        continue;
                    }
                    break;  // end of block
                }
                k += run;
                if (k > 63) {
                    fail("a coefficient past the block");
                }
                int v = bits(size);
                if (v < (1 << (size - 1))) {
                    v -= (1 << size) - 1;
                }
                const int pos = ZIGZAG[k];
                coef[static_cast<std::size_t>(pos)] = v * q[static_cast<std::size_t>(pos)];
                ++k;
            }
            // Rows then columns: out(y, x) = sum_v sum_u basis(x, u) basis(y, v) F(v, u).
            std::array<std::array<Real, 8>, 8> tmp{};
            for (int v = 0; v < 8; ++v) {
                for (int x = 0; x < 8; ++x) {
                    Real sum = 0;
                    for (int u = 0; u < 8; ++u) {
                        sum += basis[static_cast<std::size_t>(x)][static_cast<std::size_t>(u)] *
                               static_cast<Real>(coef[static_cast<std::size_t>(v * 8 + u)]);
                    }
                    tmp[static_cast<std::size_t>(v)][static_cast<std::size_t>(x)] = sum;
                }
            }
            const std::size_t stride = static_cast<std::size_t>(c.blocks_x) * 8;
            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    Real sum = 0;
                    for (int v = 0; v < 8; ++v) {
                        sum += basis[static_cast<std::size_t>(y)][static_cast<std::size_t>(v)] *
                               tmp[static_cast<std::size_t>(v)][static_cast<std::size_t>(x)];
                    }
                    const long value = std::lround(sum + 128);
                    c.plane[(static_cast<std::size_t>(by) * 8 + static_cast<std::size_t>(y)) *
                                stride +
                            static_cast<std::size_t>(bx) * 8 + static_cast<std::size_t>(x)] =
                        static_cast<std::uint8_t>(std::clamp(value, 0L, 255L));
                }
            }
        }

        // After a restart interval: drop the bits, find RSTn and reset the predictors.
        void Decoder::restart() {
            bitcount_ = 0;
            hit_marker_ = false;
            while (at_ + 1 < s_.size() &&
                   !(static_cast<unsigned char>(s_[at_]) == 0xFF &&
                     static_cast<unsigned char>(s_[at_ + 1]) >= 0xD0 &&
                     static_cast<unsigned char>(s_[at_ + 1]) <= 0xD7)) {
                ++at_;
            }
            at_ += 2;
            for (Component& c : comp_) {
                c.dc_pred = 0;
            }
        }

        void Decoder::scan() {
            const int ns = byte();
            std::vector<int> used;
            for (int k = 0; k < ns; ++k) {
                const int id = byte(), tables = byte();
                bool found = false;
                for (std::size_t i = 0; i < comp_.size(); ++i) {
                    if (comp_[i].id == id) {
                        comp_[i].dc_table = tables >> 4;
                        comp_[i].ac_table = tables & 15;
                        if (comp_[i].dc_table > 3 || comp_[i].ac_table > 3 ||
                            !dc_[static_cast<std::size_t>(comp_[i].dc_table)].present ||
                            !ac_[static_cast<std::size_t>(comp_[i].ac_table)].present) {
                            fail("a scan names a Huffman table that was not defined");
                        }
                        used.push_back(static_cast<int>(i));
                        found = true;
                    }
                }
                if (!found) {
                    fail("a scan names a component the frame lacks");
                }
            }
            const int ss = byte(), se = byte(), ahal = byte();
            if (ss != 0 || se != 63 || ahal != 0) {
                fail("a scan with spectral selection or successive approximation "
                     "(progressive)");
            }
            bitcount_ = 0;
            hit_marker_ = false;
            for (Component& c : comp_) {
                c.dc_pred = 0;
            }
            // A restart marker lies between two intervals, not after the last unit.
            int done = 0, total = 0;
            auto after_unit = [&] {
                ++done;
                if (restart_ > 0 && done % restart_ == 0 && done < total) {
                    restart();
                }
            };
            if (ns == 1) {
                // One component alone: its own blocks in raster order, as many as its own
                // dimension holds.
                Component& c = comp_[static_cast<std::size_t>(used[0])];
                const int cw = (width_ * c.h + hmax_ - 1) / hmax_;
                const int ch = (height_ * c.v + vmax_ - 1) / vmax_;
                const int nx = (cw + 7) / 8, ny = (ch + 7) / 8;
                total = nx * ny;
                for (int by = 0; by < ny; ++by) {
                    for (int bx = 0; bx < nx; ++bx) {
                        block(c, bx, by);
                        after_unit();
                    }
                }
            } else {
                const int mcus_x = (width_ + 8 * hmax_ - 1) / (8 * hmax_);
                const int mcus_y = (height_ + 8 * vmax_ - 1) / (8 * vmax_);
                total = mcus_x * mcus_y;
                for (int my = 0; my < mcus_y; ++my) {
                    for (int mx = 0; mx < mcus_x; ++mx) {
                        for (const int i : used) {
                            Component& c = comp_[static_cast<std::size_t>(i)];
                            for (int v = 0; v < c.v; ++v) {
                                for (int h = 0; h < c.h; ++h) {
                                    block(c, mx * c.h + h, my * c.v + v);
                                }
                            }
                        }
                        after_unit();
                    }
                }
            }
            // The data ends at the next marker.
            bitcount_ = 0;
            while (at_ + 1 < s_.size() &&
                   !(static_cast<unsigned char>(s_[at_]) == 0xFF &&
                     static_cast<unsigned char>(s_[at_ + 1]) != 0 &&
                     static_cast<unsigned char>(s_[at_ + 1]) != 0xFF &&
                     !(static_cast<unsigned char>(s_[at_ + 1]) >= 0xD0 &&
                       static_cast<unsigned char>(s_[at_ + 1]) <= 0xD7))) {
                ++at_;
            }
        }

        Image Decoder::run() {
            if (s_.size() < 4 || static_cast<unsigned char>(s_[0]) != 0xFF ||
                static_cast<unsigned char>(s_[1]) != 0xD8) {
                fail("no SOI marker");
            }
            at_ = 2;
            bool scanned = false;
            while (true) {
                int b = byte();
                if (b != 0xFF) {
                    fail("a marker was expected");
                }
                int marker = byte();
                while (marker == 0xFF) {
                    marker = byte();
                }
                if (marker == 0xD9) {
                    break;
                }
                if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) {
                    continue;
                }
                const int length = word();
                const std::size_t next = at_ + static_cast<std::size_t>(length) - 2;
                if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 &&
                    marker != 0xCC) {
                    if (!comp_.empty()) {
                        fail("two frames");
                    }
                    frame(length, marker);
                } else if (marker == 0xC4) {
                    tables_huffman(length);
                } else if (marker == 0xDB) {
                    tables_quant(length);
                } else if (marker == 0xDD) {
                    restart_ = word();
                } else if (marker == 0xDA) {
                    if (comp_.empty()) {
                        fail("a scan before the frame");
                    }
                    scan();
                    scanned = true;
                    continue;
                } else if (marker == 0xEE && length >= 14 && at_ + 12 <= s_.size() &&
                           s_.compare(at_, 5, "Adobe") == 0) {
                    adobe_transform_ = static_cast<unsigned char>(s_[at_ + 11]);
                }
                at_ = next;
            }
            if (!scanned) {
                fail("no scan");
            }
            Image im;
            im.width = width_;
            im.height = height_;
            im.channels = static_cast<int>(comp_.size());
            im.bytes.resize(static_cast<std::size_t>(width_) *
                            static_cast<std::size_t>(height_) *
                            static_cast<std::size_t>(im.channels));
            auto sample = [&](const Component& c, int x, int y) {
                const int sx = x * c.h / hmax_, sy = y * c.v / vmax_;
                return static_cast<int>(
                    c.plane[static_cast<std::size_t>(sy) * static_cast<std::size_t>(c.blocks_x) * 8 +
                            static_cast<std::size_t>(sx)]);
            };
            const bool rgb = comp_.size() == 3 &&
                             (adobe_transform_ == 0 ||
                              (adobe_transform_ < 0 && comp_[0].id == 'R' &&
                               comp_[1].id == 'G' && comp_[2].id == 'B'));
            for (int y = 0; y < height_; ++y) {
                for (int x = 0; x < width_; ++x) {
                    std::uint8_t* out =
                        &im.bytes[(static_cast<std::size_t>(y) * static_cast<std::size_t>(width_) +
                                   static_cast<std::size_t>(x)) *
                                  static_cast<std::size_t>(im.channels)];
                    if (comp_.size() == 1) {
                        out[0] = static_cast<std::uint8_t>(sample(comp_[0], x, y));
                        continue;
                    }
                    const int c0 = sample(comp_[0], x, y), c1 = sample(comp_[1], x, y),
                              c2 = sample(comp_[2], x, y);
                    if (rgb) {
                        out[0] = static_cast<std::uint8_t>(c0);
                        out[1] = static_cast<std::uint8_t>(c1);
                        out[2] = static_cast<std::uint8_t>(c2);
                        continue;
                    }
                    const Real cb = static_cast<Real>(c1 - 128), cr = static_cast<Real>(c2 - 128),
                               yy = static_cast<Real>(c0);
                    const Real r = yy + Real(1.402) * cr;
                    const Real g = yy - Real(0.344136) * cb - Real(0.714136) * cr;
                    const Real bl = yy + Real(1.772) * cb;
                    auto to8 = [](Real v) {
                        return static_cast<std::uint8_t>(std::clamp(std::lround(v), 0L, 255L));
                    };
                    out[0] = to8(r);
                    out[1] = to8(g);
                    out[2] = to8(bl);
                }
            }
            return im;
        }

    }  // namespace

    Image decode_jpeg(const std::string& bytes) {
        return Decoder(bytes).run();
    }

}  // namespace bolt
