// DEFLATE (RFC 1951) in a zlib wrapper (RFC 1950).
#include <array>
#include <stdexcept>

#include "bolt/scene/image.hpp"

namespace bolt {

    namespace {

        [[noreturn]] void fail(const std::string& what) {
            throw std::invalid_argument("inflate: " + what);
        }

        // Bits read least significant first.
        class Bits {
        public:
            Bits(const std::string& s, std::size_t at) : s_(s), at_(at) {}
            unsigned bit() {
                if (at_ >= s_.size()) {
                    fail("the stream ends inside a block");
                }
                const unsigned b = (static_cast<unsigned char>(s_[at_]) >> used_) & 1u;
                if (++used_ == 8) {
                    used_ = 0;
                    ++at_;
                }
                return b;
            }
            unsigned bits(int n) {
                unsigned v = 0;
                for (int k = 0; k < n; ++k) {
                    v |= bit() << k;
                }
                return v;
            }
            // Skips to the next byte boundary; the next byte's index.
            std::size_t align() {
                if (used_ != 0) {
                    used_ = 0;
                    ++at_;
                }
                return at_;
            }
            void skip(std::size_t n) { at_ += n; }
            std::size_t position() const { return at_; }

        private:
            const std::string& s_;
            std::size_t at_;
            int used_ = 0;
        };

        // A canonical Huffman code: the number of codes of each length and the symbols
        // in code order.
        struct Huffman {
            std::array<unsigned, 16> count{};
            std::vector<unsigned> symbol;
            Huffman(const unsigned char* lengths, std::size_t n) : symbol(n) {
                for (std::size_t k = 0; k < n; ++k) {
                    ++count[lengths[k]];
                }
                count[0] = 0;
                std::array<unsigned, 16> offset{};
                for (int len = 1; len < 15; ++len) {
                    offset[static_cast<std::size_t>(len) + 1] =
                        offset[static_cast<std::size_t>(len)] +
                        count[static_cast<std::size_t>(len)];
                }
                for (std::size_t k = 0; k < n; ++k) {
                    if (lengths[k] != 0) {
                        symbol[offset[lengths[k]]++] = static_cast<unsigned>(k);
                    }
                }
            }
            unsigned decode(Bits& in) const {
                int code = 0, first = 0, index = 0;
                for (int len = 1; len <= 15; ++len) {
                    code |= static_cast<int>(in.bit());
                    const int c = static_cast<int>(count[static_cast<std::size_t>(len)]);
                    if (code - c < first) {
                        return symbol[static_cast<std::size_t>(index + (code - first))];
                    }
                    index += c;
                    first += c;
                    first <<= 1;
                    code <<= 1;
                }
                fail("a bad Huffman code");
            }
        };

        constexpr int LENGTH_BASE[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,
                                         15, 17, 19, 23, 27, 31, 35, 43, 51,  59,
                                         67, 83, 99, 115, 131, 163, 195, 227, 258};
        constexpr int LENGTH_EXTRA[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                          2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        constexpr int DIST_BASE[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                                       33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                                       1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385,
                                       24577};
        constexpr int DIST_EXTRA[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                        6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

        void codes(Bits& in, std::string& out, const Huffman& lit, const Huffman& dist) {
            while (true) {
                const unsigned sym = lit.decode(in);
                if (sym < 256) {
                    out += static_cast<char>(sym);
                } else if (sym == 256) {
                    return;
                } else {
                    const unsigned s = sym - 257;
                    if (s >= 29) {
                        fail("a bad length symbol");
                    }
                    const int len = LENGTH_BASE[s] + static_cast<int>(in.bits(LENGTH_EXTRA[s]));
                    const unsigned d = dist.decode(in);
                    if (d >= 30) {
                        fail("a bad distance symbol");
                    }
                    const std::size_t back =
                        static_cast<std::size_t>(DIST_BASE[d]) + in.bits(DIST_EXTRA[d]);
                    if (back > out.size()) {
                        fail("a distance before the start");
                    }
                    for (int k = 0; k < len; ++k) {
                        out += out[out.size() - back];
                    }
                }
            }
        }

    }  // namespace

    std::string inflate_zlib(const std::string& s) {
        if (s.size() < 6 || (static_cast<unsigned char>(s[0]) & 0x0F) != 8 ||
            ((static_cast<unsigned>(static_cast<unsigned char>(s[0])) << 8) |
             static_cast<unsigned char>(s[1])) %
                    31 !=
                0) {
            fail("not a zlib stream with the deflate method");
        }
        if ((static_cast<unsigned char>(s[1]) & 0x20) != 0) {
            fail("a preset dictionary");
        }
        Bits in(s, 2);
        std::string out;
        bool last = false;
        while (!last) {
            last = in.bit() != 0;
            const unsigned type = in.bits(2);
            if (type == 0) {
                const std::size_t at = in.align();
                if (at + 4 > s.size()) {
                    fail("a stored block is cut");
                }
                const unsigned len = static_cast<unsigned char>(s[at]) |
                                     (static_cast<unsigned>(static_cast<unsigned char>(s[at + 1])) << 8);
                const unsigned nlen = static_cast<unsigned char>(s[at + 2]) |
                                      (static_cast<unsigned>(static_cast<unsigned char>(s[at + 3])) << 8);
                if ((len ^ 0xFFFFu) != nlen || at + 4 + len > s.size()) {
                    fail("a bad stored block");
                }
                out.append(s, at + 4, len);
                in.skip(4 + len);
            } else if (type == 1) {
                unsigned char l[288];
                for (int k = 0; k < 288; ++k) {
                    l[k] = k < 144 ? 8 : k < 256 ? 9 : k < 280 ? 7 : 8;
                }
                unsigned char d[30];
                for (unsigned char& x : d) {
                    x = 5;
                }
                codes(in, out, Huffman(l, 288), Huffman(d, 30));
            } else if (type == 2) {
                const unsigned nlit = in.bits(5) + 257, ndist = in.bits(5) + 1,
                               ncode = in.bits(4) + 4;
                if (nlit > 286 || ndist > 30) {
                    fail("too many codes");
                }
                static const int order[19] = {16, 17, 18, 0, 8,  7, 9,  6, 10, 5,
                                              11, 4,  12, 3, 13, 2, 14, 1, 15};
                unsigned char cl[19] = {};
                for (unsigned k = 0; k < ncode; ++k) {
                    cl[order[k]] = static_cast<unsigned char>(in.bits(3));
                }
                const Huffman code_lengths(cl, 19);
                unsigned char lengths[320] = {};
                unsigned k = 0;
                while (k < nlit + ndist) {
                    const unsigned sym = code_lengths.decode(in);
                    if (sym < 16) {
                        lengths[k++] = static_cast<unsigned char>(sym);
                        continue;
                    }
                    unsigned char value = 0;
                    unsigned repeat;
                    if (sym == 16) {
                        if (k == 0) {
                            fail("a repeat with nothing before it");
                        }
                        value = lengths[k - 1];
                        repeat = 3 + in.bits(2);
                    } else if (sym == 17) {
                        repeat = 3 + in.bits(3);
                    } else {
                        repeat = 11 + in.bits(7);
                    }
                    if (k + repeat > nlit + ndist) {
                        fail("code lengths overrun");
                    }
                    while (repeat-- > 0) {
                        lengths[k++] = value;
                    }
                }
                codes(in, out, Huffman(lengths, nlit), Huffman(lengths + nlit, ndist));
            } else {
                fail("a block of reserved type");
            }
        }
        const std::size_t at = in.align();
        if (at + 4 > s.size()) {
            fail("the Adler checksum is missing");
        }
        std::uint32_t a = 1, b = 0;
        for (const char c : out) {
            a = (a + static_cast<unsigned char>(c)) % 65521u;
            b = (b + a) % 65521u;
        }
        const std::uint32_t want = (static_cast<std::uint32_t>(static_cast<unsigned char>(s[at])) << 24) |
                                   (static_cast<std::uint32_t>(static_cast<unsigned char>(s[at + 1])) << 16) |
                                   (static_cast<std::uint32_t>(static_cast<unsigned char>(s[at + 2])) << 8) |
                                   static_cast<unsigned char>(s[at + 3]);
        if (((b << 16) | a) != want) {
            fail("the Adler checksum differs");
        }
        return out;
    }

}  // namespace bolt
