#include <stdexcept>

#include "bolt/scene/image.hpp"

namespace bolt {

    Image decode_image(const std::string& bytes) {
        if (bytes.size() >= 8 && bytes[0] == '\x89' && bytes[1] == 'P') {
            return decode_png(bytes);
        }
        if (bytes.size() >= 2 && static_cast<unsigned char>(bytes[0]) == 0xFF &&
            static_cast<unsigned char>(bytes[1]) == 0xD8) {
            return decode_jpeg(bytes);
        }
        throw std::invalid_argument("image: neither a PNG nor a JPEG (other formats are not read)");
    }

}  // namespace bolt
