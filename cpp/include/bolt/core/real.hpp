// The one real type (docs/implementation.md 0.1): every real number is a Real, the type
// the build gives as BOLT_REAL (each library and program is built once for each type,
// fp64 and fp32, from the same source; the user picks one at start-up with --dtype=).
// No other floating type is written anywhere else, but the two a stored file's bytes
// name below.
#pragma once

#include <cstdint>
#include <cstdlib>

#ifndef BOLT_REAL
#error "BOLT_REAL is set by the build (CMake: the _fp64 and _fp32 targets)"
#endif

namespace bolt {

    using Real = BOLT_REAL;

    // The two types of a stored file's records (pathtracer/reference_store.hpp): the
    // file's bytes are the same under both builds, so its reals have a type of their own.
    using StoredReal = float;
    using StoredWide = double;

    // The number a text begins with, read in the type of the build (strtod's way: `end` is where it stopped).
    inline Real parse_real(const char* text, char** end) {
        if constexpr (sizeof(Real) > sizeof(float)) {
            return std::strtod(text, end);
        } else {
            return std::strtof(text, end);
        }
    }

    // A count of operations or values (the cost table's): an integer of 64 bits in either
    // build, since it is a count.
    using OpCount = std::int64_t;

}  // namespace bolt
