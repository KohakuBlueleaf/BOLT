// The one real type (docs/implementation.md 0.1): every real number is a Real, the type
// the build gives as BOLT_REAL (each library and program is built once for each type,
// fp64 and fp32, from the same source; the user picks one at start-up with --dtype=).
// No other floating type is written anywhere else, but the two a stored file's bytes
// name below.
#pragma once

#ifndef BOLT_REAL
#error "BOLT_REAL is set by the build (CMake: the _fp64 and _fp32 targets)"
#endif

namespace bolt {

    using Real = BOLT_REAL;

    // The two types of a stored file's records (earlier/read/reference_store.hpp): the
    // file's bytes are the same under both builds, so its reals have a type of their own.
    using StoredReal = float;
    using StoredWide = double;

    // A count of operations or values (the cost table's): wide in either build, since a
    // float is wrong in the eighth digit of a count of 1e9.
    using OpCount = double;

}  // namespace bolt
