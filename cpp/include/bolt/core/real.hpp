// The one real type (docs/implementation.md 0.1): every real number is a Real, the type
// the build gives as BOLT_REAL (each library and program is built once for each type,
// fp64 and fp32, from the same source; the user picks one at start-up with --dtype=).
// No other floating type is written anywhere else.
#pragma once

#ifndef BOLT_REAL
#error "BOLT_REAL is set by the build (CMake: the _fp64 and _fp32 targets)"
#endif

namespace bolt {

    using Real = BOLT_REAL;

}  // namespace bolt
