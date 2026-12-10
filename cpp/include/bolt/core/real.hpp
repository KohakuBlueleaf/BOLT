// The one real type (docs/implementation.md 0.1): every real number is a Real, the type
// the build gives as BOLT_REAL (a CMake cache option; its default is the 64-bit IEEE
// type). No other floating type is written anywhere else.
#pragma once

#ifndef BOLT_REAL
#error "BOLT_REAL is set by the build (CMake option BOLT_REAL)"
#endif

namespace bolt {

    using Real = BOLT_REAL;

}  // namespace bolt
