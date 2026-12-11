#include "bolt/frontend/triangles/guard.hpp"

#include <atomic>

namespace bolt::guard {

    namespace {
        thread_local int depth = 0;
        thread_local std::uint64_t local_inside = 0, local_outside = 0;
        std::atomic<std::uint64_t> total_inside{0}, total_outside{0};
    }  // namespace

    CellScope::CellScope() {
        ++depth;
    }
    CellScope::~CellScope() {
        --depth;
    }

    void touch() {
        if (depth > 0) {
            ++local_inside;
        } else {
            ++local_outside;
        }
    }

    void flush() {
        total_inside += local_inside;
        total_outside += local_outside;
        local_inside = 0;
        local_outside = 0;
    }

    std::uint64_t inside() {
        return total_inside.load();
    }
    std::uint64_t outside() {
        return total_outside.load();
    }

    void reset() {
        flush();
        total_inside = 0;
        total_outside = 0;
    }

}  // namespace bolt::guard
