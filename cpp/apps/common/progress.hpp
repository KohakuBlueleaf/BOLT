// The run's own log of its stages (docs/implementation.md 9): every stage of a program says it begins, with the
// seconds since the program's first line, so that a run that dies is placed. Header only.
#pragma once

#include <chrono>
#include <cstdio>
#include <string>

#include "bolt/core/real.hpp"

namespace bolt::setup {

    using Clock = std::chrono::steady_clock;

    inline Real seconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real>(Clock::now() - t0).count();
    }

    // Every stage of a program says it begins: one line, flushed, with the seconds since the program's first line,
    // so that a run that dies is placed (docs/implementation.md 9).
    // The stage the program said last (empty before the first): what a refusal names as the stage it was in.
    inline std::string& current_stage() {
        static std::string stage;
        return stage;
    }

    inline void say_begin(const char* what) {
        static const Clock::time_point start = Clock::now();
        current_stage() = what;
        std::printf("[%7.1f s] begin: %s\n", seconds_since(start), what);
        std::fflush(stdout);
    }

}  // namespace bolt::setup
