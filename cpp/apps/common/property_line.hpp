// The form a property program prints its numbers in: one line a statement, saying the condition (what
// configuration), the measurement, the theoretical value and the error. Nothing is judged here: a line is
// read as numbers. Header only.
#pragma once

#include <cstdio>
#include <string>

namespace bolt::setup {

    // A number in scientific form with `digits` significant digits (a difference or an error).
    inline std::string sci(double v, int digits = 3) {
        char b[48];
        std::snprintf(b, sizeof b, "%.*e", digits - 1, v);
        return b;
    }

    // A number in the shortest general form (a count, a value of the order of 1).
    inline std::string num(double v) {
        char b[48];
        std::snprintf(b, sizeof b, "%.6g", v);
        return b;
    }

    inline void property_line(const std::string& statement, const std::string& condition, const std::string& measured,
                              const std::string& theory, const std::string& error) {
        std::printf("%s | condition: %s | measured: %s | theory: %s | error: %s\n", statement.c_str(),
                    condition.c_str(), measured.c_str(), theory.c_str(), error.c_str());
        std::fflush(stdout);
    }

}  // namespace bolt::setup
