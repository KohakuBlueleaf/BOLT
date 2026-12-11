// Two pictures held against each other with their standard errors (docs/implementation.md
// 9): the mean of the difference and its blocks, so that a shape is told from scatter.
#pragma once

#include <vector>

#include "bolt/core/real.hpp"

namespace bolt {

    // A picture: per pixel (rows from the top) three channels, their means and the
    // standard errors of the means.
    struct PictureData {
        int width = 0, height = 0;
        std::vector<Real> mean, error;
    };

    struct PictureComparison {
        // The mean of (a - b) over the picture, in the picture's units and in standard
        // errors.
        // Its standard error is `se` (both pictures' noise).
        Real deviation = 0.0, z = 0.0, se = 0.0;
        // The mean of b (the truth) and the deviation relative to it.
        Real truth_mean = 0.0, relative = 0.0;
        // The blocks of `block` x `block` pixels: their number, those beyond 3 standard
        // errors, and the worst one in standard errors.
        int blocks = 0, beyond3 = 0;
        Real worst = 0.0;
    };

    // A pixel is the mean of its three channels (they are ONE sample) and its error the
    // mean of the channels' errors (an upper bound); a block's difference is held to
    // the root of the sum of the errors' squares; a block with no noise at all agrees to
    // numerics().check_read_exact of its size.
    PictureComparison compare_pictures(const PictureData& a, const PictureData& b,
                                       int block);

}  // namespace bolt
