// The type the statistics programs add up in. read_stats, read_table and read_bench sum, square and fit over every
// pixel of a picture (a million terms and more), fit a regression, and evaluate Student's distribution by a continued
// fraction; their results are numbers printed for a person to judge a method by, not values of the algorithm. Such
// sums keep their accuracy only in double precision whatever type the pictures were made in (`--dtype=fp32` pictures
// are read as `Real` and widened here), so they are `double` by intent and this is the one place that says it.
// Changing the type of every statistic is changing this line.
#pragma once

namespace bolt {

    using Accum = double;

}  // namespace bolt
