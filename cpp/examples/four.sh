#!/bin/sh
# Usage: sh cpp/examples/four.sh PATH/TO/read_scene NEW_OUTPUT_DIRECTORY
# Default precision: fp32. These small images illustrate the CLI, not a quality benchmark.
set -eu
renderer=${1:?provide the path to the read_scene launcher}
out=${2:?provide a new output directory}
mkdir "$out"

# Reader defaults: Rank uses correction order 2; Direct currently supports order 0.
# Tags prevent the eight runs from overwriting one another.
"$renderer" two_lamps 480 270 out="$out" tag=default_standard_rank
"$renderer" two_lamps 480 270 out="$out" tag=default_standard_direct reader=direct
"$renderer" two_lamps 480 270 out="$out" tag=default_compressed_rank solve=compressed
"$renderer" two_lamps 480 270 out="$out" tag=default_compressed_direct solve=compressed reader=direct

# Controlled comparison: identical correction order across all four runs.
for solver in standard compressed; do
    for reader in rank direct; do
        "$renderer" two_lamps 480 270 out="$out" tag="matched_${solver}_${reader}" \
            solve="$solver" reader="$reader" order=0
    done
done
