#!/bin/bash
# Formats every .cpp and .hpp under cpp/ outside cpp/checks with clang-format, by the .clang-format at the root of the
# repository (cpp/checks is not formatted).
#
#   tools/format.sh [--check]
#
# clang-format is the one on the PATH, or the one the environment variable CLANG_FORMAT names; its version is printed
# (the version the tree was formatted with is written in cpp/README.md: a different major version may format a few
# lines differently). With --check nothing is changed: the files that the formatter would change are listed and the
# status is 1 if there is any. Includes are not reordered, and the build is not touched (cpp/out/ is left out).
set -eu
check=0
if [ "${1:-}" = "--check" ]; then check=1; fi
cd "$(dirname "$0")/.."
cf=${CLANG_FORMAT:-clang-format}
if ! command -v "$cf" > /dev/null; then
    echo "no clang-format on the PATH (or set CLANG_FORMAT)" >&2
    exit 2
fi
echo "clang-format: $("$cf" --version)"
if git rev-parse --git-dir > /dev/null 2>&1; then
    files=$(git ls-files 'cpp/*.cpp' 'cpp/*.hpp' | grep -v '^cpp/checks/')
else
    files=$(find cpp -path cpp/out -prune -o -path cpp/checks -prune -o \( -name '*.cpp' -o -name '*.hpp' \) -print | sort)
fi
count=$(echo "$files" | wc -l)
if [ "$check" -eq 1 ]; then
    status=0
    for f in $files; do
        if ! "$cf" --dry-run --Werror "$f" > /dev/null 2>&1; then echo "would change: $f"; status=1; fi
    done
    echo "$count files checked"
    exit $status
fi
echo "$files" | xargs "$cf" -i --style=file
echo "$count files formatted"
