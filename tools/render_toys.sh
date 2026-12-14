#!/bin/bash
# The toy scenes, each read with read_scene at its defaults, for the toy table of docs/results.md.
#
#   tools/render_toys.sh [--size WxH] BUILD_FOLDER OUT_FOLDER [NAME ...]
#
# BUILD_FOLDER  the CMake build folder that holds read_scene
# OUT_FOLDER    where the runs are written: OUT_FOLDER/<name>/ a run, its run.log holding the closed form's
#               `expected` lines and the `measured` lines that tools/toy_table.py reads
# NAME ...      only these toy scenes (default: the fourteen of cpp/include/bolt/scene/toy_scenes.hpp)
# --size WxH    the picture's size (default 480x270)
#
# Nothing else is set: every key of read_scene keeps its default.
set -u
width=480; height=270
while [ "$#" -gt 0 ]; do
    case $1 in
        --size) width=${2%x*}; height=${2#*x}; shift 2 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        --*) echo "unknown option $1" >&2; sed -n '2,13p' "$0" >&2; exit 2 ;;
        *) break ;;
    esac
done
if [ "$#" -lt 2 ]; then
    sed -n '2,13p' "$0" >&2
    exit 2
fi
build=$1; out=$2; shift 2
program=$build/read_scene
if [ ! -x "$program" ]; then
    echo "no read_scene in $build" >&2
    exit 2
fi
names=("$@")
if [ "${#names[@]}" -eq 0 ]; then
    names=(toy_uniform toy_ramp toy_narrow_beam toy_identity_10 toy_corner_layers toy_two_sheets toy_two_sheets_mirror
           toy_occluders_none toy_occluders_slits toy_occluders_overlap toy_occluders_small_lamp toy_fog_slab
           toy_fog_sheet toy_black_channel)
fi
status=0
for name in "${names[@]}"; do
    mkdir -p "$out/$name"
    echo "== $name"
    "$program" "$name" "$width" "$height" out="$out/$name" > "$out/$name/run.log" 2>&1 || { echo "   FAILED (see $out/$name/run.log)"; status=1; }
done
exit $status
