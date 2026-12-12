#!/bin/bash
# The reference path tracer's segments a pixel at one sample, for the eighteen pictures: control_segments is run
# for each (480 x 270, one sample) and its output kept, one file a picture, for tools/results_table.py (--segments).
#
#   tools/reference_segments.sh BUILD_FOLDER OUT_FOLDER [DINING_GLTF] [NAME ...]
#
# BUILD_FOLDER  the CMake build folder that holds control_segments (cmake --build ... --target control_segments)
# OUT_FOLDER    receives OUT_FOLDER/<name>.txt: the program's output, whose line "a pixel N segments (M of them
#               shadow rays)" is the number
# DINING_GLTF   the dining-room glTF file (its .regions file beside it), for the two dining pictures; without it
#               they are skipped
# NAME ...      only these of the eighteen (default: all)
#
# The cameras are those of tools/render_gallery.sh. WIDTH and HEIGHT (environment) default to 480 x 270.
set -u
if [ "$#" -lt 2 ]; then
    sed -n '2,14p' "$0"
    exit 2
fi
build=$1; out=$2; shift 2
dining=
if [ "$#" -gt 0 ] && [[ "$1" == *.gltf || "$1" == *.glb ]]; then
    dining=$1; shift
fi
width=${WIDTH:-480}; height=${HEIGHT:-270}
program=$build/control_segments
if [ ! -x "$program" ]; then
    echo "no control_segments in $build" >&2
    exit 2
fi
overview='cam=4.35,2.25,-1.05,2.65,0.35,-2.6,70,v'
close='cam=3.95,0.32,-1.35,2.85,0.12,-2.45,60,v'
names=("$@")
if [ "${#names[@]}" -eq 0 ]; then
    names=(blog_mirror blog_spheres blog_bleed two_boxes two_lamps steps enclosure big_lamp small_lamp
           blog_ladder dining_overview dining_close slit three_rooms blog_nextroom workshop arcade reading_room)
fi
mkdir -p "$out"
status=0
for name in "${names[@]}"; do
    case $name in
        dining_overview) scene=$dining; extra=$overview ;;
        dining_close)    scene=$dining; extra=$close ;;
        *)               scene=$name;   extra= ;;
    esac
    if [ -z "$scene" ]; then
        echo "== $name: no dining file given, skipped"
        continue
    fi
    echo "== $name"
    # shellcheck disable=SC2086
    "$program" "$scene" "$width" "$height" 1 $extra > "$out/$name.txt" 2>&1 || { echo "   FAILED (see $out/$name.txt)"; status=1; }
done
exit $status
