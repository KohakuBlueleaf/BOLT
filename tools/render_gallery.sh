#!/bin/bash
# The eighteen pictures of the first version, rendered with read_scene at its defaults.
#
#   tools/render_gallery.sh BUILD_FOLDER OUT_FOLDER DINING_GLTF [NAME ...]
#
# BUILD_FOLDER  the CMake build folder that holds read_scene (cmake --build ... --target read_scene)
# OUT_FOLDER    where the runs are written: OUT_FOLDER/<name>/ a picture, as tools/gallery.py reads them
# DINING_GLTF   the path of the dining-room glTF file (its .regions file beside it); the two dining
#               pictures are two cameras on that one file
# NAME ...      only these of the eighteen (default: all)
# WIDTH, HEIGHT (environment) the picture's size, 1920 x 1080 by default.
#
# Nothing else is set: every key of read_scene keeps its default (cpp/README.md has the table).
# The pictures are made one after the other; a run takes as long as the scene needs at that size.
set -u
if [ "$#" -lt 3 ]; then
    sed -n '2,14p' "$0"
    exit 2
fi
build=$1; out=$2; dining=$3; shift 3
width=${WIDTH:-1920}; height=${HEIGHT:-1080}
program=$build/read_scene
if [ ! -x "$program" ]; then
    echo "no read_scene in $build" >&2
    exit 2
fi
# the two dining cameras: eye x,y,z, target x,y,z, field of view (degrees), v = vertical
overview='cam=4.35,2.25,-1.05,2.65,0.35,-2.6,70,v'
close='cam=3.95,0.32,-1.35,2.85,0.12,-2.45,60,v'
names=("$@")
if [ "${#names[@]}" -eq 0 ]; then
    names=(blog_mirror blog_spheres blog_bleed two_boxes two_lamps steps enclosure big_lamp small_lamp
           blog_ladder dining_overview dining_close slit three_rooms blog_nextroom workshop arcade reading_room)
fi
status=0
for name in "${names[@]}"; do
    case $name in
        dining_overview) scene=$dining; extra=$overview ;;
        dining_close)    scene=$dining; extra=$close ;;
        *)               scene=$name;   extra= ;;
    esac
    mkdir -p "$out/$name"
    echo "== $name"
    # shellcheck disable=SC2086
    "$program" "$scene" "$width" "$height" $extra out="$out/$name" > "$out/$name/run.log" 2>&1 || { echo "   FAILED (see $out/$name/run.log)"; status=1; }
done
exit $status
