#!/bin/bash
# The pictures of the first version's gallery, rendered with read_scene at its defaults.
#
#   tools/render_gallery.sh [--size WxH] [--dining GLTF] BUILD_FOLDER OUT_FOLDER [NAME ...]
#
# BUILD_FOLDER  the CMake build folder that holds read_scene (cmake --build ... --target read_scene)
# OUT_FOLDER    where the runs are written: OUT_FOLDER/<name>/ a picture, as tools/gallery.py reads them
# NAME ...      only these of the pictures (default: all of them; without --dining the two dining pictures
#               are left out of the default, and say so)
# --size WxH    the picture's size in pixels (default 1920x1080; 160x90 makes two scenes in a minute or two)
# --dining GLTF the path of the dining room's glTF file (its .regions file beside it): the two dining pictures
#               are two cameras on that one file. The file is not in this repository.
#
# Nothing else is set: every key of read_scene keeps its default (cpp/README.md has the table).
# The pictures are made one after the other; a run takes as long as the scene needs at that size.
set -u
width=1920; height=1080; dining=
while [ "$#" -gt 0 ]; do
    case $1 in
        --size) width=${2%x*}; height=${2#*x}; shift 2 ;;
        --dining) dining=$2; shift 2 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        --*) echo "unknown option $1" >&2; sed -n '2,16p' "$0" >&2; exit 2 ;;
        *) break ;;
    esac
done
if [ "$#" -lt 2 ]; then
    sed -n '2,16p' "$0" >&2
    exit 2
fi
build=$1; out=$2; shift 2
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
    names=(blog_mirror blog_spheres blog_bleed two_boxes two_lamps steps enclosure big_lamp small_lamp)
    if [ -n "$dining" ]; then names+=(blog_ladder dining_overview dining_close); else names+=(blog_ladder); echo "no --dining: dining_overview and dining_close are left out"; fi
    names+=(slit three_rooms blog_nextroom workshop arcade reading_room)
fi
status=0
for name in "${names[@]}"; do
    case $name in
        dining_overview|dining_close)
            if [ -z "$dining" ]; then echo "$name needs --dining GLTF" >&2; status=1; continue; fi
            scene=$dining ;;
        *) scene=$name ;;
    esac
    case $name in dining_overview) extra=$overview ;; dining_close) extra=$close ;; *) extra= ;; esac
    mkdir -p "$out/$name"
    echo "== $name"
    # shellcheck disable=SC2086
    "$program" "$scene" "$width" "$height" $extra out="$out/$name" > "$out/$name/run.log" 2>&1 || { echo "   FAILED (see $out/$name/run.log)"; status=1; }
done
exit $status
