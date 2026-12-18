# Results

## The method

**The picture.** Each of the eighteen pictures is made by `read_scene` at its defaults at 1920 x 1080
(`../tools/render_gallery.sh`, which takes `--size WxH` for a smaller try), in single precision; the program also
writes the run's cost (`..._cost.txt`). The pictures and numbers below are those of the default read, Flight, at its lowest cost
(`reader=flight g=2 reps=1`).

**The reference.** The cell-free path tracer: it traces the scene's own triangles and materials with no cell, with the
roulette from the third event. `render_control SCENE WIDTH HEIGHT SAMPLES [cam=...] --batch=BASE --first-sample=N` makes
a batch on the CPU (`BASE.npy`, the mean; `BASE_sumsq.npy`; `BASE_samples.txt`) and `render_control_optix` the same
batches on an NVIDIA GPU (with `BASE_m2.npy`, the sum of the squared differences to the mean, for `BASE_sumsq.npy`), with the same estimator and keyed numbers; batches with different first samples are
independent and `read_combine` adds them into one picture with the standard error of each pixel. The references of the
table are 4096 samples a pixel at 1920 x 1080, stored per scene and size as `<scene>_gpu.npy` with
`<scene>_gpu_error.npy` in `<REF>/<scene>_1920x1080/` (the two dining cameras each have a folder of their own);
`tools/results_table.py` takes `_gpu`, then `_ref2` and `_ref` of the CPU, and says which it took. The picture and its
reference share one exposure in the gallery (`gallery.py` says the rule).

**The columns.**

| column | what it is |
| --- | --- |
| mean against the reference | the mean of the picture over the mean of the reference, over the three channels and every pixel |
| block error | the mean absolute value of the picture's difference from the reference, taken on blocks of 8 x 8 pixels (the blocks' means), as a percentage of the reference's mean: a shape is told from scatter because scatter averages out in a block |
| traced segments a pixel | (the segments of the frame and of the read) over the pixels, from the picture's `_cost.txt`; a segment is a cell's answer to a line, a stretch through the empty space, a connection, or a look-up of a lamp's map resolved by a line |
| the reference path tracer's segments a pixel a sample | the cost of path tracing at one sample a pixel, which our own segments a pixel are held against: the segments a pixel that `control_segments SCENE W H 1 [cam=...]` prints ("a pixel N segments (M of them shadow rays) per 1 samples"), one file a picture in a folder made by `../tools/reference_segments.sh` |

The reference is brought to the picture's size by a box filter (the pictures here are at the reference's size). A
cell that shows `-` has no number because the picture or its reference is not there; a picture with a value that is
not finite is marked so.

**The tools.** `../tools/results_table.py RUN_FOLDER REF_FOLDER --segments SEGMENTS_FOLDER --into results.md`
fills the tables between the marker comments of each file (without `--into` it prints the table; `--tag T` reads a run made with `read_scene`'s key `tag=T`, `--names a,b` takes only those pictures; a picture or a reference that is not there shows `-`); `../tools/gallery.py` makes the JPEG pictures and the grid of the readme.
`../tools/reference_segments.sh BUILD_FOLDER OUT_FOLDER [DINING_GLTF] [NAME ...]` runs `control_segments` for the eighteen at 480 x 270 (the dining room's two pictures only with the glTF file). All take every path as an
argument. The traced segments a pixel of a picture are the frame's and the read's segments over the picture's
pixels, so they fall as a picture grows (the frame's are made once for the scene); path tracing's a pixel at one
sample do not. For the toy scenes, `../tools/render_toys.sh` runs `read_scene` on each and `../tools/toy_table.py` reads the
`expected` and `measured` lines of the logs.

## The eighteen

<!-- BEGIN results -->
| picture | mean against the reference | block error | traced segments a pixel | the reference path tracer's segments a pixel a sample |
| --- | --- | --- | --- | --- |
| blog_mirror | 0.990 | 4.5 % | 15.8 | 10.0 |
| blog_spheres | 0.969 | 6.5 % | 23.7 | 9.4 |
| blog_bleed | 0.986 | 2.0 % | 14.0 | 11.6 |
| two_boxes | 0.995 | 0.9 % | 1.1 | 11.1 |
| two_lamps | 0.995 | 0.7 % | 1.0 | 9.4 |
| steps | 0.999 | 1.2 % | 1.1 | 13.5 |
| enclosure | 0.998 | 0.8 % | 1.1 | 10.5 |
| big_lamp | 1.002 | 1.0 % | 1.4 | 7.8 |
| small_lamp | 1.002 | 1.7 % | 1.2 | 12.3 |
| blog_ladder | 0.978 | 6.5 % | 17.4 | 9.4 |
| dining_overview | 1.002 | 1.9 % | 1.7 | 2.3 |
| dining_close | 0.992 | 4.9 % | 2.2 | 3.1 |
| slit | 1.045 | 6.2 % | 1.0 | 12.1 |
| three_rooms | 0.976 | 4.1 % | 1.0 | 12.8 |
| blog_nextroom | 0.992 | 2.4 % | 13.5 | 11.8 |
| workshop | 0.988 | 4.7 % | 26.9 | 9.1 |
| arcade | 0.985 | 5.0 % | 24.8 | 3.6 |
| reading_room | 1.003 | 4.6 % | 20.1 | 7.4 |
<!-- END results -->

What the table says. The mean of most pictures is within 1.5 % of the reference's. Outside that are the slit, which is too
bright, and the four spheres, the row of mirror balls and the three rooms, which are too dark. The error of 8 x 8 blocks is
smallest in the scenes of diffuse content with a lamp in view. It is largest where glass or mirrors focus light, where the
lowest cost leaves grain that a block does not average out, and in the slit. `limits.md` says what is known of each.

At native pixels the rest is grain in the penumbra of a lamp's shadow and bright points where glass and mirrors focus a lamp.
Shapes, positions and levels of light agree with the reference, and no outline of a bin or a patch shows.

The segments fall into two groups. A diffuse scene needs little more than the camera's own line a pixel, because the
bounced light is already in the field. Mirrors, glass, gloss and textures add the continuations of the turned light, and
a scene with many parts adds the lines that build its cells.

## At equal quality: the segments, against path tracing

The table above sets the segments against path tracing at one sample a pixel, a picture of lower quality. This one asks how
many segments path tracing needs to reach the same error. It is made at 480 x 270, with the read at its defaults and path
tracing from 1 to 256 samples a pixel, both against the same reference. The segments of Pluma are those of the whole frame,
the solve included. Two errors are used, each as a share of the reference's mean: the mean absolute error of a pixel away
from the reference's edges, which is mostly grain, and the error of 8 x 8 blocks, which is mostly the systematic part.
Where path tracing at 256 samples has not reached the error, the count is extended with the slope of independent samples (the
error falls as the square root of the samples) and marked `*`.

| scene | Pluma, whole frame | error a pixel | path tracing to reach it | ratio | error of blocks | path tracing to reach it | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| two_lamps | 1.6 | 0.8 % | 26,000 * | 17,000 | 0.7 % | 490 | 310 |
| blog_mirror | 17 | 5.3 % | 4,700 * | 270 | 4.4 % | 115 | 6.6 |
| reading_room | 79 | 10.7 % | 3,200 * | 41 | 5.0 % | 270 | 3.5 |
| workshop | 83 | 8.5 % | 2,400 * | 29 | 4.4 % | 124 | 1.5 |
| blog_spheres | 30 | 11.2 % | 590 | 20 | 6.7 % | 44 | 1.5 |
| arcade | 41 | 10.1 % | 160 | 3.8 | 4.8 % | 12 | 0.28 |

The columns of segments are a pixel. A ratio above 1 is where Pluma needs fewer. It does in every scene for the error of a
pixel, and in all but the arcade for the error of blocks. The arcade's remaining error is in its field, so more samples of
the read do not bring it down, while path tracing's keeps falling with its samples. That holds for every scene in the end:
the error of blocks settles at the precision of the bins, and with enough segments path tracing is below it.

![Per-pixel error against segments a pixel, on six scenes](../blog/figs/res-read-curve-light.svg)

![Error of 8 x 8 blocks against segments a pixel, on six scenes](../blog/figs/res-read-curve-block-light.svg)

A segment is a traced line, which makes the count the same on every machine. The matrix products of the solve and the
reconstruction on the surfaces are arithmetic without lines; `..._cost.txt` counts them in classes of their own.

## The toy scenes against their closed forms

The scenes are in `scenes.md`; each carries its expected values, printed by `read_scene` and `read_bench`
(`expected <label> = <value>` lines after the scene is loaded, and the `measured` lines after the read). Each row is one
quantity: the closed form, what the picture gives and the difference (a percentage of the closed form, or absolute
where the closed form is 0). The runs are `read_scene` at its defaults at 480 x 270 (`../tools/render_toys.sh`); a
quantity the picture cannot give is marked `n/a` with the reason. Where the closed form only bounds a quantity (the
floor at the corner of `toy_corner_layers`: the first bounce below, all bounces above) the row says whether the picture
lies inside.

Two scenes need more than the defaults, and the table after the first one gives them again with it. The floor of
`toy_corner_layers` is 40 m long, and at `n = 8` one bin is wider than the distance over which its light falls off, so the
field holds one average there. In `toy_two_sheets_mirror` all the light at the point comes by way of a small mirror, and the
few continuations of `g = 2` seldom find it.

<!-- BEGIN toy -->
| scene | quantity | closed form | picture | difference |
| --- | --- | --- | --- | --- |
| toy_uniform | radiance of every patch and pixel | 2 | 2 | +0.000679 % |
| toy_ramp | radiance at x = 0.25 | 0.23634 | 0.23477 | -0.666 % |
| toy_ramp | radiance at x = 0.50 | 0.47269 | 0.47267 | -0.00468 % |
| toy_ramp | radiance at x = 0.75 | 0.70903 | 0.70828 | -0.107 % |
| toy_narrow_beam | flux landed on the floor | 0.078523 | 0.078716 | +0.247 % |
| toy_narrow_beam | flux reflected by the floor | 0.039261 | 0.039358 | +0.247 % |
| toy_narrow_beam | centroid x | 0 | -1.7909e-10 | -1.79e-10 (absolute) |
| toy_narrow_beam | centroid z | 0 | 0.00068285 | +6.83e-04 (absolute) |
| toy_narrow_beam | mean squared distance to the axis | 0.0050052 | 0.0050087 | +0.0706 % |
| toy_identity_10 | flux on the wall after ten cells | 0.078523 | 0.077659 | -1.1 % |
| toy_identity_10 | centroid x | 0 | 8.1979e-11 | +8.20e-11 (absolute) |
| toy_identity_10 | centroid y | 1 | 1 | -2.98e-05 % |
| toy_identity_10 | mean squared distance to the axis | 0.012813 | 0.012672 | -1.1 % |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, red, s = 0.05 | 0.26403 to 0.30701 | 0.16681 | below |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, green, s = 0.05 | 0.033004 to 0.033592 | 0.019927 | below |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, blue, s = 0.05 | 0.033004 to 0.033592 | 0.019927 | below |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, red, s = 0.50 | 0.23416 to 0.27228 | 0.16681 | below |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, green, s = 0.50 | 0.02927 to 0.029791 | 0.019927 | below |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, blue, s = 0.50 | 0.02927 to 0.029791 | 0.019927 | below |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, red, s = 2.00 | 0.14758 to 0.17161 | 0.16681 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, green, s = 2.00 | 0.018448 to 0.018777 | 0.019927 | above |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, blue, s = 2.00 | 0.018448 to 0.018777 | 0.019928 | above |
| toy_two_sheets | direct coefficient | 0.375 | 0.37557 | +0.153 % |
| toy_two_sheets | direct irradiance at P, unobstructed | 0.2449 | n/a | the unobstructed lamp is not in this picture |
| toy_two_sheets | direct irradiance at P | 0.091839 | 0.091979 | +0.153 % |
| toy_two_sheets_mirror | coefficient of the light at P over the mirror's, no sheets | 0.1486 | 0.005567 | -96.2 % |
| toy_two_sheets_mirror | irradiance at P, all trips | 0.0026656 | 9.986e-05 | -96.2 % |
| toy_two_sheets_mirror | irradiance at P, the mirror path alone (lamp -> mirror -> P) | 0.0025188 | n/a | the picture holds all trips, not the first term alone |
| toy_occluders_none | irradiance fraction at x = -0.300 | 1 | 1.0014 | +0.142 % |
| toy_occluders_none | irradiance fraction at x = 0.0000 | 1 | 1.0014 | +0.142 % |
| toy_occluders_none | irradiance fraction at x = 0.4000 | 1 | 1.0012 | +0.122 % |
| toy_occluders_slits | irradiance fraction at x = -0.300 | 0.42137 | 0.43244 | +2.63 % |
| toy_occluders_slits | irradiance fraction at x = 0.0000 | 0.58658 | 0.59643 | +1.68 % |
| toy_occluders_slits | irradiance fraction at x = 0.4000 | 0.41014 | 0.41598 | +1.42 % |
| toy_occluders_overlap | irradiance fraction at x = 0.0000 | 0.20667 | 0.21269 | +2.91 % |
| toy_occluders_overlap | irradiance fraction at x = 0.1000 | 0.25859 | 0.26554 | +2.69 % |
| toy_occluders_overlap | irradiance fraction at x = 0.2000 | 0.31286 | 0.32078 | +2.53 % |
| toy_occluders_small_lamp | irradiance fraction at x = -0.005 | 0.74989 | 0.75226 | +0.316 % |
| toy_occluders_small_lamp | irradiance fraction at x = 0.0000 | 0.49978 | 0.50656 | +1.36 % |
| toy_occluders_small_lamp | irradiance fraction at x = 0.0050 | 0.24966 | 0.25291 | +1.3 % |
| toy_fog_slab | straight transmission (fog alone) | 0.16203 | 0.16033 | -1.05 % |
| toy_fog_slab | with the glass's base colour on two surfaces | 0.1588 | 0.16033 | +0.96 % |
| toy_fog_sheet | straight transmission (fog alone) | 0.12246 | 0.12177 | -0.558 % |
| toy_fog_sheet | with the glass's base colour on two sides | 0.12002 | 0.12177 | +1.46 % |
| toy_black_channel | wall radiance, red | 0 | 0 | +0.00e+00 (absolute) |
| toy_black_channel | wall radiance, green | 0.6 | 0.6 | -0.000159 % |
| toy_black_channel | wall radiance, blue | 0.6 | 0.6 | -0.000159 % |
| toy_black_channel | emitting patch radiance, each channel | 0.5 | 0.5 | +0 % |
<!-- END toy -->

With more bins, or with more samples:

| scene | keys | quantity | closed form | picture | difference |
| --- | --- | --- | --- | --- | --- |
| toy_corner_layers | `n=16` | floor radiance, red, s = 0.05 | 0.26403 to 0.30701 | 0.27002 | inside |
| toy_corner_layers | `n=16` | floor radiance, red, s = 0.50 | 0.23416 to 0.27228 | 0.24607 | inside |
| toy_corner_layers | `n=16` | floor radiance, red, s = 2.00 | 0.14758 to 0.17161 | 0.16606 | inside |
| toy_corner_layers | `n=16` | floor radiance, green and blue, s = 0.05 | 0.033004 to 0.033592 | 0.031529 | 4.5 % below |
| toy_corner_layers | `n=16` | floor radiance, green and blue, s = 0.50 | 0.02927 to 0.029791 | 0.028779 | 1.7 % below |
| toy_corner_layers | `n=16` | floor radiance, green and blue, s = 2.00 | 0.018448 to 0.018777 | 0.019589 | 4.3 % above |
| toy_two_sheets_mirror | `g=8 reps=16` | coefficient of the light at P over the mirror's, no sheets | 0.1486 | 0.14279 | -3.9 % |
