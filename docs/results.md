# Results

## The method

**The picture.** Each of the eighteen pictures is made by `read_scene` at its defaults at 1920 x 1080
(`../tools/render_gallery.sh`, which takes `--size WxH` for a smaller try), in single precision; the program also
writes the run's cost (`..._cost.txt`). The pictures and numbers below are those of the program's default read; the optional angular read, merged
after they were made, leaves the default read bit-identical. The runs took 8 seconds (`two_boxes`) to 12 minutes (`arcade`) on 86
threads.

**The reference.** The cell-free path tracer: it traces the scene's own triangles and materials with no cell, with the
roulette from the third event. `render_control SCENE WIDTH HEIGHT SAMPLES [cam=...] --batch=BASE --first-sample=N` makes
a batch on the CPU (`BASE.npy`, the mean; `BASE_sumsq.npy`; `BASE_samples.txt`) and `render_control_optix` the same
batches on an NVIDIA GPU, with the same estimator and keyed numbers; batches with different first samples are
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

**The tools.** `../tools/results_table.py RUN_FOLDER REF_FOLDER --segments SEGMENTS_FOLDER --into ../README.md --into results.md`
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
| blog_mirror | 0.990 | 1.7 % | 222.1 | 10.0 |
| blog_spheres | 0.968 | 3.4 % | 957.2 | 9.4 |
| blog_bleed | 0.984 | 1.9 % | 204.8 | 11.6 |
| two_boxes | 0.997 | 0.6 % | 193.5 | 11.1 |
| two_lamps | 0.995 | 0.5 % | 193.3 | 9.4 |
| steps | 0.999 | 0.3 % | 193.5 | 13.5 |
| enclosure | 1.000 | 0.3 % | 197.2 | 10.5 |
| big_lamp | 1.000 | 0.4 % | 197.5 | 7.8 |
| small_lamp | 1.000 | 1.5 % | 197.1 | 12.3 |
| blog_ladder | 0.979 | 2.6 % | 2767.5 | 9.4 |
| dining_overview | 0.993 | 1.1 % | 109.6 | 2.3 |
| dining_close | 0.987 | 2.2 % | 187.0 | 3.1 |
| slit | 1.047 | 5.2 % | 193.4 | 12.1 |
| three_rooms | 0.985 | 2.6 % | 193.4 | 12.8 |
| blog_nextroom | 0.986 | 1.7 % | 199.3 | 11.8 |
| workshop | 0.995 | 2.6 % | 485.7 | 9.1 |
| arcade | 0.987 | 3.9 % | 1025.5 | 3.6 |
| reading_room | 1.012 | 3.2 % | 476.4 | 7.4 |
<!-- END results -->

What the table says. The mean of every picture is within 1.6 % of its reference's except the slit (4.7 % too bright), the
four spheres (3.2 % too dark) and the row of mirror balls (2.1 % too dark); the error of 8 x 8 blocks is 0.3 % to 1.5 % in the scenes of diffuse content and
1.1 % to 5.2 % in the others, the largest being the slit's. At native pixels the difference is grain: the penumbra of an
area lamp's shadow (the four spheres' on the floor, for one) and the bright points in a mirror ball are speckle with a
harder edge where the reference is smooth; shapes, positions and levels of light agree, and no outline of a bin, a patch
or a tile shows. The traced segments a pixel are 190 to 220 in the simple scenes and up to 2800 (the row of
mirror balls) against 2 to 14 for path tracing at one sample: the first version is not cheaper than path tracing in
segments, and the two are not at equal quality, since one sample of path tracing is far noisier than these pictures.

## At equal quality: the segments, against path tracing

The table above sets the read's segments against path tracing at one sample a pixel, which is not a picture of the same
quality. This table sets them at equal quality. It is made at 480 x 270 for five scenes, with the read at its defaults
(the rank gather, `g = 8`) and path tracing (the cell-free path tracer, roulette from the third event) at 1, 4, 16 and
more samples a pixel up to 256 (128 for the four spheres and the row of mirror balls), both against the same
reference. Two errors are used, each as a share of the reference's mean: the root-mean-square error per pixel away
from the reference's edges (a reference is a value at a pixel's centre and a picture an average over the pixel, so at an
edge they differ by construction), which is the grain; and the error of 8 x 8 blocks (as in the first table), which is
the systematic part. For each, the segments path tracing needs to reach the read's error are found on its ladder, and
extended with the slope of independent samples (the error falls as the square root of the samples) where the
ladder ends short: the first three per-pixel figures, marked `*`. The error-against-cost comparison is `read_table`.

| scene | read's segments a pixel | path tracing at 1 sample | to reach the read's error per pixel | times the read's | to reach the read's error of blocks | times the read's |
| --- | --- | --- | --- | --- | --- | --- |
| two_lamps | 193 | 9.4 | 19,300 * | 100 | 920 | 4.8 |
| slit | 193 | 12.1 | 6,600 * | 34 | 380 | 2.0 |
| blog_bleed | 204 | 11.6 | 3,500 * | 17 | 88 | 0.43 |
| blog_spheres | 926 | 9.4 | 1,100 | 1.2 | 186 | 0.20 |
| blog_ladder | 2,712 | 9.4 | 760 | 0.28 | 246 | 0.09 |

A figure above 1 in a "times" column is where the read is cheaper, and below 1 where path tracing is. Where the read is
cheaper: the scenes of simple content, in the error per pixel by a factor of 17 to 100; and, in the systematic error,
the two lamps and the slit. Where it is not: the row of mirror balls in the error per pixel (3.6 times fewer segments for
path tracing), the four spheres about the same, and in the error of blocks path tracing needs fewer in the colour
bleeding, the four spheres and the row of mirror balls. Two reservations: the read has in addition the scene's own
segments, which spread over a 1920 x 1080 picture add 0.3 to 12 a pixel (by scene); and the read's error of blocks
does not fall with the segments, so with enough segments path tracing is below it. The segments of the read at this
size differ a little from those of the first table, which are at 1920 x 1080 (the four spheres' 926 against 957).

## The toy scenes against their closed forms

The scenes are in `scenes.md`; each carries its expected values, printed by `read_scene` and `read_bench`
(`expected <label> = <value>` lines after the scene is loaded, and the `measured` lines after the read). Each row is one
quantity: the closed form, what the picture gives and the difference (a percentage of the closed form, or absolute
where the closed form is 0). The runs are `read_scene` at its defaults at 480 x 270 (`../tools/render_toys.sh`); a
quantity the picture cannot give is marked `n/a` with the reason. Where the closed form only bounds a quantity (the
floor at the corner of `toy_corner_layers`: the first bounce below, all bounces above) the row says whether the picture
lies inside.

<!-- BEGIN toy -->
| scene | quantity | closed form | picture | difference |
| --- | --- | --- | --- | --- |
| toy_uniform | radiance of every patch and pixel | 2 | 2 | +0.000429 % |
| toy_ramp | radiance at x = 0.25 | 0.23634 | 0.23477 | -0.666 % |
| toy_ramp | radiance at x = 0.50 | 0.47269 | 0.47267 | -0.00468 % |
| toy_ramp | radiance at x = 0.75 | 0.70903 | 0.70828 | -0.107 % |
| toy_narrow_beam | flux landed on the floor | 0.078523 | 0.078716 | +0.247 % |
| toy_narrow_beam | flux reflected by the floor | 0.039261 | 0.039358 | +0.247 % |
| toy_narrow_beam | centroid x | 0 | -1.7909e-10 | -1.79e-10 (absolute) |
| toy_narrow_beam | centroid z | 0 | 0.00068285 | +6.83e-04 (absolute) |
| toy_narrow_beam | mean squared distance to the axis | 0.0050052 | 0.0050087 | +0.0706 % |
| toy_identity_10 | flux on the wall after ten cells | 0.078523 | 0.077659 | -1.1 % |
| toy_identity_10 | centroid x | 0 | 2.6936e-10 | +2.69e-10 (absolute) |
| toy_identity_10 | centroid y | 1 | 1 | -2.98e-05 % |
| toy_identity_10 | mean squared distance to the axis | 0.012813 | 0.012672 | -1.1 % |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, red, s = 0.05 | 0.26403 to 0.30701 | 0.27774 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, green, s = 0.05 | 0.033004 to 0.033592 | 0.033177 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, blue, s = 0.05 | 0.033004 to 0.033592 | 0.033177 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, red, s = 0.50 | 0.23416 to 0.27228 | 0.246 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, green, s = 0.50 | 0.02927 to 0.029791 | 0.029386 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, blue, s = 0.50 | 0.02927 to 0.029791 | 0.029386 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, red, s = 2.00 | 0.14758 to 0.17161 | 0.15516 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, green, s = 2.00 | 0.018448 to 0.018777 | 0.018534 | inside |
| toy_corner_layers | floor radiance, between the first bounce and all bounces, blue, s = 2.00 | 0.018448 to 0.018777 | 0.018534 | inside |
| toy_two_sheets | direct coefficient | 0.375 | 0.37557 | +0.153 % |
| toy_two_sheets | direct irradiance at P, unobstructed | 0.2449 | n/a | the unobstructed lamp is not in this picture |
| toy_two_sheets | direct irradiance at P | 0.091839 | 0.091979 | +0.153 % |
| toy_two_sheets_mirror | coefficient of the light at P over the mirror's, no sheets | 0.1486 | 0.20365 | +37 % |
| toy_two_sheets_mirror | irradiance at P, all trips | 0.0026656 | 0.003653 | +37 % |
| toy_two_sheets_mirror | irradiance at P, the mirror path alone (lamp -> mirror -> P) | 0.0025188 | n/a | the picture holds all trips, not the first term alone |
| toy_occluders_none | irradiance fraction at x = -0.300 | 1 | 1.0014 | +0.142 % |
| toy_occluders_none | irradiance fraction at x = 0.0000 | 1 | 1.0014 | +0.142 % |
| toy_occluders_none | irradiance fraction at x = 0.4000 | 1 | 1.0012 | +0.122 % |
| toy_occluders_slits | irradiance fraction at x = -0.300 | 0.42137 | 0.43312 | +2.79 % |
| toy_occluders_slits | irradiance fraction at x = 0.0000 | 0.58658 | 0.59732 | +1.83 % |
| toy_occluders_slits | irradiance fraction at x = 0.4000 | 0.41014 | 0.41666 | +1.59 % |
| toy_occluders_overlap | irradiance fraction at x = 0.0000 | 0.20667 | 0.21445 | +3.77 % |
| toy_occluders_overlap | irradiance fraction at x = 0.1000 | 0.25859 | 0.26735 | +3.39 % |
| toy_occluders_overlap | irradiance fraction at x = 0.2000 | 0.31286 | 0.32229 | +3.02 % |
| toy_occluders_small_lamp | irradiance fraction at x = -0.005 | 0.74989 | 0.75218 | +0.305 % |
| toy_occluders_small_lamp | irradiance fraction at x = 0.0000 | 0.49978 | 0.50648 | +1.34 % |
| toy_occluders_small_lamp | irradiance fraction at x = 0.0050 | 0.24966 | 0.25285 | +1.28 % |
| toy_fog_slab | straight transmission (fog alone) | 0.16203 | 0.16033 | -1.05 % |
| toy_fog_slab | with the glass's base colour on two surfaces | 0.1588 | 0.16033 | +0.96 % |
| toy_fog_sheet | straight transmission (fog alone) | 0.12246 | 0.12177 | -0.558 % |
| toy_fog_sheet | with the glass's base colour on two sides | 0.12002 | 0.12177 | +1.46 % |
| toy_black_channel | wall radiance, red | 0 | 0 | +0.00e+00 (absolute) |
| toy_black_channel | wall radiance, green | 0.6 | 0.6 | -0.000159 % |
| toy_black_channel | wall radiance, blue | 0.6 | 0.6 | -0.000159 % |
| toy_black_channel | emitting patch radiance, each channel | 0.5 | 0.5 | +0 % |
<!-- END toy -->
