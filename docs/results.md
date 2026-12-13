# Results

## The method

**The picture.** Each of the eighteen pictures is made by `read_scene` at its defaults at 1920 x 1080
(`../tools/render_gallery.sh`, which takes `--size WxH` for a smaller try); the program also writes the run's cost (`..._cost.txt`).

**The reference.** The cell-free path tracer: `render_control SCENE WIDTH HEIGHT SAMPLES [cam=...]
--batch=BASE --first-sample=N` traces the scene's own triangles and materials with no cell, and writes a
batch (`BASE.npy`, the mean; `BASE_sumsq.npy`; `BASE_samples.txt`). Batches with different first samples are
independent; `read_combine` adds them into one picture with the standard error of each pixel. A reference is
stored per scene and size as `<scene>_ref2.npy` (and `_ref2_error.npy`) or, where only an older one exists, as
`<scene>_ref.npy`, in `<REF>/<scene>_960x540/`; `tools/results_table.py` takes `_ref2` when both exist and says
which it took. The dining room's two cameras are two pictures of one scene (`cam=` sets the camera).

**The columns.**

| column | what it is |
| --- | --- |
| mean against the reference | the mean of the picture over the mean of the reference, over the three channels and every pixel |
| block error | the mean absolute value of the picture's difference from the reference, taken on blocks of 8 x 8 pixels (the blocks' means), as a percentage of the reference's mean: a shape is told from scatter because scatter averages out in a block |
| traced segments a pixel | (the segments of the frame and of the read) over the pixels, from the picture's `_cost.txt`; a segment is a cell's answer to a line, a stretch through the empty space, a connection, or a look-up of a lamp's map resolved by a line |
| the reference path tracer's segments a pixel a sample | the cost of path tracing at one sample a pixel, which our own segments a pixel are held against: the segments a pixel that `control_segments SCENE W H 1 [cam=...]` prints ("a pixel N segments (M of them shadow rays)"), one file a picture in a folder made by `../tools/reference_segments.sh` |

The reference is brought to the picture's size by a box filter. A cell that shows `-` has no number
because the picture or its reference is not there; a picture with a value that is not finite is marked so.

**The tools.** `../tools/results_table.py RUN_FOLDER REF_FOLDER --segments SEGMENTS_FOLDER --into ../README.md --into results.md`
fills the tables between the marker comments of each file (without `--into` it prints the table; `--tag T` reads a run made with `read_scene`'s key `tag=T`, `--names a,b` takes only those pictures; a picture or a reference that is not there shows `-`); `../tools/gallery.py` makes the JPEG pictures.
`../tools/reference_segments.sh BUILD_FOLDER OUT_FOLDER [DINING_GLTF] [NAME ...]` runs `control_segments` for the eighteen at 480 x 270 (the dining room's two pictures only with the glTF file). All take every path as an
argument. The traced segments a pixel of a picture are the frame's and the read's segments over the picture's
pixels, so they fall as a picture grows (the frame's are made once for the scene); path tracing's a pixel at one
sample do not.

## The eighteen

<!-- BEGIN results -->
| picture | mean against the reference | block error | traced segments a pixel | the reference path tracer's segments a pixel a sample |
| --- | --- | --- | --- | --- |
| blog_mirror | | | | |
| blog_spheres | | | | |
| blog_bleed | | | | |
| two_boxes | | | | |
| two_lamps | | | | |
| steps | | | | |
| enclosure | | | | |
| big_lamp | | | | |
| small_lamp | | | | |
| blog_ladder | | | | |
| dining_overview | | | | |
| dining_close | | | | |
| slit | | | | |
| three_rooms | | | | |
| blog_nextroom | | | | |
| workshop | | | | |
| arcade | | | | |
| reading_room | | | | |
<!-- END results -->

*The rows are filled by `tools/results_table.py` from the first version's final run.*

## The toy scenes against their closed forms

The scenes are in `scenes.md`; each carries its expected values, printed by `read_scene` and `read_bench`
(`expected <label> = <value>` lines after the scene is loaded).

<!-- BEGIN toy -->
*One row a toy scene: the closed form's value and the picture's, with the error and its standard error; made from the first version's final run.*
<!-- END toy -->
