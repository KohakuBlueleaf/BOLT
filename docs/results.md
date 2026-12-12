# Results

## The method

**The picture.** Each of the eighteen pictures is made by `read_scene` at its defaults at 1920 x 1080
(`../tools/render_gallery.sh`); the program also writes the run's cost (`..._cost.txt`).

**The reference.** The same program with every operator traced by lines: `read_scene read=lines share=rays
e=0`, which is path tracing under the cell contract. Many batches (`batch=B`, each with independent keyed
random streams) are averaged by `read_combine` into one picture with the standard error of each pixel. A
reference is stored per scene and size; the dining room's two cameras are two pictures of one scene.

**The columns.**

| column | what it is |
| --- | --- |
| mean against the reference | the mean of the picture over the mean of the reference, over the three channels and every pixel |
| block error | the mean absolute value of the picture's difference from the reference, taken on blocks of 8 x 8 pixels (the blocks' means), as a percentage of the reference's mean: a shape is told from scatter because scatter averages out in a block |
| traced segments a pixel | (the segments of the frame and of the read) over the pixels, from the picture's `_cost.txt`; a segment is a cell's answer to a line, a stretch through the empty space, a connection, or a look-up of a lamp's map resolved by a line |
| the reference path tracer's segments a pixel | the segments a pixel of one batch of the reference run (`segments_read` of a batch's cost file over its pixels); the reference is many such batches |

The reference is brought to the picture's size by a box filter. A cell that shows `-` has no number
because the picture or its reference is not there; a picture with a value that is not finite is marked so.

**The tools.** `../tools/results_table.py RUN_FOLDER REF_FOLDER --into ../README.md --into results.md`
fills the tables between the marker comments of each file; `../tools/gallery.py` makes the JPEG pictures.
Both take every path as an argument.

## The eighteen

<!-- BEGIN results -->
| picture | mean against the reference | block error | traced segments a pixel | the reference path tracer's segments a pixel |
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
