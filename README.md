# Pluma: Composable Blockwise Optical Operators for Unified Ray–Field Light Transport and Measurement

[![Article](https://img.shields.io/badge/article-English%20%7C%20%E7%B9%81%E9%AB%94%E4%B8%AD%E6%96%87-0969DA)](https://kohakublueleaf.github.io/Pluma/)
[![Docs](https://img.shields.io/badge/docs-index-1A7F37)](docs/README.md)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-8250DF)](LICENSE)

**Light is rays plus a field. An object is an operator on light. A picture is what those operators do together.**

Path tracing finds the light in a room by following random paths, one at a time, and every pixel starts over. Pluma
cuts the room into blocks, one for each object, and asks each block a single question: light comes in, what goes out?
The answers are joined into one linear system that is solved once. Every pixel then reads the bounced light from that
solution, and sends rays only for what has to be sharp.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser-dark.svg">
  <img src="docs/images/teaser-light.svg" width="1280" alt="Pluma in four steps on one scene. 1, the scene is cut into cells, a box around every object. 2, a cell is an operator: field and rays go in, the matrix M acts, field and rays come out. 3, the solve repeats u = A u + b, from the light of the lamp in round 1 to every bounce. 4, the read adds the light that rays bring and the light the field holds, and their sum is the picture.">
</picture>

At a similar cost, next to path tracing and the reference:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/compare-dark.jpg">
  <img src="docs/images/compare-light.jpg" width="1280" alt="Three scenes, a ball in a box, four spheres and a dining room. Each is shown by path tracing at 4 samples a pixel, by Pluma at its lowest cost, and as the reference.">
</picture>

[Highlights](#highlights) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) ·
[Settings](#settings) · [Limits](#limits) · [Repository](#repository) · [Documentation](#documentation)

## Highlights

- **Every bounce at once.** The solve goes to the sum of all bounces with matrix products. It has no random numbers,
  and the result serves every pixel.
- **Smooth light as a field, sharp light as rays.** Both halves come from one equation, so the picture is their plain
  sum. With no field at all, Pluma is path tracing.
- **An object is a black box.** Triangles, a formula, fog, a lamp or a measured table all give the same kind of answer.
  The solver never sees a triangle, a normal or a material.
- **Objects are independent.** Each has its own matrix. Change one object and only its matrix is rebuilt
  before the next solve.
- **Small to build.** C++20, the standard library and OpenMP. The repository includes the path tracer that makes the
  references.

## Quick start

You need Linux, a C++20 compiler with OpenMP, and CMake 3.22 or newer.

```bash
git clone https://github.com/KohakuBlueleaf/Pluma.git && cd Pluma
cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/out/build --target read_scene -j 8
cpp/out/build/read_scene enclosure 640 360
```

The last line renders the ball in a box, in about 5 seconds on 16 threads. From its output:

```text
scene enclosure: 12 regions, 36550 triangles, 13 materials, loaded 0.4 s
frame: 13 cells, 75968 entries, 3.6 s; solve 1 rounds, last change 1.2e-04
read lookup 640x360: 0.4 s (frame 3.6 s); camera lines 230400 (1.00 a pixel), ...
parts of the picture (means): ... line-carried arrival 0.103328, field-carried (the rest) 0.084163, ...
```

| File in `cpp/out/` | What it is |
| --- | --- |
| `enclosure_lookup_map.ppm` | the picture, ready to look at |
| `enclosure_lookup_map.npy` | the same picture in linear radiance |
| `enclosure_lookup_map_carried.npy` | the part of the light that lines brought |
| `enclosure_lookup_map_cell.npy` | the cell each pixel sees |
| `enclosure_lookup_map_cost.txt` | the work, counted by kind |

Try `blog_spheres`, `two_lamps` or `workshop` next. [`docs/scenes.md`](docs/scenes.md) lists every scene and says how to
bring your own in glTF.

## How it works

### An object is an operator

Put a box around an object and divide its faces into **bins**, each a small patch of the face and a small range of
directions. Light enters through some bins and leaves through others. However many times it bounces inside, the output
is linear in the input, so the object is a matrix `M`. If it shines by itself, it also has a source `s`:

```text
light out = M × light in + s
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/operator-dark.svg">
  <img src="docs/images/operator-light.svg" width="960" alt="Top, a diffuse block, rough metal and a mirror receive the same light, each with its computed matrix: broad smooth blocks, small blurred spots, a few sharp entries. Bottom, two objects that share a face: A sends 1.25 and B sends 0.50, and the same 1.25 as a sum of bounces.">
</picture>

The box with its object is a **cell**. What leaves one cell enters the next, and empty space is a cell too. Joining them
all gives one linear system for the whole scene, and its solution already contains every bounce.

### Light is rays plus a field

A diffuse wall blurs whatever reaches it, so a few bins describe its light well. A mirror keeps every direction apart,
and no reasonable number of bins can hold that. Pluma therefore splits light in two. The **field** is the part stored in
the bins and goes through matrices. The **rays** are the part that stays sharp and go from cell to cell as lines.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/light-dark.svg">
  <img src="docs/images/light-light.svg" width="960" alt="Top, a picture of four spheres as the sum of the light its lines bring and the light the field holds. Bottom, the same light on one face with no bins, coarse bins, finer bins and infinitely fine bins: the share of the field grows and fewer rays are left.">
</picture>

The bins set where the split falls. With none, all light is rays and Pluma is path tracing. With infinitely fine bins,
all light is field and the scene is one large matrix. Useful settings lie in between.

### A cell answers one question

The rest of the program knows an object only by its answer to a line that arrives. The answer is an **event**: a row of
weights on the cell's own bins (its field part), lines that go on (its ray part), and any light of its own.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cell-dark.svg">
  <img src="docs/images/cell-light.svg" width="960" alt="Top, what a mirror, a diffuse block and rough metal do with a line: one line goes on, weights on bins, or both. Bottom left, the lines of C++ at the heart of the mirror cell. Bottom right, seven kinds of cell all end as the type UnifiedCell, the only type the solve and the read see.">
</picture>

Seven kinds come with the repository:

| Kind of cell | How it gets its operator |
| --- | --- |
| `triangles` | traces lines inside the cell |
| `formula` | evaluates the material's law on each surface; the default of `read_scene` |
| `analytic` | traces lines against exact planes and spheres, with no triangles |
| `emitter` | gives light and has no matrix |
| `medium` | follows lines as they scatter in homogeneous fog |
| `table` | a matrix you supply, measured or computed elsewhere |
| `empty` | carries light from face to face |

Writing your own is a new folder in the front end: [`docs/cells.md`](docs/cells.md).

### A frame: build, solve, read

A frame has three stages, and each is needed less often than the next:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/frame-dark.svg">
  <img src="docs/images/frame-light.svg" width="960" alt="The three stages of a frame with their measured seconds: build 2.5, solve 0.6, read 0.7. Below, the matrix of the loop with each cell's own operator on the diagonal and the links between cells off it, and a table of which stages a moving camera, a changed lamp, a moved object and a changed object need again.">
</picture>

- **Build** finds which faces touch and makes each cell's matrix.
- **Solve** repeats `u = A u + b` until the field stands still. Every round runs the same matrix products, so
  the work of a round is regular and known in advance.
- **Read** answers the camera. The solved field stays valid when the camera moves.

### Reading the field at a point

The solved field is an average over each bin, and a pixel needs the light at one point. The default reader, **Flight**,
sorts the light at that point by what happened to it since it left the lamp, and adds three shares:

| Share | What it is | How it is read |
| --- | --- | --- |
| first flight | light straight from a lamp or the sky | a ray to the lamp, so shadows keep their edge |
| turned light | light that only met mirrors and glass, such as the bright spot under a glass ball | a few rays through them |
| the rest | everything that has bounced off a surface | the stored field, with the other two shares taken out |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/shares-dark.svg">
  <img src="docs/images/shares-light.svg" width="960" alt="Top, one point on the floor: a ray to the lamp for first flight, stored light arriving from the wall for the rest, and a ray through a glass ball to the lamp for turned light. Below, the three shares and their sum as pictures, for four spheres and for an arcade.">
</picture>

The rays also check the field. Where many of them agree that a wall is brighter or darker than the field says, the field
is corrected there; where they only scatter around it, it stays. The rays give the level and the field gives the smooth
shape.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/check-dark.svg">
  <img src="docs/images/check-light.svg" width="960" alt="Top, two plots of a wall. Where single rays scatter evenly around the field, the corrected curve stays on it. Where they agree that the field is too dark, the corrected curve rises to the true light. Bottom, the arcade with the field alone, after the check, and as the reference: the ceiling gains the brightness it lacked.">
</picture>

Three more readers work on the same solution. Ray sends lines on from every point, Field smooths the stored light and
nothing else, and Hybrid weighs the two.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/read-dark.svg">
  <img src="docs/images/read-light.svg" width="960" alt="Three readers on two scenes. Ray sends lines on and reads the field where they land: correct shadows, grain on every wall. Field reads the field at the point and smooths it over the surface: no grain, spread shadows. Flight adds direct light, the field and the light turned by mirrors and glass: sharp shadows and clean walls.">
</picture>

## Results

Each picture is one frame from nothing at 1920 × 1080, with the default reader at its lowest cost and no denoiser.

| | | |
| --- | --- | --- |
| ![Two boxes in a room with a red and a green wall](blog/showcase/scenes/two_boxes.jpg)<br>soft light, coloured walls | ![A room with two lamps](blog/showcase/scenes/two_lamps.jpg)<br>two lamps | ![A flight of steps](blog/showcase/scenes/steps.jpg)<br>steps |
| ![A ball in an open box](blog/showcase/scenes/enclosure.jpg)<br>a ball in a box | ![A room under a large lamp](blog/showcase/scenes/big_lamp.jpg)<br>a large lamp | ![The same room under a small lamp](blog/showcase/scenes/small_lamp.jpg)<br>a small lamp |
| ![Light through a narrow opening](blog/showcase/scenes/slit.jpg)<br>light through a slit | ![Three rooms in a row](blog/showcase/scenes/three_rooms.jpg)<br>three rooms in a row | ![A room lit from the room beside it](blog/showcase/scenes/blog_nextroom.jpg)<br>light from the next room |
| ![Coloured walls that tint a white room](blog/showcase/scenes/blog_bleed.jpg)<br>colour bleeding | ![A mirror ball](blog/showcase/scenes/blog_mirror.jpg)<br>a mirror ball | ![Four spheres of different materials](blog/showcase/scenes/blog_spheres.jpg)<br>mirror, glass, gold and paint |
| ![A row of mirror balls](blog/showcase/scenes/blog_ladder.jpg)<br>a row of mirror balls | ![A dining room from above](blog/showcase/scenes/dining_overview.jpg)<br>a dining room | ![The dining table from close by](blog/showcase/scenes/dining_close.jpg)<br>its table |
| ![A workshop with tiled walls](blog/showcase/scenes/workshop.jpg)<br>textures, a mask, four lamps | ![An arcade in the sun](blog/showcase/scenes/arcade.jpg)<br>an arcade in the sun | ![A reading room](blog/showcase/scenes/reading_room.jpg)<br>sun through a window |

### Against the reference

The reference is path tracing at 4096 samples a pixel. Left, the brightness of the whole picture, where 1 is exact.
Right, the error left after averaging blocks of 8 × 8 pixels, which takes out most of the grain.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="blog/figs/res-accuracy-dark.svg">
  <img src="blog/figs/res-accuracy-light.svg" width="960" alt="Error of the eighteen scenes against the reference, at the default settings and at g=4 reps=4.">
</picture>

### Error against work

Work is counted as the segments traced for the whole frame, divided by the pixels, so the solve is included. Each curve
raises the samples of one method.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="blog/figs/res-read-curve-dark.svg">
  <img src="blog/figs/res-read-curve-light.svg" width="960" alt="Per-pixel error against traced segments a pixel on six scenes, for Flight, Ray and path tracing from 1 to 256 samples a pixel. Flight starts below path tracing in all six. In the arcade path tracing passes it at high sample counts.">
</picture>

Path tracing keeps falling with more samples. Pluma starts low and levels off at the error of its bins, which the arcade
shows first. [`docs/results.md`](docs/results.md) has the numbers, and the
[article](https://kohakublueleaf.github.io/Pluma/) has the pictures in large.

## Settings

Settings follow the size as `key=value`, for example `read_scene blog_spheres 960 540 g=4 reps=4`.

| Key | Default | What it changes |
| --- | --- | --- |
| `reader` | `flight` | `flight`, `hybrid`, `ray` or `field` |
| `g` | `2` | rays sent on from a point, as `g × g`; raise it for mirrors, glass and rough metal |
| `reps` | `1` | how often the whole read is repeated and averaged; raise it for soft shadows |
| `lat` | `1` | camera lines a pixel, as `lat × lat`; smoother edges |
| `n` | `8` | position bins along the longest side of a face |
| `K` | `4` | direction bins at each position, as `K × K` |
| `out`, `tag` | `cpp/out`, none | where the files go, and a suffix for their names |

`g` and `reps` are the sampling budget of the read:

<img src="blog/res/res-read-budget.png" width="960" alt="Crops of four spheres, a mirror ball, the workshop and the arcade at g=1 and g=4, each with reps=1 and reps=4, next to the reference. More of either removes grain; the bright spot under the glass ball appears with g.">

`read_scene` with no argument prints every key. [`cpp/README.md`](cpp/README.md) describes them all.

## Limits

- **It runs on the CPU and is not real-time.** Large scenes such as the workshop and the arcade take minutes.
- **The bins have a size.** Light that changes within a bin is averaged. The scene `slit`, a narrow opening between two
  rooms, is the clearest case: its picture is about 5 % too bright.
- **Light focused by glass and mirrors starts as bright dots** at the lowest cost. Raise `g` and `reps`.
- **You choose the cells.** A scene comes with its regions; Pluma does not cut up a found scene by itself.

[`docs/limits.md`](docs/limits.md) has the full list.

## Repository

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pipeline-dark.svg">
  <img src="docs/images/pipeline-light.svg" width="960" alt="The program from left to right: the scene, a front end with a folder for each kind of cell, the unified cell that both sides know, and a back end with a folder for each stage, ending in the picture. The path tracer reads the same scene and makes the references.">
</picture>

| Folder | What is in it |
| --- | --- |
| [`cpp/`](cpp/README.md) | the renderer: a front end with a folder for each kind of cell, a back end with a folder for each stage, and the reference path tracer |
| [`docs/`](docs/README.md) | the mathematics, the cell contract, the specification and the guides |
| [`reference/`](reference/) | a small Python implementation on toy scenes |
| [`blog/`](blog/README.md) | the article in English and Traditional Chinese, with its figures and the tools that build it |
| `tools/` | scripts that make the pictures, tables and figures |

## Documentation

| Document | Read it for |
| --- | --- |
| [The article](https://kohakublueleaf.github.io/Pluma/) | the whole idea from the beginning, with figures |
| [`getting_started.md`](docs/getting_started.md) | building, running and looking at the files |
| [`scenes.md`](docs/scenes.md) | what you can render, and your own glTF |
| [`cells.md`](docs/cells.md) | writing a new kind of cell |
| [`architecture.md`](docs/architecture.md) | where each part is in the code |
| [`formulation.md`](docs/formulation.md) | the mathematics |
| [`contract.md`](docs/contract.md) | what a cell must answer, and why |
| [`implementation.md`](docs/implementation.md) | what each stage computes and how it is checked |

## Licence and citation

[CC BY-NC 4.0](LICENSE): share and adapt with attribution, for non-commercial purposes.

```bibtex
@misc{pluma,
  title  = {{Pluma}: Composable Blockwise Optical Operators for Unified Ray--Field Light Transport and Measurement},
  author = {Kohaku-Blueleaf},
  year   = {2026},
  url    = {https://github.com/KohakuBlueleaf/Pluma}
}
```
