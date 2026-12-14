# figures

The programs that draw figures. Each is a Python script that needs nothing but the Python standard library, draws
one figure as SVG in a light and a dark variant, and says in its own header what the figure shows and where its
numbers come from.

| program | the figure | written to |
| --- | --- | --- |
| [`teaser.py`](teaser.py) | the figure at the top of the repository's readme: the chain light, object, light; the kinds of cell and the unified cell; before the loop, the loop, after the loop and the read; the field and the rays as one light. A concept drawing with no measured number. | `docs/images/teaser-light.svg`, `docs/images/teaser-dark.svg` |

Run `python3 figures/teaser.py` from the root of a clone to draw it again (`python3 figures/teaser.py OUT_FOLDER`
writes the two files elsewhere).

The figures of the articles are not in the tree yet: each will be one program here, drawn from the numbers of a study in
[`../studies/`](../studies/) or from the formulation alone.
