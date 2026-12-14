# build

Builds the pages of `../blog/` from its fragments, checks them and photographs them. Python 3 only; no private path is read: every input
is in this repository.

    pip install -r blog/builder/requirements.txt
    python3 blog/builder/build.py            # both editions, or: build.py zh   build.py en
    python3 blog/builder/check.py --no-math  # ids, links, tags, paths, every file a page asks for exists

The output is `blog/builder/out/site/` (ignored by git): `index.html` (chooses the language), `zh/index.html` and `en/index.html` (one
self-contained page each, a whole HTML document), and `figs/` and `res/`, the files the two pages use, shared. Serve that folder, or open
`zh/index.html` in a browser. A missing drawing, picture, reference key or id stops the build and names the fragment.

| file | does |
| --- | --- |
| `build.py` | joins the fragments of an edition, numbers headings, figures and tables, resolves the references and the drawings and pictures, adds the contents list, writes the pages |
| `showcase.py` | the box at the head of the page, from `blog/showcase/`; its thumbnail strips and the one picture of all scenes (for download) are made with Pillow into `blog/builder/out/cache/` |
| `words.py` | every word the builder writes into a page, per language |
| `theme.css`, `look_blog.css`, `teaser.css`, `script.js`, `math.html`, `widgets/` | the page's look, its script (the contents rail, the jumps, the showcase), the MathJax setting and the interactive pieces |
| `check.py`, `checks/` | the static checks and two mathematics checks in a browser (every formula typeset; the race with a slowly arriving page); these need `pip install -r blog/builder/requirements-check.txt` and `python3 -m playwright install chromium`; MathJax is fetched once from its CDN into `blog/builder/out/cache/` (or `BOLT_MATHJAX` names a copy) |
| `shots.py` | screenshots of a built edition (`shots.py LANG [PIECES]`): PIECES screens spread over the page, light and dark, at four widths, in `blog/builder/out/shots/<lang>/`, and a report of anything that scrolls sideways |

`script.js`, the stylesheets, `math.html`, `words.py` and `widgets/` are copied by `tools/sync_blog.py` from where the page is written;
the other programs of this folder are this repository's own.

The CMake build of the C++ is not here: it is `../cpp/CMakeLists.txt`, and its output goes to `../cpp/out/`.
