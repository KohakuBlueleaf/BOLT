# blog

The article about BOLT, in two editions that carry the same argument and the same evidence: `zh/` (Traditional Chinese) and `en/`
(English). `builder/` builds both into one static site (`python3 blog/builder/build.py`; `builder/README.md`), and
`.github/workflows/pages.yml` publishes that site to GitHub Pages when it is started by hand.

| folder | holds |
| --- | --- |
| `zh/`, `en/` | the sections, one fragment `NN-slug.html` each, read in name order, and `refs.json` (the bibliography: key to authors, year, title, venue) |
| `figs/` | the drawings: `NAME-light.svg` and `NAME-dark.svg` for each (`NAME-zh-light.svg`, `NAME-zh-dark.svg` replace them in the zh edition when they exist) |
| `res/` | the pictures (PNG and JPEG): `NAME.png`, an optional `NAME-dark.png`, and `NAME-zh.png` for the zh edition |
| `showcase/` | the box at the head of the page: `cards.json` and `scenes.json` (what it shows, with the captions in both languages), the cards in `cards/` and the scenes in `scenes/` |

The sources are written elsewhere and copied here by `tools/sync_blog.py` (`python3 tools/sync_blog.py ARTICLES`, `ARTICLES` being the
folder of the sources); the files of these folders are its output, so a change to the text is made at the source and synced. The sync
copies only what the two pages use, and renames the figures and pictures whose names carried the method's earlier name to carry the present one.

## A fragment

A fragment is plain HTML without `<html>`, `<head>` or `<body>`; no inline style, no script, no path. Ids are ASCII and unique across the
fragments of an edition, and the two editions use the same ids. The builder numbers what is numbered, so a number is never written by hand.

- Headings: `<h2 id="s-x">Title</h2>`, `<h3>`, `<h4>`, each with an `id`; sections are numbered 1, 1.1, 1.1.1 in document order, and the
  contents list is made from the `<h2>`s. `class="unnumbered"` leaves one out. `00-*.html` holds the opening: `<h1>`, a `<p class="subtitle">`
  and `<div class="abstract">`, and the showcase, `<div data-teaser></div>`, once, after the abstract.
- References inside the text: `<a class="ref" href="#s-x"></a>` (a section or a card: "Section 1.1"), `<a class="figref" href="#fig-x"></a>`
  ("Figure 2"), `<a class="tabref" href="#tab-x"></a>` ("Table 1"). An id that does not exist stops the build.
- A drawing: `<figure id="fig-x" data-fig="NAME"><figcaption>...</figcaption></figure>`. A picture: `data-img="NAME.png"` (and an
  optional `data-img-dark`), or several `<img data-img=...>` in a `<div class="row">`. `data-want="NAME"` stands for a figure
  that is not made yet: it is a drawing or a picture when one of that name exists, a marked placeholder otherwise.
- Formulas: `\( ... \)` inline; a display formula on lines of its own, `\[ ... \]`. MathJax is loaded from its CDN (cdnjs).
- Tables: `<table id="tab-x"><caption>...</caption>...</table>` (numbered when it has a caption). Citations:
  `<cite data-key="key1,key2"></cite>`, the list is made at the end of the page from `refs.json`.
- A maturity mark `<span class="mat" data-m="renderer|research|poc|derivation|idea"></span>` writes a small label in the page's language.
- An interactive piece: `<div class="widget" data-widget="NAME" id="w-NAME"><noscript>the fallback</noscript></div>`; its code is
  `builder/widgets/NAME.js`, and the `<noscript>` text or figure is required (it carries what the piece shows without a script).

The builder also supports the working-note forms (`<section class="card">` with six fields, and `<section class="idea">`); the blog uses none.
