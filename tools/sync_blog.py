#!/usr/bin/env python3
"""sync_blog.py ARTICLES [--old DIR] [--dry-run]: copy into this repository what the published blog needs, and nothing else.

ARTICLES is the folder where the blog's sources are written: ARTICLES/blog/{zh,en}/NN-slug.html (fragments; the `_before_*` and
`_removed` folders and the notes are never read), ARTICLES/res/ and ARTICLES/res/figs/ (pictures and drawings), ARTICLES/teaser/
(the showcase: blocks.json, APPROVED.txt, gallery_now.json and their pictures), ARTICLES/build/ (the shared assets).
--old is an older folder of drawings and pictures (DIR/figs and DIR/res) that some fragments still take their figures from.

What it does (re-running it changes nothing when nothing changed; a file it manages that is no longer needed is removed):
  - blog/zh/ and blog/en/: the fragments and refs.json, with the figure and picture names renamed (below);
  - blog/figs/ and blog/res/: exactly the drawings and pictures the two editions use, found by the build's own lookup rules
    (blog/builder/build.py `prep`, pointed at the source folders), so a figure the build would not use is not copied;
  - blog/showcase/: the cards and scenes the showcase shows, with cards.json and scenes.json written from the approved entries;
  - blog/builder/widgets/ (the widgets the fragments use), build/script.js, theme.css, look_blog.css, teaser.css, math.html, words.py.
The build and check programs (blog/builder/build.py, showcase.py, check.py, shots.py, common.py, checks/) belong to this repository: they were
made from the ones in ARTICLES/build and differ from them (paths, one site for two editions); when one of those has changed since,
this tool says so, and the change is ported by hand.

Names: every figure and picture name that carries the earlier name of the method has it replaced by the present one (the prefix
`bpst` becomes `bolt`), in the files and in the fragments that refer to them; two sources that would land on one name stop the run.

Exit status 0 when it copied cleanly; 1 when the build's lookup reported an error or a copied text file holds an absolute path."""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOG = ROOT / "blog"
BUILD = BLOG / "builder"
sys.path.insert(0, str(BUILD))

RENAME = (("bpst", "bolt"),)  # old prefix -> present prefix, in figure and picture names
FRAGMENT = re.compile(r"\d\d-.+\.html$")
LANGS = ("zh", "en")
ASSETS = ("script.js", "theme.css", "look_blog.css", "teaser.css", "math.html", "words.py")
# the programs adapted from ARTICLES/build (sha256 of the version they were made from)
ADAPTED = {
    "build.py": "5453693ce8d0a895",
    "check.py": "97139caf1093aad2",
    "shots.py": "a4c8a56ed28ba129",
    "common.py": "d18d7d1a741405d1",
}
BASE64 = re.compile(r"[A-Za-z0-9+/=]{100,}")  # a picture embedded in a drawing
ABSOLUTE = re.compile(r"(?<![\w./:<=-])/(?:[A-Za-z0-9_.-]+/){2,}[A-Za-z0-9_.-]")  # an absolute path of three or more parts


def renamed(name):
    for old, new in RENAME:
        name = name.replace(old, new)
    return name


class Plan:
    """Every file the sync wants: destination (relative to the repository) -> source path or bytes."""

    def __init__(self):
        self.want = {}

    def add(self, dest, source):
        dest = str(dest)
        if dest in self.want and self.want[dest] != source:
            sys.exit(f"two sources for {dest}: {self.want[dest]} and {source}")
        self.want[dest] = source

    def put(self, dest, data):
        self.add(dest, data if isinstance(data, bytes) else data.encode())


def read_names(art, which):
    spec = art / "teaser" / which
    return json.loads(spec.read_text()) if spec.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("articles", type=Path)
    ap.add_argument("--old", type=Path, help="an older folder with figs/ and res/")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    art = args.articles.resolve()
    old = args.old.resolve() if args.old else None

    import build  # the repository's own build, pointed at the sources

    for name, digest in ADAPTED.items():
        src = art / "build" / name
        if src.exists() and hashlib.sha256(src.read_bytes()).hexdigest()[: len(digest)] != digest:
            print(f"NOTE: {src.name} in the sources has changed since blog/builder/{name} was made from it; port the change by hand")

    plan = Plan()
    problems = []

    # ---- fragments, references; the figures and pictures they use
    texts = {}
    for lang in LANGS:
        for p in sorted((art / "blog" / lang).glob("*.html")):
            if FRAGMENT.match(p.name):
                texts[(lang, p.name)] = p.read_text()
        refs = art / "blog" / lang / "refs.json"
        if refs.exists():
            plan.put(f"blog/{lang}/refs.json", refs.read_bytes())
    build.FIG_DIRS = [art / "res" / "figs"] + ([old / "figs"] if old else []) + [art / "res"]
    build.IMG_DIRS = [art / "res"] + ([old / "res"] if old else [])
    build.errors.clear()
    files, wanted, widgets = {}, [], []
    for (lang, name), text in texts.items():
        build.WANTED.clear()
        build.prep(text, f"{lang}/{name}", lang, files)
        wanted += [(n, f"{lang}/{f}") for n, f in build.WANTED]
        widgets += [w for w in re.findall(r'data-widget="([a-z0-9-]+)"', text) if w not in widgets]
        text = re.sub(r'(data-(?:fig|want|img|img-dark)=")([^"]*)(")', lambda m: m.group(1) + renamed(m.group(2)) + m.group(3), text)
        plan.put(f"blog/{lang}/{name}", text)
    problems += build.errors
    for rel, source in files.items():
        plan.add(f"blog/{renamed(rel)}", Path(source))

    # ---- the showcase: the approved cards and scenes
    teaser = art / "teaser"
    approved = set((teaser / "APPROVED.txt").read_text().split()) if (teaser / "APPROVED.txt").exists() else set()
    cards = [b for b in read_names(art, "blocks.json") if b["block"] in approved and not b.get("pending")]
    rank = lambda b: (0 if b["block"] == "alg" else 1 if b["block"] == "real" else 2 if b["block"].startswith("toy") else 3)
    cards.sort(key=rank)
    out = []
    for b in cards:
        files_of = {}
        for lang, pair in b["files"].items():
            files_of[lang] = {}
            for theme, f in pair.items():
                plan.add(f"blog/showcase/cards/{renamed(Path(f).name)}", teaser / f)
                files_of[lang][theme] = f"cards/{renamed(Path(f).name)}"
        out.append({"block": b["block"], "label": b["label"], "alt": b["alt"], "files": files_of})
    if out:
        plan.put("blog/showcase/cards.json", json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    scenes = read_names(art, "gallery_now.json") if "gallery_now" in approved else []
    out = []
    for g in scenes:
        plan.add(f"blog/showcase/scenes/{renamed(Path(g['file']).name)}", teaser / g["file"])
        out.append({**{k: v for k, v in g.items() if k != "file"}, "file": f"scenes/{renamed(Path(g['file']).name)}"})
    if out:
        plan.put("blog/showcase/scenes.json", json.dumps(out, ensure_ascii=False, indent=1) + "\n")

    # ---- the widgets and the shared assets
    for w in ["_lib"] + widgets:
        plan.add(f"blog/builder/widgets/{w}.js", art / "build" / "widgets" / f"{w}.js")
    for a in ASSETS:
        plan.add(f"blog/builder/{a}", art / "build" / a)

    # ---- write: what changed is written, what is managed and no longer wanted is removed
    managed = [BLOG / "zh", BLOG / "en", BLOG / "figs", BLOG / "res", BLOG / "showcase", BUILD / "widgets"]
    existing = {str(f.relative_to(ROOT)) for d in managed if d.exists() for f in d.rglob("*") if f.is_file()}
    written = removed = 0
    for dest, source in sorted(plan.want.items()):
        data = source if isinstance(source, bytes) else source.read_bytes()
        if dest.endswith((".html", ".svg", ".js", ".css", ".json", ".py")) and ABSOLUTE.search(BASE64.sub("", data.decode("utf-8", "ignore"))):
            problems.append(f"{dest}: an absolute path in the text")
        target = ROOT / dest
        if target.exists() and target.read_bytes() == data:
            continue
        written += 1
        if not args.dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    for dest in sorted(existing - set(plan.want)):
        removed += 1
        if not args.dry_run:
            (ROOT / dest).unlink()
    if not args.dry_run:
        for d in managed:  # empty folders left by removals
            for sub in sorted((x for x in d.rglob("*") if x.is_dir()), reverse=True) if d.exists() else []:
                if not any(sub.iterdir()):
                    sub.rmdir()

    # ---- the report
    def total(prefix):
        return sum((s if isinstance(s, bytes) else s.read_bytes()).__len__() for d, s in plan.want.items() if d.startswith(prefix))

    print(f"{len(texts)} fragments, {len(files)} drawing and picture files, {len(cards)} cards, {len(scenes)} scenes, {len(widgets)} widgets")
    for prefix in ("blog/zh/", "blog/en/", "blog/figs/", "blog/res/", "blog/showcase/", "blog/builder/"):
        n = sum(1 for d in plan.want if d.startswith(prefix))
        print(f"  {prefix:16s} {n:4d} files {total(prefix) / 1e6:7.2f} MB")
    print(f"  total managed {len(plan.want)} files {total('') / 1e6:.2f} MB; written {written}, removed {removed}" + (" (dry run)" if args.dry_run else ""))
    if wanted:
        print(f"{len(wanted)} figures still placeholders in the sources:", ", ".join(sorted({n for n, _ in wanted})))
    for p in problems:
        print("PROBLEM", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
