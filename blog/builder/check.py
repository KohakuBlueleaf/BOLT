#!/usr/bin/env python3
"""check.py [zh] [en] [--no-math]: the built pages of blog/builder/out/site/: duplicate ids, dangling #links, balanced tags, no absolute path in
the text, every src a file beside the page, and two mathematics checks (every formula typeset; the race with a slow page).
Exit 0 only if all pass. The mathematics checks need Playwright with Chromium (blog/builder/requirements.txt)."""
import collections
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "checks"))


def check(page, math=True):
    page = Path(page).resolve()
    t = page.read_text()
    problems = []
    ids = re.findall(r'\bid="([^"]+)"', t)
    dup = sorted(k for k, v in collections.Counter(ids).items() if v > 1)
    if dup:
        problems.append(f"duplicate ids: {dup[:10]}")
    dangling = sorted(set(re.findall(r'href="#([^"]+)"', t)) - set(ids))
    if dangling:
        problems.append(f"links to nothing: {dangling[:10]}")
    for g in ("table", "ul", "ol", "figure", "details", "section", "div", "p", "nav", "dl", "ol"):
        o, c = len(re.findall(rf"<{g}[ >]", t)), len(re.findall(rf"</{g}>", t))
        if o != c:
            problems.append(f"<{g}> opened {o} times, closed {c} times")
    # an absolute path in the text of the page (the script and the style are not text, but a path there would be as wrong)
    for m in re.finditer(r"((?<![\w./:<=-])/(?:[A-Za-z0-9_.-]+/){2,}[A-Za-z0-9_.-]|file://|[A-Za-z]:\\\\)", t):
        problems.append(f"absolute path in the page: ...{t[max(0, m.start() - 30):m.end() + 40]!r}")
        break
    for src in sorted(set(re.findall(r'\bsrc="([^"]+)"', t))):
        if re.match(r"(https?:|data:|//)", src):
            if src.startswith(("http", "//")) and "cdnjs.cloudflare.com" not in src:
                problems.append(f"external src not on the allowed list: {src}")
            continue
        if not (page.parent / src).resolve().is_file():
            problems.append(f"src is not a file: {src}")
    for url in sorted(set(re.findall(r"url\(([^)]+)\)", t))):
        if not url.startswith(("http", "data:")) and not (page.parent / url).resolve().is_file():
            problems.append(f"url() is not a file: {url}")
    if not t.startswith("<!doctype html>"):
        problems.append("the page is not a whole document")
    empty = re.findall(r'<a class="(?:ref|figref|tabref)"[^>]*></a>', t)
    if empty:
        problems.append(f"{len(empty)} cross references left empty")
    for name in re.findall(r'<figure[^>]*data-want="([^"]+)"', t):
        print(f"WARN figure wanted and not made yet: {name}")
    for p in problems:
        print("FAIL", p)
    if not problems:
        print("ok: ids, links, tags, paths, src")
    ok = not problems
    if math:
        import math_all_rendered
        import math_race
        ok1, r1 = math_all_rendered.run(page)
        print("math all rendered:", {k: (v if not isinstance(v, list) else len(v)) for k, v in r1.items()}, "OK" if ok1 else "FAIL")
        for x in r1["without_mjx"][:5]:
            print("   no-mjx:", x)
        for x in r1["raw_text_nodes"][:5]:
            print("   raw:", x)
        ok2, r2 = math_race.run(page)
        print("math race: display formulas %d, left raw %d, containers %d" % tuple(r2), "OK" if ok2 else "FAIL")
        ok = ok and ok1 and ok2
    print(("PASS " if ok else "FAILED ") + str(page.name))
    return ok


if __name__ == "__main__":
    import common

    langs = [a for a in sys.argv[1:] if not a.startswith("--")] or ["zh", "en"]
    results = [check(common.page_file(lang), math="--no-math" not in sys.argv) for lang in langs]
    sys.exit(0 if all(results) else 1)
