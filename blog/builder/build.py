#!/usr/bin/env python3
"""build.py [zh] [en]: the blog's editions -> one static site (default: both editions).

    python3 blog/builder/build.py            # both
    python3 blog/builder/build.py en

Reads blog/<lang>/NN-slug.html in name order (the fragment vocabulary is in blog/README.md), the drawings in blog/figs/, the
pictures in blog/res/ and the showcase in blog/showcase/, and writes blog/builder/out/site/: index.html (a page that chooses the
language), zh/index.html and en/index.html (one self-contained page each), and figs/ and res/ (the files the pages use,
shared by both). A missing drawing, picture, reference key or id stops the build and names the fragment. Needs beautifulsoup4
and Pillow (blog/builder/requirements.txt)."""
import html
import json
import re
import shutil
import sys
from pathlib import Path

from bs4 import BeautifulSoup, Tag

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from showcase import showcase  # noqa: E402
from words import FIELD_LABELS, FIELDS, MATURITY, NAMES, STATUS, WORDS  # noqa: E402

ROOT = HERE.parent.parent
BLOG = ROOT / "blog"
OUT = HERE / "out" / "site"
FIG_DIRS = [BLOG / "figs"]  # NAME-light.svg and NAME-dark.svg (NAME-zh-light.svg and NAME-zh-dark.svg for the zh edition)
IMG_DIRS = [BLOG / "res"]  # pictures; a path with a subfolder is kept
ASSET = "../"  # the pages sit in OUT/<lang>/, the files they use in OUT/figs/ and OUT/res/
LANGS = ("zh", "en")
STATUSES = ("accepted", "rejected", "conditional", "open")
errors = []
WANTED = []  # (name, fragment) of every <figure data-want> that is still a placeholder


def err(frag, msg):
    errors.append(f"[{frag}] {msg}")


def stop_if_errors():
    if errors:
        print("BUILD STOPPED:", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        sys.exit(1)


def text_of(tag):
    return re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()


def frag_of(tag):
    node = tag
    while node is not None:
        if isinstance(node, Tag) and node.get("data-frag"):
            return node["data-frag"]
        node = node.parent
    return "?"


def new(soup, name, cls=None, **attrs):
    tag = soup.new_tag(name)
    if cls:
        tag["class"] = cls.split() if isinstance(cls, str) else list(cls)
    for k, v in attrs.items():
        tag[k.replace("_", "-")] = v
    return tag


def fragment_soup(markup):
    return BeautifulSoup(markup, "html.parser")


# ---------------------------------------------------------------- assets
def find_fig(name, lang):
    bases = ([f"{name}-zh"] if lang == "zh" else []) + [name]
    for base in bases:
        for d in FIG_DIRS:
            light, dark = d / f"{base}-light.svg", d / f"{base}-dark.svg"
            if light.exists() and dark.exists():
                return base, light, dark
            if light.exists() != dark.exists():
                return base, light if light.exists() else None, dark if dark.exists() else None
    return None


def find_img(name):
    for d in IMG_DIRS:
        if (d / name).exists():
            return d / name
    return None


def zh_of(file):
    """photo.png -> photo-zh.png; photo-dark.png -> photo-zh-dark.png"""
    p = Path(file)
    stem = p.stem[: -len("-dark")] + "-zh-dark" if p.stem.endswith("-dark") else p.stem + "-zh"
    return (p.parent / (stem + p.suffix)).as_posix()


def pick_img(file, lang):
    """The picture of this edition's language when a variant exists (zh: NAME-zh.ext, NAME-zh-dark.ext), else the plain file."""
    if file and lang == "zh" and "-zh" not in Path(file).stem:
        variant = zh_of(file)
        if find_img(variant):
            return variant
    return file


def prep(markup, frag, lang, files):
    """One fragment: bare display formulas wrapped, drawings and pictures resolved into the figure markup, ids checked."""
    markup = re.sub(r"(?ms)^\\\[(.*?)\\\][ \t]*$", lambda m: '<div class="math">\\[' + m.group(1) + "\\]</div>", markup)
    soup = fragment_soup(markup)
    for h in soup.find_all(["h2", "h3", "h4"]):
        if not h.get("id") and not h.find_parent(class_=["card", "idea", "abstract"]):
            err(frag, f"heading without id: {text_of(h)[:60]}")
    for fig in soup.find_all("figure"):
        caption = fig.find("figcaption")
        alt_default = text_of(caption)[:140] if caption else ""
        placeholder = None
        if fig.get("data-want"):
            name = fig["data-want"]
            found = find_fig(name, lang)
            raster = next((f"{b}{ext}" for b in ([f"{name}-zh"] if lang == "zh" else []) + [name] for ext in (".png", ".jpg") if find_img(f"{b}{ext}")), None)
            dark_names = ([f"{name}-zh-dark"] if lang == "zh" else []) + [f"{name}-dark"]
            if found and found[1] is not None and found[2] is not None:
                fig["data-fig"] = name
                del fig["data-want"]
            elif raster:
                fig["data-img"] = raster
                dark = next((f"{d}{ext}" for d in dark_names for ext in (".png", ".jpg") if find_img(f"{d}{ext}")), None)
                if dark:
                    fig["data-img-dark"] = dark
                del fig["data-want"]
            else:
                placeholder = name
        pictures = fig.find_all("img", attrs={"data-img": True})
        if placeholder:
            WANTED.append((placeholder, frag))
            frame = new(soup, "div", "frame placeholder")
            box = new(soup, "div", "want")
            n = new(soup, "span", "wn")
            n.string = placeholder
            t = new(soup, "span", "wt")
            t.string = WORDS[lang]["want"]
            box.append(n)
            box.append(t)
            frame.append(box)
            fig.insert(0, frame)
            fig["class"] = ["fig"]
            if not fig.get("id"):
                fig["id"] = "fig-" + placeholder
        elif fig.get("data-fig"):
            name = fig["data-fig"]
            found = find_fig(name, lang)
            if not found:
                err(frag, f"figure '{name}': no {name}-light.svg / {name}-dark.svg in {FIG_DIRS[0]}")
                continue
            base, light, dark = found
            if light is None or dark is None:
                err(frag, f"figure '{name}': only one of the light / dark pair exists ({base})")
                continue
            for theme, path in (("light", light), ("dark", dark)):
                files[f"figs/{base}-{theme}.svg"] = str(path)
            frame = new(soup, "div", "frame")
            for theme in ("light", "dark"):
                img = new(soup, "img", theme, src=f"{ASSET}figs/{base}-{theme}.svg", alt=alt_default, loading="lazy")
                frame.append(img)
            fig.insert(0, frame)
            fig["class"] = ["fig"]
            nat = re.search(r'<svg[^>]*\swidth="([\d.]+)', Path(light).read_text(errors="ignore")[:800])
            if nat:  # the drawing's own size: the page never shows it larger than this (theme.css: --nw)
                fig["style"] = f"--nw:{round(float(nat.group(1)))}px"
            if not fig.get("id"):
                fig["id"] = "fig-" + name
        elif fig.get("data-img") or pictures:
            frame = new(soup, "div", "frame raster")
            spec = []  # (img tag to fill, file, dark file)
            if fig.get("data-img"):
                img = new(soup, "img")
                spec.append((img, pick_img(fig["data-img"], lang), pick_img(fig.get("data-img-dark"), lang)))
                frame.append(img)
            else:
                row = fig.find("div", class_="row") or fig
                holder = new(soup, "div", "row")
                for p in pictures:
                    spec.append((p, pick_img(p["data-img"], lang), pick_img(p.get("data-img-dark"), lang)))
                    p.extract()
                    holder.append(p)
                frame.append(holder)
                if row is not fig and not row.find(True):
                    row.extract()
            for img, file, dark_file in spec:
                path = find_img(file)
                if path is None:
                    err(frag, f"picture '{file}': not in {IMG_DIRS[0]}")
                    continue
                files[f"res/{file}"] = str(path)
                alt = img.get("alt") or alt_default
                for a in ("data-img", "data-img-dark"):
                    if img.has_attr(a):
                        del img[a]
                img["alt"], img["loading"], img["src"] = alt, "lazy", f"{ASSET}res/{file}"
                if dark_file:
                    dpath = find_img(dark_file)
                    if dpath is None:
                        err(frag, f"picture '{dark_file}' (dark): not found")
                        continue
                    files[f"res/{dark_file}"] = str(dpath)
                    img["class"] = ["light"]
                    twin = new(soup, "img", "dark", src=f"{ASSET}res/{dark_file}", alt=alt, loading="lazy")
                    img.insert_after(twin)
            for a in ("data-img", "data-img-dark"):
                if fig.has_attr(a):
                    del fig[a]
            fig.insert(0, frame)
            fig["class"] = ["fig"]
            if not fig.get("id"):
                fig["id"] = "fig-" + re.sub(r"-zh$", "", Path(spec[0][1]).stem).replace("_", "-") if spec else "fig"
        else:
            err(frag, "a <figure> with neither data-fig nor data-img")
    # Resolve every frame at build time. The comparison loads only the selected pair.
    for widget in soup.find_all("div", attrs={"data-widget": "read-pairs"}):
        frames = {}
        for scene in ("enclosure", "blog_spheres", "workshop", "arcade", "reading_room"):
            frames[scene] = {}
            for method in ("ray", "field", "hybrid", "flight", "flight16", "pt1", "pt4", "reference"):
                file = f"read-pairs/{scene}-{method}.png"
                path = find_img(file)
                if path is None:
                    err(frag, f"missing comparison frame: {file}")
                    continue
                files[f"res/{file}"] = str(path)
                frames[scene][method] = f"{ASSET}res/{file}"
        widget["data-frames"] = json.dumps(frames)
    for tag in soup.find_all("img", attrs={"data-img": True}):
        err(frag, f"<img data-img={tag['data-img']}> outside a <figure>")
    return soup


# ---------------------------------------------------------------- references
def load_refs(lang):
    p = BLOG / lang / "refs.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fmt_ref(r):
    if isinstance(r, str):
        return html.escape(r)
    parts = []
    if r.get("authors"):
        parts.append(html.escape(r["authors"]) + ".")
    if r.get("year"):
        parts.append(f'{html.escape(str(r["year"]))}.')
    if r.get("title"):
        parts.append(html.escape(r["title"]) + ".")
    venue = ", ".join(x for x in (html.escape(r.get("venue", "")), html.escape(str(r.get("pages", "")))) if x)
    if venue:
        parts.append(venue + ".")
    text = " ".join(parts)
    if r.get("url"):
        text += f' <a href="{html.escape(r["url"])}">{html.escape(r["url"])}</a>'
    return text


# ---------------------------------------------------------------- the page
def build(lang, files=None):
    """One edition: the page's text and the files it uses (published path -> source path in `files`)."""
    artifact = "blog"
    WANTED.clear()
    words = WORDS[lang]
    src = BLOG / lang
    frags = sorted(p for p in src.glob("*.html") if re.match(r"\d\d-.+\.html$", p.name))
    if not frags:
        sys.exit(f"no NN-slug.html fragment in {src}")
    files = {} if files is None else files
    master = BeautifulSoup("", "html.parser")
    body = new(master, "div", ["lang", f"look-{artifact}"], lang=words["html_lang"])
    body["data-lang"] = lang
    for p in frags:
        soup = prep(p.read_text(), p.name, lang, files)
        for node in list(soup.contents):
            if isinstance(node, Tag):
                node["data-frag"] = p.name
            body.append(node)
    stop_if_errors()

    # ---- the showcase
    uses_teaser = False
    for ph in body.find_all("div", attrs={"data-teaser": True}):
        uses_teaser = True
        ph.replace_with(fragment_soup(showcase(lang, files, ASSET)))
    stop_if_errors()

    # ---- interactive pieces: <div class="widget" data-widget="NAME" id="w-NAME"><noscript>fallback</noscript></div>; the code is blog/builder/widgets/NAME.js
    used_widgets = []
    for w in body.find_all("div", attrs={"data-widget": True}):
        name = w["data-widget"]
        if not re.fullmatch(r"[a-z0-9-]+", name) or not (HERE / "widgets" / f"{name}.js").exists():
            err(frag_of(w), f"data-widget={name!r}: no blog/builder/widgets/{name}.js")
            continue
        if w.get("id") != f"w-{name}":
            err(frag_of(w), f"a widget needs id=\"w-{name}\"")
        if w.find("noscript") is None or not text_of(w.find("noscript")).strip():
            err(frag_of(w), f"widget {name}: a <noscript> with the static fallback (text or a figure) is required")
        w["class"] = ["widget"]
        if name not in used_widgets:
            used_widgets.append(name)
    stop_if_errors()

    def inner(tag, markup):
        tag.append(fragment_soup(markup))

    # ---- title block
    h1 = body.find("h1")
    if h1 is None:
        h1 = new(master, "h1")
        h1.string = NAMES[(artifact, lang)]
        h1["data-frag"] = "(default)"
        body.insert(0, h1)
    head = new(master, "header", "titleblock")
    h1.insert_before(head)
    # the explicit language switch: the other edition, at the same place (both editions carry the same ids)
    other = "en" if lang == "zh" else "zh"
    head.append(fragment_soup(
        f'<nav class="lang-switch" aria-label="{SWITCH[lang]["aria"]}">'
        f'<span class="cur" aria-current="page">{SWITCH[lang]["label"]}</span>'
        f'<a href="../{other}/" hreflang="{SWITCH[other]["lang"]}" lang="{SWITCH[other]["lang"]}" data-lang="{other}">'
        f'{SWITCH[other]["label"]}</a></nav>'))
    node = h1
    while node is not None:
        nxt = node.next_sibling
        if isinstance(node, Tag) and node is not h1 and (node.name in ("h2", "h3") or (node.name == "section" and {"card", "idea"} & set(node.get("class") or []))):
            break
        head.append(node.extract())
        node = nxt
    for ab in body.find_all("div", class_="abstract"):
        label = new(master, "p", "abs-label")
        label.string = words["abstract"]
        ab.insert(0, label)

    # ---- headings: numbered, in order; ids registered
    registry = {}  # id -> ("sec", number text) | ("fig", n) | ("tab", n) | ("card", number)
    counters = [0, 0, 0]
    heads = []
    for h in body.find_all(["h2", "h3", "h4"]):
        if h.find_parent(class_=["card", "idea", "abstract", "titleblock"]) or "unnumbered" in (h.get("class") or []):
            continue
        lv = int(h.name[1]) - 2
        counters[lv] += 1
        for j in range(lv + 1, 3):
            counters[j] = 0
        number = ".".join(str(c) for c in counters[: lv + 1])
        n = new(master, "span", "n")
        n.string = number
        t = new(master, "span", "t")
        t.extend(list(h.contents))
        h.clear()
        h.append(n)
        h.append(t)
        registry[h["id"]] = ("sec", number)
        heads.append((h, number))

    # ---- cards and ideas: numbered per h2 section, header and fields built
    cards = []
    section_no = "0"
    section_k = 0
    for el in list(body.children):
        if not isinstance(el, Tag):
            continue
        if el.name == "h2" and el.get("id") in registry:
            section_no, section_k = registry[el["id"]][1], 0
        if el.name != "section" or not ({"card", "idea"} & set(el.get("class") or [])):
            continue
        fr = frag_of(el)
        kind = "card" if "card" in el["class"] else "idea"
        cid = el.get("id")
        if not cid:
            err(fr, f"a {kind} without id")
            continue
        section_k += 1
        number = f"{section_no}-{section_k}"
        registry[cid] = ("card", number)
        title = el.find("h3") or el.find("h4")
        if title is None:
            err(fr, f"{kind} {cid}: no <h3> title")
            continue
        title.extract()
        title.name = "h3"
        cn = new(master, "span", "cn")
        cn.string = number
        chead = new(master, "div", "chead")
        chead.append(cn)
        chead.append(title)
        if kind == "card":
            status = el.get("data-status")
            if status not in STATUSES:
                err(fr, f"card {cid}: data-status must be one of {STATUSES}")
                continue
            chip = new(master, "span", "chip")
            chip["data-s"] = status
            chip.string = STATUS[lang][status]
            chead.append(chip)
            fields = {f.get("data-f"): f for f in el.find_all("div", attrs={"data-f": True}, recursive=False)}
            missing = [k for k in FIELDS if k not in fields]
            extra = [k for k in fields if k not in FIELDS]
            if missing or extra:
                err(fr, f"card {cid}: missing fields {missing}, unknown fields {extra} (six fields: {FIELDS})")
                continue
            if not fields["evidence"].find("figure"):
                print(f"warning: [{fr}] card {cid}: the evidence field has no figure", file=sys.stderr)
            stray = [c for c in el.children if isinstance(c, Tag) and c.get("data-f") is None]
            if stray:
                err(fr, f"card {cid}: content outside the six fields: <{stray[0].name}>")
                continue
            el.clear()
            el.append(chead)
            for key, label in zip(FIELDS, FIELD_LABELS[lang]):
                f = new(master, "div", "f")
                f["data-f"] = key
                fl = new(master, "div", "fl")
                fl.string = label
                fb = new(master, "div", "fb")
                fb.extend(list(fields[key].contents))
                f.append(fl)
                f.append(fb)
                el.append(f)
            el["data-title"] = text_of(title)
        else:
            chip = new(master, "span", "chip")
            chip["data-s"] = "idea"
            chip.string = words["idea"]
            chip["title"] = words["idea_title"]
            chead.append(chip)
            ib = new(master, "div", "ib")
            ib.extend(list(el.contents))
            el.clear()
            el.append(chead)
            el.append(ib)
            el["data-title"] = text_of(title)
        cards.append(el)

    # ---- figures and tables numbered in order
    nfig = ntab = 0
    for fig in body.find_all("figure"):
        cap = fig.find("figcaption")
        if not cap or fig.find_parent(class_="show"):  # the showcase's own slides are not numbered
            continue
        nfig += 1
        registry[fig["id"]] = ("fig", nfig)
        fn = new(master, "span", "fn")
        fn.string = f'{words["figure"]} {nfig}'
        cap.insert(0, fn)
        hint = new(master, "p", "hint")
        hint.string = words["hint"]
        fr = fig.find("div", class_="frame")
        if fr is not None:
            fr.insert_after(hint)
    for tab in body.find_all("table"):
        cap = tab.find("caption")
        wrap = new(master, "div", "tablewrap" + (" ongoing" if "ongoing" in (tab.get("class") or []) else ""))
        first = tab.find("tr")
        cols = sum(int(c.get("colspan", 1)) for c in first.find_all(["th", "td"], recursive=False)) if first else 1
        tab["style"] = f"--cols:{cols}"
        tab.insert_before(wrap)
        wrap.append(tab.extract())
        if cap is None:
            continue
        ntab += 1
        ident = tab.get("id") or f"tab-{ntab}"
        if tab.get("id"):
            del tab["id"]
        registry[ident] = ("tab", ntab)
        box = new(master, "div", "tbl", id=ident)
        wrap.insert_before(box)
        fn = new(master, "span", "fn")
        fn.string = f'{words["table"]} {ntab}'
        tcap = new(master, "p", "tcap")
        tcap.append(fn)
        tcap.extend(list(cap.contents))
        cap.extract()
        box.append(tcap)
        box.append(wrap.extract())

    # ---- cross references
    for a in body.find_all("a", href=re.compile(r"^#")):
        classes = a.get("class") or []
        target = a["href"][1:]
        if not ({"ref", "figref", "tabref"} & set(classes)):
            continue
        hit = registry.get(target)
        if hit is None:
            err(frag_of(a), f'<a class="{" ".join(classes)}" href="#{target}">: no section, figure, table or card with this id')
            continue
        kind, num = hit
        if "figref" in classes or "tabref" in classes:
            if kind not in ("fig", "tab"):
                err(frag_of(a), f"{' '.join(classes)} to #{target}, which is not a figure or table")
                continue
            a.string = f'{words["figure"] if kind == "fig" else words["table"]} {num}'
        elif not a.get_text(strip=True):
            a.string = str(num)

    # ---- maturity marks
    for m in body.find_all("span", class_="mat"):
        key = m.get("data-m")
        if key not in MATURITY[lang]:
            err(frag_of(m), f"maturity mark with data-m={key!r}; one of {list(MATURITY[lang])}")
            continue
        label, meaning = MATURITY[lang][key]
        m.clear()
        m.string = label
        m["title"] = meaning

    # ---- citations
    refs = load_refs(lang)
    order = []
    for c in body.find_all("cite"):
        keys = [k.strip() for k in (c.get("data-key") or "").split(",") if k.strip()]
        bad = [k for k in keys if k not in refs]
        if bad or not keys:
            err(frag_of(c), f"<cite data-key={c.get('data-key')!r}>: not in refs.json: {bad}")
            continue
        for k in keys:
            if k not in order:
                order.append(k)
        span = new(master, "span", "cite")
        span.append("[")
        for i, k in enumerate(keys):
            if i:
                span.append(", ")
            a = new(master, "a", href=f"#ref-{k}")
            a.string = str(order.index(k) + 1)
            span.append(a)
        span.append("]")
        c.replace_with(span)
    if order:
        h = new(master, "h2", "unnumbered refs-h", id="references")
        h.string = words["references"]
        h["data-frag"] = "(builder)"
        body.append(h)
        ol = new(master, "ol", "refs")
        for i, k in enumerate(order, 1):
            li = new(master, "li", id=f"ref-{k}")
            n = new(master, "span", "rn")
            n.string = f"[{i}]"
            li.append(n)
            span = new(master, "span")
            span.append(fragment_soup(fmt_ref(refs[k])))
            li.append(span)
            ol.append(li)
        body.append(ol)
    stop_if_errors()

    # ---- the per-section index of cards (working note)
    for h, number in heads:
        if h.name != "h2":
            continue
        mine = []
        for sib in h.next_siblings:
            if isinstance(sib, Tag) and sib.name == "h2":
                break
            if isinstance(sib, Tag) and sib in cards:
                mine.append(sib)
        if not mine:
            continue
        nav = new(master, "nav", "cardindex")
        p = new(master, "p", "ci-h")
        p.string = words["cards_here"]
        nav.append(p)
        ul = new(master, "ul")
        for c in mine:
            li = new(master, "li")
            a = new(master, "a", href="#" + c["id"])
            cn = new(master, "span", "cn")
            cn.string = registry[c["id"]][1]
            a.append(cn)
            a.append(" " + c["data-title"])
            li.append(a)
            chip = c.find("span", class_="chip")
            li.append(fragment_soup(str(chip)))
            ul.append(li)
        nav.append(ul)
        anchor = h
        nxt = h.find_next_sibling()
        if nxt is not None and nxt.name == "p" and "lead" in (nxt.get("class") or []):
            anchor = nxt
        anchor.insert_after(nav)

    # ---- the contents list
    items = []
    deepest = 2  # the contents list: sections only
    seq = []
    for h, number in heads:
        lv = int(h.name[1])
        if lv <= deepest:
            seq.append((f"l{lv}", h["id"], number, text_of(h.find("span", class_="t")), None, h))
    if order:
        seq.append(("l2", "references", None, words["references"], None, body.find("h2", id="references")))
    # document order
    position = {id(t): i for i, t in enumerate(body.find_all(True))}
    seq.sort(key=lambda s: position[id(s[5])])
    lis = []
    for cls, ident, number, title, status, _ in seq:
        num = f'<span class="num">{html.escape(number)}</span>' if number else ""
        st = f' data-s="{status}"' if status else ""
        lis.append(f'<li class="{cls}"{st}><a href="#{ident}">{num}{html.escape(title)}</a></li>')
    ol_html = "<ol>" + "".join(lis) + "</ol>"
    toc = fragment_soup(f'<nav class="toc"><p class="toc-h">{words["contents"]}</p>{ol_html}</nav>')

    # ---- serialise: title block, contents list (a sticky rail on a wide screen), flow (the text)
    for tag in body.find_all(attrs={"data-frag": True}):
        del tag["data-frag"]
    for tag in body.find_all(attrs={"data-title": True}):
        del tag["data-title"]
    side = new(master, "aside", "side")
    for c in list(toc.contents):
        side.append(c.extract())
    flow = new(master, "div", "flow")
    for n in [n for n in list(body.contents) if n is not head]:
        flow.append(n.extract())
    shell_el = new(master, "div", "shell")
    shell_el.append(head.extract())
    shell_el.append(side)
    shell_el.append(flow)
    body.append(shell_el)
    widget_js = "".join((HERE / "widgets" / n).read_text() + "\n" for n in (["_lib.js"] + [f"{u}.js" for u in used_widgets]) if used_widgets)
    css = "\n".join((HERE / n).read_text() for n in ("theme.css", f"look_{artifact}.css") + (("teaser.css",) if uses_teaser else ()))
    name = NAMES[(artifact, lang)]
    page = (
        "<!doctype html>\n"
        f'<html lang="{words["html_lang"]}"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        f"<title>{html.escape(name)}</title>\n"
        f"<style>\n{SKELETON_CSS}</style>\n"
        f"<style>\n{css}\n{SWITCH_CSS}</style>\n</head><body>\n"
        + (HERE / "math.html").read_text()
        + str(body)
        + f'\n<button type="button" class="back" hidden>{words["back"]}</button>\n'
        + f'<script>\n{widget_js}{(HERE / "script.js").read_text()}\n{SWITCH_JS}</script>\n'
        "</body></html>\n"
    )
    ids = re.findall(r'\bid="([^"]+)"', page)
    print(f"{lang}: {len(frags)} fragments, {len(files)} files, {nfig} figures, {ntab} tables, {len(cards)} cards, "
          f"{len(order)} references, {len(ids)} ids, {len(page)} bytes")
    if WANTED:
        print(f"wanted figures still unmade ({len(WANTED)}): " + ", ".join(f"{n} [{f}]" for n, f in WANTED))
    return page


INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pluma: Composable Blockwise Optical Operators for Unified Ray–Field Light Transport and Measurement</title>
<style>
:root { color-scheme: light dark; font: 17px/1.7 system-ui, sans-serif }
body { max-width: 34em; margin: 12vh auto; padding: 0 20px; text-align: center }
a { display: inline-block; margin: 8px 12px; padding: 8px 22px; border: 1px solid currentColor; border-radius: 999px; color: inherit; text-decoration: none }
</style>
<script>
var l = '';
try { l = localStorage.getItem('bolt-lang') || ''; } catch (e) {}
if (l !== 'zh' && l !== 'en') l = (navigator.language || '').toLowerCase().indexOf('zh') === 0 ? 'zh' : 'en';
location.replace(l + '/' + location.hash);
</script>
</head><body>
<h1>Pluma</h1>
<p>Composable Blockwise Optical Operators for Unified Ray–Field Light Transport and Measurement</p>
<p><a href="en/">English</a><a href="zh/">&#32321;&#39636;&#20013;&#25991;</a></p>
</body></html>
"""

# the language switch at the head of each edition: its words, its look (the theme's tokens), and its script
# (the chosen edition is remembered for the root page, and the reader lands at the same section)
SWITCH = {"zh": {"label": "繁體中文", "lang": "zh-Hant", "aria": "語言"},
          "en": {"label": "English", "lang": "en", "aria": "Language"}}
SWITCH_CSS = (".lang-switch{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:6px;margin:0 0 6px;font:14px/1.4 var(--sans)}"
              ".lang-switch>*{padding:3px 12px;border:1px solid var(--line);border-radius:999px;color:var(--mute);text-decoration:none}"
              ".lang-switch .cur{color:var(--fg);border-color:var(--fg);font-weight:600}"
              ".lang-switch a:hover,.lang-switch a:focus-visible{color:var(--accent);border-color:var(--accent)}")
SWITCH_JS = """document.querySelectorAll('.lang-switch a[data-lang]').forEach(function (a) {
  a.addEventListener('click', function () {
    try { localStorage.setItem('bolt-lang', a.getAttribute('data-lang')); } catch (e) {}
    a.setAttribute('href', '../' + a.getAttribute('data-lang') + '/' + location.hash);
  });
});
"""

# the frame the page expects around it (a margin-free body, images no wider than the screen, `hidden` that always hides)
SKELETON_CSS = (":root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}"
                "body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}\n")


def main(langs):
    for lang in langs:
        if lang not in LANGS:
            sys.exit(__doc__)
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    files = {}
    for lang in langs:
        page = build(lang, files)
        (OUT / lang).mkdir()
        (OUT / lang / "index.html").write_text(page)
    for rel, source in files.items():
        (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, OUT / rel)
    (OUT / "index.html").write_text(INDEX)
    (OUT / ".nojekyll").write_text("")
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"{OUT}: {len(files)} files shared, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1:] or list(LANGS))
