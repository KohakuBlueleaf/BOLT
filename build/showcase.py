"""The showcase at the head of the blog: one box with two tabs (the cards, the scenes), each showing one item at a time with a
strip of thumbnails to pick from; the caption changes with the item.

Reads blog/showcase/: `cards.json` (the cards, each in four files: two languages, light and dark, in `cards/`) and `scenes.json`
(the scenes, one picture each in `scenes/`). `showcase(lang, files, asset)` returns the markup and adds to `files` (published path ->
source path) every picture the markup uses. The strip's thumbnails and the one picture of all scenes for download are made here from the
cards and scenes (Pillow) and kept in build/out/cache/."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHOW = HERE.parent / "blog" / "showcase"
CACHE = HERE / "out" / "cache"
SHEET = "scenes-grid-3x6.jpg"  # the download: all scenes but the overview, 3 rows x 6 columns

WORDS = {
    "tabs": {"zh": ("算法與結果", "場景"), "en": ("Method and results", "Scenes")},
    "prev_next": {"zh": ("上一張", "下一張"), "en": ("Previous", "Next")},
    "wip": {"zh": "修正中", "en": "being fixed"},
    "save": {"zh": ("下載 {n} 個場景的總圖(3 列 × 6 欄)", "已儲存", "沒有儲存"), "en": ("Download all {n} scenes as one picture (3 rows × 6 columns)", "Saved", "Not saved")},
}


def esc(text):
    return text.replace("&", "&amp;").replace('"', "&quot;")


def _stale(out, sources):
    return not out.exists() or out.stat().st_mtime < max(Path(s).stat().st_mtime for s in sources)


def sprite(name, sources, files, asset, cell=(208, 116)):
    """ONE JPEG holding the strip's thumbnails side by side: each source cropped to the cell's shape. Returns its URL."""
    out = CACHE / "thumbs" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if _stale(out, sources):
        from PIL import Image, ImageOps

        sheet = Image.new("RGB", (cell[0] * len(sources), cell[1]))
        for i, s in enumerate(sources):
            sheet.paste(ImageOps.fit(Image.open(s).convert("RGB"), cell, Image.LANCZOS, centering=(0.5, 0.35)), (i * cell[0], 0))
        sheet.save(out, quality=84, optimize=True)
    files[f"figs/{name}"] = str(out)
    return f"{asset}figs/{name}"


def grid(name, sources, files, asset, cols=6, cell=(960, 540), gap=12):
    """All scenes as ONE picture (rows of `cols`), for the viewer to save."""
    out = CACHE / "thumbs" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if _stale(out, sources):
        from PIL import Image, ImageOps

        rows = -(-len(sources) // cols)
        sheet = Image.new("RGB", (cols * cell[0] + (cols + 1) * gap, rows * cell[1] + (rows + 1) * gap), (255, 255, 255))
        for i, s in enumerate(sources):
            sheet.paste(ImageOps.fit(Image.open(s).convert("RGB"), cell, Image.LANCZOS), (gap + (i % cols) * (cell[0] + gap), gap + (i // cols) * (cell[1] + gap)))
        sheet.save(out, quality=91, optimize=True)
    files[f"figs/{name}"] = str(out)
    return f"{asset}figs/{name}"


def cells(url, n, cls=""):
    return [f'<span class="ti{cls}" style="background-image:url({url});background-position:-{i * 104}px 0"></span>' for i in range(n)]


def showcase(lang, files, asset):
    panes = []  # (tab label, [(label, markup)], thumbnails, note)

    cards_spec = SHOW / "cards.json"
    cards = json.loads(cards_spec.read_text()) if cards_spec.exists() else []
    if cards:
        slides = []
        for card in cards:
            pair, alt = card["files"][lang], esc(card["alt"][lang])
            for theme in ("light", "dark"):
                files[f"figs/{Path(pair[theme]).name}"] = str(SHOW / pair[theme])
            slides.append((card["label"][lang], f'<div class="card"><img class="light" loading="lazy" alt="{alt}" src="{asset}figs/{Path(pair["light"]).name}">'
                           f'<img class="dark" loading="lazy" alt="{alt}" src="{asset}figs/{Path(pair["dark"]).name}"></div>'))
        light = cells(sprite(f"sp-cards-{lang}-light.jpg", [SHOW / c["files"][lang]["light"] for c in cards], files, asset), len(cards), " light")
        dark = cells(sprite(f"sp-cards-{lang}-dark.jpg", [SHOW / c["files"][lang]["dark"] for c in cards], files, asset), len(cards), " dark")
        panes.append((WORDS["tabs"][lang][0], slides, [a + b for a, b in zip(light, dark)], ""))

    scenes_spec = SHOW / "scenes.json"
    scenes = json.loads(scenes_spec.read_text()) if scenes_spec.exists() else []
    if scenes:
        slides = []
        for g in scenes:
            files[f"figs/gal-{g['name']}.jpg"] = str(SHOW / g["file"])
            mark = f' <span class="wip">{WORDS["wip"][lang]}</span>' if g.get("wip") else ""
            slides.append((g["title"][lang], f'<figure><img loading="lazy" alt="{esc(g["title"][lang])}" src="{asset}figs/gal-{g["name"]}.jpg">'
                           f'<figcaption>{mark}{g["caption"][lang]} <span class="cond">{g.get("cond", {}).get(lang, "")}</span></figcaption></figure>'))
        thumbs = cells(sprite("sp-scenes.jpg", [SHOW / g["file"] for g in scenes], files, asset), len(scenes))
        listed = [g for g in scenes if g["name"] != "overview"]
        sheet = grid(SHEET, [SHOW / g["file"] for g in listed], files, asset)
        text, done, failed = WORDS["save"][lang]
        text = text.format(n=len(listed))
        panes.append((WORDS["tabs"][lang][1], slides, thumbs, f'<button type="button" class="save" hidden data-file="{sheet}" data-name="bolt_scenes_3x6.jpg" '
                      f'data-ok="{done}" data-fail="{failed}">{text}</button>'))
    if not panes:
        return ""

    prev, nxt = WORDS["prev_next"][lang]
    out = ['<section class="show" data-show>\n<div class="tabs">']
    out += [f'<button type="button" class="tab{" on" if k == 0 else ""}">{label}</button>' for k, (label, _, _, _) in enumerate(panes)]
    out.append("</div>\n")
    for k, (_, slides, thumbs, note) in enumerate(panes):
        out.append(f'<div class="pane{"" if k == 0 else " off"}">\n<div class="strip">')
        out += [f'<button type="button" class="thumb{" on" if i == 0 else ""}" title="{esc(slides[i][0])}" aria-label="{esc(slides[i][0])}">{t}</button>' for i, t in enumerate(thumbs)]
        out.append(f'</div>\n<div class="bar"><button type="button" class="prev" aria-label="{prev}">&#8249;</button>'
                   f'<span class="what">{slides[0][0]}</span><span class="count">1 / {len(slides)}</span>'
                   f'<button type="button" class="next" aria-label="{nxt}">&#8250;</button></div>\n<div class="stage">\n')
        for i, (label, body) in enumerate(slides):
            if k == 0 and i == 0:
                body = body.replace(' loading="lazy"', "")
            out.append(f'<div class="slide{"" if i == 0 else " off"}" data-label="{esc(label)}">{body}</div>\n')
        out.append("</div>\n" + (f'<p class="note">{note}</p>\n' if note else "") + "</div>\n")
    out.append("</section>\n")
    return "".join(out)
