#!/usr/bin/env python3
"""shots.py LANG [PIECES]: screenshots of the built page, light and dark, at 1280, 1920, 2560 and 400 px wide: PIECES (default 10) pieces of one
screen height, evenly spread over the page, in blog/builder/out/shots/<lang>/<theme>_<width>_<nn>.png (PIECES 0: every piece of the page). Also reports a page that scrolls sideways and elements wider than
the screen that are not inside a box that scrolls on its own."""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

OVERFLOW = """() => {
  const vw = document.documentElement.clientWidth, bad = [];
  const clipped = (el) => { for (let p = el.parentElement; p; p = p.parentElement) { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll' || o === 'hidden') return true; } return false; };
  document.querySelectorAll('body *').forEach(el => { const r = el.getBoundingClientRect(); if (r.width && r.right > vw + 1 && !clipped(el) && getComputedStyle(el).position !== 'fixed') bad.push(el.tagName.toLowerCase() + '.' + (el.className && el.className.baseVal === undefined ? el.className : '') + ' right=' + Math.round(r.right)); });
  return {scrollWidth: document.documentElement.scrollWidth, clientWidth: vw, wide: bad.slice(0, 8), total: document.documentElement.scrollHeight};
}"""


def main(lang, pieces=10, widths=(1280, 1920, 2560, 400), height=900):
    local = common.page_file(lang)
    shots = common.OUT / "shots" / lang
    shutil.rmtree(shots, ignore_errors=True)
    shots.mkdir(parents=True)
    problems = 0
    with sync_playwright() as p:
        br = p.chromium.launch()
        for theme in ("light", "dark"):
            for width in widths:
                scale = 2 if width < 600 else 1
                ctx = br.new_context(viewport={"width": width, "height": height if width > 600 else 800}, color_scheme=theme, device_scale_factor=scale)
                pg = ctx.new_page()
                common.mathjax_route(pg)
                pg.goto("file://" + str(local), wait_until="load")
                for _ in range(40):
                    left = pg.evaluate("""() => { const w = document.createTreeWalker(document.querySelector('.lang'), NodeFilter.SHOW_TEXT); let n; while ((n = w.nextNode())) if (/\\\\[(\\[]/.test(n.nodeValue) && !n.parentElement.closest('mjx-container, script, style')) return true; return false; }""")
                    if not left:
                        break
                    pg.wait_for_timeout(500)
                pg.add_style_tag(content="*{animation:none!important;transition:none!important;scroll-behavior:auto!important}")
                pg.evaluate("document.querySelectorAll('img[loading=lazy]').forEach(i => i.loading = 'eager')")
                pg.wait_for_timeout(800)
                r = pg.evaluate(OVERFLOW)
                flag = ""
                if r["scrollWidth"] > r["clientWidth"] + 1 or r["wide"]:
                    flag = "  <-- OVERFLOW"
                    problems += 1
                print(f"{theme:5s} {width:4d}px: height {r['total']}px, scrollWidth {r['scrollWidth']} / {r['clientWidth']}{flag}")
                for w in r["wide"]:
                    print("      wider than the screen:", w)
                vh = pg.evaluate("window.innerHeight")
                count = -(-r["total"] // vh)
                picks = range(count) if pieces <= 0 or pieces >= count else sorted({round(i * (count - 1) / (pieces - 1)) for i in range(pieces)})
                for n in picks:
                    pg.evaluate(f"window.scrollTo(0, {n * vh})")
                    pg.wait_for_timeout(250)
                    pg.screenshot(path=str(shots / f"{theme}_{width}_{n:03d}.png"))
                ctx.close()
        br.close()
    print(f"{len(list(shots.glob('*.png')))} pieces in {shots}")
    return problems


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(1 if main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 10) else 0)
