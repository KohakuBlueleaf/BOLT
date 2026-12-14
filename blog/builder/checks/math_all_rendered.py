"""Every display formula of a built page is typeset, no \\( \\) left as text, no MathJax error. Usage: math_all_rendered.py PAGE.html"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from playwright.sync_api import sync_playwright  # noqa: E402
import common  # noqa: E402

JS = """() => {
  const root = document.querySelector('.lang');
  const bad = [];
  root.querySelectorAll('div.math').forEach(d => { if (!d.querySelector('mjx-container')) bad.push(d.textContent.slice(0, 90)); });
  const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT); const raw = [];
  while (w.nextNode()) { const t = w.currentNode.nodeValue; if (/\\\\\\(|\\\\\\[|\\\\\\)|\\\\\\]/.test(t) && !w.currentNode.parentElement.closest('mjx-container, script, style')) raw.push(t.trim().slice(0, 110)); }
  return {math_divs: root.querySelectorAll('div.math').length, without_mjx: bad, raw_text_nodes: raw, mjx: root.querySelectorAll('mjx-container').length, merror: root.querySelectorAll('mjx-merror').length};
}"""


def run(page_path, wait=12000):
    local = Path(page_path).resolve()
    with sync_playwright() as p:
        br = p.chromium.launch(); pg = br.new_page(viewport={"width": 1100, "height": 1200})
        common.mathjax_route(pg)
        pg.goto("file://" + str(local), wait_until="domcontentloaded"); pg.wait_for_timeout(wait)
        r = pg.evaluate(JS); br.close()
    ok = not r["without_mjx"] and not r["raw_text_nodes"] and r["merror"] == 0
    return ok, r


if __name__ == "__main__":
    ok, r = run(sys.argv[1])
    print("math:", {k: (v if not isinstance(v, list) else len(v)) for k, v in r.items()}, "OK" if ok else "FAIL")
    for x in r["without_mjx"][:8]: print("   no-mjx:", x)
    for x in r["raw_text_nodes"][:12]: print("   raw:", x)
    sys.exit(0 if ok else 1)
