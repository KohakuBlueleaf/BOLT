"""Shared by check.py and shots.py: the web tools (Playwright with Chromium; MathJax served from disk, because a test may have no network)."""
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MATHJAX = Path(os.environ.get("BOLT_MATHJAX", OUT / "cache" / "mathjax-3.2.2-tex-svg-full.min.js"))  # BOLT_MATHJAX: a copy of the file kept elsewhere
MATHJAX_URL = "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg-full.min.js"


def page_file(lang):
    return OUT / "site" / lang / "index.html"


def mathjax_route(page):
    """Serve MathJax from disk (fetched once from the CDN the page itself uses)."""
    if not MATHJAX.exists():
        MATHJAX.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MATHJAX_URL, MATHJAX)
    page.route("**/tex-svg-full.min.js", lambda r: r.fulfill(path=str(MATHJAX), content_type="application/javascript"))
