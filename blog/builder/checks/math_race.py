"""The race: MathJax served instantly (as from a cache) while the page itself arrives slowly in two halves. Every display formula must
still be typeset. Usage: math_race.py PAGE.html"""
import http.server, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from playwright.sync_api import sync_playwright  # noqa: E402
import common  # noqa: E402


def run(page_path, settle=9000):
    html = Path(page_path).read_bytes()
    # cut in the middle of the text, on a line start, so that both halves hold part of the page
    start = html.index(b'class="lang')
    cut = html.index(b"\n", (start + len(html)) // 2)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path != "/":
                self.send_response(404); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
            base = ('<base href="file://' + str(Path(page_path).resolve().parent) + '/">').encode()
            self.wfile.write(html[:cut].replace(b"<head>", b"<head>" + base, 1)); self.wfile.flush(); time.sleep(4.0)
            self.wfile.write(html[cut:])
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        br = p.chromium.launch(); pg = br.new_page(viewport={"width": 1100, "height": 1200})
        common.mathjax_route(pg)
        pg.goto(f"http://127.0.0.1:{srv.server_port}/", wait_until="domcontentloaded", timeout=60000); pg.wait_for_timeout(settle)
        r = pg.evaluate("""() => { const root = document.querySelector('.lang'); let left = 0; root.querySelectorAll('div.math').forEach(d => { if (!d.querySelector('mjx-container')) left++; }); return [root.querySelectorAll('div.math').length, left, root.querySelectorAll('mjx-container').length]; }""")
        br.close()
    srv.shutdown()
    return r[1] == 0, r


if __name__ == "__main__":
    ok, r = run(sys.argv[1])
    print("race: display formulas %d, left raw %d, containers %d" % tuple(r), "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
