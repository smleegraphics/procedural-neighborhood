"""Write the JS-rendered sections into site/index.html, so the page shows real content with JS off.

    .venv/bin/python scripts/site/prerender.py            # also run at the end of build_site_data.py

The page's own renderer (site/sections.js) runs once in headless Chrome on a stub page holding only the
containers it fills, so there is one renderer and no second copy in Python. Each container's HTML goes
between `<!-- prerendered -->` markers inside the same element of index.html; on load, sections.js renders
the same HTML over it. The hero still gets its image the same way (site/data/shots.js), for a page without JS.
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SITE = Path(__file__).resolve().parents[2] / "site"
INDEX = SITE / "index.html"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SECTIONS = ("hurdles", "asset-grid", "next")       # the containers sections.js fills
OPEN, CLOSE = "<!-- prerendered: scripts/site/prerender.py -->", "<!-- /prerendered -->"

STUB = """<!doctype html><meta charset="utf-8">
<body>{containers}
<script src="data/content.js"></script><script src="data/shots.js"></script><script src="data/hurdles.js"></script>
<script src="sections.js"></script>
<script>
  const out = {{}};
  for (const id of {ids}) out[id] = document.getElementById(id).innerHTML.trim();
  out.hero = (window.SITE_SHOTS || {{}}).hero?.src || null;
  const p = document.createElement("pre"); p.id = "prerender-out"; p.textContent = JSON.stringify(out); document.body.append(p);
</script>"""


def render() -> dict:
    """Each container's HTML as sections.js renders it, and the hero still's src."""
    containers = "".join(f'<div id="{i}"></div>' for i in SECTIONS)
    with tempfile.TemporaryDirectory() as prof:
        stub = SITE / "_prerender.html"       # in site/ so the scripts' relative paths resolve
        stub.write_text(STUB.format(containers=containers, ids=json.dumps(list(SECTIONS))))
        try:
            # No check=True: on macOS headless Chrome can exit non-zero in its teardown after printing the DOM;
            # the marker below is what says the render finished.
            run = subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}",
                                  "--allow-file-access-from-files", "--dump-dom", stub.as_uri()],
                                 capture_output=True, text=True, timeout=120)
        finally:
            stub.unlink(missing_ok=True)
    m = re.search(r'<pre id="prerender-out">(.*?)</pre>', run.stdout, re.S)
    if not m:
        sys.exit(f"prerender: the stub page didn't finish (exit {run.returncode}; a script error in sections.js "
                 f"or its data?)\n{run.stderr[-2000:]}")
    return json.loads(html.unescape(m.group(1)))


def splice(page: str, out: dict) -> str:
    for i in SECTIONS:
        # the element's opening tag, then either the markers (a rebuild) or nothing (the first build)
        pat = re.compile(rf'(<(\w+) id="{re.escape(i)}"[^>]*>)(?:\s*{re.escape(OPEN)}.*?{re.escape(CLOSE)}\s*)?(</\2>)', re.S)
        page, n = pat.subn(lambda m: f"{m.group(1)}{OPEN}\n{out[i]}\n{CLOSE}{m.group(3)}", page)
        if n != 1:
            sys.exit(f"prerender: index.html has {n} empty or prerendered elements with id={i}")
    if out["hero"]:
        page, n = re.subn(r'(<img id="hero-still")(?: src="[^"]*")?', rf'\1 src="{out["hero"]}"', page)
        if n != 1:
            sys.exit("prerender: no hero-still image in index.html")
    return page


def main() -> None:
    page = INDEX.read_text()
    new = splice(page, render())
    INDEX.write_text(new)
    print(f"prerendered {', '.join(SECTIONS)} into {INDEX.name} ({'changed' if new != page else 'unchanged'})")


if __name__ == "__main__":
    main()
