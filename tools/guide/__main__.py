"""Build the hand1 build guide.

Usage: uv run python -m tools.guide [--no-pdf]

Writes docs/guide/hand1-build-guide.html, the pictures under docs/guide/img/ and, with
headless Chrome, docs/guide/hand1-build-guide.pdf. A picture is rendered again only when
what it shows has changed (its key is in the SVG). The HTML's hash is in its title, which
Chrome copies into the PDF's metadata, so tests/test_guide.py can tell which HTML a PDF
was printed from.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tools.guide import pages

OUT = pages.D.ROOT / "docs" / "guide"
HTML, PDF = OUT / "hand1-build-guide.html", OUT / "hand1-build-guide.pdf"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def pdf_title(data: bytes) -> str:
    """The /Title Chrome wrote into the PDF's information dictionary."""
    m = re.search(rb"/Title \((.*?)\)", data, re.S)
    if not m:
        return ""
    raw = m.group(1)
    if raw.startswith(b"\xfe\xff"):
        return re.sub(rb"\\(.)", rb"\1", raw)[2:].decode("utf-16-be", "replace")
    return raw.decode("latin-1")


def print_pdf(html: Path, pdf: Path) -> None:
    for attempt in range(2):
        with tempfile.TemporaryDirectory() as profile:
            res = subprocess.run(
                [CHROME, "--headless", "--disable-gpu", "--no-first-run", "--disable-default-apps",
                 "--disable-component-update", "--disable-background-networking", f"--user-data-dir={profile}",
                 "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()],
                check=False, capture_output=True, timeout=600,
            )  # fmt: skip
        if res.returncode == 0 or (res.returncode == 2 and pdf.is_file() and pdf.read_bytes().rstrip().endswith(b"%%EOF")):
            return
        if attempt == 1:
            res.check_returncode()


MEASURE = """<script>
const mm = 96 / 25.4, out = [];
for (const p of document.querySelectorAll('.page')) {
  const box = p.getBoundingClientRect(), foot = p.querySelector('.foot');
  let low = 0;
  for (const el of p.querySelectorAll(':scope > :not(.head):not(.foot):not(.tab):not(.ver), :scope > .step *'))
    low = Math.max(low, el.getBoundingClientRect().bottom - box.top);
  const limit = foot ? foot.getBoundingClientRect().top - box.top : box.height;
  out.push([p.id, +((low - limit) / mm).toFixed(1), [...p.querySelectorAll('.step')].map(s => +(s.getBoundingClientRect().height / mm).toFixed(1))]);
}
document.body.innerHTML = '<pre id=measure>' + JSON.stringify(out) + '</pre>';
</script>"""


def measure(html: Path) -> list[tuple[str, float, list[float]]]:
    """Per page: (id, mm by which its content passes the footer line (negative is room left),
    the height of each step block). Chrome lays out a copy of the HTML with a measuring script
    in a temporary directory so docs/guide/ is never dirtied by an interrupted run."""
    import json

    base = f'<base href="{html.parent.resolve().as_uri()}/">'
    source = html.read_text().replace("<head>", "<head>" + base, 1).replace("</body>", MEASURE + "</body>")
    dom = ""
    for attempt in range(2):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "measure.html"
            profile = Path(tmp) / "profile"
            probe.write_text(source)
            res = subprocess.run(
                [CHROME, "--headless", "--disable-gpu", "--no-first-run", "--disable-default-apps",
                 "--disable-component-update", "--disable-background-networking", f"--user-data-dir={profile}",
                 "--virtual-time-budget=20000", "--dump-dom", probe.as_uri()],
                check=False, capture_output=True, text=True, timeout=600,
            )  # fmt: skip
            dom = res.stdout
        m = re.search(r'<pre id="measure">(.*?)</pre>', dom, re.S)
        if res.returncode == 0 or (res.returncode == 2 and m is not None):
            assert m is not None, "headless Chrome DOM dump missing <pre id=\"measure\">"
            return [tuple(row) for row in json.loads(m.group(1))]
        if attempt == 1:
            res.check_returncode()
    raise RuntimeError("unreachable")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-pdf", action="store_true", help="write the HTML and pictures only")
    args = ap.parse_args(argv)
    t0 = time.time()
    doc, figs = pages.build()
    OUT.mkdir(parents=True, exist_ok=True)
    drawn = sum(fig.write() for fig in figs.values())
    wanted = {f"{name}.svg" for name in figs}
    for old in (OUT / "img").glob("*.svg"):
        if old.name not in wanted:
            old.unlink()
    HTML.write_text(doc)
    print(f"{HTML.relative_to(pages.D.ROOT)}: {doc.count('<div class=') and len(re.findall(r'id=p\d+', doc))} pages, "
          f"{len(figs)} pictures ({drawn} rendered), {time.time() - t0:.0f} s")  # fmt: skip
    if args.no_pdf:
        return 0
    over = [(page, mm) for page, mm, _ in measure(HTML) if mm > 0]
    if over:
        print("content runs past the footer on: " + ", ".join(f"{p} by {mm} mm" for p, mm in over), file=sys.stderr)
        return 1
    print_pdf(HTML, PDF)
    data = PDF.read_bytes()
    want = pages.content_hash(doc)
    if want not in pdf_title(data):
        print(f"the PDF's title {pdf_title(data)!r} does not carry the HTML's hash {want}", file=sys.stderr)
        return 1
    n = len(re.findall(rb"/Type\s*/Page\b", data))
    print(f"{PDF.relative_to(pages.D.ROOT)}: {n} pages, {len(data) / 1e6:.1f} MB, hash {want}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
