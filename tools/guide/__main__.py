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
import math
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


_PAGE_DIV_RE = re.compile(r"<div\b[^>]*\bclass=(?:\"[^\"]*\bpage\b[^\"]*\"|'[^']*\bpage\b[^']*'|page(?=\s|>))")


def count_pages(html_text: str) -> int:
    """Number of <div class=page> elements in a guide HTML document."""
    return len(_PAGE_DIV_RE.findall(html_text))


def print_pdf(html: Path, pdf: Path) -> None:
    html, pdf = html.resolve(), pdf.resolve()
    pdf.parent.mkdir(parents=True, exist_ok=True)
    last_res: subprocess.CompletedProcess[bytes] | None = None
    for _attempt in range(2):
        with (
            tempfile.TemporaryDirectory() as profile,
            tempfile.TemporaryDirectory(prefix=f".{pdf.name}.", dir=pdf.parent) as stage,
        ):
            tmp_pdf = Path(stage) / pdf.name
            res = subprocess.run(
                [CHROME, "--headless", "--disable-gpu", "--no-first-run", "--disable-default-apps",
                 "--disable-component-update", "--disable-background-networking", f"--user-data-dir={profile}",
                 "--no-pdf-header-footer", f"--print-to-pdf={tmp_pdf}", html.as_uri()],
                check=False, capture_output=True, timeout=600,
            )  # fmt: skip
            last_res = res
            if res.returncode == 0 and tmp_pdf.is_file():
                data = tmp_pdf.read_bytes()
                if data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF"):
                    os.replace(tmp_pdf, pdf)
                    return
    assert last_res is not None
    if last_res.returncode != 0:
        last_res.check_returncode()
    raise RuntimeError(f"headless Chrome exited 0 without producing a valid PDF at {pdf}")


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

    html = html.resolve()
    raw_html = html.read_text()
    expected_pages = count_pages(raw_html)
    base = f'<base href="{html.parent.as_uri()}/">'
    source = raw_html.replace("<head>", "<head>" + base, 1).replace("</body>", MEASURE + "</body>")
    last_res: subprocess.CompletedProcess[str] | None = None
    for _attempt in range(2):
        with tempfile.TemporaryDirectory() as tmp:
            probe = (Path(tmp) / "measure.html").resolve()
            profile = Path(tmp) / "profile"
            probe.write_text(source)
            res = subprocess.run(
                [CHROME, "--headless", "--disable-gpu", "--no-first-run", "--disable-default-apps",
                 "--disable-component-update", "--disable-background-networking", f"--user-data-dir={profile}",
                 "--virtual-time-budget=20000", "--dump-dom", probe.as_uri()],
                check=False, capture_output=True, text=True, timeout=600,
            )  # fmt: skip
            dom = res.stdout or ""
        last_res = res
        m = re.search(r'<pre id="measure">(.*?)</pre>', dom, re.S)
        if res.returncode == 0 and m is not None:
            try:
                raw = json.loads(m.group(1))
                if isinstance(raw, list) and raw and len(raw) == expected_pages:
                    rows: list[tuple[str, float, list[float]]] = []
                    for row in raw:
                        if not (isinstance(row, list) and len(row) == 3):
                            raise ValueError("invalid measure row shape")
                        page_id, mm, steps = row
                        if (
                            not isinstance(page_id, str)
                            or isinstance(mm, bool)
                            or not isinstance(mm, (int, float))
                            or not math.isfinite(mm)
                            or not isinstance(steps, list)
                            or any(
                                isinstance(h, bool) or not isinstance(h, (int, float)) or not math.isfinite(h)
                                for h in steps
                            )
                        ):
                            raise ValueError("invalid measure row types")
                        rows.append((page_id, float(mm), [float(h) for h in steps]))
                    return rows
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    assert last_res is not None
    if last_res.returncode != 0:
        last_res.check_returncode()
    raise RuntimeError('headless Chrome DOM dump missing or invalid <pre id="measure">')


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
