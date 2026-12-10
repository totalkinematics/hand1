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
import html as html_lib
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

_PDF_SIMPLE_ESCAPES = {
    ord("n"): 0x0A,
    ord("r"): 0x0D,
    ord("t"): 0x09,
    ord("b"): 0x08,
    ord("f"): 0x0C,
    ord("("): ord("("),
    ord(")"): ord(")"),
    ord("\\"): ord("\\"),
}
_PDF_TITLE_RE = re.compile(rb"/Title(?=[\x00\t\n\x0c\r (<])[\x00\t\n\x0c\r ]*([(<])")
_HTML_NON_CONTENT_RE = re.compile(r"<!--.*?-->|<(style|script)\b[^>]*>.*?</\1>", re.I | re.S)
_HTML_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.I | re.S)
_PAGE_DIV_RE = re.compile(
    r"<div\b[^>]*\bclass=(?:\"[^\"]*\bpage\b[^\"]*\"|'[^']*\bpage\b[^']*'|page(?=[\s>/]))",
    re.I,
)


def _decode_pdf_text(raw: bytes) -> str:
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", "replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", "replace")
    return raw.decode("latin-1")


def pdf_title(data: bytes) -> str:
    """The /Title Chrome wrote into the PDF's information dictionary.
    Handles ISO 32000-1 literal strings (balanced parens, escapes, octal) and hex strings."""
    m = _PDF_TITLE_RE.search(data)
    if not m:
        return ""
    delim = m.group(1)
    i = m.end()
    n = len(data)
    if delim == b"<":
        end = data.find(b">", i)
        if end < 0:
            return ""
        hex_bytes = re.sub(rb"[\x00\t\n\x0c\r ]+", b"", data[i:end])
        if not re.fullmatch(rb"[0-9A-Fa-f]*", hex_bytes):
            return ""
        if len(hex_bytes) % 2 == 1:
            hex_bytes += b"0"
        return _decode_pdf_text(bytes.fromhex(hex_bytes.decode("ascii")))
    out = bytearray()
    depth = 1
    while i < n:
        ch = data[i]
        if ch == ord("\\"):
            i += 1
            if i >= n:
                return ""
            nxt = data[i]
            if nxt == ord("\r"):
                i += 2 if i + 1 < n and data[i + 1] == ord("\n") else 1
            elif nxt == ord("\n"):
                i += 1
            elif ord("0") <= nxt <= ord("7"):
                oct_digits = bytearray([nxt])
                i += 1
                for _ in range(2):
                    if i < n and ord("0") <= data[i] <= ord("7"):
                        oct_digits.append(data[i])
                        i += 1
                    else:
                        break
                out.append(int(oct_digits, 8) & 0xFF)
            else:
                out.append(_PDF_SIMPLE_ESCAPES.get(nxt, nxt))
                i += 1
        elif ch == ord("("):
            depth += 1
            out.append(ch)
            i += 1
        elif ch == ord(")"):
            depth -= 1
            if depth == 0:
                return _decode_pdf_text(bytes(out))
            out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return ""


def html_title(html_text: str) -> str:
    """Decoded <title> text from a guide HTML document."""
    cleaned = _HTML_NON_CONTENT_RE.sub("", html_text)
    m = _HTML_TITLE_RE.search(cleaned)
    return html_lib.unescape(m.group(1)) if m else ""


def count_pages(html_text: str) -> int:
    """Number of <div class=page> elements in a guide HTML document (ignoring comments/style/script)."""
    cleaned = _HTML_NON_CONTENT_RE.sub("", html_text)
    return len(_PAGE_DIV_RE.findall(cleaned))


def count_pdf_pages(data: bytes) -> int:
    """Number of /Type /Page objects in a PDF document."""
    return len(re.findall(rb"/Type\s*/Page\b", data))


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
    expected_pages = count_pages(doc)
    print(f"{HTML.relative_to(pages.D.ROOT)}: {expected_pages} pages, "
          f"{len(figs)} pictures ({drawn} rendered), {time.time() - t0:.0f} s")  # fmt: skip
    if args.no_pdf:
        return 0
    over = [(page, mm) for page, mm, _ in measure(HTML) if mm > 0]
    if over:
        print("content runs past the footer on: " + ", ".join(f"{p} by {mm} mm" for p, mm in over), file=sys.stderr)
        return 1
    expected_title = html_title(doc)
    want = pages.content_hash(doc)
    if not expected_title or not expected_title.endswith(want):
        print(f"the HTML's title {expected_title!r} does not carry the hash {want}", file=sys.stderr)
        return 1
    PDF.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{PDF.name}.", dir=PDF.parent) as stage:
        staged_pdf = Path(stage) / PDF.name
        print_pdf(HTML, staged_pdf)
        data = staged_pdf.read_bytes()
        actual_title = pdf_title(data)
        if actual_title != expected_title:
            print(f"the PDF's title {actual_title!r} does not match the HTML's title {expected_title!r}", file=sys.stderr)
            return 1
        n = count_pdf_pages(data)
        if n != expected_pages:
            print(f"the PDF has {n} pages, expected {expected_pages} from {HTML.name}", file=sys.stderr)
            return 1
        os.replace(staged_pdf, PDF)
    print(f"{PDF.relative_to(pages.D.ROOT)}: {n} pages, {len(data) / 1e6:.1f} MB, hash {want}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
