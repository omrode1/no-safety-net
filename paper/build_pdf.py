"""Render paper/draft.md to paper/draft.pdf (not committed; attached to GitHub releases).

Why this route: no LaTeX or pandoc on the laptop. Python-Markdown turns the draft into one HTML page (tables, figure
inlined as base64 so the page is self-contained), and Microsoft Edge in headless mode prints it to PDF with A4 margins.

Usage: python paper/build_pdf.py   (needs `pip install markdown` and Edge, Chrome or Chromium)
"""
from __future__ import annotations

import base64
import re
import shutil
import subprocess
from pathlib import Path

import markdown

PAPER = Path(__file__).resolve().parent
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 6pt; }
h2 { font-size: 13pt; margin: 16pt 0 4pt; border-bottom: 1px solid #ccc; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; }
p, li { text-align: justify; }
table { border-collapse: collapse; margin: 8pt 0; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 2pt 5pt; }
th { background: #f0f0f0; }
code { font-family: Consolas, monospace; font-size: 8.5pt; }
img { max-width: 100%; display: block; margin: 8pt auto; }
"""


def inline_images(html: str) -> str:
    def repl(m: re.Match) -> str:
        src = (PAPER / m.group(1)).resolve()
        mime = "image/svg+xml" if src.suffix == ".svg" else f"image/{src.suffix.lstrip('.')}"
        return f'src="data:{mime};base64,{base64.b64encode(src.read_bytes()).decode()}"'

    return re.sub(r'src="(?!data:|https?:)([^"]+)"', repl, html)


def main() -> None:
    md = (PAPER / "draft.md").read_text(encoding="utf-8")
    title = md.splitlines()[0].lstrip("# ").strip()
    body = inline_images(markdown.markdown(md, extensions=["tables", "sane_lists"]))
    html = PAPER / "draft.html"
    html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    # Edge on the Windows laptop; on Linux any Chromium-family browser has the same headless print flags.
    edge = next((e for e in EDGE if e.exists()), None) or next(
        (Path(w) for b in ("microsoft-edge", "google-chrome", "chromium", "chromium-browser") if (w := shutil.which(b))), None)
    if edge is None:
        raise SystemExit("No Edge/Chrome/Chromium found; open paper/draft.html in a browser and print to PDF")
    pdf = PAPER / "draft.pdf"
    subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, timeout=120)
    html.unlink()
    print(f"wrote {pdf} ({pdf.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
