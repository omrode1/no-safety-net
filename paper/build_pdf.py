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
/* Two-column conference/arXiv layout: centred title block, single-column abstract, two-column body.
   Tables and figures span both columns because several are too wide for one. */
@page { size: A4; margin: 20mm 17mm 22mm;
        @bottom-center { content: counter(page); font-family: 'Liberation Serif', 'Times New Roman', serif; font-size: 9pt; } }
body { font-family: 'Liberation Serif', 'Times New Roman', Times, serif; font-size: 9.6pt; line-height: 1.32; color: #000;
       hyphens: auto; }
.front { text-align: center; margin-bottom: 10pt; }
.front h1 { font-size: 16.5pt; line-height: 1.22; margin: 0 6% 8pt; font-weight: bold; }
.front p { margin: 2pt 0; font-size: 10.5pt; }
.front p em { font-size: 8.5pt; color: #333; }
.abstract { margin: 10pt 9% 14pt; text-align: justify; font-size: 9pt; }
.abstract h2 { text-align: center; font-size: 10pt; border: 0; margin: 0 0 3pt; }
.abstract p { text-indent: 0; }
.cols { column-count: 2; column-gap: 7mm; text-align: justify; }
h2 { font-size: 11pt; margin: 11pt 0 4pt; break-after: avoid; }
h3 { font-size: 9.8pt; font-style: italic; margin: 8pt 0 3pt; break-after: avoid; }
p { margin: 0 0 4pt; }
li { margin-bottom: 2pt; }
ul, ol { padding-left: 13pt; margin: 2pt 0 5pt; }
table { column-span: all; border-collapse: collapse; margin: 7pt auto 9pt; font-size: 8.2pt; break-inside: avoid;
        border-top: 1.2px solid #000; border-bottom: 1.2px solid #000; }
th { border-bottom: 0.8px solid #000; padding: 2.5pt 6pt; font-weight: bold; text-align: left; }
td { padding: 1.6pt 6pt; text-align: left; }
p:has(> img) { column-span: all; text-align: center; margin: 6pt 0 8pt; }
img { max-width: 88%; }
p:has(> img) + p { column-span: all; font-size: 8.6pt; text-align: left; margin: -4pt 6% 9pt; }
code { font-family: 'Liberation Mono', Consolas, monospace; font-size: 8pt; }
.refs { font-size: 8pt; line-height: 1.25; }
.refs ul { list-style: none; padding-left: 0; }
.refs li, .refs p { margin-bottom: 1.2pt; text-align: left; padding-left: 10pt; text-indent: -10pt; }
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
    # Front matter (title, author line, date, abstract) sits above the two-column body; references get a smaller face.
    cut = body.index("<h2>1.")
    front, rest = body[:cut], body[cut:]
    ab = front.index("<h2>Abstract")
    body = f"<div class='front'>{front[:ab]}</div><div class='abstract'>{front[ab:]}</div><div class='cols'>"
    r = rest.find("<h2>References")
    body += (rest if r < 0 else f"{rest[:r]}<div class='refs'>{rest[r:]}</div>") + "</div>"
    html = PAPER / "draft.html"
    html.write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{title}</title>"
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
