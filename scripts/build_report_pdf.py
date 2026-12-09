"""Render docs/REPORT.md as a paper-style PDF (docs/REPORT.pdf) with headless Chrome/Edge.

    python scripts/build_report_pdf.py

Requires the `markdown` package (in requirements-dev.txt) and a local Chrome or Edge.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "REPORT.md"
OUT = ROOT / "docs" / "REPORT.pdf"

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm;
        @bottom-center { content: counter(page); font: 9pt 'Times New Roman', serif; color: #555; } }
html { font-size: 10.4pt; }
body { font-family: 'Cambria', 'Georgia', 'Times New Roman', serif; color: #111; line-height: 1.45;
       max-width: 100%; margin: 0; text-align: justify; hyphens: auto; }
h1 { font-size: 17pt; line-height: 1.25; text-align: center; margin: 0 0 6pt; font-weight: 700; }
h1 + p, h1 + p + p { text-align: center; }
h2 { font-size: 12.5pt; margin: 16pt 0 5pt; border-bottom: 0.6pt solid #999; padding-bottom: 2pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 11pt 0 4pt; break-after: avoid; }
p { margin: 0 0 6pt; }
hr { border: none; border-top: 0.6pt solid #999; margin: 10pt 0; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; background: #f3f3f3; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f6f6f6; border: 0.5pt solid #ddd; padding: 6pt 8pt; font-size: 8.5pt; line-height: 1.35;
      white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; margin: 6pt auto 9pt; font-size: 8.8pt; break-inside: avoid; text-align: left; }
th { border-top: 1pt solid #111; border-bottom: 0.6pt solid #111; padding: 3pt 7pt; font-weight: 700; }
td { padding: 2.4pt 7pt; border-bottom: 0.3pt solid #ddd; }
tr:last-child td { border-bottom: 1pt solid #111; }
blockquote { margin: 6pt 18pt; font-style: italic; color: #333; }
p[align=center] { text-align: center; break-inside: avoid; margin: 8pt 0; }
img { max-width: 100%; height: auto; }
em { font-size: 9.4pt; }
ul, ol { margin: 0 0 6pt 16pt; padding: 0; }
li { margin-bottom: 2pt; }
a { color: #1a3d8f; text-decoration: none; }
"""


def find_browser() -> str:
    candidates = [
        os.environ.get("CHROME_PATH", ""),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    sys.exit("No Chrome/Edge found. Set CHROME_PATH to a Chromium-based browser.")


def main() -> None:
    body = markdown.markdown(
        SRC.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"]
    )
    html = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Report</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    # Write next to REPORT.md so relative image paths (../artifacts/...) resolve.
    with tempfile.NamedTemporaryFile(
        "w", suffix=".html", dir=SRC.parent, delete=False, encoding="utf-8"
    ) as fh:
        fh.write(html)
        tmp = Path(fh.name)
    profile = Path(tempfile.mkdtemp(prefix="report-pdf-"))
    try:
        subprocess.run(
            [
                find_browser(),
                "--headless=new",
                "--disable-gpu",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={profile / 'report.pdf'}",
                tmp.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    finally:
        tmp.unlink(missing_ok=True)
    built = profile / "report.pdf"
    if not built.exists():
        shutil.rmtree(profile, ignore_errors=True)
        sys.exit("PDF was not written: check that Chrome or Edge can run headless.")
    try:
        shutil.copyfile(built, OUT)
    except PermissionError:
        sys.exit(f"{OUT} is open in another program. Close it and run this script again.")
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
