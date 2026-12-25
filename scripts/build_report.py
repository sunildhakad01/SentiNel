"""Render docs/technical_report.md to reports/SentiNel_technical_report.pdf.

Needs the `research` extra, Node.js and the frontend's Playwright (cd frontend && npm ci).
"""

import re
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "technical_report.md"
TARGET = ROOT / "reports" / "SentiNel_technical_report.pdf"
BLOB = "https://github.com/sunildhakad01/SentiNel/blob/main/docs/"
CSS = """
@page { size: A4; margin: 20mm 18mm }
body { font: 10.2pt/1.5 Inter, "Helvetica Neue", Arial, sans-serif; color: #0f172a }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 4pt } h2 { font-size: 14pt; margin: 18pt 0 6pt } h3 { font-size: 11.5pt; margin: 12pt 0 4pt }
h1, h2, h3 { break-after: avoid } p, li { orphans: 3; widows: 3 } a { color: #0f766e; text-decoration: none; overflow-wrap: anywhere }
table { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 8pt 0; break-inside: avoid; font-variant-numeric: tabular-nums }
th { text-align: left; border-bottom: 1.2pt solid #0f172a } th, td { padding: 3pt 5pt; vertical-align: top } td { border-bottom: .4pt solid #cbd5e1 }
th:not(:first-child)[style], td[style] { white-space: nowrap } th[style] { white-space: normal !important }
img { width: 100%; break-inside: avoid } blockquote { border-left: 2.5pt solid #14b8a6; margin: 8pt 0; padding: 0 10pt; color: #334155 }
"""
PRINT = """
const { chromium } = require('@playwright/test');
(async () => { const b = await chromium.launch(); const p = await b.newPage();
await p.goto('file://' + process.argv[1], { waitUntil: 'load' }); await p.evaluate(() => document.fonts.ready);
await p.pdf({ path: process.argv[2], preferCSSPageSize: true, displayHeaderFooter: true, headerTemplate: '<span></span>',
footerTemplate: '<div style="font:7pt sans-serif;color:#64748b;width:100%;text-align:center">SentiNel technical report · <span class="pageNumber"></span></div>' });
await b.close() })()
"""


def main() -> None:
    text = re.sub(r"\]\((?!https?:|#|\.\./reports)([^)]+)\)", rf"]({BLOB}\1)", SOURCE.read_text())
    body = markdown.markdown(text, extensions=["tables", "toc"])
    body = body.replace("../reports/", (ROOT / "reports").as_uri() + "/")
    page = f"<!doctype html><html lang=en><meta charset=utf-8><title>SentiNel technical report</title><style>{CSS}</style>{body}</html>"
    with tempfile.TemporaryDirectory() as d:
        html = Path(d) / "report.html"
        html.write_text(page)
        subprocess.run(["node", "-e", PRINT, str(html), str(TARGET)], cwd=ROOT / "frontend", check=True)  # noqa: S603, S607
    print(TARGET)


if __name__ == "__main__":
    main()
