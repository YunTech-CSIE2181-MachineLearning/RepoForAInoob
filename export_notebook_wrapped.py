"""Export an executed Jupyter Notebook to a print-friendly, code-wrapped PDF.

Usage from a repo root on Windows (PowerShell):
    uv run --with nbconvert python export_notebook_wrapped.py notebooks/TrackA_Midterm_Project.ipynb

Requires nbconvert and an installed Chrome / Edge browser. Does not execute cells.
Default: open wrapped HTML for Chrome/Edge printing (Ctrl+P). Use --auto for headless PDF.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import webbrowser

from nbconvert import HTMLExporter
from nbformat import read as read_notebook


WRAP_CSS = r"""
<style id="notebook-pdf-wrap">
/* Keep code indentation, but break long code or output lines for the printed page. */
pre, code, .highlight pre, .input_area pre, .output_area pre,
.jp-InputArea-editor pre, .jp-OutputArea-output pre, pre.cm-line, .cm-line {
    white-space: pre-wrap !important;
    overflow-wrap: anywhere !important;
    word-break: break-word !important;
    max-width: 100% !important;
}
.highlight, .input_area, .output_area, .jp-InputArea,
.jp-InputArea-editor, .jp-OutputArea, .jp-OutputArea-output {
    max-width: 100% !important;
    overflow: visible !important;
}
img, svg {max-width: 100% !important; height: auto !important;}
table {max-width: 100% !important;}
@page {size: A4 landscape; margin: 12mm;}
@media print {
    body {background: white !important;}
    pre {font-size: 8.5pt !important; line-height: 1.35 !important;}
    .cell, .jp-Cell {max-width: 100% !important;}
    .jp-Notebook, .container {max-width: 100% !important; width: 100% !important;}
}
</style>
"""


def find_browser() -> str | None:
    # Prefer existing user installations; do not download Chromium.
    candidates = []
    for exe in ("msedge", "msedge.exe", "chrome", "chrome.exe", "chromium", "chromium.exe"):
        item = shutil.which(exe)
        if item:
            candidates.append(item)
    if sys.platform == "win32":
        for env_name in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
            base = os.environ.get(env_name)
            if not base:
                continue
            for relative in (
                r"Microsoft\Edge\Application\msedge.exe",
                r"Google\Chrome\Application\chrome.exe",
            ):
                candidates.append(str(Path(base) / relative))
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path, help="Input .ipynb file, including saved outputs")
    parser.add_argument("--auto", action="store_true", help="Try automatic Chrome/Edge headless PDF printing (optional)")
    parser.add_argument("--browser", type=Path, help="Explicit path to Chrome or Edge executable")
    parser.add_argument("--pdf", type=Path, help="Destination PDF file (default: beside input notebook)")
    args = parser.parse_args()

    notebook_path = args.notebook.expanduser().resolve()
    if not notebook_path.is_file():
        parser.error(f"Notebook not found: {notebook_path}")
    pdf_path = (args.pdf.expanduser().resolve() if args.pdf else notebook_path.with_suffix(".pdf"))
    html_path = notebook_path.with_name(notebook_path.stem + "_wrapped_print.html")

    # HTMLExporter preserves the notebook's saved outputs (charts, tables, etc.).
    nb = read_notebook(notebook_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    output_cells = sum(bool(c.get("outputs")) for c in code_cells)
    print(f"Notebook: {notebook_path}")
    print(f"Code cells: {len(code_cells)}; cells with saved outputs: {output_cells}")
    if output_cells == 0:
        print("WARNING: No saved execution outputs were found. Open and save the executed notebook first.")

    exporter = HTMLExporter(template_name="classic")
    html, _ = exporter.from_notebook_node(nb)
    if "</head>" not in html:
        raise RuntimeError("Expected </head> in HTML export; cannot inject print CSS")
    html = html.replace("</head>", WRAP_CSS + "\n</head>", 1)
    html_path.write_text(html, encoding="utf-8")
    print(f"Wrapped HTML: {html_path}")

    if not args.auto:
        webbrowser.open(html_path.as_uri())
        print("Use Chrome/Edge: Ctrl+P -> Destination: Save as PDF -> Landscape -> Save.")
        return 0

    browser = str(args.browser.expanduser().resolve()) if args.browser else find_browser()
    if not browser or not Path(browser).is_file():
        print("Browser not found. Open the wrapped HTML in Chrome/Edge and press Ctrl+P to save PDF.")
        return 0

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    # PDF generation happens in a separate browser process, not via Playwright/asyncio.
    with tempfile.TemporaryDirectory(prefix="nb_print_") as user_data:
        cmd = [
            browser, "--headless=new", "--disable-gpu", "--no-first-run",
            "--disable-extensions", "--no-pdf-header-footer",
            "--allow-file-access-from-files", "--hide-scrollbars",
            "--virtual-time-budget=6000", f"--user-data-dir={user_data}",
            f"--print-to-pdf={pdf_path}", html_path.as_uri(),
        ]
        if sys.platform != "win32" and hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.insert(1, "--no-sandbox")  # Container/root smoke tests only.
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=100)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Automatic printing failed: {exc}")
            print(f"Manual fallback: open {html_path} in Chrome/Edge and use Ctrl+P.")
            return 0

    if pdf_path.exists() and pdf_path.stat().st_size > 1000:
        print(f"PDF generated: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
        return 0
    print(f"Browser did not create the PDF (exit code {result.returncode}).")
    if result.stderr.strip():
        print(result.stderr.strip()[-1200:])
    print(f"Manual fallback: open {html_path} in Chrome/Edge and use Ctrl+P.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
