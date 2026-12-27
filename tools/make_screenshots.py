"""Capture every code cell tagged `shot-*` (code + output + execution counter) -> screenshots/<tag>.png

Uses the locally installed Google Chrome (headless).   python tools/make_screenshots.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT, JUPYTER = ROOT / "screenshots", Path(sys.executable).with_name("jupyter")
CSS = ".jp-InputArea-editor pre, .jp-OutputArea-output pre {white-space: pre-wrap !important; overflow-wrap: anywhere}"

with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
    for nb in sorted((ROOT / "notebooks").glob("0*.ipynb")):
        subprocess.run([str(JUPYTER), "nbconvert", "--to", "html", str(nb), "--output-dir", tmp], check=True, capture_output=True)
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1180, "height": 900}, device_scale_factor=1.6)
    for html in sorted(Path(tmp).glob("*.html")):
        page.goto(html.as_uri()); page.wait_for_load_state("networkidle"); page.add_style_tag(content=CSS)
        cells = page.locator('div.jp-Cell[class*="celltag_shot-"]')
        for i in range(cells.count()):
            tag = next(c for c in cells.nth(i).get_attribute("class").split() if c.startswith("celltag_shot-"))
            cells.nth(i).screenshot(path=str(OUT / f"{tag.removeprefix('celltag_shot-')}.png"))
            print("saved", tag.removeprefix("celltag_shot-"))
    browser.close()
