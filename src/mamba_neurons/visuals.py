"""Summary images for the README: architecture figure, one-image X/Twitter summary, conference poster.

Local explanation: each image is an HTML/CSS template in docs/templates/ (shared stylesheet visuals.css; the Mamba
block diagram mamba_block.svg is inlined into architecture.html and poster.html) filled with the README values
(`readme.values`, HTML-escaped) plus a few HTML-only values below. The filled
page is written to a temporary .html file whose <base href> is the repository root, so it can embed the committed
figures, and headless Chromium screenshots it at a fixed viewport (Playwright `page.screenshot`,
https://playwright.dev/python/docs/screenshots). A page that overflows its viewport raises instead of being cropped.
Sizes: X/Twitter in-stream images are 16:9 (1600 × 900 px); the poster follows the NeurIPS 2026 main-conference format,
140 cm × 90 cm landscape (https://neurips.cc/Conferences/2026/PosterInstructions), laid out at 1 CSS px per mm and
rendered at 2 device px per CSS px.
Global context: called by the `readme` phase before README.md is rendered; outputs land in docs/images/.
"""

from __future__ import annotations

import html
import re
import tempfile
from pathlib import Path

from .jsonio import load_json
from .readme import example_rows, render, short, word

TEMPLATES = Path("docs/templates")
IMAGES = Path("docs/images")
BLOCK_SVG = TEMPLATES / "mamba_block.svg"
SPECS = {  # name: (viewport width, viewport height, device scale factor)
    "architecture": (1600, 900, 1),
    "summary_x": (1600, 900, 1),
    "poster": (1400, 900, 2),
}
# Elements whose content spills out of their own box (e.g. a grid column taller than its row) or out of the page;
# body/html have overflow: hidden, so a plain scrollHeight check on the document would miss text drawn over the footer.
OVERFLOW_JS = """[...document.querySelectorAll('body, body *')]
  .filter(e => !(e instanceof SVGElement) || e.tagName === 'svg')
  .filter(e => getComputedStyle(e).display !== 'inline' && e.clientHeight > 0)
  .filter(e => e.scrollHeight > e.clientHeight + 10  // spill of a text line or more (glyph and badge overhang of a few px is fine)
               || e.getBoundingClientRect().bottom > innerHeight + 1 || e.getBoundingClientRect().right > innerWidth + 1)
  .map(e => e.tagName.toLowerCase() + (e.className && typeof e.className === 'string' ? '.' + e.className : ''))"""
EXAMPLE_POLE = "neuron:L37:N71:+"  # the H2b "first" neuron; rows chosen by readme.example_rows (prompt 0, seed 0)


def _html_text(text: str, target: str = "") -> str:
    """HTML-escape a prompt or continuation, show newlines as ⏎ and bold whole-word occurrences of `target`."""
    out = html.escape(text.strip()).replace("\n", " ⏎ ")
    return re.sub(rf"\b({re.escape(target)})\b", r"<b>\1</b>", out, flags=re.IGNORECASE) if target else out


def html_values(settings) -> dict[str, str]:
    """Values used only by the image templates: the fixed-rule example continuations, as HTML."""
    h2b = load_json(settings.results_path() / "h2b.json")
    rows = example_rows(h2b, EXAMPLE_POLE)
    target = word(h2b["results"][EXAMPLE_POLE])
    by = {r["condition"] if not r["condition"].startswith("random:") else "random": r for r in rows}
    vals = {f"ex_{c}": _html_text(r["text"], target) for c, r in by.items()}
    return vals | {"ex_prompt": _html_text(rows[0]["prompt"]), "ex_word": target, "ex_pole": short(EXAMPLE_POLE),
                   "ex_random_neuron": by["random"]["condition"].split(":")[1],
                   "ex_dose": f"{h2b['results'][EXAMPLE_POLE]['level']:g}×"}


def render_all(settings, vals: dict[str, str]) -> list[Path]:
    """Render every template in SPECS to docs/images/<name>.png and return the paths."""
    from playwright.sync_api import sync_playwright  # dev dependency; `uv run playwright install chromium` once

    page_vals = {k: html.escape(v, quote=False) for k, v in vals.items()} | html_values(settings)
    page_vals |= {"base_href": Path.cwd().resolve().as_uri() + "/",
                  "block_svg": render(BLOCK_SVG.read_text(encoding="utf-8"), page_vals, strict=False)}
    IMAGES.mkdir(parents=True, exist_ok=True)
    out = []
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch()
        for name, (width, height, scale) in SPECS.items():
            page_file = Path(tmp) / f"{name}.html"
            page_file.write_text(render((TEMPLATES / f"{name}.html").read_text(encoding="utf-8"), page_vals, strict=False),
                                 encoding="utf-8")
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale)
            page.goto(page_file.as_uri())
            page.wait_for_load_state("networkidle")  # embedded PNGs loaded
            if overflow := page.evaluate(OVERFLOW_JS):
                raise ValueError(f"{name}: content overflows its box ({overflow}); shorten the template")
            target = IMAGES / f"{name}.png"
            page.screenshot(path=str(target))
            page.close()
            out.append(target)
        browser.close()
    return out
