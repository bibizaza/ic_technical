"""Build the HTML Technical Update (performance part) and its PDF.

    conda run -n ptf_opt python -m html_deck.build                 # last date before today
    conda run -n ptf_opt python -m html_deck.build --date 2026-11-25
    conda run -n ptf_opt python -m html_deck.build --no-pdf

Reads the same local files as the PowerPoint pipeline (master_prices.csv and
ic_file.xlsx in the Dropbox ic folder, or IC_DROPBOX_PATH). No Bloomberg call.
Writes <out>/IC_Technical_Performance_<date>.html and .pdf (default out: outputs/html_deck/).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_DROPBOX = "/Users/larazanella/Library/CloudStorage/Dropbox/Tools_In_Construction/ic"


def _png_data_uri(path: Path, px: int) -> str:
    """Small PNG data URI, so the file stays light and works offline."""
    from PIL import Image

    im = Image.open(path).convert("RGBA")
    im.thumbnail((px, px))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def _eu_flag() -> str:
    """EU flag (12 gold stars on blue). assets/flags has no eu.png."""
    import math
    star = []
    for k in range(10):
        a, r = math.pi / 2 + k * math.pi / 5, (1.0 if k % 2 == 0 else 0.382)
        star.append(f"{r * math.cos(a):.3f},{-r * math.sin(a):.3f}")
    pts = " ".join(star)
    stars = "".join(
        f'<polygon transform="translate({45 + 20 * math.cos(k * math.pi / 6):.2f},{30 + 20 * math.sin(k * math.pi / 6):.2f}) scale(3.3)" points="{pts}"/>'
        for k in range(12))
    # square view of the star ring, so it fills the round flag like the others
    return _svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="15 0 60 60"><rect width="90" height="60" fill="#003399"/>'
                    f'<g fill="#FFCC00">{stars}</g></svg>')


def _globe() -> str:
    """Globe for emerging markets / global ('un' in the credit config)."""
    # fills its square, so it is the same size as the round flags
    return _svg_uri('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#4f7bb5" stroke-width="1.4">'
                    '<rect width="24" height="24" fill="#e8eff8" stroke="none"/><circle cx="12" cy="12" r="8.6"/>'
                    '<ellipse cx="12" cy="12" rx="3.6" ry="8.6"/><path d="M3.4 12h17.2M5 7.6h14M5 16.4h14"/></svg>')


def _round_flag(path: Path, px: int = 96) -> str:
    """Flag cut to a square (the US keeps its blue corner), drawn round by the page.
    Upscaled with LANCZOS so the circle edge stays smooth."""
    from PIL import Image

    im = Image.open(path).convert("RGBA")
    w, h = im.size
    s = min(w, h)
    x0 = 0 if path.stem == "us" else (w - s) // 2
    im = im.crop((x0, (h - s) // 2, x0 + s, (h - s) // 2 + s)).resize((px, px), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _jpg_data_uri(path: Path, px: int) -> str:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail((px, px))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# commodity icons: a filled circle in the metal's colour with its chemical symbol (periodic-table style);
# energy: an oil drop or a gas flame. Same round size and light ring as the flags.
METALS = {  # key: (symbol, fill, text)
    "cm_au": ("Au", "#d6b04c", "#4a3a10"), "cm_ag": ("Ag", "#c9cdd1", "#343a40"),
    "cm_pt": ("Pt", "#cfdce5", "#34495a"), "cm_pd": ("Pd", "#8d959c", "#ffffff"),
    "cm_cu": ("Cu", "#c46f38", "#ffffff"), "cm_li": ("Li", "#b8b2d8", "#2f2a55"),
    "cm_co": ("Co", "#2f55a4", "#ffffff"), "cm_mn": ("Mn", "#a07a90", "#ffffff"),
    "cm_u": ("U", "#b8cc3a", "#2c3606"),
}
SVG_FONT = "Inter,Helvetica Neue,Helvetica,Arial,sans-serif"


def commodity_icons() -> dict:
    out = {}
    for k, (sym, fill, ink) in METALS.items():
        size = 30 if len(sym) == 1 else 26
        out[k] = _svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" fill="{fill}"/>'
                          f'<text x="32" y="33" text-anchor="middle" dominant-baseline="central" font-family="{SVG_FONT}" '
                          f'font-weight="700" font-size="{size}" fill="{ink}" letter-spacing="-0.5">{sym}</text></svg>')
    out["cm_oil"] = _svg_uri('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" fill="#343b42"/>'
                             '<path d="M32 14C32 14 20 29 20 38a12 12 0 0 0 24 0c0-9-12-24-12-24z" fill="#f4f1ea"/>'
                             '<path d="M26.5 39a5.5 5.5 0 0 0 5.5 5.5" stroke="#343b42" stroke-width="2.4" fill="none" stroke-linecap="round"/></svg>')
    out["cm_gas"] = _svg_uri('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" fill="#e2702e"/>'
                             '<path d="M33 12c1 8 11 12 11 25a12 12 0 0 1-24 0c0-6 3-9 5-12 0 4 2 6 4 7-1-8 2-15 4-20z" fill="#fff4e8"/>'
                             '<path d="M32 33c2 3 6 5 6 9a6 6 0 0 1-12 0c0-3 2-5 3-6 0 2 1 3 2 3 0-2 0-4 1-6z" fill="#f6a15f"/></svg>')
    return out


def group_icons() -> dict:
    """Small line icons next to the commodity group lines (gold, no circle): bolt, leaf, ingot."""
    st = 'fill="none" stroke="#97752c" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"'
    return {
        "g_energy": _svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" {st}><path d="M13 2 4.5 13.5H11L10 22l8.5-11.5H12z"/></svg>'),
        "g_green": _svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" {st}><path d="M5 19c0-8 5-14 15-15 0 10-6 15-13 15z"/><path d="M5 19 13 11"/></svg>'),
        "g_precious": _svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" {st}><path d="M7 8h10l4 9H3z"/><path d="M9.5 8 8 17M14.5 8 16 17"/></svg>'),
    }


def flag_keys() -> list:
    """Icons shown as round flags (the page adds the circle and a thin light border)."""
    return ["eu", "un"] + sorted(p.stem for p in (REPO / "assets/flags").glob("*.png")) + sorted(commodity_icons())


def icons() -> dict:
    """Country flags and crypto logos already in assets/, keyed like the perf configs."""
    out = {"eu": _eu_flag(), "un": _globe(), **commodity_icons(), **group_icons()}
    for p in sorted((REPO / "assets/flags").glob("*.png")):
        out[p.stem] = _round_flag(p)
    for p in sorted((REPO / "assets/crypto").glob("*")):
        if p.suffix.lower() in (".png", ".jpeg", ".jpg"):
            out[p.stem] = _png_data_uri(p, 48)
    return out


LONG_NAMES = HERE / "assets/long_names.json"


def add_long_names(data: dict) -> list:
    """Full official name per ticker, for the detail panel line, from assets/long_names.json
    (filled by hand, e.g. from Bloomberg's NAME field; no Bloomberg call here).
    Returns the names that have no full name yet (the panel shows the ticker only)."""
    raw = json.loads(LONG_NAMES.read_text(encoding="utf-8")) if LONG_NAMES.exists() else {}
    full = {t: v.strip() for t, v in raw.items() if not t.startswith("_") and isinstance(v, str) and v.strip()}
    missing = []
    for c in data["classes"]:
        for r in c["rows"]:
            if r["ticker"] in full:
                r["full"] = full[r["ticker"]]
            else:
                missing.append(f'{c["title"]}: {r["name"]} ({r["ticker"]})')
    return missing


def render_html(data: dict) -> str:
    chartjs = (REPO / "assets/chart.umd.min.js").read_text()
    data = {**data, "icons": icons(), "flags": flag_keys()}
    return ((HERE / "template.html").read_text()
            .replace("/*__DATA__*/", "const D=" + json.dumps(data, separators=(",", ":")) + ";")
            .replace("/*__CHARTJS__*/", chartjs)
            # crest from market-herculis, cut to its circle: fully transparent outside (no shadow ring)
            .replace("__CREST__", _png_data_uri(HERE / "assets/herculis_crest_clean.png", 256))
            # the marble used on market.herculis.ai and Delphi (market-herculis/web-codex/assets)
            .replace("__MARBLE__", _jpg_data_uri(HERE / "assets/herculis-marble-gold.jpg", 1400)))


# every visible name (weekly rankings) and every table cell (names and values) must show in full
NAME_CHECK_JS = """() => {
  const bad = [], rg = document.createRange();
  const fits = (el, txt) => { rg.selectNodeContents(el); const cs = getComputedStyle(el);
    const room = el.getBoundingClientRect().width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    if (el.offsetWidth && rg.getBoundingClientRect().width > room + 1)
      bad.push(el.closest('section').id + ': ' + txt.trim()); };
  document.querySelectorAll('.rr .n').forEach(n => fits(n, n.innerText));
  document.querySelectorAll('.pt tr.row:not(.stale) td').forEach(td => fits(td, td.innerText));  // names and values
  return bad; }"""


def check_names(html_path: Path, sizes=((1280, 720), (1440, 900)), extra_css: str = "") -> list:
    """Names that do not fit their column, at each size and in the PDF view. Empty = all fine."""
    from playwright.sync_api import sync_playwright

    bad = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        for w, h in sizes:
            pg = b.new_page(viewport={"width": w, "height": h})
            pg.goto(html_path.resolve().as_uri())
            if extra_css:
                pg.add_style_tag(content=extra_css)
                pg.evaluate("document.fonts.ready.then(()=>window.fitNames&&window.fitNames())")
            pg.wait_for_timeout(400)
            bad += [f"{w}x{h} {x}" for x in pg.evaluate(NAME_CHECK_JS)]
            pg.evaluate("document.body.classList.add('present'); window.dispatchEvent(new Event('resize'))")
            pg.wait_for_timeout(200)
            bad += [f"{w}x{h} full screen {x}" for x in pg.evaluate(NAME_CHECK_JS)]
            pg.close()
        pg = b.new_page(viewport={"width": 1280, "height": 800})
        pg.goto(html_path.resolve().as_uri())
        if extra_css:
            pg.add_style_tag(content=extra_css)
        pg.emulate_media(media="print")
        pg.evaluate("window.preparePrint && window.preparePrint()")
        pg.wait_for_timeout(400)
        bad += [f"PDF {x}" for x in pg.evaluate(NAME_CHECK_JS)]
        b.close()
    return bad


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    """Print the same HTML to PDF: one 1280x800 page per slide, plus the appendix."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1280, "height": 800})
        pg.goto(html_path.resolve().as_uri())
        pg.emulate_media(media="print")
        pg.evaluate("window.preparePrint && window.preparePrint()")
        pg.wait_for_timeout(800)
        pg.pdf(path=str(pdf_path), width="1280px", height="800px", print_background=True,
               margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
        b.close()


def default_asof(csv: Path, today: date | None = None) -> date:
    """Last price date before today. Today's row is skipped: during the day it holds
    intraday prices with blanks, and the pptx uses the previous close."""
    import pandas as pd

    today = today or date.today()
    d = pd.read_csv(csv, sep=";", header=0, skiprows=[1], usecols=[0]).iloc[:, 0]
    d = pd.to_datetime(d, format="%d/%m/%Y", errors="coerce").dropna()
    d = d[d.dt.date < today]
    if d.empty:
        raise ValueError(f"No price date before {today} in {csv}")
    return d.max().date()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="price date YYYY-MM-DD (default: last date before today in master_prices.csv)")
    ap.add_argument("--out", default=str(REPO / "outputs/html_deck"), help="output folder")
    ap.add_argument("--price-mode", default="Last Price", choices=["Last Price", "Last Close"])
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args(argv)

    from data_loader import create_temp_excel_from_csv
    from html_deck.perf_data import build_performance_data

    dropbox = Path(os.environ.get("IC_DROPBOX_PATH", DEFAULT_DROPBOX))
    csv, xlsx = dropbox / "master_prices.csv", dropbox / "ic_file.xlsx"
    asof = date.fromisoformat(a.date) if a.date else default_asof(csv)
    print(f"Price date {asof}" + ("" if a.date else " (last date before today; today's row is skipped)"))
    excel = create_temp_excel_from_csv(csv, xlsx, asof)
    try:
        data = build_performance_data(str(excel), a.price_mode)
    finally:
        Path(excel).unlink(missing_ok=True)

    no_full = add_long_names(data)
    if no_full:
        print(f"{len(no_full)} names have no full name in {LONG_NAMES.name} (panel shows the ticker only)")
    failed = [c["title"] for c in data["classes"] if c.get("error")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"IC_Technical_Performance_{data['asof'] or asof}"
    html_path = out / f"{stem}.html"
    html_path.write_text(render_html(data), encoding="utf-8")
    print(f"HTML  {html_path}  ({html_path.stat().st_size / 1e6:.1f} MB)")
    if not a.no_pdf:
        pdf_path = out / f"{stem}.pdf"
        render_pdf(html_path, pdf_path)
        print(f"PDF   {pdf_path}")
    cut = check_names(html_path)
    if cut:
        print("ERROR: these names do not fit their column (they would be cut):")
        for x in cut:
            print("   ", x)
        return 1
    print("Names: every name shows in full (1280x720, 1440x900, full screen, PDF)")
    if failed:
        print(f"WARNING: no data for {', '.join(failed)} (see the error above). The slide says so.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
