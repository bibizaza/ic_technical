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


# commodity icons: a plain round dot in the commodity's colour (nothing written inside),
# same round size and light ring as the flags. WTI and Brent get different dark tones.
COMMODITY_DOTS = {
    "cm_au": "#d6b04c", "cm_ag": "#c9cdd1", "cm_pt": "#cfdce5", "cm_pd": "#8d959c",
    "cm_cu": "#c46f38", "cm_co": "#2f55a4", "cm_li": "#b8a9dc", "cm_mn": "#a07a90",
    "cm_u": "#b8cc3a", "cm_wti": "#23272b", "cm_brent": "#5b3a26", "cm_gas": "#e0552b",
}


def commodity_icons() -> dict:
    return {k: _svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" fill="{c}"/></svg>')
            for k, c in COMMODITY_DOTS.items()}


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
  // a table that must fit its card in full (Technical: In a Nutshell)
  document.querySelectorAll('.fitbox').forEach(b => { if (b.offsetHeight && b.scrollHeight > b.clientHeight + 1)
    bad.push(b.closest('section').id + ': table taller than its card'); });
  // KAIROS cards: all text inside the card (no hidden overflow), and no text cut on one line
  document.querySelectorAll('#tx_kairos .gl, #ap_kairos .card').forEach(c => { if (c.offsetHeight && (c.scrollHeight > c.clientHeight + 1 || c.scrollWidth > c.clientWidth + 1))
    bad.push(c.closest('section').id + ': text does not fit a card: ' + c.innerText.trim().slice(0, 40)); });
  // line-end labels (Technical: Equity YTD): inside their column, never on top of each other
  document.querySelectorAll('.ylabs').forEach(box => { if (!box.offsetHeight) return;
    const id = box.closest('section').id, br = box.getBoundingClientRect();
    const L = [...box.querySelectorAll('.ylab')].map(e => ({t: e.innerText, r: e.getBoundingClientRect()})).sort((a, b) => a.r.top - b.r.top);
    L.forEach((x, k) => {
      if (x.r.right > br.right + 1 || x.r.top < br.top - 1 || x.r.bottom > br.bottom + 1) bad.push(id + ': label outside its column: ' + x.t);
      if (k && x.r.top < L[k - 1].r.bottom - 0.5) bad.push(id + ': labels overlap: ' + L[k - 1].t + ' / ' + x.t); }); });
  return bad; }"""


# KAIROS panels (they open on a click): open each one and check that no text runs out of its table cell
# (it would overlap the next column) and that nothing is wider than the panel.
PANEL_CHECK_JS = """() => {
  if (typeof openK !== 'function' || !document.querySelector('#tx_kairos')) return [];
  const bad = [], rg = document.createRange();
  for (const k of ['trade', 'perf', 'dmas', 'rev', 'vol', 'chart', 'bt']) {
    openK(k);
    const box = document.querySelector('#dbody');
    box.querySelectorAll('td, th').forEach(el => { rg.selectNodeContents(el); const cs = getComputedStyle(el);
      const room = el.getBoundingClientRect().width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
      if (el.offsetWidth && rg.getBoundingClientRect().width > room + 1)
        bad.push('KAIROS panel ' + k + ': text runs out of its cell: ' + el.innerText.trim().slice(0, 40)); });
    box.querySelectorAll('.dt, .kx').forEach(c => { if (c.scrollWidth > c.clientWidth + 1)
      bad.push('KAIROS panel ' + k + ': text wider than the panel'); });
  }
  document.body.classList.remove('open');
  return bad; }"""

def check_names(html_path: Path, sizes=((1280, 720), (1440, 900)), extra_css: str = "") -> list:
    """Names that do not fit their column, at each size and in the PDF view. Empty = all fine."""
    from playwright.sync_api import sync_playwright

    bad, errs = [], []
    with sync_playwright() as p:
        b = p.chromium.launch()
        for w, h in sizes:
            pg = b.new_page(viewport={"width": w, "height": h})
            pg.on("pageerror", lambda e: errs.append(f"script error: {e}"))
            pg.goto(html_path.resolve().as_uri())
            if not pg.evaluate("document.querySelectorAll('.slide').length"):
                errs.append("the page shows no slide")
            if extra_css:
                pg.add_style_tag(content=extra_css)
                pg.evaluate("document.fonts.ready.then(()=>window.fitNames&&window.fitNames())")
            pg.wait_for_timeout(400)
            bad += [f"{w}x{h} {x}" for x in pg.evaluate(NAME_CHECK_JS)]
            bad += [f"{w}x{h} {x}" for x in pg.evaluate(PANEL_CHECK_JS)]
            pg.evaluate("document.body.classList.add('present'); window.dispatchEvent(new Event('resize'))")
            pg.wait_for_timeout(200)
            bad += [f"{w}x{h} full screen {x}" for x in pg.evaluate(NAME_CHECK_JS)]
            bad += [f"{w}x{h} full screen {x}" for x in pg.evaluate(PANEL_CHECK_JS)]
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
    return sorted(set(errs)) + bad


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


def technical(history: Path, asof: str, xlsx: Path, excel) -> dict:
    """The Technical section data (history.json scores). A failure is shown on the slide, not hidden."""
    from html_deck.tech_data import nutshell

    if not history.exists():
        return {"error": f"{history.name} not found in {history.parent}"}
    try:
        return nutshell(history, asof, str(xlsx), str(excel))
    except Exception as e:  # noqa: BLE001 - surface, do not hide
        return {"error": f"{type(e).__name__}: {e}"}


def kairos_gauge(folder: Path, asof: str) -> dict:
    """The KAIROS slide data (read only from the KAIROS daily files). A failure shows on the slide."""
    from html_deck.kairos_data import kairos

    if not (folder / "kairos_us.json").exists():
        return {"error": f"kairos_us.json not found in {folder}"}
    try:
        return kairos(folder, asof)
    except Exception as e:  # noqa: BLE001 - surface, do not hide
        return {"error": f"{type(e).__name__}: {e}"}


def midas_gauge(root: Path, asof: str, csv: Path | None = None) -> dict:
    """The MIDAS gold slide data (read only: the history csv, default root/outputs, and the factsheet
    library in root/scripts). A failure shows on the slide."""
    from html_deck.midas_data import midas_gold

    csv = csv or root / "outputs" / "midas_daily_history.csv"
    if not csv.exists():
        return {"error": f"MIDAS history not found: {csv}"}
    try:
        return midas_gold(root, asof, csv)
    except Exception as e:  # noqa: BLE001 - surface, do not hide
        return {"error": f"{type(e).__name__}: {e}"}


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
        data["tech"] = technical(dropbox / "history.json", data["asof"] or asof.isoformat(), xlsx, excel)
        data["kairos"] = kairos_gauge(Path(os.environ.get("KAIROS_DIR", dropbox.parent / "kairos/daily")),
                                      data["asof"] or asof.isoformat())
        from html_deck.midas_data import DEFAULT_ROOT, history_csv
        midas_root = Path(os.environ.get("MIDAS_DIR", DEFAULT_ROOT))
        midas_csv = history_csv(midas_root, dropbox.parent, os.environ.get("MIDAS_HISTORY"))
        print(f"MIDAS gold history: {midas_csv}")
        data["midas"] = midas_gauge(midas_root, data["asof"] or asof.isoformat(), midas_csv)
    finally:
        Path(excel).unlink(missing_ok=True)

    no_full = add_long_names(data)
    if no_full:
        print(f"{len(no_full)} names have no full name in {LONG_NAMES.name} (panel shows the ticker only)")
    failed = [c["title"] for c in data["classes"] if c.get("error")]
    if data["kairos"].get("error"):
        failed.append("KAIROS")
        print(f"ERROR KAIROS: {data['kairos']['error']}")
    elif data["kairos"]["asof"] != (data["asof"] or asof.isoformat()):
        print(f"WARNING: KAIROS has no signal on {data['asof']}; the slide shows {data['kairos']['asof']}")
    if data["midas"].get("error"):
        failed.append("MIDAS")
        print(f"ERROR MIDAS: {data['midas']['error']}")
    elif data["midas"]["stale_days"] > 3:
        print(f"WARNING: MIDAS gold data ends {data['midas']['asof']}, {data['midas']['stale_days']} days before the deck date; "
              "the slide says so. Run the MIDAS daily job to update it.")
    if not data["kairos"].get("error"):
        I = data["kairos"]["inputs"]
        print(f"KAIROS inputs: {len(I['dates'])} days from {I['src']}" + (f" ({I['why']})" if I.get("why") else ""))
        B = data["kairos"]["backtest"]
        if B.get("why"):
            print(f"WARNING: no KAIROS backtest chart: {B['why']}")
        else:
            P = B["proof"]
            print(f"KAIROS backtest: {len(B['dates'])} days {B['dates'][0]} to {B['dates'][-1]}; proof vs kairos_us.json of {P['end']}: "
                  f"KAIROS {P['core_total']:+.3f} (file {P['file']['core_total']:+.3f}), S&P 500 {P['bh_total']:+.3f} (file {P['file']['bh_total']:+.3f})")
    if data["tech"].get("error"):
        failed.append("Technical")
        print(f"ERROR Technical: {data['tech']['error']}")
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
        print("ERROR: these names, tables or labels do not fit (they would be cut or overlap):")
        for x in cut:
            print("   ", x)
        return 1
    print("Names: every name shows in full; the nutshell table fits; YTD labels do not overlap; KAIROS text fits, panels included (1280x720, 1440x900, full screen, PDF)")
    if failed:
        print(f"WARNING: no data for {', '.join(failed)} (see the error above). The slide says so.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
