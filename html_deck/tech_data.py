"""Technical section of the HTML deck: "In a Nutshell" (DMAS, RSI, vs 50d, outlook).

Scores come from history.json, the file the pptx technical slides write each week
(pipeline/assemble.py). Nothing is recomputed here: the deck shows what the pptx stored.
Market caps use the same sources as the pptx nutshell slide (market_compass/technical_slide):
equities from the ic_file.xlsx "market_cap" sheet, precious metals as reserves x spot price.
Crypto market caps come only from the CoinMarketCap API in the pptx, so they show "—" here.

The Equity YTD slide needs no extra data: it uses the equity YTD lines of the
performance part (same rule as the pptx YTD Evolution chart).
"""
from __future__ import annotations

import contextlib
import io
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

# Rows in the order of the pptx nutshell slide. (label, history.json key(s), icon key, market cap key)
# Equity names are the deck's own names (same as the Performance pages).
GROUPS = [
    ("eq", "Equity", [
        ("S&P 500", ["S&P 500"], "us", "S&P 500"),
        ("CSI 300", ["CSI 300"], "cn", "CSI 300"),
        ("Nikkei 225", ["Nikkei 225"], "jp", "Nikkei 225"),
        ("TASI", ["TASI"], "sa", "TASI"),
        ("Sensex", ["Sensex"], "in", "Sensex"),
        ("Dax", ["Dax", "DAX"], "de", "DAX"),      # old key "Dax" until 17 Mar 2026, "DAX" after
        ("SMI", ["SMI"], "ch", "SMI"),
        ("Mexbol", ["MEXBOL"], "mx", "Mexbol"),
        ("Bovespa", ["IBOV"], "br", "IBOV"),
    ]),
    ("co", "Commodity", [
        ("Gold", ["Gold"], "cm_au", "Gold"),
        ("Silver", ["Silver"], "cm_ag", "Silver"),
        ("Platinum", ["Platinum"], "cm_pt", "Platinum"),
        ("Palladium", ["Palladium"], "cm_pd", "Palladium"),
        ("Oil (WTI)", ["Oil"], "cm_wti", "Oil (WTI)"),
        ("Copper", ["Copper"], "cm_cu", "Copper"),
    ]),
    ("cr", "Crypto", [
        ("Bitcoin", ["Bitcoin"], "btc", None),
        ("Ethereum", ["Ethereum"], "eth", None),
        ("Ripple", ["Ripple"], "xrp", None),
        ("Solana", ["Solana"], "sol", None),
        ("Binance", ["Binance"], "bnb", None),
    ]),
]

FIRST = "2026-02-10"   # first week of the weekly history (older "Dax" lines are daily tests)


def outlook(dmas: Optional[float]) -> Optional[str]:
    """Same bands as market_compass/technical_slide/data_prep.get_outlook."""
    if dmas is None:
        return None
    return ("Bullish" if dmas >= 70 else "Constructive" if dmas >= 55 else "Neutral" if dmas >= 45
            else "Cautious" if dmas >= 30 else "Bearish")


def merged(hist: dict, keys: list) -> list:
    """All entries of one name, by date. A later key wins on a shared date ("DAX" over "Dax");
    inside one key the last entry of a date wins."""
    by = {}
    for k in keys:
        for e in hist.get(k, []):
            if e.get("date"):
                by[e["date"]] = e
    return [by[d] for d in sorted(by)]


def weekly(entries: list, asof: str) -> list:
    """One entry per week (the last one of each Monday-to-Sunday week), from FIRST to asof."""
    out = {}
    for e in entries:
        d = e["date"]
        if FIRST <= d <= asof:
            out[date.fromisoformat(d).isocalendar()[:2]] = e
    return [out[k] for k in sorted(out)]


def _num(x):
    return None if x is None else (int(x) if float(x).is_integer() else round(float(x), 2))


def _caps(xlsx: Optional[str], excel: Optional[str]) -> dict:
    """Market caps as the pptx formats them ("58.49 T", "25.1 T"). Missing = not in the dict."""
    caps = {}
    with contextlib.redirect_stdout(io.StringIO()):   # the pptx helpers print a lot
        try:
            from market_compass.technical_slide.market_caps import get_equity_market_caps
            if xlsx:
                caps.update(get_equity_market_caps(xlsx))
        except Exception:  # noqa: BLE001 - the column then shows "—"
            pass
        try:
            from market_compass.technical_slide.commodity_data import calculate_all_commodity_market_caps
            from performance import equity_perf as eq
            if excel:
                df = eq._load_price_data(excel, ["GCA Comdty", "SIA Comdty", "XPT Comdty", "XPD Curncy"])
                caps.update(calculate_all_commodity_market_caps(df))
        except Exception:  # noqa: BLE001
            pass
    return {k: v for k, v in caps.items() if isinstance(v, str) and v.strip() not in ("", "—")}


def nutshell(history_path: Path, asof: str, xlsx: Optional[str] = None, excel: Optional[str] = None) -> dict:
    """This week's scores per name, the change since last week, and the weekly history."""
    hist = json.loads(Path(history_path).read_text(encoding="utf-8"))
    caps = _caps(xlsx, excel)
    groups, this_wk, prev_wk = [], None, None
    for key, title, rows in GROUPS:
        out = []
        for label, hkeys, icon, capkey in rows:
            w = weekly(merged(hist, hkeys), asof)
            if not w:
                out.append({"name": label, "icon": icon, "missing": True})
                continue
            cur = w[-1]
            # last week = the last entry at least 5 days before this one (as pipeline/assemble.py)
            cut = (date.fromisoformat(cur["date"]) - timedelta(days=5)).isoformat()
            prev = next((e for e in reversed(w) if e["date"] <= cut), None)
            this_wk, prev_wk = max(this_wk or "", cur["date"]), max(prev_wk or "", prev["date"] if prev else "")
            out.append({
                "name": label, "icon": icon, "date": cur["date"],
                "cap": caps.get(capkey) if capkey else None,
                "dmas": _num(cur.get("dmas")), "rsi": _num(cur.get("rsi")),
                "vs50": _num(cur.get("price_vs_50ma_pct")),
                "outlook": cur.get("rating") or outlook(cur.get("dmas")),
                "tech": _num(cur.get("technical_score")), "mom": _num(cur.get("momentum_score")),
                "prev": None if prev is None else {
                    "date": prev["date"], "dmas": _num(prev.get("dmas")), "rsi": _num(prev.get("rsi")),
                    "vs50": _num(prev.get("price_vs_50ma_pct")), "tech": _num(prev.get("technical_score")),
                    "mom": _num(prev.get("momentum_score")),
                    "outlook": prev.get("rating") or outlook(prev.get("dmas"))},
                "hist": [{"d": e["date"], "dmas": _num(e.get("dmas")), "tech": _num(e.get("technical_score")),
                          "mom": _num(e.get("momentum_score")),
                          "o": e.get("rating") or outlook(e.get("dmas"))} for e in w],
            })
        groups.append({"key": key, "title": title, "rows": out})
    return {"asof": this_wk, "prev": prev_wk or None, "groups": groups,
            "caps_note": "Crypto market caps come from the CoinMarketCap API in the pptx; not available offline."}
