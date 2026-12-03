"""Performance data for the HTML deck.

Every number comes from the same helpers the PowerPoint slides use
(performance/*_perf.py), so the HTML and the pptx show the same values.
This module only collects them into one JSON-ready dict.

Units: equities, FX, crypto, credit and commodities in percent; rates in basis points.
"""
from __future__ import annotations

import math
import os
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from utils import adjust_prices_for_mode

BASE = ["1W", "1M", "3M", "6M", "12M", "YTD"]          # from the pptx helpers
HORIZONS = ["1W", "MTD", "1M", "3M", "6M", "YTD", "12M", "3Y", "5Y"]
DAYS = {"1W": 7, "1M": 30, "3M": 90, "6M": 180, "12M": 365}


def extras(df: pd.DataFrame, ticker: str, bp: bool = False) -> dict:
    """MTD, 3Y and 5Y (not in the pptx). Same rules as the pptx 12M and YTD:
    current = last valid price; base = last valid price on or before the start.
    MTD base = last price of the previous month. 3Y / 5Y are cumulative, not
    annualised. None when the history is too short. bp=True: yield change in bp."""
    out = {"MTD": None, "3Y": None, "5Y": None}
    if ticker not in df.columns:
        return out
    v = df.loc[df[ticker].notna(), ["Date", ticker]]
    if v.empty:
        return out
    cur, today = v[ticker].iloc[-1], df["Date"].max()
    starts = {"MTD": pd.Timestamp(year=today.year, month=today.month, day=1) - pd.Timedelta(days=1),
              "3Y": today - pd.DateOffset(years=3), "5Y": today - pd.DateOffset(years=5)}
    for k, d in starts.items():
        past = v.loc[v["Date"] <= d, ticker]
        if past.empty or (not bp and past.iloc[-1] == 0):
            continue
        b = past.iloc[-1]
        out[k] = _num((cur - b) * 100.0 if bp else (cur - b) / b * 100.0)
    return out


# Gold (GCA) and silver (SIA) are dated futures that start in mid-2024 in the price
# file, so 3Y / 5Y have no base price. Older years come from spot prices saved locally in
# assets/metal_spot_history.csv (2016-2024, daily; not in git, see README). This is static
# history: no download. Without the file, 3Y / 5Y stay empty ("–").
LONG_HISTORY = {"GCA Comdty": "XAU", "SIA Comdty": "XAG"}
_HIST = None


def _spot_history() -> pd.DataFrame:
    global _HIST
    if _HIST is None:
        from pathlib import Path
        f = Path(__file__).resolve().parent / "assets" / "metal_spot_history.csv"
        _HIST = (pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index() if f.exists()
                 else pd.DataFrame(columns=list(LONG_HISTORY.values()), dtype=float))
    return _HIST


def splice_long(df: pd.DataFrame, ticker: str, r: dict) -> list:
    """Fill 3Y / 5Y when the ticker's own history is too short and a spot series exists.
    return = own return since its first price x spot return from the start date to that
    first price. Returns the horizons it filled (shown with a * in the deck)."""
    col = LONG_HISTORY.get(ticker)
    if not col or ticker not in df.columns:
        return []
    v = df.loc[df[ticker].notna(), ["Date", ticker]]
    if v.empty:
        return []
    h = _spot_history()[col].dropna()
    if h.empty:
        return []
    t1, p1, cur, today = v["Date"].iloc[0], v[ticker].iloc[0], v[ticker].iloc[-1], df["Date"].max()
    done = []
    for k, n in (("3Y", 3), ("5Y", 5)):
        if r.get(k) is not None:
            continue
        a, b = h[h.index <= today - pd.DateOffset(years=n)], h[h.index <= t1]
        if a.empty or b.empty or not p1:
            continue
        r[k] = _num((cur / p1 * b.iloc[-1] / a.iloc[-1] - 1) * 100.0)
        done.append(k)
    return done


def _num(x) -> Optional[float]:
    """float, or None for NaN / missing (JSON has no NaN)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, 4)


STALE_DAYS = 14  # no price change for longer than this = flagged in the deck


def _last_move(df: pd.DataFrame, ticker: str) -> Optional[str]:
    """Date of the last real price change. The price file is forward-filled, so a dead
    ticker keeps its last value: a flat line is the only sign it stopped updating."""
    if ticker not in df.columns:
        return None
    v = df.loc[df[ticker].notna(), ["Date", ticker]]
    if v.empty:
        return None
    ch = v.loc[v[ticker].diff() != 0, "Date"]
    return _d(ch.iloc[-1])


def stale_since(df: pd.DataFrame, ticker: str) -> Optional[str]:
    """Last change date when the price has been flat for more than STALE_DAYS."""
    d = _last_move(df, ticker)
    if d is None or df.empty:
        return None
    return d if (df["Date"].max() - pd.Timestamp(d)).days > STALE_DAYS else None


def _last(df: pd.DataFrame, ticker: str) -> Optional[float]:
    if ticker not in df.columns:
        return None
    s = df[ticker].dropna()
    return _num(s.iloc[-1]) if len(s) else None


def ytd_paths(df: pd.DataFrame, tickers: Dict[str, str], mode: str = "pct") -> dict:
    """Daily path since 1 January of the last data year, one series per name.

    Same rule as the YTD evolution slides: prices forward-filled by date, baseline =
    first valid price of the year. mode 'pct' = % change, 'bp' = yield change in bp.
    """
    if df.empty:
        return {"dates": [], "series": {}}
    last = df["Date"].max()
    yr = df[df["Date"] >= pd.Timestamp(year=last.year, month=1, day=1)].sort_values("Date")
    dates = [d.strftime("%Y-%m-%d") for d in yr["Date"]]
    series = {}
    for t, name in tickers.items():
        if t not in yr.columns:
            continue
        s = pd.to_numeric(yr[t], errors="coerce").ffill()
        i0 = s.first_valid_index()
        if i0 is None:
            continue
        b = s.loc[i0]
        if pd.isna(b) or (mode == "pct" and b == 0):
            continue
        vals = (s - b) * 100.0 if mode == "bp" else (s - b) / b * 100.0
        series[name] = [_num(round(v, 2)) if pd.notna(v) else None for v in vals]
    return {"dates": dates, "series": series}


def _table_rows(perf: pd.DataFrame, meta: Dict[str, dict], df: pd.DataFrame, bp: bool = False) -> List[dict]:
    """perf = a module's _build_returns_table output (index = ticker)."""
    rows = []
    for t, m in meta.items():
        r = {h: (_num(perf.loc[t, h]) if t in perf.index else None) for h in BASE}
        r.update(extras(df, t, bp))
        rows.append({"ticker": t, "level": _last(df, t), "r": r, "stale": stale_since(df, t), **m})
    return rows


# --------------------------------------------------------------------------- equities
def equities(excel_path: str, price_mode: str) -> dict:
    from performance import equity_perf as eq

    cfg = eq.FX_IMPACT_EUR_CONFIG  # the 9 indices, with name, flag and currency
    chf = eq.FX_IMPACT_CHF_CONFIG
    names = {t: c["name"] for t, c in cfg.items()}
    fx_pairs = sorted({c["fx_pair"] for c in list(cfg.values()) + list(chf.values()) if c["fx_pair"]})

    cols = set(pd.read_excel(excel_path, sheet_name="data_prices", nrows=0).columns)
    tickers = list(cfg) + [p for p in fx_pairs if p in cols]
    df = eq._load_price_data(excel_path, tickers)
    df, used = adjust_prices_for_mode(df, price_mode)

    perf = eq._build_returns_table(df, names)
    meta = {t: {"name": c["name"], "icon": c["flag"], "ccy": c["currency"]} for t, c in cfg.items()}
    rows = _table_rows(perf, meta, df)

    # Same returns for a EUR or CHF investor: index price / (EURxxx or CHFxxx).
    # YTD equals the FX impact slides: (p_end/p_start) * (fx_start/fx_end) - 1.
    ccy_view = {}
    for base, conf in (("EUR", cfg), ("CHF", chf)):
        conv = df[["Date"]].copy()
        for t, c in conf.items():
            p = c["fx_pair"]
            if p is None:
                conv[t] = df[t]
            elif p in df.columns:
                conv[t] = df[t] / df[p]
            else:
                conv[t] = float("nan")
        cperf = eq._build_returns_table(conv, names)
        ccy_view[base] = {t: {**{h: _num(cperf.loc[t, h]) for h in BASE}, **extras(conv, t)} for t in conf}

    paths = ytd_paths(df, {t: names[t] for t in eq.EQUITY_YTD_CONFIG if t in names})
    colors = {names[t]: c["color"] for t, c in eq.EQUITY_YTD_CONFIG.items() if t in names}
    return {"key": "eq", "title": "Equities", "unit": "%", "sort": True, "rows": rows,
            "ccy": ccy_view, "paths": paths, "colors": colors, "asof": _d(used)}


# --------------------------------------------------------------------------- FX
def fx(excel_path: str, price_mode: str) -> dict:
    from performance import fx_perf as m

    cfg = m.CURRENCY_CONFIG
    names = {c["ticker"]: c["name"] for c in cfg}
    df = m._load_price_data(excel_path, list(names))
    df, used = adjust_prices_for_mode(df, price_mode)
    perf = m._build_returns_table(df, names)
    meta = {c["ticker"]: {"name": c["name"], "icon": c["flag"]} for c in cfg}
    return {"key": "fx", "title": "Currencies", "unit": "%", "sort": True,
            "rows": _table_rows(perf, meta, df), "paths": ytd_paths(df, names), "asof": _d(used),
            "note": "A rise means the first currency gains (EUR/USD up = euro stronger)."}


# --------------------------------------------------------------------------- crypto
def crypto(excel_path: str, price_mode: str) -> dict:
    from performance import crypto_perf as m

    cfg = m.CRYPTO_CONFIG
    names = {c["ticker"]: c["name"] for c in cfg}
    ytd_cfg = m.CRYPTO_YTD_CONFIG
    cols = set(pd.read_excel(excel_path, sheet_name="data_prices", nrows=0).columns)
    extra = [t for t in ytd_cfg if t not in names and t in cols]
    df = m._load_price_data(excel_path, list(names) + extra)
    df, used = adjust_prices_for_mode(df, price_mode)
    perf = m._build_returns_table(df, names)
    meta = {c["ticker"]: {"name": c["name"], "icon": c["flag"]} for c in cfg}
    ytd_names = {t: c["name"] for t, c in ytd_cfg.items() if t in df.columns}
    return {"key": "cr", "title": "Crypto", "unit": "%", "sort": True,
            "rows": _table_rows(perf, meta, df),
            "paths": ytd_paths(df, {**names, **ytd_names}),
            "path_default": list(ytd_names.values()),
            "colors": {c["name"]: c["color"] for t, c in ytd_cfg.items() if t in df.columns},
            "asof": _d(used)}


# --------------------------------------------------------------------------- rates
def rates(excel_path: str, price_mode: str) -> dict:
    from performance import rates_perf as m

    meta, names = {}, {}
    for c in m.COUNTRY_CONFIG:
        for t, tenor in c["tickers"].items():
            short = {"United States": "US", "Eurozone": "Euro", "Switzerland": "Swiss",
                     "Japan": "Japan", "China": "China"}.get(c["name"], c["name"])
            names[t] = f"{short} {tenor}"
            meta[t] = {"name": names[t], "icon": c["flag"], "group": c["name"], "tenor": tenor}
    df = m._load_price_data(excel_path, list(names))
    df, used = adjust_prices_for_mode(df, price_mode)
    perf = m._build_returns_table(df, names)  # basis points
    ten_y = {t: names[t] for t in names if meta[t]["tenor"] == "10Y"}
    return {"key": "rt", "title": "Rates", "unit": "bp", "sort": False, "invert": True,
            "rows": _table_rows(perf, meta, df, bp=True), "paths": ytd_paths(df, names, mode="bp"),
            "path_default": list(ten_y.values()), "asof": _d(used),
            "note": "Change in government bond yield, in basis points (1 bp = 0.01%). Yields up = bond prices down, so up is red."}


# --------------------------------------------------------------------------- credit
def credit(excel_path: str, price_mode: str) -> dict:
    from performance import corp_bonds_perf as m

    cfg = m.CORP_BOND_CONFIG
    # the banner already says Credit: "US IG Corp" -> "US IG"
    short = {t: c["name"].removesuffix(" Corp") for t, c in cfg.items()}
    # full names for the weekly ranking and the detail panel title ("US – Inv. Grade");
    # the historical table sits under IG / HY group lines, so it shows the region only
    region = {"EM": "Emerging Markets", "US": "US", "EUR": "Euro", "CHF": "Swiss"}
    grade = {"IG": "Inv. Grade", "HY": "High Yield"}
    df = m._load_price_data(excel_path, list(cfg))
    df, used = adjust_prices_for_mode(df, price_mode)
    today = df["Date"].max()
    ytd_start = pd.Timestamp(year=today.year, month=1, day=1)
    rows = []
    for t, c in cfg.items():
        r = {h: None for h in BASE}
        if t in df.columns:
            r["1W"] = _num(m._compute_weekly_return(df, t) * 100)
            for h in ("1M", "3M", "6M", "12M"):
                r[h] = _num(m._compute_horizon_return(df, t, today, DAYS[h]) * 100)
            v = df.loc[df[t].notna()]  # same YTD rule as the credit historical slide
            s = v.loc[v["Date"] <= ytd_start, t]
            if len(s) and s.iloc[-1] and not v.empty:
                r["YTD"] = _num((v[t].iloc[-1] - s.iloc[-1]) / s.iloc[-1] * 100)
        r.update(extras(df, t))
        reg = region[short[t].split()[0]]
        rows.append({"ticker": t, "name": short[t], "label": f"{reg} – {grade[c['credit']]}", "region": reg,
                     "icon": c["flag"],
                     "group": "Investment grade" if c["credit"] == "IG" else "High yield",
                     "level": _last(df, t), "r": r, "stale": stale_since(df, t)})
    return {"key": "cb", "title": "Credit", "unit": "%", "sort": False, "rows": rows,
            "paths": ytd_paths(df, short), "asof": _d(used),
            "note": "Corporate bond total-return indices."}


# --------------------------------------------------------------------------- commodities
# round dot per commodity (colours in build.COMMODITY_DOTS)
COMMODITY_ICON = {
    "CL1 Comdty": "cm_wti", "CO1 Comdty": "cm_brent", "TTFG1MON OECM Index": "cm_gas",
    "UXA1 Comdty": "cm_u", "LMY1 Comdty": "cm_li", "IMR1 Comdty": "cm_mn", "IMRU5 Comdty": "cm_mn",
    "LP1 Comdty": "cm_cu", "CVT1 Comdty": "cm_co", "GCA Comdty": "cm_au", "SIA Comdty": "cm_ag",
    "XPT Comdty": "cm_pt", "XPD Curncy": "cm_pd",
}

# Manganese: the pptx ticker IMRU5 Comdty is the Sep 2025 contract, expired (so stale). The deck uses
# the live 1st generic of the same family, IMR1 Comdty (Zhengzhou silicon manganese, ZCE, CNY),
# from a hand export in the data folder (no Bloomberg call here). Missing file = keep IMRU5.
IMR1_XLSX = os.environ.get(
    "IC_IMR1_XLSX",
    "/Users/larazanella/Library/CloudStorage/Dropbox/Tools_In_Construction/data/bloomberg_manual/2026-12-03_manganese_IMR1.xlsx")
SUBSTITUTE = {"IMRU5 Comdty": "IMR1 Comdty"}


def _add_substitutes(df: pd.DataFrame) -> Dict[str, str]:
    """Add the IMR1 column to df (value on or before each date, never after: no look-ahead).
    Returns {old ticker: new ticker} for the substitutes that were added."""
    done = {}
    path = Path(IMR1_XLSX)
    if not path.exists():
        print(f"WARNING: {path} not found; Manganese stays on the expired IMRU5 Comdty")
        return done
    s = pd.read_excel(path, sheet_name="IMR1 Comdty")[["Date", "IMR1 Comdty"]]
    s["Date"] = pd.to_datetime(s["Date"])
    s = s.dropna().sort_values("Date")
    m = pd.merge_asof(df[["Date"]], s, on="Date", direction="backward")
    df["IMR1 Comdty"] = m["IMR1 Comdty"].astype(float).values
    done["IMRU5 Comdty"] = "IMR1 Comdty"
    return done


def commodities(excel_path: str, price_mode: str) -> dict:
    from performance import commodity_perf as m

    meta, names = {}, {}
    for cat in m.COMMODITY_CATEGORIES:
        for it in cat["items"]:
            names[it["ticker"]] = it["name"]
            meta[it["ticker"]] = {"name": it["name"], "group": cat["name"], "icon": COMMODITY_ICON.get(it["ticker"])}
    ytd_cfg = m.COMMODITY_YTD_CONFIG
    df = m._load_price_data(excel_path, list(names))
    for old, new in _add_substitutes(df).items():  # same order, new ticker
        names = {(new if t == old else t): v for t, v in names.items()}
        meta = {(new if t == old else t): ({**v, "replaces": old} if t == old else v) for t, v in meta.items()}
    df, used = adjust_prices_for_mode(df, price_mode)
    today = df["Date"].max()
    ys = df[df["Date"] >= pd.Timestamp(year=today.year, month=1, day=1)]
    rows = []
    for t, mt in meta.items():
        r = {h: _num(m._compute_horizon_returns(df, t, today, DAYS[h])) for h in DAYS}
        s = ys[t].dropna() if t in ys.columns else pd.Series(dtype=float)
        # same YTD rule as the commodity historical slide: first price of the year
        r["YTD"] = _num((s.iloc[-1] / s.iloc[0] - 1) * 100) if len(ys) >= 2 and len(s) else None
        r.update(extras(df, t))
        row = {"ticker": t, "level": _last(df, t), "r": r, "stale": stale_since(df, t), **mt}
        sp = splice_long(df, t, r)
        if sp:
            row["spliced"] = sp
        rows.append(row)
    foot = None
    if any(r.get("spliced") for r in rows):
        foot = ("* Gold and silver 3Y / 5Y: the Bloomberg futures history starts in mid-2024. "
                "Older years use spot gold and silver.")
    return {"key": "co", "foot": foot, "title": "Commodities", "unit": "%", "sort": False, "rows": rows,
            "note": "Energy, green transition and precious metals.",
            "paths": ytd_paths(df, names),
            "path_default": [c["name"] for t, c in ytd_cfg.items() if SUBSTITUTE.get(t, t) in names or t in names],
            "colors": {c["name"]: c["color"] for c in ytd_cfg.values()}, "asof": _d(used)}


def _d(ts) -> Optional[str]:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


# Same order as the pptx: Equity, Rates, Credit, Commodities, Currency, Crypto.
BUILDERS = [equities, rates, credit, commodities, fx, crypto]


def build_performance_data(excel_path: str, price_mode: str = "Last Price") -> dict:
    """All six asset classes. A class that fails is kept with its error, so the deck
    shows the gap instead of hiding it."""
    classes = []
    for b in BUILDERS:
        try:
            classes.append(b(str(excel_path), price_mode))
        except Exception as e:  # noqa: BLE001 - surface, do not hide
            traceback.print_exc()
            classes.append({"key": b.__name__, "title": b.__name__.title(), "error": f"{type(e).__name__}: {e}",
                            "rows": [], "paths": {"dates": [], "series": {}}})
    asof = max((c.get("asof") or "" for c in classes), default="") or None
    return {"asof": asof, "price_mode": price_mode, "horizons": HORIZONS, "classes": classes}
