"""MIDAS gold gauge for the HTML deck. Read only: nothing here runs MIDAS or pulls data.

Source: the production gold history, midas_daily_history.csv. Since Dec 2026 the intern PC runs MIDAS
each weekday and writes it to Dropbox Tools_In_Construction/midas/outputs/ (gold_positioning
scripts/midas_pc_daily.py, docs/midas_pc_setup.md). The deck reads that copy; history_csv() says which file.
Live rule since 2026-11-04 (gold_positioning METHODOLOGY.md, docs/decision_zonly_live_2026_11_04.md):
LONG iff z <= 2.0, else CASH, binary 10/0 (column allocation_v2_pct; position says LONG/CASH).
Fair value, trend (MARS) and bubble (LPPLS) are context only: they do not change the position.

Track record: the MIDAS factsheet library (gold_positioning/scripts/_factsheet_lib.py), the only
place of the MIDAS return math (100% sleeve, daily, compound, log-return Sharpe, cost = bps x
|change in position|). It is loaded from its file, so its package name cannot clash with ours.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pandas as pd

Z_LIMIT = 2.0            # LONG iff z <= 2.0
COST_BPS = 10.0          # the factsheet's institutional convention
CHART_YEARS = 2          # this year and the year before
SINCE_YEAR = 2019        # factsheet track-record window
DEFAULT_ROOT = Path("/Users/larazanella/GitHub/Projects/gold_positioning")
HISTORY_IN_DROPBOX = Path("midas") / "outputs" / "midas_daily_history.csv"   # under Tools_In_Construction
# Client wording rule of the MIDAS factsheet (hard rule 6): never call 2019-2026 out-of-sample.
WINDOW_NOTE = "selected on 2019-2026 data; live out-of-sample since the 2026-04-10 freeze"


def _lib(root: Path):
    spec = importlib.util.spec_from_file_location("midas_factsheet_lib", root / "scripts" / "_factsheet_lib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _f(x, nd=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x) else round(float(x), nd)


def _stats(lib, g: pd.DataFrame) -> dict:
    out = {}
    for k, col in (("midas", "midas_net"), ("gold", "bh_net")):
        cum, sh, dd = lib.stats_log_sharpe(g[col])
        out[k] = {"total": _f(cum), "sharpe": _f(sh, 2), "dd": _f(dd)}
    out["start"], out["end"] = g["date"].iloc[0].strftime("%Y-%m-%d"), g["date"].iloc[-1].strftime("%Y-%m-%d")
    return out


def history_csv(root: Path, tools_dir: Path | None, env: str | None = None) -> Path:
    """The history file to read: MIDAS_HISTORY if set, else the PC's Dropbox copy, else the repo copy
    (the Mac's hand run, used until the Dropbox copy exists)."""
    if env:
        return Path(env)
    if tools_dir is not None and (tools_dir / HISTORY_IN_DROPBOX).exists():
        return tools_dir / HISTORY_IN_DROPBOX
    return root / "outputs" / "midas_daily_history.csv"


def midas_gold(root: Path, asof: str, csv: Path | None = None) -> dict:
    """Slide data, cut at the deck date. A row after the deck date is never used.
    root: gold_positioning (the factsheet library). csv: the history; default root/outputs."""
    csv = Path(csv) if csv is not None else root / "outputs" / "midas_daily_history.csv"
    h = pd.read_csv(csv, parse_dates=["date"]).sort_values("date")
    h = h[h["date"] <= pd.Timestamp(asof)].reset_index(drop=True)
    if h.empty:
        return {"error": f"no MIDAS gold row on or before {asof} in {csv}"}
    pos = (h["allocation_v2_pct"] > 0).astype(int)
    # the two live columns must agree; a gap would mean the history is not the z-only rule
    bad = int((pos != (h["position"] == "LONG").astype(int)).sum())
    if bad:
        return {"error": f"{bad} rows where position and allocation_v2_pct disagree in {csv}"}

    last = h.iloc[-1]
    ch = pos.diff().fillna(0) != 0
    trades = [{"date": d.strftime("%Y-%m-%d"), "to": "LONG" if p else "CASH"}
              for d, p in zip(h.loc[ch, "date"], pos[ch])]
    t0 = pd.Timestamp(year=last["date"].year - CHART_YEARS + 1, month=1, day=1)   # from 1 January, as the KAIROS chart
    c = h[h["date"] >= t0]

    lib = _lib(root)
    bt = lib.load_daily_backtest(csv, "gold_spot", "allocation_v2_pct", cost_bps=COST_BPS)
    bt = bt[bt["date"] <= pd.Timestamp(asof)]
    yr = int(last["date"].year)
    perf = {"this_year": _stats(lib, bt[bt["year"] == yr]),
            "since": _stats(lib, bt[bt["year"] >= SINCE_YEAR]),
            "since_year": SINCE_YEAR, "cost_bps": COST_BPS, "window_note": WINDOW_NOTE}
    # the rule fires on z; a sell needs z above the limit
    return {
        "asof": last["date"].strftime("%Y-%m-%d"),
        "deck_asof": asof,
        "stale_days": int((pd.Timestamp(asof) - last["date"]).days),
        "z_limit": Z_LIMIT,
        "dates": [d.strftime("%Y-%m-%d") for d in c["date"]],
        "px": [_f(v, 2) for v in c["gold_spot"]],
        "fv": [_f(v, 2) for v in c["fv_pca_ema21"]],
        "z": [_f(v, 3) for v in c["z_score"]],
        "pos": [int(v) for v in pos[c.index]],
        "trades": trades[-8:],
        "now": {
            "position": "LONG" if pos.iloc[-1] else "CASH",
            "alloc": _f(last["allocation_v2_pct"], 1),
            "spot": _f(last["gold_spot"], 2),
            "z": _f(last["z_score"], 3),
            "fv": _f(last["fv_pca"], 2),
            "dev": _f(last["deviation_pct"], 4),
            "fv_status": None if pd.isna(last["fv_status"]) else str(last["fv_status"]),
            "mars": _f(last["mars_score_ema"], 1),
            "mars_grade": None if pd.isna(last["mars_grade"]) else str(last["mars_grade"]),
            "trend": None if pd.isna(last["trend_quality"]) else str(last["trend_quality"]),
            "bubble": None if pd.isna(last["bubble_status"]) else str(last["bubble_status"]),
            "lppls_ci": _f(last["lppls_ci"], 2),
            "narrative": None if pd.isna(last["narrative"]) else str(last["narrative"]),
        },
        "perf": perf,
    }
