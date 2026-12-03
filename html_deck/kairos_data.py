"""Technical section: the KAIROS S&P 500 gauge, read from the files the daily KAIROS job writes.

Read only. Nothing here runs or changes the KAIROS job or its rules (locked, spec 11e).
Inputs, in the Dropbox kairos/daily folder:
  kairos_us.json       series since 2025-01-02 (price, weight held, target), trades, track record
  signals_history.csv  one row per day: held, target, sigma21, dmas, rev_z, canary, trade
  test/kairos_us.json  an earlier run (used only for the track record, see below)

The deck shows KAIROS as of the deck date:
- the series and the trades are cut at the deck date;
- the day's figures come from the signals_history.csv row of that date;
- the track record ("this year" return and worst fall) is not in the csv: it comes from the newest
  kairos_us.json whose date is on or before the deck date, and the slide names that date.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional


# ---- copied from research/us_gauge/kairos_email.py (build_email, "What would make us trade"),
# branch of ic_technical-us-gauge. Same formulas, nothing new: size = 15% / volatility in 5-point
# steps; a trade needs a 10-point move, so the next sizes are held - 10 and held + 10 points.
def trade_levels(held: float) -> dict:
    """Volatility levels that move the size by 10 points from `held` (None when out of range)."""
    out = {"cut_to": None, "cut_above": None, "raise_to": None, "raise_below": None}
    if held > 0:
        if held - .10 >= .05:
            out["cut_to"], out["cut_above"] = round(held - .10, 4), .15 / (held - .075)
        if held + .10 <= 1.0001:
            out["raise_to"], out["raise_below"] = round(held + .10, 4), .15 / (held + .075)
    return out


def _f(x) -> Optional[float]:
    try:
        return None if x in ("", None) else float(x)
    except ValueError:
        return None


def _row(csv_path: Path, asof: str) -> dict:
    """The signals_history.csv row of the deck date (or the last one before it)."""
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r.get("date") and r["date"] <= asof]
    if not rows:
        raise ValueError(f"no KAIROS signal on or before {asof} in {csv_path.name}")
    return max(rows, key=lambda r: r["date"])


def _perf(folder: Path, asof: str) -> Optional[dict]:
    """Track record from the newest kairos_us.json dated on or before the deck date."""
    best = None
    for p in (folder / "kairos_us.json", folder / "test/kairos_us.json"):
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            if j.get("perf") and j.get("asof", "") <= asof and (best is None or j["asof"] > best["asof"]):
                best = {**j["perf"], "asof": j["asof"], "file": str(p.relative_to(folder))}
    return best


def _inputs(j: dict, csv_path: Path, day: str) -> dict:
    """Daily history of the three inputs (DMAS, revisions z, 21-day volatility) up to the deck date.
    kairos_us.json has no such series today; if the KAIROS job adds them (same names, aligned with
    "dates"), they are used. Otherwise only the signals_history.csv rows exist (from 30 Nov 2026)."""
    if all(k in j for k in ("dmas", "rev_z", "sigma21")):
        keep = [k for k, d in enumerate(j["dates"]) if d <= day]
        return {"src": "kairos_us.json", "dates": [j["dates"][k] for k in keep],
                **{f: [j[f][k] for k in keep] for f in ("dmas", "rev_z", "sigma21")}}
    rows = sorted((r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r.get("date") and r["date"] <= day),
                  key=lambda r: r["date"])
    return {"src": "signals_history.csv", "dates": [r["date"] for r in rows],
            **{f: [_f(r[f]) for r in rows] for f in ("dmas", "rev_z", "sigma21")}}


def next_month_day(asof: str) -> str:
    """First weekday of the next month (the cash check day). Copied from build_core_slide.py (v7 slide)."""
    from datetime import date, timedelta
    first = (date.fromisoformat(asof).replace(day=1) + timedelta(days=32)).replace(day=1)
    while first.weekday() > 4:
        first += timedelta(days=1)
    return first.isoformat()


def kairos(folder: Path, asof: str) -> dict:
    folder = Path(folder)
    j = json.loads((folder / "kairos_us.json").read_text(encoding="utf-8"))
    r = _row(folder / "signals_history.csv", asof)
    day = r["date"]
    keep = [k for k, d in enumerate(j["dates"]) if d <= day]
    held = _f(r["held"])
    trades = [t for t in j.get("trades", []) if t["signal"] <= day]
    new = trades[-1] if trades and trades[-1]["signal"] == day else None
    after = new["to"] if new else held                    # the weight held after the day's trade
    cv = _f(r.get("canary"))
    return {
        "asof": day, "json_asof": j.get("asof"),
        "dates": [j["dates"][k] for k in keep], "px": [j["px"][k] for k in keep],
        "w": [j["w"][k] for k in keep], "ma200": [j["ma200"][k] for k in keep] if "ma200" in j else None,
        "trades": [t for t in trades if t["trade"] <= day or t is new],
        "new": new,
        "now": {"held": held, "after": after, "target": _f(r["target"]), "target_raw": _f(r["target_raw"]),
                "sigma21": _f(r["sigma21"]), "dmas": _f(r["dmas"]), "rev_z": _f(r["rev_z"]),
                "canary": cv, "light": None if cv is None else "Green" if cv == 1 else "Amber" if cv == .5 else "Red"},
        "levels": trade_levels(after),
        "perf": _perf(folder, day),
        "inputs": _inputs(j, folder / "signals_history.csv", day),
        "cash_day": next_month_day(day),
        # early buy-back inputs exist only for the newest KAIROS run: shown with that run's date
        "latest": {"asof": j.get("asof"), **{k: j.get("now", {}).get(k) for k in ("vix", "fall_1y", "breadth_ratio")}},
        "periods": [{k: (None if isinstance(v, float) and v != v else v) for k, v in q.items()}   # NaN -> None
                    for q in j.get("periods", [])], "full_label": j.get("full_label"),
    }
