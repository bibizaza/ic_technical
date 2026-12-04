"""Technical section: the KAIROS S&P 500 gauge, read from the files the daily KAIROS job writes.

Read only. Nothing here runs or changes the KAIROS job or its rules (locked, spec 11e).
Inputs, in the Dropbox kairos/daily folder:
  kairos_us.json       series since 2025-01-02 (price, weight held, target), trades, track record
  signals_history.csv  one row per day: held, target, sigma21, dmas, rev_z, canary, trade
  (and the input history and the backtest from the KAIROS code itself: kairos_inputs.py, kairos_backtest.py)
  test/kairos_us.json  an earlier run (used only for the track record, see below)

The deck shows KAIROS as of the deck date:
- the series and the trades are cut at the deck date;
- the day's figures come from the signals_history.csv row of that date;
- the track record ("this year" return and worst fall) comes from the backtest cut at the deck date
  (kairos_backtest.py); without a backtest, from the newest kairos_us.json dated on or before the deck date.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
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


# The KAIROS code folder (the us-gauge worktree). Its own functions give the input history (kairos_inputs.py).
KAIROS_CODE = Path(os.environ.get("KAIROS_CODE_DIR", "/Users/larazanella/Desktop/GitHub/Projects/ic_technical-us-gauge"))


def _run_code(code_dir: Path, script: str, *args: str) -> dict:
    """Run one of the deck's read-only scripts in the KAIROS code folder, in a separate process."""
    env = {**os.environ, "PYTHONPATH": str(code_dir), "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, str(Path(__file__).with_name(script)), *args],
                       cwd=code_dir, env=env, capture_output=True, text=True, timeout=900)
    if r.returncode:
        raise RuntimeError((r.stderr.strip().splitlines() or ["no message"])[-1])
    return json.loads(r.stdout)


def _from_code(code_dir: Path, day: str, start: str) -> dict:
    """Input history computed by the KAIROS code's own functions (kairos_inputs.py)."""
    return _run_code(code_dir, "kairos_inputs.py", day, start)


def _backtest_code(code_dir: Path, end: str, day: str) -> dict:
    """Backtest series built by the KAIROS code's own main() (kairos_backtest.py)."""
    return _run_code(code_dir, "kairos_backtest.py", end, day)


PROOF_TOL = .001


def backtest(j: dict, day: str, code_dir: Optional[Path]) -> dict:
    """KAIROS vs S&P 500 since Feb 1999, cut at the deck date. Proof first: with the same end date as
    kairos_us.json, the full-window total return, Sharpe and worst fall of both series must equal the
    file's periods[0] within PROOF_TOL. Otherwise no chart: {"why": ...}."""
    if code_dir is None or not Path(code_dir).exists():
        return {"why": "no KAIROS code folder"}
    if not j.get("periods") or not j.get("asof"):
        return {"why": "kairos_us.json has no backtest periods"}
    try:
        b = _backtest_code(Path(code_dir), j["asof"], day)
    except Exception as e:  # noqa: BLE001 - shown as a note, the slide still builds
        return {"why": f"the KAIROS code failed: {type(e).__name__}: {e}"}
    ref, got = j["periods"][0], b["proof"]
    off = [k for k in ("core_total", "core_sharpe", "core_dd", "bh_total", "bh_sharpe", "bh_dd")
           if ref.get(k) is None or abs(got[k] - ref[k]) > PROOF_TOL]
    if got["end"] != j["asof"] or off:
        return {"why": f"proof failed against kairos_us.json of {j['asof']}: " + (", ".join(off) or f"ends {got['end']}")}
    if not b["dates"] or b["dates"][-1] != day:
        return {"why": f"the backtest ends on {b['dates'][-1] if b['dates'] else '-'}, not {day}"}
    clean = lambda q: {k: (None if isinstance(v, float) and v != v else v) for k, v in q.items()}
    return {"dates": b["dates"], "core": b["core"], "bh": b["bh"], "periods": [clean(q) for q in b["periods"]],
            "years": [clean(q) for q in b.get("years", [])], "windows": [clean(q) for q in b.get("windows", [])],
            "proof": {**got, "file": {k: ref[k] for k in got if k in ref}}}


def _same(h: dict, row: dict) -> bool:
    """The last point equals the KAIROS file of that day (csv: rev_z to 4 decimals, sigma21 to 5)."""
    tol = {"dmas": 1e-9, "rev_z": 6e-5, "sigma21": 6e-6}
    return all(h[f][-1] is not None and abs(h[f][-1] - _f(row[f])) <= t for f, t in tol.items())


def _inputs(j: dict, csv_path: Path, row: dict, code_dir: Optional[Path]) -> dict:
    """Daily history of the three inputs (DMAS, revisions z, 21-day volatility) up to the deck date.
    1. series in kairos_us.json, if the KAIROS job adds them (same names, aligned with "dates");
    2. else the KAIROS code's own functions on its stored inputs (kairos_inputs.py), kept only if the last
       point equals the signals_history.csv row of the deck date;
    3. else the signals_history.csv rows (only from 30 Nov 2026), with the reason in "why"."""
    day = row["date"]
    if all(k in j for k in ("dmas", "rev_z", "sigma21")):
        keep = [k for k, d in enumerate(j["dates"]) if d <= day]
        return {"src": "kairos_us.json", "dates": [j["dates"][k] for k in keep],
                **{f: [j[f][k] for k in keep] for f in ("dmas", "rev_z", "sigma21")}}
    why = "no KAIROS code folder"
    if code_dir is not None and Path(code_dir).exists():
        try:
            h = _from_code(Path(code_dir), day, j["dates"][0])
            if h["dates"] and h["dates"][-1] == day and _same(h, row):
                return {"src": "kairos code", "dates": h["dates"], **{f: h[f] for f in ("dmas", "rev_z", "sigma21")}}
            why = (f"the KAIROS code gives a different value on {day}" if h["dates"] and h["dates"][-1] == day
                   else f"the KAIROS code data ends on {h['dates'][-1] if h['dates'] else '-'}, not {day}")
        except Exception as e:  # noqa: BLE001 - shown as a note, the slide still builds
            why = f"the KAIROS code failed: {type(e).__name__}: {e}"
    rows = sorted((r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r.get("date") and r["date"] <= day),
                  key=lambda r: r["date"])
    return {"src": "signals_history.csv", "why": why, "dates": [r["date"] for r in rows],
            **{f: [_f(r[f]) for r in rows] for f in ("dmas", "rev_z", "sigma21")}}


def check_month(asof: str) -> str:
    """Month of the next cash check. KAIROS checks on the first trading day of each month (run_fast.states:
    the first S&P trading day of a new month sets the state; the KAIROS email says "the first trading day of
    the month"). The deck gives the month only: KAIROS has no holiday calendar for future days."""
    from datetime import date, timedelta
    return (date.fromisoformat(asof).replace(day=1) + timedelta(days=32)).strftime("%B")


def kairos(folder: Path, asof: str, code_dir: Optional[Path] = KAIROS_CODE) -> dict:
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
    bt = backtest(j, day, code_dir)
    out = {
        "asof": day, "json_asof": j.get("asof"),
        "dates": [j["dates"][k] for k in keep], "px": [j["px"][k] for k in keep],
        "w": [j["w"][k] for k in keep], "ma200": [j["ma200"][k] for k in keep] if "ma200" in j else None,
        "trades": [t for t in trades if t["trade"] <= day or t is new],
        "new": new,
        "now": {"held": held, "after": after, "target": _f(r["target"]), "target_raw": _f(r["target_raw"]),
                "sigma21": _f(r["sigma21"]), "dmas": _f(r["dmas"]), "rev_z": _f(r["rev_z"]),
                "canary": cv, "light": None if cv is None else "Green" if cv == 1 else "Amber" if cv == .5 else "Red"},
        "levels": trade_levels(after),
        "perf": None,                                     # set below: backtest this year, else the KAIROS file
        "inputs": _inputs(j, folder / "signals_history.csv", r, code_dir),
        "backtest": bt,
        "check_month": check_month(day),
        # early buy-back inputs exist only for the newest KAIROS run: shown with that run's date
        "latest": {"asof": j.get("asof"), **{k: j.get("now", {}).get(k) for k in ("vix", "fall_1y", "breadth_ratio")}},
        "periods": [{k: (None if isinstance(v, float) and v != v else v) for k, v in q.items()}   # NaN -> None
                    for q in j.get("periods", [])], "full_label": j.get("full_label"),
    }
    out["perf"] = perf_from_backtest(bt) or _perf(folder, day)
    cal = {w["window"]: w for w in bt.get("windows", [])}          # Calmar for the kairos_us.json periods
    for q in out["periods"]:
        w = cal.get(q.get("window"), {})
        q["core_calmar"], q["bh_calmar"] = w.get("core_calmar"), w.get("bh_calmar")
    return out


def perf_from_backtest(bt: dict) -> Optional[dict]:
    """Track record "this year" from the backtest cut at the deck date (its "This year" period), so the
    Track record panel and the Backtest view show the same numbers to the same day. Same definitions as
    the KAIROS file's perf (core_slide_data.main: cumulative return and worst fall since the first day of
    the year). None when there is no backtest: the KAIROS file's perf is used instead."""
    q = next((q for q in bt.get("periods", []) if q.get("key") == "This year"), None) if bt.get("dates") else None
    if q is None:
        return None
    return {"since": q["start"], "asof": q["end"], "ytd_model": q["core_total"], "ytd_spx": q["bh_total"],
            "dd_model": q["core_dd"], "dd_spx": q["bh_dd"], "file": "backtest"}
