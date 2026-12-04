"""KAIROS backtest (KAIROS vs S&P 500 with dividends, daily since 1999-02-01), from the KAIROS code itself.

Run by kairos_data.py in a separate process, with the KAIROS code folder (the us-gauge worktree) as the
working folder and on PYTHONPATH:   python kairos_backtest.py <end date> <deck date>
Prints one JSON object on stdout.

Read only, nothing copied from the KAIROS logic. It does not run the KAIROS job (no email, no history row):
- the data is the daily run's data: stored history plus the new days of the HTEI master file, joined in
  memory by daily.load_tails(daily.read_master()); every series is cut at <end date>;
- core_slide_data.main(json_path=<temp file>, research=False) builds the backtest. Its stats() is wrapped
  to record each series it gets. The last per-period loop of main() calls stats() twice per window, CORE
  then S&P 500, full window first: those two series are the backtest. The temp file is deleted.
Proof: stats() of the recorded full series must give main()'s own periods[0] (total, Sharpe, worst fall).
The deck checks them against kairos_us.json of the same end date (kairos_data.backtest).
The series are then cut at <deck date>; returns are causal, so the cut equals a run on that date.
Period figures use the KAIROS stats() and main()'s "return a year" expression. Sharpe is always stats():
return above cash (T-bills, then BIL) over volatility. Calmar = return a year / |worst fall| (for a calendar
year or a period of one year or less: its return / |worst fall|); None when the worst fall is 0.
"windows" adds Calmar to main()'s own periods (the kairos_us.json table): same series, same end date.
"""
import contextlib
import json
import os
import sys
import tempfile

import pandas as pd


def calmar(total, nd, dd):
    """Calmar of a period of nd trading days: return a year / |worst fall|. Over more than 250 days the return a
    year is main()'s expression; for about one year (225-250 days: a calendar year, this year) it is the return
    itself; shorter periods (a fall, a rebound) have none. None also when there was no fall."""
    if nd > 250:
        r = (1 + total) ** (252 / nd) - 1
    elif nd >= 225:
        r = total
    else:
        return None
    return None if dd is None or pd.isna(dd) or dd == 0 or pd.isna(r) else r / abs(dd)


def main(end: str, deck: str) -> dict:
    with contextlib.redirect_stdout(sys.stderr):          # keep stdout for the JSON only
        from research.us_gauge import core_slide_data as C
        from research.us_gauge import daily
        from research.us_gauge import data as DATA

        _, problems = daily.load_tails(daily.read_master())
        e = pd.Timestamp(end)
        raw = DATA.load
        cut = lambda name, refresh=False: raw(name, refresh=refresh).loc[:e]
        DATA.load = cut                                     # load_inputs() reads data.load
        C.load = cut                                        # core_slide_data's own import (AGG, EEM)
        calls, stats = [], C.stats

        def rec(r, cash):
            calls.append((r, cash))
            return stats(r, cash)
        C.stats = rec
        fd, tmp = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            out = C.main(json_path=tmp, research=False)
        finally:
            os.unlink(tmp)
        n = len(out["periods"])
        (core, cash), (bh, _) = calls[-2 * n], calls[-2 * n + 1]
        t_c, s_c, d_c = stats(core, cash)
        t_b, s_b, d_b = stats(bh, cash)
        own = out["periods"][0]
        assert abs(t_c - own["core_total"]) < 1e-12 and abs(t_b - own["bh_total"]) < 1e-12, "not the full-window series"
        windows = []                                       # main()'s own windows, end date of kairos_us.json
        for k, q in enumerate(out["periods"]):
            row = {"window": q["window"]}
            for nm, (x, c) in (("core", calls[-2 * n + 2 * k]), ("bh", calls[-2 * n + 2 * k + 1])):
                t_, _, d_ = stats(x, c)
                nd = len(x)
                row[f"{nm}_calmar"] = calmar(t_, nd, d_)
            windows.append(row)

        d = pd.Timestamp(deck)
        core, bh, cash = core.loc[:d], bh.loc[:d], cash.loc[:d]
        yr = core.index[core.index.year == core.index[-1].year][0]
        wins = [("Full", f"Full {core.index[0]:%Y}–{core.index[-1]:%Y}", None, None),
                ("First half", "First half 1999–2012", None, "2012-12-31"),
                ("Second half", f"Second half 2013–{core.index[-1]:%Y}", "2013-01-01", None),
                ("This year", f"This year {core.index[-1]:%Y}", yr, None)]
        per = []
        for key, label, a, b in wins:
            row = {"key": key, "label": label, "start": str(core.loc[a:b].index[0].date()), "end": str(core.loc[a:b].index[-1].date())}
            for nm, x in (("core", core), ("bh", bh)):
                t_, s_, d_ = stats(x.loc[a:b], cash)
                nd = len(x.loc[a:b])
                row.update({f"{nm}_total": t_, f"{nm}_cagr": (1 + t_) ** (252 / nd) - 1 if nd > 250 else None,   # as in main()
                            f"{nm}_sharpe": None if pd.isna(s_) else s_, f"{nm}_dd": d_})
            nd = len(core.loc[a:b])
            row["core_calmar"], row["bh_calmar"] = calmar(row["core_total"], nd, row["core_dd"]), calmar(row["bh_total"], nd, row["bh_dd"])
            per.append(row)
        years = []                                         # calendar years (1999 from 1 Feb, this year to the deck date)
        for y in sorted(set(core.index.year)):
            a, b = f"{y}-01-01", f"{y}-12-31"
            row = {"year": int(y), "start": str(core.loc[a:b].index[0].date()), "end": str(core.loc[a:b].index[-1].date())}
            for nm, x in (("core", core), ("bh", bh)):
                t_, s_, d_ = stats(x.loc[a:b], cash)
                ex = x.loc[a:b] - cash.reindex(x.loc[a:b].index)
                row[f"{nm}_all_cash"] = bool((ex.abs() < 1e-15).all())   # no return above cash all year: Sharpe 0/0
                row.update({f"{nm}_total": t_, f"{nm}_sharpe": None if pd.isna(s_) else s_, f"{nm}_dd": d_,
                            f"{nm}_calmar": calmar(t_, 240, d_)})   # a calendar year: its own return / |worst fall|
            years.append(row)
    lvl = lambda x: [round(float(v), 4) for v in (1 + x).cumprod() * 100]
    return {"asof": out["asof"], "problems": problems,
            "proof": {"end": str(calls[-2 * n][0].index[-1].date()), "core_total": t_c, "core_sharpe": s_c, "core_dd": d_c,
                      "bh_total": t_b, "bh_sharpe": s_b, "bh_dd": d_b},
            "dates": [str(x.date()) for x in core.index], "core": lvl(core), "bh": lvl(bh), "periods": per,
            "years": years, "windows": windows}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2])))
