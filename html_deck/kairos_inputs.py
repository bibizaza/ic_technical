"""Daily history of the three KAIROS inputs (DMAS, revisions z, 21-day volatility), from the KAIROS code itself.

Run by kairos_data.py in a separate process, with the KAIROS code folder (the us-gauge worktree) as the
working folder and on PYTHONPATH:   python kairos_inputs.py <deck date> <first date>
Prints one JSON object on stdout.

Read only. It does not run the KAIROS job (no email, no file written, no history row). It reads the same
stored inputs as research/us_gauge/daily.py and calls the KAIROS code's own functions, nothing new:
- prices and EPS: data.load_inputs(), with the new days from the HTEI master file joined in memory by
  daily.load_tails(daily.read_master()) (the same join as the daily run);
- DMAS: core_slide_data.dmas_daily (the stored out/dmas_daily_1955.csv, then gauge.dmas_on for later days);
- revisions z: revisions.rev_zscore(revisions(fy1, fy2, detect_rolls(fy1, fy2), window=63));
- volatility: eq_ret.rolling(21).std() * sqrt(252), as in core_slide_data.main.
Everything is cut at the deck date before it is computed.
"""
import contextlib
import json
import sys

import numpy as np
import pandas as pd


def main(day: str, start: str) -> dict:
    with contextlib.redirect_stdout(sys.stderr):          # keep stdout for the JSON only
        from research.us_gauge import daily
        from research.us_gauge import data as DATA
        from research.us_gauge.core_slide_data import dmas_daily
        from research.us_gauge.revisions import detect_rolls, revisions, rev_zscore
        from research.us_gauge.run_s1 import read_only_external

        _, problems = daily.load_tails(daily.read_master())
        with read_only_external():
            inp = DATA.load_inputs()
        inp = inp.loc[:pd.Timestamp(day)]
        dm = dmas_daily(inp.px).reindex(inp.index)
        rz = rev_zscore(revisions(inp.fy1, inp.fy2, detect_rolls(inp.fy1, inp.fy2), window=63))
        sig = inp.eq_ret.rolling(21).std() * np.sqrt(252)
    keep = inp.index[inp.index >= pd.Timestamp(start)]
    clean = lambda s: [None if pd.isna(v) else float(v) for v in s.reindex(keep)]
    return {"dates": [str(d.date()) for d in keep], "dmas": clean(dm), "rev_z": clean(rz), "sigma21": clean(sig),
            "problems": problems}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2])))
