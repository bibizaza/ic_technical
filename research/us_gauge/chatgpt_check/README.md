# Independent check of the ChatGPT KAIROS version (22 Dec 2026)

Research only. The live KAIROS job does not use this folder.

## Note for the ChatGPT assistant
There were not six training windows. The first test used ONE growing history (first observation Feb 2000,
first forecast Mar 2003, minimum 36 outcomes) with six settings: horizon 1 or 3 months x ridge penalty 0.10, 0.25, 1.00.
That first test (`forecast_first_six.py`) was NOT your recipe. Differences:
- it learned the gap of the five equal-weight funds, not of the earlier nine-sector mix
- input 27 was the KAIROS equity target, not the trial SPY weight
- it had no pre-1998 observations

`forecast_original.py` replaces it. It uses your recipe and your archived inputs (US.npz, old.npz), in separate code.
It matches your stored forecast (max difference 5e-16) and your switch permission (0 days different).
It then changes one setting at a time.

All rows: same equity target, 5 equal funds, 10 bp costs, next-close trades, data to 13 Nov 2026,
WITHOUT the 2% minimum-size check (with it, the original gives 1.589 since 2020, not 1.505).

| Test | Sharpe since 1999 | Sharpe since 2020 |
|---|---|---|
| Same size, S&P 500 only (no switch) | 0.766 | 1.096 |
| Original recipe | 0.938 | 1.505 |
| Older observations kept: 300 / 200 / 100 / 50 / 0 (of 406) | 0.899 / 0.813 / 0.831 / 0.789 / 0.796 | 1.333 / 1.071 / 1.269 / 1.011 / 1.105 |
| Rolling window: 120 / 180 / 240 / 360 / 480 months | 0.774 / 0.766 / 0.809 / 0.853 / 0.863 | 0.880 / 0.888 / 1.143 / 1.190 / 1.200 |
| Ridge penalty: 0.05 / 0.10 / 0.50 / 1.00 (original 0.25) | 0.816 / 0.817 / 0.918 / 0.815 | 1.061 / 1.049 / 1.471 / 1.070 |
| On/off limit: 0.0 / 0.1 / 0.3 / 0.4 points (original 0.2) | 0.824 / 0.834 / 0.813 / 0.853 | 1.171 / 1.116 / 1.070 / 1.204 |

Forecast against the real next-month gap, original recipe: right sign 50% before 2020, 39% since 2020;
correlation 0.00 before 2020, -0.06 since 2020 (all months, before the market rule).

Please try to break this: is there an error in the 18 changed runs, and is there a reason, fixed before the results
were known, for exactly 406 observations, penalty 0.25 and limit 0.2?

## Files
- `forecast_original.py` original recipe and 18 changes -> `results_original_recipe.csv`, `training_windows.csv`
- `forecast_first_six.py` the first, different test -> `training_windows_first_six.csv`
- `engine.py` weights, sector picks, trades and costs, from the written rules

Run: `python3 forecast_original.py` in this folder. It needs the Dropbox market_store and the ChatGPT archive in `~/Documents/Codex/2026-12-16/ar`.

## Later the same day: the 21-day exit (KAIROS-Analysis-Review.zip, 15:52)
The review zip is intact and its own check script passes. It predates this folder, so it does not answer the 18 changed runs above.
`exit_21day.py` rebuilds the 21-day exit: 0 of 6,991 target days differ from ChatGPT's (Core and Confirmed). Data to 13 Nov 2026.

| Model | Sharpe since 1999, without -> with the exit | Since 2020 |
|---|---|---|
| Live daily KAIROS | 0.690 -> 0.788 | 0.863 -> 1.017 |
| New sizing, no sectors | 0.766 -> 0.876 | 1.096 -> 1.237 |
| New sizing + original switch (no 2% check) | 0.938 -> 1.012 | 1.505 -> 1.595 |

`exit_settings.py` changes one setting at a time without sectors: all 15 versions beat "no extra exit", since 1999 and since 2020,
on both the live and the new sizing. This is not the case for the sector forecast.
Not proven: on the live model it changed the weight in 21 periods, 11 better and 10 worse. The 95% range of the gain since 2020
is -0.08 to +0.44 (live) and -0.11 to +0.45 (new sizing), before any correction for the search. ChatGPT's own search-corrected p is 1.0.
No live rule changed. Adoption needs a new spec section, a pre-registered test and the user's decision.
