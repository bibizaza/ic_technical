# The locked gauge on 10 other equity markets (pre-registered, spec 12, one run)

**Overall: DOES NOT REPLICATE — 0 of 10 markets PASS.** Rule declared before the run: at least 5 PASS = replicates; 1 to 4 = partly; 0 = does not replicate. The US product does not change in any case.

Gauge = spec 11d unchanged (15% vol target on 21 days, DMAS 45 / 30 with month lock, F floor 50%, S at max(live, 50%), B at 100% for US markets only, 5-point sizes, trade next day if the gap is ≥ 10 points, 10 bp). Sharpe = excess return over local cash. Code: `run_markets.py`.

## Summary

| Market | Sample | Years | Sharpe gauge | Sharpe B&H | Worst fall gauge | B&H | Return a year gauge | B&H | Placebo p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| STOXX Europe 600 | 1987-12 → 2026-11-16 | 39.7 | 0.55 | 0.42 | -27.2% | -58.4% | 8.7% | 8.9% | 0.015 | **FAIL** |
| Euro Stoxx 50 | 1987-12 → 2026-11-12 | 39.7 | 0.34 | 0.39 | -41.5% | -63.0% | 6.3% | 9.1% | 0.308 | **FAIL** |
| DAX | 1981-01 → 2026-11-12 | 46.0 | 0.39 | 0.35 | -25.2% | -72.7% | 7.8% | 9.1% | 0.106 | **FAIL** |
| FTSE 100 (ISF ETF) | 2001-05 → 2026-11-16 | 25.6 | 0.17 | 0.27 | -20.0% | -45.0% | 3.9% | 5.9% | 0.614 | **FAIL** |
| SMI | 1989-01 → 2026-11-12 | 37.7 | 0.52 | 0.50 | -30.1% | -53.2% | 6.7% | 9.1% | 0.065 | **FAIL** |
| Nikkei 225 | 1985-07 → 2026-11-12 | 40.7 | 0.29 | 0.29 | -43.2% | -76.2% | 4.3% | 5.4% | 0.159 | **FAIL** |
| MSCI EM (EEM ETF) | 2004-04 → 2026-11-13 | 22.6 | 0.36 | 0.33 | -25.6% | -66.4% | 5.6% | 7.2% | 0.099 | **FAIL** |
| MSCI China (MCHI ETF) | 2012-04 → 2026-11-13 | 14.6 | 0.18 | 0.18 | -29.0% | -62.8% | 3.1% | 3.0% | 0.262 | **FAIL** (short sample) |
| Nasdaq 100 | 1986-09 → 2026-11-12 | 40.1 | 0.65 | 0.56 | -30.2% | -82.5% | 11.4% | 15.3% | 0.005 | **FAIL** |
| Russell 2000 (IWM ETF) | 2001-05 → 2026-11-13 | 25.4 | 0.34 | 0.39 | -26.6% | -59.0% | 5.4% | 8.4% | 0.298 | **FAIL** |

## Gates by market

### STOXX Europe 600: **FAIL** (fails G4)

Closes `BBG_SXXP`; dividend proxy 3.0%; cash EU; fear index EU; NYSE breadth no; earnings key yes. F / S / B episodes: 7 / 6 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.551 vs 0.416; 1987-12 → 2007-05 0.798 vs 0.506; 2007-05 → 2026-11 0.344 vs 0.341 | PASS |
| G2 worst fall shallower than buy and hold | -27.2% vs -58.4% | PASS |
| G3 bootstrap not-better share < 25% | 13.9% | PASS |
| G4 placebo p <= 0.01 | p = 0.015 (placebo median Sharpe 0.330) | FAIL |

### Euro Stoxx 50: **FAIL** (fails G1, G3, G4)

Closes `STOXX50E.INDX`; dividend proxy 3.0%; cash EU; fear index EU; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 11 / 10 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.336 vs 0.386; 1987-12 → 2007-05 0.753 vs 0.503; 2007-05 → 2026-11 -0.070 vs 0.284 | FAIL |
| G2 worst fall shallower than buy and hold | -41.5% vs -63.0% | PASS |
| G3 bootstrap not-better share < 25% | 65.0% | FAIL |
| G4 placebo p <= 0.01 | p = 0.308 (placebo median Sharpe 0.283) | FAIL |

### DAX: **FAIL** (fails G1, G3, G4)

Closes `GDAXI.INDX`; dividend proxy 0.0%; cash EU; fear index EU; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 11 / 10 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.391 vs 0.354; 1981-01 → 2004-01 0.437 vs 0.273; 2004-02 → 2026-11 0.344 vs 0.442 | FAIL |
| G2 worst fall shallower than buy and hold | -25.2% vs -72.7% | PASS |
| G3 bootstrap not-better share < 25% | 36.1% | FAIL |
| G4 placebo p <= 0.01 | p = 0.106 (placebo median Sharpe 0.264) | FAIL |

### FTSE 100 (ISF ETF): **FAIL** (fails G1, G3, G4)

Closes `ISF.LSE_TR`; dividend proxy 0.0%; cash GB; fear index EU; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 5 / 4 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.173 vs 0.266; 2001-05 → 2014-02 0.205 vs 0.147; 2014-02 → 2026-11 0.138 vs 0.462 | FAIL |
| G2 worst fall shallower than buy and hold | -20.0% vs -45.0% | PASS |
| G3 bootstrap not-better share < 25% | 80.7% | FAIL |
| G4 placebo p <= 0.01 | p = 0.614 (placebo median Sharpe 0.195) | FAIL |

### SMI: **FAIL** (fails G1, G3, G4)

Closes `SSMI.INDX`; dividend proxy 2.5%; cash CH; fear index EU; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 10 / 9 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.517 vs 0.498; 1989-01 → 2007-12 0.765 vs 0.585; 2007-12 → 2026-11 0.238 vs 0.406 | FAIL |
| G2 worst fall shallower than buy and hold | -30.1% vs -53.2% | PASS |
| G3 bootstrap not-better share < 25% | 46.0% | FAIL |
| G4 placebo p <= 0.01 | p = 0.065 (placebo median Sharpe 0.365) | FAIL |

### Nikkei 225: **FAIL** (fails G1, G3, G4)

Closes `N225.INDX`; dividend proxy 1.5%; cash JP; fear index US_LAG; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 17 / 13 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.295 vs 0.286; 1985-07 → 2005-11 0.255 vs 0.095; 2005-11 → 2026-11 0.331 vs 0.465 | FAIL |
| G2 worst fall shallower than buy and hold | -43.2% vs -76.2% | PASS |
| G3 bootstrap not-better share < 25% | 48.3% | FAIL |
| G4 placebo p <= 0.01 | p = 0.159 (placebo median Sharpe 0.194) | FAIL |

### MSCI EM (EEM ETF): **FAIL** (fails G3, G4)

Closes `EEM.US_TR`; dividend proxy 0.0%; cash US; fear index US; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 8 / 7 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.362 vs 0.327; 2004-04 → 2015-07 0.365 vs 0.343; 2015-07 → 2026-11 0.360 vs 0.322 | PASS |
| G2 worst fall shallower than buy and hold | -25.6% vs -66.4% | PASS |
| G3 bootstrap not-better share < 25% | 41.3% | FAIL |
| G4 placebo p <= 0.01 | p = 0.099 (placebo median Sharpe 0.238) | FAIL |

### MSCI China (MCHI ETF): **FAIL** (fails G1, G3, G4)

Closes `MCHI.US_TR`; dividend proxy 0.0%; cash US; fear index US; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 5 / 5 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.176 vs 0.181; 2012-04 → 2019-07 0.091 vs 0.383; 2019-07 → 2026-11 0.267 vs 0.032 | FAIL |
| G2 worst fall shallower than buy and hold | -29.0% vs -62.8% | PASS |
| G3 bootstrap not-better share < 25% | 49.1% | FAIL |
| G4 placebo p <= 0.01 | p = 0.262 (placebo median Sharpe 0.089) | FAIL |

### Nasdaq 100: **FAIL** (fails G1)

Closes `NDX.INDX`; dividend proxy 1.0%; cash US; fear index US; NYSE breadth yes; earnings key no (DMAS alone). F / S / B episodes: 8 / 15 / 5.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.655 vs 0.562; 1986-09 → 2006-10 0.449 vs 0.454; 2006-10 → 2026-11 0.868 vs 0.711 | FAIL |
| G2 worst fall shallower than buy and hold | -30.2% vs -82.5% | PASS |
| G3 bootstrap not-better share < 25% | 21.4% | PASS |
| G4 placebo p <= 0.01 | p = 0.005 (placebo median Sharpe 0.446) | PASS |

### Russell 2000 (IWM ETF): **FAIL** (fails G1, G3, G4)

Closes `IWM.US_TR`; dividend proxy 0.0%; cash US; fear index US; NYSE breadth yes; earnings key no (DMAS alone). F / S / B episodes: 8 / 8 / 4.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.338 vs 0.389; 2001-05 → 2014-02 0.510 vs 0.382; 2014-02 → 2026-11 0.166 vs 0.400 | FAIL |
| G2 worst fall shallower than buy and hold | -26.6% vs -59.0% | PASS |
| G3 bootstrap not-better share < 25% | 65.0% | FAIL |
| G4 placebo p <= 0.01 | p = 0.298 (placebo median Sharpe 0.288) | FAIL |

## Information only (no gate)

| Market | B&H | Keys only | Keys x vol | Full gauge | Price only: gauge vs B&H | Trades a year | Days in cash | Average weight | Weight today | Desired today | DMAS today |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| STOXX Europe 600 | 0.42 | 0.55 | 0.53 | 0.55 | 0.36 vs 0.24 | 8.5 | 23% | 72% | 100% | 100% | 82 |
| Euro Stoxx 50 | 0.39 | 0.28 | 0.30 | 0.34 | 0.17 vs 0.24 | 11.7 | 32% | 61% | 0% | 0% | 72 |
| DAX | 0.35 | 0.39 | 0.39 | 0.39 | n/a (total return) | 12.7 | 29% | 62% | 90% | 90% | 77 |
| FTSE 100 (ISF ETF) | 0.27 | 0.27 | 0.25 | 0.17 | n/a (total return) | 8.3 | 25% | 69% | 100% | 100% | 65 |
| SMI | 0.50 | 0.53 | 0.55 | 0.52 | 0.37 vs 0.35 | 7.7 | 33% | 63% | 100% | 100% | 98 |
| Nikkei 225 | 0.29 | 0.33 | 0.30 | 0.29 | 0.23 vs 0.22 | 15.3 | 34% | 55% | 0% | 0% | 21 |
| MSCI EM (EEM ETF) | 0.33 | 0.31 | 0.24 | 0.36 | n/a (total return) | 18.0 | 29% | 55% | 0% | 0% | 19 |
| MSCI China (MCHI ETF) | 0.18 | 0.09 | 0.16 | 0.18 | n/a (total return) | 19.5 | 37% | 47% | 0% | 0% | 12 |
| Nasdaq 100 | 0.56 | 0.47 | 0.46 | 0.65 | 0.61 vs 0.52 | 17.0 | 25% | 61% | 0% | 0% | 25 |
| Russell 2000 (IWM ETF) | 0.39 | 0.27 | 0.19 | 0.34 | n/a (total return) | 16.8 | 28% | 60% | 0% | 0% | 37 |

STOXX 600 with DMAS alone (no earnings key): Sharpe 0.456, worst fall -23.0%, return a year 7.3% (with the key: 0.551, -27.2%, 8.7%).

## Data notes (daily moves above 15%, not removed)

- STOXX Europe 600: none
- Euro Stoxx 50: none
- DAX: none
- FTSE 100 (ISF ETF): none
- SMI: none
- Nikkei 225: none
- MSCI EM (EEM ETF): 2008-10-13 +23%, 2008-10-15 -16%, 2008-10-28 +26%
- MSCI China (MCHI ETF): 2022-03-16 +21%
- Nasdaq 100: 1987-10-19 -15%, 2001-01-03 +19%
- Russell 2000 (IWM ETF): none

Window: first decision day = the later of the 252nd trading day and the first cash rate; returns from t + 2; last day = shortest daily input (US cash BIL, VIX, VSTOXX, NYSE breadth). Halves split at the middle trading day. US VIX for Europe before 1999 and for Japan = last VIX close strictly before the local day.

## Plain verdict per market (run 2, the registered run)

- **STOXX Europe 600 — FAIL, but closest.** Better Sharpe (0.55 vs 0.42), in both halves, half the worst fall. Fails only the placebo (p 0.015, bar 0.01). The only market with the earnings key; without it the Sharpe is 0.46.
- **Euro Stoxx 50 — FAIL.** Good before 2007, bad after (Sharpe −0.07 vs 0.28): many false exits in a choppy market.
- **DAX — FAIL.** Better on the full window (0.39 vs 0.35) only because of 1981–2003; worse after 2004.
- **FTSE 100 — FAIL.** Worse (0.17 vs 0.27). A flat, dividend-heavy market with sharp V-shaped falls: the gauge sells low and buys back higher.
- **SMI — FAIL.** About equal on the full window (0.52 vs 0.50); worse after 2008.
- **Nikkei 225 — FAIL.** Helps in the 1990 bust, hurts in the 2005–2026 recovery. Equal overall.
- **MSCI EM — FAIL.** Slightly better (0.36 vs 0.33) and in both halves, but not by enough (bootstrap 41%, placebo p 0.10).
- **MSCI China — FAIL (short sample, 14.6 years).** Equal overall; bad first half, good second half.
- **Nasdaq 100 — FAIL by a hair.** Better full window (0.65 vs 0.56), strong placebo (p 0.005), but the first half is 0.449 vs 0.454.
- **Russell 2000 — FAIL.** Worse (0.34 vs 0.39); worse after 2014.

**What all 10 share:** the worst fall is cut by about half in every market (G2 passes 10 of 10). The Sharpe gain is not reliable: it often comes from one era (late 1980s to early 2000s) and is gone in 2005–2026 outside the US.

**Run 1 (window error, not the registered run):** `RESULTS_markets_run1_window_error.md`. It started each sample about one year early with the gauge in cash. It showed 1 of 10 PASS (STOXX 600, placebo p 0.008). The fix moved STOXX 600's placebo p to 0.015, so it fails. Spec 12 correction note explains the fix.
