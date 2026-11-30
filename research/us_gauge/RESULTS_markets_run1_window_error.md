# The locked gauge on 10 other equity markets (pre-registered, spec 12, one run)

**Overall: PARTLY REPLICATES — 1 of 10 markets PASS.** Rule declared before the run: at least 5 PASS = replicates; 1 to 4 = partly; 0 = does not replicate. The US product does not change in any case.

Gauge = spec 11d unchanged (15% vol target on 21 days, DMAS 45 / 30 with month lock, F floor 50%, S at max(live, 50%), B at 100% for US markets only, 5-point sizes, trade next day if the gap is ≥ 10 points, 10 bp). Sharpe = excess return over local cash. Code: `run_markets.py`.

## Summary

| Market | Sample | Years | Sharpe gauge | Sharpe B&H | Worst fall gauge | B&H | Return a year gauge | B&H | Placebo p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| STOXX Europe 600 | 1987-01 → 2026-11-16 | 40.7 | 0.54 | 0.39 | -27.2% | -58.4% | 8.6% | 8.4% | 0.008 | **PASS** |
| Euro Stoxx 50 | 1987-01 → 2026-11-12 | 40.7 | 0.33 | 0.34 | -41.5% | -63.0% | 6.2% | 8.1% | 0.188 | **FAIL** |
| DAX | 1980-01 → 2026-11-12 | 47.0 | 0.39 | 0.34 | -25.2% | -72.7% | 7.8% | 8.9% | 0.075 | **FAIL** |
| FTSE 100 (ISF ETF) | 2000-05 → 2026-11-16 | 26.6 | 0.17 | 0.24 | -20.0% | -47.1% | 3.9% | 5.6% | 0.527 | **FAIL** |
| SMI | 1988-01 → 2026-11-12 | 38.7 | 0.51 | 0.50 | -30.1% | -53.2% | 6.6% | 9.1% | 0.065 | **FAIL** |
| Nikkei 225 | 1985-07 → 2026-11-12 | 40.7 | 0.29 | 0.29 | -43.2% | -76.2% | 4.3% | 5.4% | 0.147 | **FAIL** |
| MSCI EM (EEM ETF) | 2003-04 → 2026-11-13 | 23.6 | 0.35 | 0.41 | -25.6% | -66.4% | 5.4% | 9.5% | 0.267 | **FAIL** |
| MSCI China (MCHI ETF) | 2011-04 → 2026-11-13 | 15.6 | 0.17 | 0.14 | -29.0% | -62.8% | 2.9% | 1.6% | 0.201 | **FAIL** |
| Nasdaq 100 | 1985-09 → 2026-11-12 | 41.1 | 0.65 | 0.57 | -30.2% | -82.5% | 11.3% | 15.6% | 0.006 | **FAIL** |
| Russell 2000 (IWM ETF) | 2000-05 → 2026-11-13 | 26.4 | 0.33 | 0.38 | -26.6% | -59.0% | 5.4% | 8.3% | 0.277 | **FAIL** |

## Gates by market

### STOXX Europe 600: **PASS**

Closes `BBG_SXXP`; dividend proxy 3.0%; cash EU; fear index EU; NYSE breadth no; earnings key yes. F / S / B episodes: 7 / 6 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.544 vs 0.387; 1987-01 → 2006-11 0.763 vs 0.418; 2006-11 → 2026-11 0.368 vs 0.360 | PASS |
| G2 worst fall shallower than buy and hold | -27.2% vs -58.4% | PASS |
| G3 bootstrap not-better share < 25% | 11.4% | PASS |
| G4 placebo p <= 0.01 | p = 0.008 (placebo median Sharpe 0.302) | PASS |

### Euro Stoxx 50: **FAIL** (fails G1, G3, G4)

Closes `STOXX50E.INDX`; dividend proxy 3.0%; cash EU; fear index EU; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 11 / 10 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.332 vs 0.341; 1987-01 → 2006-11 0.728 vs 0.388; 2006-11 → 2026-11 -0.042 vs 0.298 | FAIL |
| G2 worst fall shallower than buy and hold | -41.5% vs -63.0% | PASS |
| G3 bootstrap not-better share < 25% | 56.9% | FAIL |
| G4 placebo p <= 0.01 | p = 0.188 (placebo median Sharpe 0.241) | FAIL |

### DAX: **FAIL** (fails G1, G3, G4)

Closes `GDAXI.INDX`; dividend proxy 0.0%; cash EU; fear index EU; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 11 / 10 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.386 vs 0.341; 1980-01 → 2003-07 0.402 vs 0.225; 2003-08 → 2026-11 0.371 vs 0.464 | FAIL |
| G2 worst fall shallower than buy and hold | -25.2% vs -72.7% | PASS |
| G3 bootstrap not-better share < 25% | 34.4% | FAIL |
| G4 placebo p <= 0.01 | p = 0.075 (placebo median Sharpe 0.251) | FAIL |

### FTSE 100 (ISF ETF): **FAIL** (fails G1, G3, G4)

Closes `ISF.LSE_TR`; dividend proxy 0.0%; cash GB; fear index EU; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 5 / 4 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.170 vs 0.244; 2000-05 → 2013-08 0.213 vs 0.116; 2013-08 → 2026-11 0.124 vs 0.455 | FAIL |
| G2 worst fall shallower than buy and hold | -20.0% vs -47.1% | PASS |
| G3 bootstrap not-better share < 25% | 73.4% | FAIL |
| G4 placebo p <= 0.01 | p = 0.527 (placebo median Sharpe 0.175) | FAIL |

### SMI: **FAIL** (fails G1, G3, G4)

Closes `SSMI.INDX`; dividend proxy 2.5%; cash CH; fear index EU; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 10 / 9 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.510 vs 0.496; 1988-01 → 2007-06 0.782 vs 0.603; 2007-06 → 2026-11 0.207 vs 0.383 | FAIL |
| G2 worst fall shallower than buy and hold | -30.1% vs -53.2% | PASS |
| G3 bootstrap not-better share < 25% | 48.2% | FAIL |
| G4 placebo p <= 0.01 | p = 0.065 (placebo median Sharpe 0.364) | FAIL |

### Nikkei 225: **FAIL** (fails G1, G3, G4)

Closes `N225.INDX`; dividend proxy 1.5%; cash JP; fear index US_LAG; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 17 / 13 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.295 vs 0.286; 1985-07 → 2005-11 0.248 vs 0.091; 2005-11 → 2026-11 0.336 vs 0.468 | FAIL |
| G2 worst fall shallower than buy and hold | -43.2% vs -76.2% | PASS |
| G3 bootstrap not-better share < 25% | 47.5% | FAIL |
| G4 placebo p <= 0.01 | p = 0.147 (placebo median Sharpe 0.158) | FAIL |

### MSCI EM (EEM ETF): **FAIL** (fails G1, G3, G4)

Closes `EEM.US_TR`; dividend proxy 0.0%; cash US; fear index US; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 8 / 7 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.354 vs 0.406; 2003-04 → 2015-01 0.393 vs 0.505; 2015-01 → 2026-11 0.314 vs 0.277 | FAIL |
| G2 worst fall shallower than buy and hold | -25.6% vs -66.4% | PASS |
| G3 bootstrap not-better share < 25% | 62.7% | FAIL |
| G4 placebo p <= 0.01 | p = 0.267 (placebo median Sharpe 0.298) | FAIL |

### MSCI China (MCHI ETF): **FAIL** (fails G1, G3, G4)

Closes `MCHI.US_TR`; dividend proxy 0.0%; cash US; fear index US; NYSE breadth no; earnings key no (DMAS alone). F / S / B episodes: 5 / 5 / 0.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.170 vs 0.137; 2011-04 → 2019-01 0.142 vs 0.245; 2019-01 → 2026-11 0.198 vs 0.049 | FAIL |
| G2 worst fall shallower than buy and hold | -29.0% vs -62.8% | PASS |
| G3 bootstrap not-better share < 25% | 46.8% | FAIL |
| G4 placebo p <= 0.01 | p = 0.201 (placebo median Sharpe 0.050) | FAIL |

### Nasdaq 100: **FAIL** (fails G1, G3)

Closes `NDX.INDX`; dividend proxy 1.0%; cash US; fear index US; NYSE breadth yes; earnings key no (DMAS alone). F / S / B episodes: 8 / 15 / 5.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.646 vs 0.569; 1985-09 → 2006-04 0.454 vs 0.482; 2006-04 → 2026-11 0.844 vs 0.691 | FAIL |
| G2 worst fall shallower than buy and hold | -30.2% vs -82.5% | PASS |
| G3 bootstrap not-better share < 25% | 25.0% | FAIL |
| G4 placebo p <= 0.01 | p = 0.006 (placebo median Sharpe 0.439) | PASS |

### Russell 2000 (IWM ETF): **FAIL** (fails G1, G3, G4)

Closes `IWM.US_TR`; dividend proxy 0.0%; cash US; fear index US; NYSE breadth yes; earnings key no (DMAS alone). F / S / B episodes: 8 / 8 / 4.

| Gate | Evidence | Result |
|---|---|---|
| G1 Sharpe > buy and hold, full and both halves | full 0.331 vs 0.378; 2000-05 → 2013-08 0.434 vs 0.329; 2013-08 → 2026-11 0.233 vs 0.439 | FAIL |
| G2 worst fall shallower than buy and hold | -26.6% vs -59.0% | PASS |
| G3 bootstrap not-better share < 25% | 60.5% | FAIL |
| G4 placebo p <= 0.01 | p = 0.277 (placebo median Sharpe 0.272) | FAIL |

## Information only (no gate)

| Market | B&H | Keys only | Keys x vol | Full gauge | Price only: gauge vs B&H | Trades a year | Days in cash | Average weight | Weight today | Desired today | DMAS today |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| STOXX Europe 600 | 0.39 | 0.55 | 0.53 | 0.54 | 0.35 vs 0.21 | 8.3 | 25% | 70% | 100% | 100% | 82 |
| Euro Stoxx 50 | 0.34 | 0.28 | 0.30 | 0.33 | 0.17 vs 0.19 | 11.4 | 34% | 59% | 0% | 0% | 72 |
| DAX | 0.34 | 0.39 | 0.39 | 0.39 | n/a (total return) | 12.5 | 30% | 61% | 90% | 90% | 77 |
| FTSE 100 (ISF ETF) | 0.24 | 0.27 | 0.25 | 0.17 | n/a (total return) | 8.0 | 28% | 66% | 100% | 100% | 65 |
| SMI | 0.50 | 0.53 | 0.55 | 0.51 | 0.36 vs 0.35 | 7.5 | 35% | 61% | 100% | 100% | 98 |
| Nikkei 225 | 0.29 | 0.33 | 0.30 | 0.29 | 0.23 vs 0.22 | 15.3 | 34% | 55% | 0% | 0% | 21 |
| MSCI EM (EEM ETF) | 0.41 | 0.31 | 0.24 | 0.35 | n/a (total return) | 17.2 | 32% | 53% | 0% | 0% | 19 |
| MSCI China (MCHI ETF) | 0.14 | 0.09 | 0.16 | 0.17 | n/a (total return) | 18.2 | 41% | 44% | 0% | 0% | 12 |
| Nasdaq 100 | 0.57 | 0.47 | 0.46 | 0.65 | 0.60 vs 0.53 | 16.6 | 27% | 60% | 0% | 0% | 25 |
| Russell 2000 (IWM ETF) | 0.38 | 0.27 | 0.19 | 0.33 | n/a (total return) | 16.2 | 31% | 58% | 0% | 0% | 37 |

STOXX 600 with DMAS alone (no earnings key): Sharpe 0.450, worst fall -23.0%, return a year 7.2% (with the key: 0.544, -27.2%, 8.6%).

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
