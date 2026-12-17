# HTML Technical Update (pilot): performance part

One HTML file that works offline (data, Chart.js and images inside), plus a PDF printed
from the same HTML. The PowerPoint pipeline is not changed.

## Run

```bash
conda run -n ptf_opt python -m html_deck.build                  # last date before today
conda run -n ptf_opt python -m html_deck.build --date 2026-11-25
conda run -n ptf_opt python -m html_deck.build --no-pdf
```

Output: `outputs/html_deck/IC_Technical_Performance_<date>.html` and `.pdf` (`--out` to change).
Input: `master_prices.csv` and `ic_file.xlsx` in the Dropbox `ic` folder (or `IC_DROPBOX_PATH`),
the same files the pptx uses. No Bloomberg call.

## What is in it

Asset classes come in the pptx order: Equities, Rates, Credit, Commodities, Currencies, Crypto.
Each slide has the marble banner of market.herculis.ai and Delphi
(`assets/herculis-marble-gold.jpg`, copied from `market-herculis/web-codex/assets`) and the crest
(`assets/herculis_crest_clean.png`: `market-herculis/web-codex/assets/herculis_crest.webp` cut to its
circle at 512 px, fully transparent outside; the source files all carry a soft shadow ring).

Each asset class has two pages, like the PDF (Weekly Performance + Historical Performance).
One page, one message:

1. **This week**: one ranking, best at the top. Rates keep the pptx order instead:
   by country (US, Eurozone, Switzerland, Japan, China), then 2Y / 10Y / 30Y, with flags.
2. **All periods**: one table with YTD first, then 1W, MTD, 1M, 3M, 6M, 1Y, 3Y and 5Y
   (3Y and 5Y are total, not per year). Click a column name to rank by it
   (default YTD; rates: pptx order). Groups (rates by country, credit IG/HY, commodity types) stay together.
   Equities have a Local / In EUR / In CHF switch here (the pptx FX impact view).

Commodities come in three groups like the pptx (Energy, Green transition, Precious metals),
ranked best to worst inside each group on the weekly page. Each has a round icon drawn inline:
a plain dot in the commodity's colour (nothing written inside; WTI and Brent in different dark
tones); the group lines carry a small bolt, leaf or ingot.

Flags are round (cut square from `assets/flags`, drawn as a circle with a thin light border);
the EU flag and the EM globe are drawn the same size. Weekly rankings with 9 rows or less
spread their rows over the card (taller rows, thicker bars).

Click any name (or its bar) for its detail panel: a large centred panel with the last level,
every period (Local, and In EUR / In CHF for equities) and a big chart of the year so far.
Esc or a click outside closes it.
Under the panel title, one small grey line says what the line is: the full official name and
the ticker (`GCA Comdty (older years: spot)` for the chained metals). Full names come from
`assets/long_names.json`, filled by hand (for example from Bloomberg's NAME field; the build makes
no Bloomberg call). An empty value shows the ticker only; the build prints how many are missing.
Credit names drop "Corp" (the banner already says Credit). To see a slide bigger, use full screen (F).

| Asset class | Replaces in the pptx | Switches |
|---|---|---|
| Equities | weekly bar, historical table, FX impact EUR, FX impact CHF | currency Local / EUR / CHF (page 2) |
| Currencies | weekly, historical | |
| Crypto | weekly, historical | |
| Rates | weekly, historical | |
| Credit | weekly, historical | |
| Commodities | weekly, historical | |

## Technical section

Three slides after Performance (side menu group TECHNICAL).

1. **In a Nutshell**: one table, 20 names in three groups (Equity, Commodity, Crypto) in the pptx order.
   Columns: DMAS (value and a bar in the outlook colour), the last 8 weeks of DMAS (small line),
   the change since last week (▲ / ▼), RSI, price vs 50-day average, market cap, outlook
   ("Bearish → Cautious" when it changed). Click a name: DMAS every week since February,
   the outlook of each week on hover, and the technical and momentum scores.
2. **Equity | Year to date**: one line per index (the 9 equities), change since the last close
   of the previous year. Labels at the right end, pushed apart so they never overlap.
   Hover a line or a label to bring it forward; click a label to hide or show its line.

3. **Equity | S&P 500 gauge (KAIROS)**, in the look of the v7 herculis.ai slide: one clean view with
   the ring (% invested, S&P 500 / T-bills), three tiles (trend, earnings, volatility), the S&P 500 with
   its 200-day average, and the share invested (trade dates marked). The rest opens on a click:
   the ring card shows what would make us trade, a tile shows that input's history and rule, and
   "Track record" shows this year, the last 3 trades and the backtest periods. A click on the S&P 500 chart
   opens a technical analysis pop-up (as in the first HTML pilot): 50-, 100- and 200-day averages on or off,
   one lower panel (share invested, RSI 14 or MACD 12/26/9), a range (3M, 6M, YTD, All: both charts together),
   and a Signals rail with one card per shown indicator (value, state, one sentence). The header gives the last
   close with its 1-day and YTD change. Price axis on the right with the last values as tags, a crosshair on both
   charts and a white tooltip card. The pop-up scrolls inside if the screen is small; the text never shrinks. The
   50- and 100-day averages are simple averages of the deck's closes (from 2 Jan 2025, so they start in March
   and May 2025); the 200-day average is the KAIROS one. A "Backtest" switch in the same pop-up shows KAIROS vs
   the S&P 500 (with dividends), growth of 100 since Feb 1999 (log scale), for 4 periods (full, 1999-2012,
   2013-now, this year), the big falls shaded, and a table (total, a year, Sharpe, Calmar, worst fall). A
   "By year" button shows each calendar year (1999 from 1 Feb, this year to the deck date): a bar chart of the
   returns and a table (return, difference, worst fall, Sharpe and Calmar of each), newest first, years when the
   S&P 500 fell shaded, and one summary line counted from the rows. The
   "Track record" panel shows the full-period chart above its tables. The PDF prints the clean
   view, plus an appendix page with the trade rules and the track record.

Data (`tech_data.py`): the scores come from `history.json` in the Dropbox `ic` folder, which the pptx
technical slides write each week. Nothing is recomputed. "This week" is the last entry up to the
price date; "last week" is the last entry at least 5 days before it (like `pipeline/assemble.py`).
One entry per week is kept (the last of each week); mid-week reruns are dropped.
The DAX is under two keys: "Dax" until 17 Mar 2026 and "DAX" after. They are merged; on a shared
date "DAX" wins. Outlook bands (same as the pptx): 70+ Bullish, 55 Constructive, 45 Neutral,
30 Cautious, under 30 Bearish.
Market caps: equities from the `market_cap` sheet of `ic_file.xlsx`, precious metals as reserves x
spot price (both from `market_compass/technical_slide`). Oil, copper and crypto show "—"
(crypto caps come from the CoinMarketCap API in the pptx; the deck makes no web call).
The YTD lines are the equity YTD lines of the performance part.

KAIROS (`kairos_data.py`) reads the files of the KAIROS daily job in the Dropbox `kairos/daily` folder
(or `KAIROS_DIR`); it never runs the job or changes its rules (locked, spec 11e). The deck shows KAIROS
on the deck date: the series and trades are cut there, and the day's figures come from that date's row
of `signals_history.csv`. The trade levels use the formula copied from `research/us_gauge/kairos_email.py`
(branch of the us-gauge work): from a held weight w, cut to w - 10 points above a volatility of
15% / (w - 7.5 points), raise to w + 10 points below 15% / (w + 7.5 points). The track record "this year" is
the backtest's "This year" period cut at the deck date (the same numbers as the Backtest view); without a
backtest it comes from the newest `kairos_us.json` (main or `test/`) dated on or before the deck date, and the
slide names that date. The input histories (DMAS, revisions z, volatility) are not in kairos_us.json
today. The tiles' panels get them since Jan 2025 from the KAIROS code itself (`kairos_inputs.py`, run in a
separate process in the us-gauge worktree, or `KAIROS_CODE_DIR`): its own functions on its stored inputs,
read only (no email, no file written). They are kept only if the last point equals the deck date's row of
`signals_history.csv`; otherwise the panel shows those csv rows and says why (the build prints the source).
If the KAIROS job adds `dmas`, `rev_z`, `sigma21` series to the json, they are used first.
The backtest comes from the KAIROS code too (`kairos_backtest.py`, read only): `core_slide_data.main()` builds it
(temp json, deleted), and the series that its `stats()` gets for the full window are kept. Proof at each build:
with the same end date as `kairos_us.json`, total return, Sharpe and worst fall of KAIROS and the S&P 500 must
equal the file's first period within 0.001, or no chart is shown (the build prints both numbers).
The series are then cut at the deck date. The PDF appendix has no backtest chart: there is no room on that page.
Sharpe is always the KAIROS `stats()` one: return above cash (T-bills) ÷ volatility; "–" when KAIROS held only
cash all year (2008: 0 ÷ 0). Calmar = return a year ÷ |worst fall|: over more than 250 days the return a year is
`main()`'s expression; for a calendar year, and for about one year (225-250 days: this year), it is the return itself;
shorter periods (a fall, a rebound) and periods with no fall show "–". The Track record table gets the same
Calmar for the `kairos_us.json` periods (same series and end date as the proof).
The cash check is on the first trading day of the month (as in the KAIROS code); the deck names the month.

The build also fails if the page has a script error (then no slide shows), if the nutshell table is taller than its card, if two YTD labels overlap,
or if text does not fit a KAIROS card or runs out of a table cell in a KAIROS panel (each panel is opened).

Press F for full screen; arrow keys move between slides; Esc leaves.

No name is ever cut ("…"): on each slide the name column is measured in the browser and fits
its longest name (any font, any size). The build fails if a name or a table value does not fit
its cell at 1280x720, 1440x900, full screen or in the PDF (`check_names` in `build.py`).

The PDF prints the 15 pages as they open (local currency), then two appendix pages: the equity returns in EUR and CHF, and the KAIROS details. The MIDAS gold slide comes after KAIROS.

MTD, 3Y and 5Y are not in the pptx. They use the same rules as its 12M and YTD
(`extras()` in `perf_data.py`). Names with a short history (Swiss rates, some coins)
show "–" for 3Y or 5Y.

Gold (GCA Comdty) and silver (SIA Comdty) are dated futures that start in mid-2024 in
`master_prices.csv`. Their 3Y and 5Y are chained: own return since the first price, times
the spot return (XAU, XAG) before it. The spot prices are in `assets/metal_spot_history.csv`
(2016-2024, daily closes from the gold_positioning project's EODHD files). These cells show a `*`.
That file stays local (not in git). Without it, gold and silver 3Y / 5Y show "–".
The real fix is a gold and silver series with a long history in the Bloomberg pull.

## Big moves (name pop-up)

The name pop-up has a switch: Price | Big moves. Big moves marks the days when the move was
more than 2 times the normal daily move, and shows a bar for each day's z-score.
z = the day's change (log return, or yield change in bp) ÷ the volatility of the previous
252 own trading days (`move_z` in `perf_data.py`). A day that repeats the last price
(weekend, holiday) is not a trading day: it is left out. The price file has no volume and
no flows, so this is a price-only measure.

## MIDAS gold gauge (slide after KAIROS)

Read only from `gold_positioning/outputs/midas_daily_history.csv` (`MIDAS_DIR`, default
`/Users/larazanella/GitHub/Projects/gold_positioning`). The build never runs MIDAS.
Live rule: hold gold while z <= 2.0, else cash (10/0). Fair value and trend (MARS) are
context only. Track record with the MIDAS factsheet library (`scripts/_factsheet_lib.py`,
loaded from its file): 100% of the sleeve, 10 bp per trade, cash at 0%. When the history ends
more than 3 days before the deck date, the slide says "not updated for N days" and the
build prints a warning. To update it, run the MIDAS daily job (it needs Bloomberg).

## Stale prices

The price file is forward-filled, so a ticker that stops updating keeps its last value.
When a price has not changed for more than 14 days (`STALE_DAYS` in `perf_data.py`), the
deck shows "not updated since <date>" next to it and greys its values.

Manganese is IMR1 Comdty, the live 1st generic Zhengzhou silicon manganese future (ZCE, CNY),
read from `master_prices.csv` like every other name. The old dated contract expired in September
2025, so the 2 Dec 2026 pptx still shows it stale: the figure check skips Manganese for that pptx.

## Numbers

`perf_data.py` calls the same helpers as the pptx slides (`performance/*_perf.py`), so the
values match. `tests/test_html_deck_perf.py` checks this.
