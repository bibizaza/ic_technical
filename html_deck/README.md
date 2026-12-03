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

Press F for full screen; arrow keys move between slides; Esc leaves.

No name is ever cut ("…"): on each slide the name column is measured in the browser and fits
its longest name (any font, any size). The build fails if a name or a table value does not fit
its cell at 1280x720, 1440x900, full screen or in the PDF (`check_names` in `build.py`).

The PDF prints the 12 pages as they open (local currency), then one appendix page with the equity returns in EUR and CHF.

MTD, 3Y and 5Y are not in the pptx. They use the same rules as its 12M and YTD
(`extras()` in `perf_data.py`). Names with a short history (Swiss rates, some coins)
show "–" for 3Y or 5Y.

Gold (GCA Comdty) and silver (SIA Comdty) are dated futures that start in mid-2024 in
`master_prices.csv`. Their 3Y and 5Y are chained: own return since the first price, times
the spot return (XAU, XAG) before it. The spot prices are in `assets/metal_spot_history.csv`
(2016-2024, daily closes from the gold_positioning project's EODHD files). These cells show a `*`.
That file stays local (not in git). Without it, gold and silver 3Y / 5Y show "–".
The real fix is a gold and silver series with a long history in the Bloomberg pull.

## Stale prices

The price file is forward-filled, so a ticker that stops updating keeps its last value.
When a price has not changed for more than 14 days (`STALE_DAYS` in `perf_data.py`), the
deck shows "not updated since <date>" next to it and greys its values.

Manganese: the pptx ticker IMRU5 Comdty is the September 2025 contract, expired (stale since
12 Sep 2025). The deck uses the live 1st generic of the same family, IMR1 Comdty (Zhengzhou
silicon manganese, ZCE, CNY), from the hand export
`data/bloomberg_manual/2026-12-03_manganese_IMR1.xlsx` in the Dropbox data folder (`IMR1_XLSX`
in `perf_data.py`, or `IC_IMR1_XLSX`). The value used on each date is the last close on or before
it. Without the file, Manganese stays on IMRU5. The figure check skips Manganese for this reason.
To extend the series, add the new weeks to that file (same sheet and columns).

## Numbers

`perf_data.py` calls the same helpers as the pptx slides (`performance/*_perf.py`), so the
values match. `tests/test_html_deck_perf.py` checks this.
