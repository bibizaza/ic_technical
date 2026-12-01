# HTML Technical Update (pilot): performance part

One HTML file that works offline (data, Chart.js and images inside), plus a PDF printed
from the same HTML. The PowerPoint pipeline is not changed.

## Run

```bash
conda run -n ptf_opt python -m html_deck.build                  # last date in master_prices.csv
conda run -n ptf_opt python -m html_deck.build --date 2026-11-25
conda run -n ptf_opt python -m html_deck.build --no-pdf
```

Output: `outputs/html_deck/IC_Technical_Performance_<date>.html` and `.pdf` (`--out` to change).
Input: `master_prices.csv` and `ic_file.xlsx` in the Dropbox `ic` folder (or `IC_DROPBOX_PATH`),
the same files the pptx uses. No Bloomberg call.

## What is in it

Each asset class has three pages. One page, one message:

1. **This week**: one ranking, best at the top (rates: biggest fall in yield at the top).
2. **All periods**: one table with YTD first, then 1W, MTD, 1M, 3M, 6M, 1Y and a last column you
   switch between 3Y and 5Y (total, not per year). Click a column name to rank by it
   (default YTD). Groups (rates by country, credit IG/HY, commodity types) stay together.
3. **Year to date**: the YTD ranking next to the year-so-far lines. The dot next to a name
   is the colour of its line; point at a name to light up its line.

Click any name for its detail panel.

| Asset class | Replaces in the pptx | Switches |
|---|---|---|
| Equities | weekly bar, historical table, YTD evolution, FX impact EUR, FX impact CHF | currency Local / EUR / CHF (pages 2 and 3) |
| Currencies | weekly, historical | |
| Crypto | weekly, historical, YTD evolution | lines Main / All |
| Rates | weekly, historical | maturity 2Y / 10Y / 30Y for the lines |
| Credit | weekly, historical | |
| Commodities | weekly, historical, YTD evolution | lines Main / All |

Click any name or bar: a side panel shows all periods and that name's year so far.
Press F for full screen; arrow keys move between slides; Esc leaves.

The PDF prints the 18 pages as they open (local currency; the table shows both 3Y and
5Y), then one appendix page with the equity returns in EUR and CHF.

MTD, 3Y and 5Y are not in the pptx. They use the same rules as its 12M and YTD
(`extras()` in `perf_data.py`). Names with a short history (Gold, Silver, Swiss rates,
some coins) show "–" for 3Y or 5Y.

## Numbers

`perf_data.py` calls the same helpers as the pptx slides (`performance/*_perf.py`), so the
values match. `tests/test_html_deck_perf.py` checks this.
