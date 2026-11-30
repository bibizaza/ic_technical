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

Each asset class has two pages. One page, one message, one order:

1. **This week**: one ranking, best at the top (rates: biggest fall in yield at the top).
   No table and no switches.
2. **Year to date**: the YTD ranking next to the year-so-far lines. The dot next to a name
   is the colour of its line; point at a name to light up its line.

The table with all periods (1W to YTD) is in the PDF appendix, and opens in the HTML
when you click a name.

| Asset class | Replaces in the pptx | Switches (YTD page) |
|---|---|---|
| Equities | weekly bar, historical table, YTD evolution, FX impact EUR, FX impact CHF | currency Local / EUR / CHF |
| Currencies | weekly, historical | |
| Crypto | weekly, historical, YTD evolution | lines Main / All |
| Rates | weekly, historical | maturity 2Y / 10Y / 30Y for the lines |
| Credit | weekly, historical | |
| Commodities | weekly, historical, YTD evolution | lines Main / All |

Click any name or bar: a side panel shows all periods and that name's year so far.
Press F for full screen; arrow keys move between slides; Esc leaves.

The PDF prints the 12 pages as they open (local currency), then the appendix: one
all-periods table per asset class and the equity returns in EUR and CHF.

## Numbers

`perf_data.py` calls the same helpers as the pptx slides (`performance/*_perf.py`), so the
values match. `tests/test_html_deck_perf.py` checks this.
