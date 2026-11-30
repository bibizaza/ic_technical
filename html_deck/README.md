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

Each asset class has two pages:

1. **This week**: ranked bars and a table of all periods. Period switch 1W to YTD.
2. **Since 1 January**: the year-so-far lines and the YTD ranking. Click a legend name to hide a line.

| Asset class | Replaces in the pptx | Extra switches |
|---|---|---|
| Equities | weekly bar, historical table, YTD evolution, FX impact EUR, FX impact CHF | currency Local / EUR / CHF (both pages) |
| Currencies | weekly, historical | |
| Crypto | weekly, historical, YTD evolution | lines Main / All |
| Rates | weekly, historical | maturity 2Y / 10Y / 30Y for the lines |
| Credit | weekly, historical | |
| Commodities | weekly, historical, YTD evolution | lines Main / All |

Click any name or bar: a side panel shows all periods and that name's year so far.
Press F for full screen; arrow keys move between slides; Esc leaves.

The PDF prints each page as it opens (1W, local currency), then an appendix page with
the equity returns in EUR and CHF.

## Numbers

`perf_data.py` calls the same helpers as the pptx slides (`performance/*_perf.py`), so the
values match. `tests/test_html_deck_perf.py` checks this.
