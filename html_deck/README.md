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

| HTML slide | Replaces in the pptx | Extra layers in the HTML |
|---|---|---|
| At a glance | (new) | period switch; click a box to open its slide |
| Equities | weekly bar, historical table, YTD evolution, FX impact EUR, FX impact CHF | period 1W to YTD, YTD path, currency Local / EUR / CHF |
| Currencies | weekly, historical | period, YTD path |
| Crypto | weekly, historical, YTD evolution | period, YTD path |
| Rates | weekly, historical | period, YTD path (10Y by default) |
| Credit | weekly, historical | period, YTD path |
| Commodities | weekly, historical, YTD evolution | period, YTD path |

Click any name or bar: a side panel shows all periods and that name's year so far.
Press F for full screen; arrow keys move between slides; Esc leaves.

The PDF prints each slide as it opens (1W, local currency), then an appendix with every
hidden layer: the YTD path of each class and the equity returns in EUR and CHF.

## Numbers

`perf_data.py` calls the same helpers as the pptx slides (`performance/*_perf.py`), so the
values match. `tests/test_html_deck_perf.py` checks this.
