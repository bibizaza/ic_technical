# KAIROS: daily update and email for the US gauge (design, 2026-11-30)

Name: **KAIROS** (Greek for "the right moment to act"), chosen by the user on 2026-11-30. KAIROS US = the US gauge of spec 11d/11e.

## Why

The US gauge (spec 11d, locked in 11e) trades on any day when the target moves 10 points or more from the held weight. So the signal must be computed every trading day, not only for the Wednesday committee. The user wants a daily email, like the HTEI email. KAIROS replaces HTEI: the HTEI scores and email stop (user decision, 2026-11-30); other markets come back through KAIROS when they pass their own tests.

## Approaches

1. **The intern PC pulls the Bloomberg-only inputs (picked by the user).** The HTEI updater already pulls Bloomberg each morning into `master_data.csv`. We add 4 columns. The gauge then runs on its own every day.
2. Keep the Bloomberg-only inputs as manual downloads, and warn when they are old. Rejected: the cash signal can be wrong if a download is forgotten.

## Inputs and where they come from each day

| Gauge input | Daily source |
|---|---|
| S&P 500 price (`BBG_SPX`) | `master_data.csv` column `SPX Index` (already there) |
| VIX (`FRED_VIXCLS`) | `master_data.csv` column `VIX Index` (already there; 99.9% match) |
| S&P BEst EPS FY1 / FY2 | **new** columns `SPX_BEST_EPS_1FY`, `SPX_BEST_EPS_2FY` = `SPX Index` `BEST_EPS` with override `BEST_FPERIOD_OVERRIDE` = `1FY` / `2FY` |
| NYSE advancing / declining issues | **new** columns `NYAADV Index`, `NYADCL Index` (`PX_LAST`) |
| T-bill ETF, AGG, EEM total return | EODHD adjusted close (as `refresh_canary.py`), BIL added |
| Shiller dividend | stored, monthly, carried forward (no change) |

The stored history (market_store) stays as it is. The daily job joins the new days from `master_data.csv` to the stored history in memory. Where both have a value for the same day, they must agree (price and VIX within 0.1%, EPS within 0.5%, NYSE counts exact). If not, the job does not compute the signal and the email says why.

## Part A: HTEI updater (repo `tactical_equity_spx`)

- `data_layer/update_master.py`: a `SPECIAL_COLUMNS` entry may carry overrides as a third item. Requests are grouped by field, overrides and start date. Old two-item entries work as before.
- Add the 2 EPS entries. The 2 NYSE columns need no entry (they end in ` Index`).
- Tests in `tests/test_update_master.py`.
- `tools/run_daily_pc.py`: keep the Bloomberg pull only. Remove the HTEI scores, the HTEI email and the HTEI signal files from the daily run (user decision, 2026-11-30). The code stays in git, so it can be turned back on.
- Branch from `main`, pull request. Deploy: back up, then copy the file to the live Dropbox path `Tools_In_Construction/data/update_master.py`, and add the 4 empty columns to `master_data.csv`. Do it when no writer runs (not near 07:00 or 22:30). The updater fills the last 10 business days on its next run, so the new columns join the stored history with no gap (stored EPS ends 2026-11-20, NYSE 2026-11-16).

## Part B: daily gauge job (repo `ic_technical`, branch `docs/us-quant-gauge`)

- `research/us_gauge/daily.py`:
  1. Wait until `master_data.csv` has the last settled New York close in all 6 columns (check every 10 minutes, stop at 10:00).
  2. Refresh BIL, AGG, EEM from EODHD.
  3. Join the new days, check the overlap, extend the daily DMAS file.
  4. Run the locked computation (`core_slide_data.py`) and rebuild the slide PNG.
  5. Add one row to `Tools_In_Construction/kairos/daily/signals_history.csv`.
  6. Send the email.
- Email (code `research/us_gauge/kairos_email.py`, mockups in `mockups/kairos_email/`):
  - Subject: `KAIROS US Mon 30 Nov: HOLD 75%`, `KAIROS US Mon 30 Nov: TRADE 75% → 65% on Tue 1 Dec`, or `KAIROS US Mon 30 Nov: NO SIGNAL`.
  - Body, top to bottom: state (HOLD / TRADE / NO SIGNAL) and the weight; size today (bar, no-trade zone, today's target, why); what would make us trade (volatility levels for the next size change, the cash rule); stay invested or cash (trend and earnings keys); stress warning light (information only); track record this year (KAIROS vs S&P 500, return and worst fall, last 3 trades); footer with the timing rule and the date of each input.
  - Email-safe HTML: tables and inline styles only, no SVG. The slide PNG is attached.
  - NO SIGNAL: if data is missing or does not agree, the email lists the problems and says not to trade on it.
- Mail: the Gmail setup that QUASAR already uses on the Mac (`~/.config/quasar/news.env`), sent to the same address. No new password.
- Schedule: launchd `ch.herculis.kairos.daily`, Tuesday to Saturday at 07:30, under `caffeinate`. If the Mac sleeps, it runs when the Mac wakes.

## Not changed

No rule, threshold or layer of the gauge (spec 11e lock). No other project reads the HTEI signal files in production (only research scripts).

## Left to the builder

File layout inside `daily.py`, the HTML of the email, log paths.

## Built (2026-11-30)

- PC: `tactical_equity_spx` PR #7 (branch `feat/kairos-bbg-columns`). Live updater deployed to Dropbox (version `kairos-2026-11-30`); 4 empty columns added to `master_data.csv`. Backups: `master_data.bak_kairos_20261130_1455.csv`, `update_master.py.bak_kairos_20261130_1455`. The HTEI cut in `run_daily_pc.py` is live only after the PC runs `git pull`.
- Mac: `research/us_gauge/daily.py`, launchd `~/Library/LaunchAgents/ch.herculis.kairos.daily.plist` (Tue–Sat 07:30), log `~/Library/Logs/kairos_daily.log`, outputs `Tools_In_Construction/kairos/daily/`. Mail settings `~/.config/kairos/mail.env`; password from the Keychain item `quasar-gmail-app`.
- Research runs are unchanged: `data.LIVE_TAIL` is empty unless `daily.py` fills it; `core_slide_data.main()` gives the same files as before plus a `perf` field.
- First check on the first real run: the PC's `SPX_BEST_EPS_1FY/2FY` must match the stored hand export on 2026-11-17..20 (limit 0.5%), else the email says NO SIGNAL.
- 2026-12-01, first real run: NO SIGNAL. The PC's `SPX_BEST_EPS_1FY` is 2.2% below the hand export (355.25 vs 363.41 on 2026-11-17); `2FY` matches to 0.1%, and daily changes agree. Fix (commit 9560478): EPS joined by ratio on the last common day, checked on changes (limit 0.3%), and a fiscal-year roll after the stored history gives NO SIGNAL until the user downloads EPS again. Open: find the Bloomberg setting that makes 1FY equal to the chart export.

## Move to the intern PC (user decision, 2026-12-14)

- Why: the Mac job read `master_data.csv` through Dropbox. Runs on 2, 9, 10 and 11 Dec failed: the Mac slept, and a cloud-only file cannot be downloaded by a background launchd job (`Errno 11 Resource deadlock avoided`). A retry (bd722b3) did not help.
- Now: the PC job (`tactical_equity_spx/tools/run_daily_pc.py`, PR #8) runs KAIROS right after the pull, through `tools/kairos_step.py`. KAIROS reads paths, mail and EODHD key from settings (f63eec5); the Mac paths stay the defaults.
- Setup steps: `docs/kairos_pc_setup.md`. The Mac job `ch.herculis.kairos.daily` stays on until the PC sends a good email; then it is turned off.
- No rule, threshold or layer of the gauge changes (spec 11e lock).
