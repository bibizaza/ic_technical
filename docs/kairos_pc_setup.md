# KAIROS on the intern PC: setup steps

From 2026-12-14, KAIROS runs on the intern PC, right after the Bloomberg pull of 07:00.
Before, it ran on the Mac at 07:30 and read `master_data.csv` through Dropbox. The Mac slept or
Dropbox was late, so the runs on 2, 9, 10 and 11 Dec 2026 failed.

Code:
- KAIROS: repo `bibizaza/ic_technical`, branch `docs/us-quant-gauge` (commit f63eec5 or later).
- PC job: repo `bibizaza/tactical_equity_spx`, `tools/kairos_step.py`, PR #8.

Do the steps in this order. Do them between 10:00 and 22:00 (no job runs then).

## 1. Get the KAIROS code

In a command window:

```
cd C:\Users\User3\GitHub
git clone https://github.com/bibizaza/ic_technical.git
cd ic_technical
git checkout docs/us-quant-gauge
```

If the folder is already there: `git fetch` then `git checkout docs/us-quant-gauge` then `git pull`.

## 2. Install the packages

Use the same Python as the daily job (`C:\Python313\python.exe`):

```
C:\Python313\python.exe -m pip install pandas numpy playwright
C:\Python313\python.exe -m playwright install chromium
```

Chromium makes the slide picture (PNG) for the email.

## 3. Dropbox: keep the KAIROS folders on the PC

In Dropbox, right-click each folder and choose **Make available offline**:
- `Tools_In_Construction\data\market_store`
- `Tools_In_Construction\kairos\daily`

Reason: on the Mac, a cloud-only file stopped the job. Offline folders stop this.

## 4. Add the settings to the `.env` of `tactical_equity_spx`

Add these lines. Use the real paths of this PC.

```
KAIROS_REPO=C:\Users\User3\GitHub\ic_technical
KAIROS_DROPBOX=C:\Users\User3\Dropbox\Tools_In_Construction
EODHD_API_KEY=<the EODHD key>
```

The email uses `SMTP_USER`, `SMTP_PASS` and `RECIPIENT`, which are already in `.env`
(the old HTEI email). KAIROS goes to the `RECIPIENT` address.

## 5. Get the new PC job

After PR #8 is merged:

```
cd <tactical_equity_spx folder>
git checkout main
git pull
```

## 6. Test once by hand, with no email

```
cd C:\Users\User3\GitHub\ic_technical
set PYTHONPATH=%CD%
set KAIROS_DROPBOX=C:\Users\User3\Dropbox\Tools_In_Construction
set KAIROS_MASTER_CSV=<the MASTER_CSV path from .env>
set EODHD_API_KEY=<the EODHD key>
C:\Python313\python.exe -m research.us_gauge.daily --test --no-email --no-wait
```

Good result: the last line starts with `[TEST] KAIROS US`, for example `[TEST] KAIROS US Fri 11 Dec: HOLD 60%`.
The test writes only to `kairos\daily\test`. Send the last 20 lines to the user if it fails.

## 7. Go live

- The next 07:00 run does the pull and then KAIROS. `status.txt` ends with `KAIROS OK`.
- On the same day, the user turns off the Mac job (one machine only writes the outputs):
  `launchctl bootout gui/$(id -u)/ch.herculis.kairos.daily`
