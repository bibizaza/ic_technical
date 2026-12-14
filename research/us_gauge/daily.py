"""KAIROS US daily run (design: docs/superpowers/specs/2026-11-30-us-gauge-daily-design.md).

Reads the new days from the HTEI master file (pulled by the intern PC at 07:00), joins them to the stored
history in memory, runs the locked computation (spec 11d/11e), saves the slide and one history row, and emails.

Usage (repo root):  PYTHONPATH=. python -m research.us_gauge.daily [--no-wait] [--test] [--no-email]
  --test      subject starts with [TEST]; no history row
  --no-email  build everything, print the subject, send nothing
"""
import argparse
import csv
import os
import re
import smtplib
import ssl
import subprocess
import sys
import time
import traceback
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formatdate, make_msgid
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd

from research.us_gauge import data as DATA
from research.us_gauge.revisions import detect_rolls
from research.us_gauge.kairos_email import build_email

ROOT = Path(__file__).resolve().parents[2]
DROPBOX = DATA.DROPBOX                                     # KAIROS_DROPBOX on the intern PC, else the Mac path
MASTER = Path(os.environ.get('KAIROS_MASTER_CSV') or DROPBOX / 'Optima/tools/factors/master_data.csv')
OUT = DROPBOX / 'kairos' / 'daily'
MASTER_PATH = MASTER                                       # --master (tests only) points elsewhere
MAIL_ENV = Path.home() / '.config/kairos/mail.env'
KEYCHAIN_ITEM = 'quasar-gmail-app'
DEADLINE_HOUR, WAIT_SECONDS = 10, 600
RETRY_TRIES, RETRY_SECONDS = 12, 150                       # file read and email: up to 30 min of retries

# store series -> master column, and the largest relative gap allowed on days both have
TAIL = {'BBG_SPX': 'SPX Index', 'FRED_VIXCLS': 'VIX Index',
        'BBG_SPX_EPS_FY1': 'SPX_BEST_EPS_1FY', 'BBG_SPX_EPS_FY2': 'SPX_BEST_EPS_2FY',
        'BBG_NYSE_ADV': 'NYAADV Index', 'BBG_NYSE_DEC': 'NYADCL Index'}
TOL = {'BBG_SPX': .001, 'FRED_VIXCLS': .01, 'BBG_SPX_EPS_FY1': .005, 'BBG_SPX_EPS_FY2': .005,
       'BBG_NYSE_ADV': .01, 'BBG_NYSE_DEC': .01}
MAX_GAP_BDAYS = 3
# EPS: the PC's BEST_EPS 1FY sits ~2.2% below the hand export (FY2 matches to 0.1%) while daily changes agree
# (first real run, 2026-12-01). So EPS is joined by ratio on the last common day (chain-linking), and checked on
# changes, not levels. A fiscal-year roll after the stored history stops the signal until the user re-downloads.
RATIO_JOIN = ('BBG_SPX_EPS_FY1', 'BBG_SPX_EPS_FY2')
MAX_CHANGE_GAP = .003


def expected_day(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """Last weekday whose New York close has settled (17:30 New York), as in the HTEI updater."""
    now = pd.Timestamp.now(tz='America/New_York') if now is None else now.tz_convert('America/New_York')
    day = now.tz_localize(None).normalize()
    if (now.hour, now.minute) < (17, 30):
        day -= pd.Timedelta(days=1)
    while day.weekday() >= 5:
        day -= pd.Timedelta(days=1)
    return day


def day_status(master: pd.DataFrame, day: pd.Timestamp) -> str:
    """'ok' (all 6 columns there), 'holiday' (the PC row exists, other markets traded, the S&P did not), 'wait'."""
    if day not in master.index:
        return 'wait'
    row = master.loc[[day]].iloc[-1]
    if pd.isna(row.get('SPX Index')):
        return 'holiday' if row.notna().sum() >= 50 else 'wait'
    return 'ok' if row[list(TAIL.values())].notna().all() else 'wait'


def ratio_join(stored: pd.Series, tail: pd.Series) -> tuple[pd.Series, float]:
    """Scale the tail so it equals the stored value on their last common day. NaN ratio if no common day."""
    stored, tail = stored.dropna().sort_index(), tail.dropna().sort_index()
    common = stored.index.intersection(tail.index)
    if not len(common):
        return tail, float('nan')
    k = float(stored.loc[common[-1]] / tail.loc[common[-1]])
    return tail * k, k


def check_join(name: str, stored: pd.Series, tail: pd.Series, n: int = 20) -> list[str]:
    """Problems when the PC values disagree with the stored ones, or leave a gap after the stored history."""
    stored, tail = stored.dropna().sort_index(), tail.dropna().sort_index()
    out = []
    common = stored.index.intersection(tail.index)[-n:]
    if name in RATIO_JOIN:
        if not len(common):
            out.append(f'{TAIL[name]}: no day in common with the stored history, so it cannot be joined.')
        else:
            gap = (np.log(tail.loc[common] / tail.loc[common[0]]) - np.log(stored.loc[common] / stored.loc[common[0]])).abs().max()
            if gap > MAX_CHANGE_GAP:
                out.append(f'{TAIL[name]}: the PC changes differ from the stored ones by {gap:.2%} over '
                           f'{common[0].date()}–{common[-1].date()} (limit {MAX_CHANGE_GAP:.1%}).')
    elif len(common):
        rel = ((tail.loc[common] - stored.loc[common]).abs() / stored.loc[common].abs()).max()
        if rel > TOL[name]:
            d = (tail.loc[common] - stored.loc[common]).abs().idxmax()
            out.append(f'{TAIL[name]}: the PC value {tail.loc[d]:,.2f} differs from the stored {stored.loc[d]:,.2f} '
                       f'on {d.date()} ({rel:.2%}, limit {TOL[name]:.1%}).')
    after = tail.index[tail.index > stored.index[-1]]
    if len(after) and len(pd.bdate_range(stored.index[-1], after[0])) - 2 > MAX_GAP_BDAYS:
        out.append(f'{TAIL[name]}: gap from {stored.index[-1].date()} (stored) to {after[0].date()} (PC).')
    return out


def retry(fn, what: str, tries: int | None = None, pause: float | None = None,
          errors: tuple = (OSError,), never: tuple = ()):
    """Call fn(); on a passing error wait and try again. Raise the last error when all tries fail.
    Why: 3 runs in Dec 2026 failed on a Dropbox lock of master_data.csv (Errno 11) and on no network after wake."""
    tries = RETRY_TRIES if tries is None else tries
    pause = RETRY_SECONDS if pause is None else pause
    for k in range(1, tries + 1):
        try:
            return fn()
        except never:
            raise
        except errors as e:
            if k == tries:
                raise
            print(f'{datetime.now():%H:%M} {what} failed ({type(e).__name__}: {e}); try {k + 1} of {tries} '
                  f'in {pause:.0f} s', flush=True)
            time.sleep(pause)


def read_master() -> pd.DataFrame:
    return retry(lambda: pd.read_csv(MASTER_PATH, index_col='date', parse_dates=True, low_memory=False),
                 'reading master_data.csv')


def load_tails(master: pd.DataFrame) -> tuple[dict, list[str]]:
    """Set data.LIVE_TAIL from the master file; return the stored last dates and the problems."""
    DATA.LIVE_TAIL.clear()
    problems, stored_end = [], {}
    for name, col in TAIL.items():
        stored = DATA.load(name, refresh=False)
        stored_end[name] = stored.dropna().index[-1]
        tail = pd.to_numeric(master[col], errors='coerce')
        problems += check_join(name, stored, tail)
        if name in RATIO_JOIN:
            tail, _ = ratio_join(stored, tail)
        DATA.LIVE_TAIL[name] = tail
    fy1, fy2 = DATA.load('BBG_SPX_EPS_FY1', refresh=False), DATA.load('BBG_SPX_EPS_FY2', refresh=False)
    both = fy1.dropna().index.intersection(fy2.dropna().index)
    fy1, fy2 = fy1.loc[both], fy2.loc[both]
    new_rolls = [d for d in detect_rolls(fy1, fy2) if d > min(stored_end['BBG_SPX_EPS_FY1'], stored_end['BBG_SPX_EPS_FY2'])]
    if new_rolls:
        problems.append(f'S&P earnings: fiscal-year change on {new_rolls[0].date()}. Download SPX BEst EPS FY1/FY2 '
                        'from Bloomberg again (bloomberg_manual) so the join can be checked.')
    return stored_end, problems


def render_png(html: Path, png: Path) -> None:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={'width': 1280, 'height': 720})
        pg.goto(html.as_uri())
        pg.wait_for_timeout(500)
        pg.screenshot(path=str(png), full_page=True)
        b.close()


def mail_settings() -> tuple[str, list[str], str]:
    """Intern PC: SMTP_USER / SMTP_PASS / RECIPIENT from its .env (as the old HTEI email).
    Mac: ~/.config/kairos/mail.env and the Keychain."""
    e = os.environ
    if e.get('SMTP_USER') and e.get('SMTP_PASS') and e.get('RECIPIENT'):
        return (e['SMTP_USER'].strip(), [t.strip() for t in e['RECIPIENT'].split(',') if t.strip()],
                e['SMTP_PASS'].strip())
    env = dict(l.split('=', 1) for l in MAIL_ENV.read_text().splitlines() if '=' in l and not l.startswith('#'))
    pw = os.environ.get('KAIROS_GMAIL_APP_PASSWORD') or subprocess.run(
        ['security', 'find-generic-password', '-s', KEYCHAIN_ITEM, '-w'], capture_output=True, text=True, timeout=10).stdout.strip()
    if not pw:
        raise RuntimeError(f'No Gmail app password (Keychain item {KEYCHAIN_ITEM}).')
    return env['KAIROS_MAIL_FROM'].strip(), [t.strip() for t in env['KAIROS_MAIL_TO'].split(',') if t.strip()], pw


def html_to_text(html: str) -> str:
    t = re.sub(r'(?i)<br\s*/?>|</(div|tr|p|h\d)>', '\n', html)
    t = unescape(re.sub(r'<[^>]+>', ' ', t))
    lines = [re.sub(r'[ \t]+', ' ', l).strip() for l in t.splitlines()]
    return '\n'.join(l for l in lines if l)


def send(subject: str, html: str, png: Path | None) -> None:
    frm, to, pw = mail_settings()
    msg = MIMEMultipart('mixed')
    msg['Subject'], msg['From'], msg['To'] = subject, frm, ', '.join(to)
    msg['Date'] = formatdate(localtime=True)
    msg['Message-ID'] = make_msgid(domain=frm.split('@')[-1])
    body = MIMEMultipart('alternative')                    # plain text + HTML: fewer spam flags
    body.attach(MIMEText(html_to_text(html), 'plain', 'utf-8'))
    body.attach(MIMEText(html, 'html', 'utf-8'))
    msg.attach(body)
    if png and png.exists():
        img = MIMEImage(png.read_bytes(), 'png')
        img.add_header('Content-Disposition', 'attachment', filename=png.name)
        msg.attach(img)
    def once():
        with smtplib.SMTP('smtp.gmail.com', 587, timeout=30) as s:
            s.starttls(context=ssl.create_default_context())
            s.login(frm, pw)
            s.send_message(msg)
    retry(once, 'sending the email', errors=(OSError, smtplib.SMTPException),
          never=(smtplib.SMTPAuthenticationError,))    # a wrong password does not heal by waiting


def append_history(D: dict) -> None:
    path = OUT / 'signals_history.csv'
    n = D['now']
    T = D.get('trades', [])
    trade = f'{T[-1]["frm"]:.2f}->{T[-1]["to"]:.2f}' if T and T[-1]['signal'] == D['asof'] else ''
    row = dict(date=D['asof'], held=n['weight'], target=n['desired'], target_raw=n['desired_raw'], sigma21=round(n['sigma21'], 5),
               dmas=n['dmas'], rev_z=round(n['rev_z'], 4), canary=n.get('canary'), trade=trade,
               written=datetime.now().isoformat(timespec='seconds'))
    new = not path.exists()
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def already_done(day: pd.Timestamp) -> bool:
    path = OUT / 'signals_history.csv'
    return path.exists() and str(day.date()) in pd.read_csv(path, usecols=['date'])['date'].astype(str).values


def run(wait: bool, test: bool, email: bool) -> int:
    from research.us_gauge import core_slide_data as C
    sys.path.insert(0, str(ROOT / 'mockups'))
    import build_core_slide as S

    out = OUT / 'test' if test else OUT
    out.mkdir(parents=True, exist_ok=True)
    day = expected_day()
    if not test and already_done(day):
        print(f'{day.date()}: already sent. Nothing to do.')
        return 0
    master = read_master()
    status = day_status(master, day)
    while status == 'wait' and wait and datetime.now().hour < DEADLINE_HOUR:
        print(f'{datetime.now():%H:%M} waiting for the PC data for {day.date()}...', flush=True)
        time.sleep(WAIT_SECONDS)
        master = read_master()
        status = day_status(master, day)
    if status == 'holiday':
        print(f'{day.date()}: US market closed. No email.')
        return 0
    tag = '[TEST] ' if test else ''
    problems = []
    if status == 'wait':
        problems.append(f'The PC data for {day.date()} is missing or incomplete at {datetime.now():%H:%M} '
                        f'(columns: {", ".join(TAIL.values())}).')
    try:
        from research.us_gauge import refresh_canary
        refresh_canary.main()
    except Exception as e:                                # stale EODHD data is shown in the email, not fatal
        print(f'EODHD refresh failed: {e}')
    stored_end, join_problems = load_tails(master)
    problems += join_problems
    json_path, html_path, png = out / 'kairos_us.json', out / 'kairos_us_slide.html', out / 'kairos_us_slide.png'
    D = None
    if not problems:
        D = C.main(json_path=json_path, research=False)
        if D['asof'] != str(day.date()):
            problems.append(f'The computation ends on {D["asof"]}, not on {day.date()}.')
    if problems:
        D = D or {'asof': str(day.date()), 'now': {'weight': float('nan'), 'desired': float('nan'), 'sigma21': float('nan')}}
        subject, html = build_email(D, problems=problems)
        png = None
    else:
        S.main(json_path, html_path)
        render_png(html_path, png)
        last = lambda name: str(DATA.load(name, refresh=False).dropna().index[-1].date())
        dates = {'S&P': last('BBG_SPX'), 'VIX': last('FRED_VIXCLS'), 'EPS': last('BBG_SPX_EPS_FY1'),
                 'Breadth': D['breadth_asof'], 'T-Bills': last('BIL.US_TR'), 'AGG/EEM': D['now']['canary_asof']}
        subject, html = build_email(D, D.get('perf'), dates)
    subject = tag + subject
    (out / 'kairos_us_email.html').write_text(html)
    print(subject)
    if email:
        send(subject, html, png)
        print('email sent')
    if not problems and not test:
        append_history(D)
    return 1 if problems else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-wait', action='store_true')
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--no-email', action='store_true')
    ap.add_argument('--master', help='another master file (tests only; implies --test)')
    a = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):                # Windows console (intern PC): print → and · safely
        if (getattr(stream, 'encoding', '') or '').lower() != 'utf-8' and hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    global MASTER_PATH
    if a.master:
        MASTER_PATH, a.test = Path(a.master), True
    try:
        sys.exit(run(wait=not a.no_wait, test=a.test, email=not a.no_email))
    except Exception:
        err = traceback.format_exc()
        print(err, file=sys.stderr)
        if not a.no_email:
            day = expected_day()
            subject, html = build_email({'asof': str(day.date()), 'now': {'weight': float('nan'), 'desired': float('nan'),
                                         'sigma21': float('nan')}}, problems=[err.strip().splitlines()[-1]])
            send(('[TEST] ' if a.test else '') + subject, html, None)
        sys.exit(2)


if __name__ == '__main__':
    main()
