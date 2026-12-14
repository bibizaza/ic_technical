"""Refresh the EODHD inputs (spec 11e + KAIROS daily): AGG, EEM (warning light) and BIL (cash) total return, adjusted close.

Adjusted closes change back in time at each dividend, so the full history is fetched again each time.
Usage: python -m research.us_gauge.refresh_canary
"""
import json
import os
import sys
import urllib.request
from datetime import date
import pandas as pd
from research.us_gauge.data import STORE

SYMBOLS = {'AGG.US': 'AGG.US_TR', 'EEM.US': 'EEM.US_TR', 'BIL.US': 'BIL.US_TR'}   # BIL = cash leg (KAIROS daily)


def eodhd_key() -> str:
    """EODHD_API_KEY from the environment (intern PC .env) first; else the market store's Mac lookup."""
    k = os.environ.get('EODHD_API_KEY') or os.environ.get('EODHD_API_TOKEN')
    if k:
        return k
    from market_store import _key
    return _key()


def main():
    sys.path.insert(0, str(STORE))
    from market_store import save
    key = eodhd_key()
    for sym, name in SYMBOLS.items():
        u = f'https://eodhd.com/api/eod/{sym}?api_token={key}&fmt=json&from=1990-01-01'
        rows = json.load(urllib.request.urlopen(u, timeout=120))
        s = pd.Series({r['date']: r['adjusted_close'] for r in rows if r.get('adjusted_close') is not None}, dtype=float)
        s.index = pd.to_datetime(s.index)
        s = s[s.index < pd.Timestamp(date.today())].sort_index()   # drop today's partial bar
        if len(s) < 4000:
            raise RuntimeError(f'{sym}: only {len(s)} rows returned; store not changed')
        save(name, s)
        print(f'{name}: {s.index[0].date()} → {s.index[-1].date()} ({len(s)} rows)')


if __name__ == '__main__':
    main()
