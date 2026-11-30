"""Store the extra inputs for the other-markets run (spec 12): ETF total returns (EODHD adjusted close)
and two free FRED call-money rates. Writes to market_store; the key is never printed.

Usage: python -m research.us_gauge.markets_ingest
"""
import io
import json
import sys
import urllib.request
from datetime import date
import pandas as pd
from research.us_gauge.data import STORE

ETFS = {'ISF.LSE': 'ISF.LSE_TR', 'IWM.US': 'IWM.US_TR', 'MCHI.US': 'MCHI.US_TR'}
FRED = ('IRSTCI01JPM156N', 'IRSTCI01CHM156N')


def main():
    sys.path.insert(0, str(STORE))
    from market_store import _key, save
    for sym, name in ETFS.items():
        u = f'https://eodhistoricaldata.com/api/eod/{sym}?api_token={_key()}&fmt=json&from=1900-01-01'
        rows = json.load(urllib.request.urlopen(u, timeout=120))
        s = pd.Series({r['date']: r['adjusted_close'] for r in rows if r.get('adjusted_close') is not None}, dtype=float)
        s.index = pd.to_datetime(s.index)
        s = s[s.index < pd.Timestamp(date.today())].sort_index()
        if len(s) < 3000:
            raise RuntimeError(f'{sym}: only {len(s)} rows returned; store not changed')
        save(name, s)
        print(f'{name}: {s.index[0].date()} -> {s.index[-1].date()} ({len(s)} rows)')
    for sid in FRED:
        raw = urllib.request.urlopen(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}', timeout=120).read().decode()
        df = pd.read_csv(io.StringIO(raw), index_col=0, parse_dates=True)
        s = pd.to_numeric(df.iloc[:, 0], errors='coerce').dropna()
        save(f'FRED_{sid}', s)
        print(f'FRED_{sid}: {s.index[0].date()} -> {s.index[-1].date()} ({len(s)} rows)')


if __name__ == '__main__':
    main()
