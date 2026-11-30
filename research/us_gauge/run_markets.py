"""The locked gauge (spec 11d / 11e) on 10 other equity markets — pre-registered in spec section 12. One run.

Per market: desired = max(key state x vol size, F floor 50%, S at max(live, 50%), B at 100%), 5-point sizes,
trade next day if the gap is >= 10 points or to / from cash, 10 bp. Versus buy and hold, local cash.
Gates G1-G4 (spec 12). Before anything else, the generic code must reproduce run_t.product() on US inputs.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from research.us_gauge import run_vol
from research.us_gauge.data import load, load_inputs, cash_daily
from research.us_gauge.run_s1 import read_only_external
from research.us_gauge.gauge import dmas_on
from research.us_gauge.run_c import sharpe, floor_weights
from research.us_gauge.run_p import episodes as f_episodes
from research.us_gauge.run_fast import states, to_weights
from research.us_gauge.run_s import shock_episodes
from research.us_gauge.run_b import breadth, deemer_ratio, thrust_days, thrust_episodes
from research.us_gauge.revisions import detect_rolls, revisions, rev_zscore
from research.us_gauge.trading import net_returns
from research.us_gauge.evaluate import bootstrap_not_better
from research.us_gauge.core_slide_data import layer
from research.us_gauge.run_pos import fast_act
from research.us_gauge.run_q import stats

HERE = Path(__file__).resolve().parent
N_PLACEBO, MIN_SHIFT, P_PASS, BOOT_PASS, SHORT_YEARS = 1000, 252, .10 / 10, .25, 15
V2X_FROM, EPS_FROM, ISF_SPLIT = pd.Timestamp('1999-01-04'), pd.Timestamp('2005-04-05'), pd.Timestamp('2001-10-19')

MARKETS = [  # key, name, closes, dividend proxy, cash, fear index, NYSE breadth, earnings key
    ('SXXP', 'STOXX Europe 600', 'BBG_SXXP', .030, 'EU', 'EU', False, True),
    ('SX5E', 'Euro Stoxx 50', 'STOXX50E.INDX', .030, 'EU', 'EU', False, False),
    ('DAX', 'DAX', 'GDAXI.INDX', 0., 'EU', 'EU', False, False),
    ('UKX', 'FTSE 100 (ISF ETF)', 'ISF.LSE_TR', 0., 'GB', 'EU', False, False),
    ('SMI', 'SMI', 'SSMI.INDX', .025, 'CH', 'EU', False, False),
    ('NKY', 'Nikkei 225', 'N225.INDX', .015, 'JP', 'US_LAG', False, False),
    ('EM', 'MSCI EM (EEM ETF)', 'EEM.US_TR', 0., 'US', 'US', False, False),
    ('CN', 'MSCI China (MCHI ETF)', 'MCHI.US_TR', 0., 'US', 'US', False, False),
    ('NDX', 'Nasdaq 100', 'NDX.INDX', .010, 'US', 'US', True, False),
    ('RTY', 'Russell 2000 (IWM ETF)', 'IWM.US_TR', 0., 'US', 'US', True, False),
]
CASH = {  # (series, used up to and including this date); the last segment runs to the end
    'EU': [('FRED_IR3TIB01DEM156N', '1998-12-31'), ('ECB_EURIBOR3M', None)],
    'GB': [('FRED_IR3TIB01GBM156N', None)],
    'CH': [('FRED_IRSTCI01CHM156N', '1999-06-30'), ('FRED_IR3TIB01CHM156N', None)],
    'JP': [('FRED_IRSTCI01JPM156N', '2002-03-31'), ('FRED_IR3TIB01JPM156N', None)],
}


def ld(name):
    with read_only_external():
        return load(name, refresh=False).sort_index().astype(float)


# ---------------------------------------------------------------- the product, any market
def gauge_desired(idx, px, eq_ret, dm, rz, fear, td):
    """Spec 11d on one market. dm (DMAS) and rz (revision z, or None) on the decision days; fear on idx;
    td = breadth thrust days or None. Returns the desired weight on each signal day (before rounding) and parts."""
    days = dm.index
    r_out = pd.Series(True, index=days) if rz is None else ~(rz.reindex(days) >= 0)   # NaN counts as "out"
    cash_d = (dm < 45) & r_out
    s1 = states(days, cash_d, dm < 30, dm, None)
    w1 = to_weights(idx, s1)
    v = run_vol.target_weight(eq_ret)
    half = np.maximum(v.shift(2).fillna(0.), .5)
    epf = f_episodes(idx, s1, fear, fear, px, .5, 30.)
    wf = floor_weights(idx, list(zip(epf.i_entry, epf.i_end)), .5)
    eps_s = shock_episodes(px, w1)
    ws = layer(idx, eps_s, half)
    if td is not None:
        eps_b = thrust_episodes(px, w1, td)
        wb = layer(idx, eps_b, pd.Series(1., index=idx))
    else:
        eps_b, wb = eps_s.iloc[:0], pd.Series(0., index=idx)
    st = s1.reindex(idx).ffill()
    lay = pd.concat([wf.shift(-2), ws.shift(-2), wb.shift(-2)], axis=1).max(axis=1)
    desired = pd.concat([st * v, lay], axis=1).max(axis=1)
    return dict(desired=desired, st=st, v=v, s1=s1, n_f=len(epf), n_s=len(eps_s), n_b=len(eps_b))


def check_us():
    """The generic code must give exactly the product's desired weight on US inputs (run_t.product)."""
    from research.us_gauge.run_t import product
    P = product()
    I, idx = P['inputs'], P['idx']
    days = P['days']
    dm = pd.read_csv(HERE / 'out/dmas_daily_1955.csv', index_col=0, parse_dates=True).iloc[:, 0].reindex(days)
    rz = rev_zscore(revisions(I.fy1, I.fy2, detect_rolls(I.fy1, I.fy2), window=63)).reindex(days)
    br = breadth()
    g = gauge_desired(idx, I.px, I.eq_ret, dm, rz, I.vix, thrust_days(deemer_ratio(br.adv, br.dec)))
    assert np.allclose(g['desired'].fillna(-1), P['base'].fillna(-1)), 'generic gauge differs from the US product'
    print('US check: generic code = run_t.product() (exact).')


# ---------------------------------------------------------------- inputs per market
def closes(name):
    px = ld(name)
    px = px[px.notna() & (px > 0)]
    px = px[~px.index.duplicated()]
    if name == 'ISF.LSE_TR':                         # unadjusted 5:3 split (spec 12)
        px = px.where(px.index >= ISF_SPLIT, px / (5 / 3))
    return px


def local_cash(kind, idx):
    """Daily cash return and the first day it exists."""
    if kind == 'US':
        c = cash_daily(ld('FRED_DTB3'), ld('BIL.US_TR'), idx)
        return c, ld('FRED_DTB3').index[0], ld('BIL.US_TR').index[-1]
    parts, prev = [], None
    for name, upto in CASH[kind]:
        s = ld(name).dropna()
        if prev is not None:
            s = s[s.index > prev]
        if upto is not None:
            s = s[s.index <= pd.Timestamp(upto)]
            prev = pd.Timestamp(upto)
        parts.append(s)
    m = pd.concat(parts).sort_index()
    return (m.reindex(idx, method='ffill') / 100 / 252).rename('cash_ret'), m.index[0], None


def fear_index(kind, idx):
    """VSTOXX (same hours as Europe) from 1999-01-04, US VIX before; US VIX for US markets.
    US VIX for a market that closes before New York (Europe before 1999, Japan) = last VIX close strictly before day t."""
    vix = ld('FRED_VIXCLS').dropna()
    vix_lag = pd.Series(vix.to_numpy(), index=vix.index + pd.Timedelta(days=1)).reindex(idx, method='ffill')
    if kind == 'US':
        return vix.reindex(idx, method='ffill'), vix.index[-1]
    if kind == 'US_LAG':
        return vix_lag, vix.index[-1]
    v2x = ld('BBG_V2X').dropna()
    return vix_lag.where(idx < V2X_FROM, v2x.reindex(idx, method='ffill')), v2x.index[-1]


def sxxp_rev_z(idx):
    fy1, fy2 = ld('BBG_SXXP_EPS_FY1'), ld('BBG_SXXP_EPS_FY2')
    fy2 = fy2.mask(fy2.eq(fy1.reindex(fy2.index, method='ffill')))
    fy1, fy2 = (s.reindex(idx, method='ffill').where(idx >= EPS_FROM) for s in (fy1, fy2))
    return rev_zscore(revisions(fy1, fy2, detect_rolls(fy1, fy2), window=63))


def dmas_cached(key, px, days):
    f = HERE / f'out/dmas_mkt_{key}.csv'
    if f.exists():
        c = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        if c.index.equals(days):
            return c
    c = dmas_on(px, days)
    c.to_csv(f)
    return c


def build(spec, td_all, br_last):
    key, name, src, div, cash_kind, fear_kind, use_b, use_eps = spec
    px = closes(src)
    raw_cash_idx = px.index
    cash0, cash_first, cash_last = local_cash(cash_kind, raw_cash_idx)
    fear0, fear_last = fear_index(fear_kind, raw_cash_idx)
    lasts = [px.index[-1], fear_last] + ([cash_last] if cash_last is not None else []) + \
            ([br_last] if use_b else [])
    end = min(lasts)
    px = px.loc[:end]
    idx = px.index
    r_px = px.pct_change(fill_method=None)
    eq_ret = r_px + div / 252
    cash = cash0.reindex(idx)
    fear = fear0.reindex(idx)
    start = max(idx[252], idx[idx.searchsorted(cash_first)])
    days = idx[idx >= start]
    dm = dmas_cached(key, px, days)
    rz = sxxp_rev_z(idx) if use_eps else None
    td = td_all if use_b else None
    g = gauge_desired(idx, px, eq_ret, dm, rz, fear, td)
    big = r_px[r_px.abs() > .15]
    return dict(key=key, name=name, src=src, div=div, idx=idx, px=px, eq_ret=eq_ret, r_px=r_px, cash=cash,
                days=days, dm=dm, rz=rz, fear=fear, td=td, g=g, big=big, use_eps=use_eps)


# ---------------------------------------------------------------- run one market
def trade(idx, desired, eq_ret, cash):
    w = fast_act(idx, (desired * 20).round() / 20)
    return net_returns(w, eq_ret, cash).where(w.notna()), w


def evaluate(M):
    idx, cash, eq = M['idx'], M['cash'], M['eq_ret']
    start = M['days'][0]                    # spec 12 window: nothing before the first decision day (fix after run 1)
    M['g']['desired'] = M['g']['desired'].where(idx >= start)
    r, w = trade(idx, M['g']['desired'], eq, cash)
    sample = r.dropna().index
    sample = sample[cash.reindex(sample).notna() & eq.reindex(sample).notna()]
    r, bh, c = r.loc[sample], eq.loc[sample], cash.loc[sample]
    mid = sample[len(sample) // 2]
    halves = [(f'{sample[0]:%Y-%m} → {sample[len(sample) // 2 - 1]:%Y-%m}', sample[0], sample[len(sample) // 2 - 1]),
              (f'{mid:%Y-%m} → {sample[-1]:%Y-%m}', mid, sample[-1])]
    sx, dx, cx = stats(r, c)
    sb, db, cb = stats(bh, c)
    hs = [(h, sharpe(bh.loc[a:b], c.loc[a:b]), sharpe(r.loc[a:b], c.loc[a:b])) for h, a, b in halves]
    nb = bootstrap_not_better(r, bh, c)
    rng = np.random.default_rng(7)
    d5 = (M['g']['desired'] * 20).round() / 20
    dd = d5.dropna()
    pl = np.empty(N_PLACEBO)
    for i, s in enumerate(rng.integers(MIN_SHIFT, len(dd) - MIN_SHIFT + 1, size=N_PLACEBO)):
        sh = pd.Series(np.roll(dd.to_numpy(), int(s)), index=dd.index).reindex(idx)
        rp = net_returns(fast_act(idx, sh), eq, cash).reindex(sample)
        pl[i] = sharpe(rp, c)
    p = float((pl >= sx).mean())
    gates = [('G1 Sharpe > buy and hold, full and both halves',
              f'full {sx:.3f} vs {sb:.3f}; ' + '; '.join(f'{h} {x:.3f} vs {b_:.3f}' for h, b_, x in hs),
              sx > sb and all(x > b_ for _, b_, x in hs)),
             ('G2 worst fall shallower than buy and hold', f'{dx:.1%} vs {db:.1%}', dx > db),
             ('G3 bootstrap not-better share < 25%', f'{nb:.1%}', nb < BOOT_PASS),
             (f'G4 placebo p <= {P_PASS:.2f}', f'p = {p:.3f} (placebo median Sharpe {np.median(pl):.3f})', p <= P_PASS)]
    years = len(sample) / 252
    # ---- information only ----
    st, v = M['g']['st'], M['g']['v']
    info = {}
    w_keys = to_weights(idx, M['g']['s1'])
    r_keys = net_returns(w_keys, eq, cash).reindex(sample)
    r_vol, _ = trade(idx, st * v, eq, cash)
    info['build'] = [('Buy and hold', sb), ('Keys only (100% or 0%)', sharpe(r_keys, c)),
                     ('Keys x vol size', sharpe(r_vol.reindex(sample), c)), ('Full gauge', sx)]
    if M['div'] > 0:
        rpo = net_returns(w, M['r_px'], cash).reindex(sample)
        info['price_only'] = (sharpe(rpo, c), sharpe(M['r_px'].reindex(sample), c))
    if M['use_eps']:
        g0 = gauge_desired(idx, M['px'], eq, M['dm'], None, M['fear'], M['td'])
        r0, _ = trade(idx, g0['desired'].where(idx >= start), eq, cash)
        info['no_eps'] = stats(r0.reindex(sample), c)
    ws = w.loc[sample]
    info['trades'] = float((ws.diff().abs() > 1e-9).sum() / years)
    info['cash_share'] = float((ws == 0).mean())
    info['avg_w'] = float(ws.mean())
    info['today'] = (float(w.iloc[-1]), float(d5.iloc[-1]), float(M['dm'].iloc[-1]))
    return dict(r=r, bh=bh, gates=gates, verdict='PASS' if all(g[2] for g in gates) else 'FAIL',
                sx=sx, sb=sb, dx=dx, db=db, cx=cx, cb=cb, p=p, nb=nb, sample=sample, years=years,
                short=years < SHORT_YEARS, info=info)


# ---------------------------------------------------------------- main (one run)
def main():
    check_us()
    br = breadth()
    td_all = thrust_days(deemer_ratio(br.adv, br.dec))
    R, Ms = {}, {}
    for spec in MARKETS:
        M = build(spec, td_all, br.index[-1])
        Ms[spec[0]] = M
        R[spec[0]] = evaluate(M)
        e = R[spec[0]]
        print(f"{spec[0]:5s} {e['verdict']} {e['sample'][0].date()} → {e['sample'][-1].date()} Sharpe {e['sx']:.3f} vs {e['sb']:.3f} p {e['p']:.3f}", flush=True)
    n_pass = sum(R[k]['verdict'] == 'PASS' for k in R)
    overall = 'REPLICATES' if n_pass >= 5 else 'PARTLY REPLICATES' if n_pass >= 1 else 'DOES NOT REPLICATE'
    L = ['# The locked gauge on 10 other equity markets (pre-registered, spec 12, one run)', '',
         f'**Overall: {overall} — {n_pass} of 10 markets PASS.** Rule declared before the run: at least 5 PASS = replicates; '
         '1 to 4 = partly; 0 = does not replicate. The US product does not change in any case.', '',
         'Gauge = spec 11d unchanged (15% vol target on 21 days, DMAS 45 / 30 with month lock, F floor 50%, S at max(live, 50%), '
         'B at 100% for US markets only, 5-point sizes, trade next day if the gap is ≥ 10 points, 10 bp). '
         'Sharpe = excess return over local cash. Code: `run_markets.py`.', '',
         '## Summary', '',
         '| Market | Sample | Years | Sharpe gauge | Sharpe B&H | Worst fall gauge | B&H | Return a year gauge | B&H | Placebo p | Verdict |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for spec in MARKETS:
        k, e = spec[0], R[spec[0]]
        L.append(f"| {spec[1]} | {e['sample'][0]:%Y-%m} → {e['sample'][-1]:%Y-%m-%d} | {e['years']:.1f} | {e['sx']:.2f} | {e['sb']:.2f} | "
                 f"{e['dx']:.1%} | {e['db']:.1%} | {e['cx']:.1%} | {e['cb']:.1%} | {e['p']:.3f} | "
                 f"**{e['verdict']}**{' (short sample)' if e['short'] else ''} |")
    L += ['', '## Gates by market', '']
    for spec in MARKETS:
        k, e, M = spec[0], R[spec[0]], Ms[spec[0]]
        failed = [g[0][:2] for g in e['gates'] if not g[2]]
        L += [f"### {spec[1]}: **{e['verdict']}**" + (f" (fails {', '.join(failed)})" if failed else ''), '',
              f"Closes `{spec[2]}`; dividend proxy {spec[3]:.1%}; cash {spec[4]}; fear index {spec[5]}; "
              f"NYSE breadth {'yes' if spec[6] else 'no'}; earnings key {'yes' if spec[7] else 'no (DMAS alone)'}. "
              f"F / S / B episodes: {M['g']['n_f']} / {M['g']['n_s']} / {M['g']['n_b']}.", '',
              '| Gate | Evidence | Result |', '|---|---|---|']
        L += [f'| {g} | {ev} | {"PASS" if ok else "FAIL"} |' for g, ev, ok in e['gates']]
        L.append('')
    L += ['## Information only (no gate)', '',
          '| Market | B&H | Keys only | Keys x vol | Full gauge | Price only: gauge vs B&H | Trades a year | Days in cash | Average weight | Weight today | Desired today | DMAS today |',
          '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for spec in MARKETS:
        e = R[spec[0]]
        i = e['info']
        po = f"{i['price_only'][0]:.2f} vs {i['price_only'][1]:.2f}" if 'price_only' in i else 'n/a (total return)'
        b = dict(i['build'])
        L.append(f"| {spec[1]} | {b['Buy and hold']:.2f} | {b['Keys only (100% or 0%)']:.2f} | {b['Keys x vol size']:.2f} | {b['Full gauge']:.2f} | {po} | "
                 f"{i['trades']:.1f} | {i['cash_share']:.0%} | {i['avg_w']:.0%} | {i['today'][0]:.0%} | {i['today'][1]:.0%} | {i['today'][2]:.0f} |")
    s0 = R['SXXP']['info']['no_eps']
    L += ['', f"STOXX 600 with DMAS alone (no earnings key): Sharpe {s0[0]:.3f}, worst fall {s0[1]:.1%}, return a year {s0[2]:.1%} "
          f"(with the key: {R['SXXP']['sx']:.3f}, {R['SXXP']['dx']:.1%}, {R['SXXP']['cx']:.1%}).", '',
          '## Data notes (daily moves above 15%, not removed)', '']
    L += [f"- {spec[1]}: " + (', '.join(f'{d.date()} {x:+.0%}' for d, x in Ms[spec[0]]['big'].items()) or 'none') for spec in MARKETS]
    L += ['', 'Window: first decision day = the later of the 252nd trading day and the first cash rate; returns from t + 2; '
          'last day = shortest daily input (US cash BIL, VIX, VSTOXX, NYSE breadth). Halves split at the middle trading day. '
          'US VIX for Europe before 1999 and for Japan = last VIX close strictly before the local day.']
    (HERE / 'RESULTS_markets.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    if '--check' in sys.argv:            # the US equality check only; computes nothing on other markets
        check_us()
        sys.exit(0)
    if '--one-run' not in sys.argv:
        sys.exit('Pre-registered single run: pass --one-run.')
    main()
