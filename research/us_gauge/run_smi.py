"""SMI with its own second key — pre-registered in spec 12CH (batch of 2). One run.

Base = the SMI gauge of spec 12 (DMAS alone as the key). A = earnings key (SMI BEst EPS) + VSMI as the fear
index. B = franc key (EURCHF 63-day change, 5-year z; out when the franc strengthens). Each test vs the base.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from research.us_gauge.run_markets import MARKETS, build, gauge_desired, trade, ld
from research.us_gauge.run_c import sharpe
from research.us_gauge.revisions import detect_rolls, revisions, rev_zscore
from research.us_gauge.evaluate import bootstrap_not_better
from research.us_gauge.run_q import stats

HERE = Path(__file__).resolve().parent
N_PLACEBO, MIN_SHIFT, P_PASS, BOOT_PASS, MAX_GAP_DAYS = 1000, 252, .10 / 2, .25, 10


def lagged(s: pd.Series, idx) -> pd.Series:
    """Last value strictly before each day of idx."""
    s = s.dropna().sort_index()
    return pd.Series(s.to_numpy(), index=s.index + pd.Timedelta(days=1)).reindex(idx, method='ffill')


def clean_start(s: pd.Series) -> pd.Timestamp:
    """First date after which the series has no gap longer than MAX_GAP_DAYS calendar days."""
    d = s.dropna().index
    gaps = d.to_series().diff().dt.days
    big = gaps[gaps > MAX_GAP_DAYS]
    return d[0] if big.empty else big.index[-1]


def key_a(idx):
    try:
        fy1, fy2, v3x = ld('BBG_SMI_EPS_FY1'), ld('BBG_SMI_EPS_FY2'), ld('BBG_V3X')
    except Exception as e:
        raise SystemExit(f'Bloomberg SMI file not stored yet ({e}). Download it first (spec 12CH).')
    fy2 = fy2.mask(fy2.eq(fy1.reindex(fy2.index, method='ffill')))
    start = max(clean_start(fy1), clean_start(fy2))
    f1, f2 = (s.reindex(idx, method='ffill').where(idx >= start) for s in (fy1, fy2))
    rolls = detect_rolls(f1, f2)
    return rev_zscore(revisions(f1, f2, rolls, window=63)), v3x.dropna(), start, rolls


def key_b(idx):
    eurchf = ld('FRED_DEXSZUS') * ld('FRED_DEXUSEU')           # CHF per USD x USD per EUR = CHF per EUR
    e = lagged(eurchf, idx)
    return rev_zscore(np.log(e / e.shift(63)).rename('chf'))


def run_test(M, z, fear, base_r, label):
    idx, eq, cash, days = M['idx'], M['eq_ret'], M['cash'], M['days']
    zd = z.reindex(days)
    first = zd.first_valid_index()
    des = lambda zz: gauge_desired(idx, M['px'], eq, M['dm'], zz, fear, None)['desired'].where(idx >= days[0])
    r, w = trade(idx, des(zd), eq, cash)
    s0 = idx[idx.get_loc(first) + 2]
    sample = r.loc[s0:].dropna().index
    sample = sample[base_r.reindex(sample).notna()]
    rx, rb, bh, c = r.loc[sample], base_r.loc[sample], eq.loc[sample], cash.loc[sample]
    h = len(sample) // 2
    halves = [(f'{sample[0]:%Y-%m} → {sample[h - 1]:%Y-%m}', sample[0], sample[h - 1]), (f'{sample[h]:%Y-%m} → {sample[-1]:%Y-%m}', sample[h], sample[-1])]
    sx, dx, cx = stats(rx, c)
    sb, db, cb = stats(rb, c)
    sh, dh, ch = stats(bh, c)
    hs = [(nm, sharpe(rb.loc[a:b], c.loc[a:b]), sharpe(rx.loc[a:b], c.loc[a:b])) for nm, a, b in halves]
    nb = bootstrap_not_better(rx, rb, c)
    zz = zd.dropna()
    rng = np.random.default_rng(7)
    pl = np.empty(N_PLACEBO)
    for i, s in enumerate(rng.integers(MIN_SHIFT, len(zz) - MIN_SHIFT + 1, size=N_PLACEBO)):
        zs = pd.Series(np.roll(zz.to_numpy(), int(s)), index=zz.index).reindex(days)
        pl[i] = sharpe(trade(idx, des(zs), eq, cash)[0].reindex(sample), c)
    p = float((pl >= sx).mean())
    gates = [('G1 Sharpe > base, window and both halves', f'window {sx:.3f} vs {sb:.3f}; ' + '; '.join(f'{nm} {x:.3f} vs {b_:.3f}' for nm, b_, x in hs),
              sx > sb and all(x > b_ for _, b_, x in hs)),
             ('G2 worst fall not deeper than base by > 2 pts', f'{dx:.1%} vs {db:.1%}', dx >= db - .02),
             ('G3 bootstrap not-better share < 25%', f'{nb:.1%}', nb < BOOT_PASS),
             (f'G4 placebo p <= {P_PASS:.2f}', f'p = {p:.3f} (placebo median Sharpe {np.median(pl):.3f})', p <= P_PASS),
             ('G5 Sharpe > buy and hold', f'{sx:.3f} vs {sh:.3f}', sx > sh)]
    ws = w.loc[sample]
    return dict(label=label, sample=sample, gates=gates, verdict='PASS' if all(g[2] for g in gates) else 'FAIL',
                sx=sx, sb=sb, sh=sh, dx=dx, db=db, dh=dh, cx=cx, cb=cb, ch=ch, p=p,
                out_share=float((~(zd.loc[first:] >= 0)).mean()),
                trades=float((ws.diff().abs() > 1e-9).sum() / (len(sample) / 252)), today=float(w.iloc[-1]),
                z_today=float(zd.iloc[-1]) if pd.notna(zd.iloc[-1]) else np.nan)


def main():
    spec = next(m for m in MARKETS if m[0] == 'SMI')
    M = build(spec, None, None)
    idx, days = M['idx'], M['days']
    za, v3x, eps_start, rolls = key_a(idx)
    zb = key_b(idx)
    fear_a = M['fear'].where(idx < v3x.index[0], v3x.reindex(idx, method='ffill'))
    base_r, base_w = trade(idx, M['g']['desired'].where(idx >= days[0]), M['eq_ret'], M['cash'])
    print(f'EPS used from {eps_start.date()}; rolls: {[str(d.date()) for d in rolls]}; VSMI from {v3x.index[0].date()}', flush=True)
    A = run_test(M, za, fear_a, base_r, 'A earnings key + VSMI')
    print('A', A['verdict'], flush=True)
    B = run_test(M, zb, M['fear'], base_r, 'B franc key')
    print('B', B['verdict'], flush=True)
    # information only: both keys (in if either key is in)
    both_in = (za.reindex(days) >= 0) | (zb.reindex(days) >= 0)
    zc = pd.Series(np.where(both_in, 1., -1.), index=days).where(za.reindex(days).notna() | zb.reindex(days).notna())
    rc, _ = trade(idx, gauge_desired(idx, M['px'], M['eq_ret'], M['dm'], zc, fear_a, None)['desired'].where(idx >= days[0]), M['eq_ret'], M['cash'])
    common = A['sample'].intersection(B['sample'])
    cc = M['cash'].loc[common]
    sc = stats(rc.loc[common], cc)
    L = ['# SMI with its own second key (pre-registered, spec 12CH, batch of 2, one run)', '',
         f"**A (earnings key + VSMI): {A['verdict']}. B (franc key): {B['verdict']}.** Consequence (declared before the run): "
         'PASS → proposed to the user as the SMI gauge (the higher Sharpe if both pass); FAIL → rejected list.', '',
         f'Base = the SMI gauge of spec 12 (DMAS alone), inputs to {idx[-1].date()}. 10 bp, CH cash. '
         f'A: SMI BEst EPS used from {eps_start.date()} (first date with no gap > {MAX_GAP_DAYS} days in FY1 and FY2); '
         f'{len(rolls)} fiscal-year rolls found; VSMI from {v3x.index[0].date()}. B: EURCHF from FRED (lagged one day). Code: `run_smi.py`.', '']
    for T in (A, B):
        failed = [g[0][:2] for g in T['gates'] if not g[2]]
        L += [f"## {T['label']}: **{T['verdict']}**" + (f" (fails {', '.join(failed)})" if failed else ''), '',
              '| Gate | Evidence | Result |', '|---|---|---|']
        L += [f'| {g} | {e} | {"PASS" if ok else "FAIL"} |' for g, e, ok in T['gates']]
        L += ['', f"| {T['sample'][0].date()} → {T['sample'][-1].date()} | Base (spec 12) | {T['label']} | Buy and hold |", '|---|---:|---:|---:|',
              f"| Sharpe | {T['sb']:.2f} | {T['sx']:.2f} | {T['sh']:.2f} |",
              f"| Return a year | {T['cb']:.1%} | {T['cx']:.1%} | {T['ch']:.1%} |",
              f"| Worst fall | {T['db']:.1%} | {T['dx']:.1%} | {T['dh']:.1%} |",
              f"| Share of days the key is out | | {T['out_share']:.0%} | |",
              f"| Trades a year | | {T['trades']:.1f} | |",
              f"| Weight today / key z today | | {T['today']:.0%} / {T['z_today']:+.2f} | |", '']
    L += ['## Information only: both keys together (not a test)', '',
          f'Cash only if DMAS < 45 AND earnings out AND franc out, VSMI fear index, {common[0].date()} → {common[-1].date()}: '
          f'Sharpe {sc[0]:.3f}, worst fall {sc[1]:.1%}, return a year {sc[2]:.1%}.']
    (HERE / 'RESULTS_smi.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    if '--one-run' not in sys.argv:
        sys.exit('Pre-registered single run: pass --one-run.')
    main()
