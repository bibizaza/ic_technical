"""KAIROS daily email (design 2026-11-30): subject + HTML from the core slide data (spec 11d/11e).

Email-safe: tables and inline styles only, no SVG, no CSS classes, no web fonts.
"""
from datetime import date, timedelta
from html import escape

INK, SUB, MUTED, LINE, CANVAS = '#171717', '#525252', '#737373', '#E5E5E5', '#FAFAFA'
NAVY, GOLD = '#0B1F3A', '#C9A227'
GREEN, AMBER, RED, SLATE = '#059669', '#D97706', '#DC2626', '#94A3B8'
FONT = "-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"


def _d(s: str) -> str:
    x = date.fromisoformat(s)
    return f'{x.strftime("%a")} {x.day} {x.strftime("%b")}'


def _next_bday(s: str) -> str:
    x = date.fromisoformat(s) + timedelta(days=1)
    while x.weekday() > 4:
        x += timedelta(days=1)
    return str(x)


def _pct(x: float, signed=False) -> str:
    return (f'{x:+.1%}' if signed else f'{x:.0%}').replace('-', '−')


def _pill(text: str, color: str) -> str:
    return (f'<span style="display:inline-block;padding:2px 8px;border-radius:10px;border:1px solid {color};'
            f'color:{color};font-size:11px;font-weight:700;letter-spacing:.04em">{text}</span>')


def _zone_bar(held: float, target: float) -> str:
    """0-100% bar in 5-point cells: gold = held; under it, the no-trade zone (held ± 10 pts); ▼ = today's target."""
    lo, hi = max(held - .05, 0), min(held + .05, 1)          # targets that do not trade (5-pt steps)
    top, bar, zone = [], [], []
    for i in range(20):
        a, b = i * .05, (i + 1) * .05
        bar.append(f'<td style="width:5%;height:14px;background:{GOLD if b <= held + 1e-9 else '#E2E8F0'};padding:0;border-right:1px solid #fff"></td>')
        on = abs(target - (a + .025)) <= .025 + 1e-9 and target < b - 1e-9 or (i == 19 and target >= .999)
        top.append(f'<td style="width:5%;text-align:center;font-size:11px;color:{NAVY};padding:0;line-height:12px">{"▼" if on else ""}</td>')
        z = lo - 1e-9 <= a <= hi + 1e-9 and a < 1 - 1e-9
        zone.append(f'<td style="width:5%;height:6px;background:{'#CBD5E1' if z else '#fff'};padding:0"></td>')
    zl = lo
    k = int(round(zl / .05))
    label = (f'<tr><td colspan="{k}" style="padding:0"></td><td colspan="{20 - k}" style="font-size:10px;color:{NAVY};padding:2px 0 0;font-weight:700">'
             f'NO-TRADE ZONE {_pct(zl)}–{_pct(min(hi, 1))}</td></tr>') if k < 20 else ''
    scale = ''.join(f'<td colspan="4" style="font-size:10px;color:{MUTED};padding:4px 0 0">{k_}%</td>' for k_ in (0, 20, 40, 60, 80))
    return (f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;table-layout:fixed">'
            f'<tr>{"".join(top)}</tr><tr>{"".join(bar)}</tr><tr>{"".join(zone)}</tr>{label}<tr>{scale}</tr></table>')


def _row(icon: str, color: str, title: str, text: str) -> str:
    return (f'<tr><td style="width:28px;vertical-align:top;padding:8px 0">'
            f'<div style="width:22px;height:22px;border-radius:11px;background:{color};color:#fff;text-align:center;'
            f'font-size:12px;line-height:22px;font-weight:700">{icon}</div></td>'
            f'<td style="padding:8px 0 8px 8px;border-bottom:1px solid {LINE}"><div style="font-size:14px;font-weight:700;color:{INK}">{title}</div>'
            f'<div style="font-size:13px;color:{SUB};line-height:1.45;margin-top:2px">{text}</div></td></tr>')


def _card(title: str, body: str) -> str:
    return (f'<tr><td style="padding:0 24px 16px"><div style="font-size:11px;font-weight:700;letter-spacing:.08em;color:{MUTED};'
            f'text-transform:uppercase;margin:6px 0 6px">{title}</div>{body}</td></tr>')


def build_email(D: dict, perf: dict | None = None, data_dates: dict | None = None, problems: list | None = None) -> tuple[str, str]:
    """Return (subject, html). D = core_slide_data.json; perf = {'ytd_model','ytd_spx','since','dd_model','dd_spx'};
    data_dates = {input name: last date}; problems = list of strings -> NO SIGNAL email."""
    n, asof = D['now'], D['asof']
    held, want, sig = n['weight'], n['desired'], n['sigma21']
    trade_day = _next_bday(asof)
    T = D.get('trades', [])
    new = T[-1] if T and T[-1]['signal'] == asof else None
    if problems:
        subject = f'KAIROS US {_d(asof)}: NO SIGNAL'
        state, color, line = 'NO SIGNAL', RED, 'The data check failed. Do not trade on this email.'
    elif new:
        subject = f'KAIROS US {_d(asof)}: TRADE {_pct(new["frm"])} → {_pct(new["to"])} on {_d(trade_day)}'
        state, color, line = 'TRADE', AMBER, f'Move from {_pct(new["frm"])} to {_pct(new["to"])} in the S&P 500 at the close of {_d(trade_day)}.'
    else:
        subject = f'KAIROS US {_d(asof)}: HOLD {_pct(held)}'
        state, color, line = 'HOLD', GREEN, f'No trade on {_d(trade_day)}.'
    after = new['to'] if new and not problems else held

    big = ('—' if problems else _pct(after))
    split = ('' if problems else f'<span style="font-size:16px;font-weight:600;color:{SUB}">S&amp;P 500</span>'
             f'<span style="font-size:16px;color:{MUTED}"> · {_pct(1 - after)} ETF on T-Bills</span>')
    hero = (f'<tr><td style="padding:20px 24px 8px">'
            f'<div>{_pill(state, color)}</div>'
            f'<div style="font-size:40px;font-weight:800;color:{INK};line-height:1.1;margin-top:8px">{big} {split}</div>'
            f'<div style="font-size:14px;color:{SUB};margin-top:6px">{line}</div></td></tr>')

    if problems:
        body = ''.join(_row('!', RED, 'Data problem', escape(p)) for p in problems)
        sections = _card('Why there is no signal', f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0">{body}</table>')
    else:
        lo, hi = max(held - .05, 0), min(held + .05, 1)
        inside = abs(want - held) < .10 - 1e-9
        why = (f'Target today <b>{_pct(want)}</b> = 15% ÷ volatility {sig:.1%}. '
               + (f'It is inside the no-trade zone ({_pct(lo)}–{_pct(hi)}), so we do not trade. '
                  f'We trade only when the target is 10 points or more away from {_pct(held)}: smaller moves are not worth the cost.' if inside else
                  f'It is 10 points or more away from {_pct(held)}, so we trade.'))
        size = _zone_bar(held, want) + f'<div style="font-size:13px;color:{SUB};line-height:1.45;margin-top:8px">{why}</div>'
        rows = []                                      # triggers from the weight held after today's trade
        if after > 0:
            parts = []
            if after - .10 >= .05:
                parts.append(f'cut to {_pct(after - .10)} if volatility rises above <b>{.15 / (after - .075):.1%}</b>')
            if after + .10 <= 1.0001:
                parts.append(f'raise to {_pct(after + .10)} if it falls below <b>{.15 / (after + .075):.1%}</b>')
            if parts:
                rows.append(_row('↕', AMBER, 'Change size', '; '.join(parts) + f' (now {sig:.1%}).'))
            rows.append(_row('✕', RED, 'Go to cash',
                             f'on the first trading day of the month if trend &lt; 45 <b>and</b> earnings &lt; 0; '
                             f'any day if trend &lt; 30 and earnings &lt; 0.'))
        else:
            rows.append(_row('↑', GREEN, 'Buy back', 'on the first trading day of the month if trend ≥ 45 or earnings ≥ 0, '
                             'or earlier on a re-entry signal (fear over, shock, breadth).'))
        trigger = f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0">{"".join(rows)}</table>'
        t_in, e_in = n['dmas'] >= 45, n['rev_z'] >= 0
        verdict = ('Both keys on: stay invested.' if t_in and e_in else 'Trend off, earnings on: stay invested.' if e_in
                   else 'Trend on, earnings off: stay invested.' if t_in else 'Both keys off: cash.')
        key = lambda name, v, rule, on: (f'<td style="width:50%;padding:10px;border:1px solid {LINE};vertical-align:top">'
                                         f'<div style="font-size:12px;color:{MUTED}">{name}</div>'
                                         f'<div style="font-size:22px;font-weight:800;color:{INK}">{v} {_pill("ON" if on else "OFF", GREEN if on else RED)}</div>'
                                         f'<div style="font-size:11px;color:{MUTED}">{rule}</div></td>')
        keys = (f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse"><tr>'
                + key('Trend (DMAS)', f'{n["dmas"]:.0f}', 'on at 45 or more', t_in)
                + key('Earnings revisions', f'{n["rev_z"]:+.1f}'.replace('-', '−'), 'on at 0 or more', e_in)
                + f'</tr></table><div style="font-size:13px;color:{SUB};margin-top:8px">{verdict} We go to cash only when both are off.</div>')
        cv = n.get('canary')
        light = ''
        if cv is not None:
            c = GREEN if cv == 1 else AMBER if cv == .5 else RED
            ud = lambda m: 'up' if m >= 0 else 'down'
            light = _card('Stress warning light (information only)', f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0">'
                          + _row('!', c, f'{"Green" if cv == 1 else "Amber" if cv == .5 else "Red"}',
                                 f'Emerging markets {ud(n["canary_eem"])}, US bonds {ud(n["canary_agg"])} (recent momentum). '
                                 'It does not change the weight.') + '</table>')
        sections = (_card('Size today', size) + _card('What would make us trade', trigger)
                    + _card('Stay invested or cash', keys) + light)
        if perf:
            cell = lambda v: f'<td style="padding:6px 0;text-align:right;font-size:14px;font-weight:700;color:{INK}">{v}</td>'
            perf_t = (f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse">'
                      f'<tr><td></td><td style="text-align:right;font-size:11px;color:{MUTED}">KAIROS</td><td style="text-align:right;font-size:11px;color:{MUTED}">S&amp;P 500</td></tr>'
                      f'<tr><td style="font-size:13px;color:{SUB}">Return since {(lambda x: f'{x.day} {x.strftime("%b")}')(date.fromisoformat(perf["since"])) if perf["since"][:1].isdigit() else perf["since"]}</td>{cell(_pct(perf["ytd_model"], True))}{cell(_pct(perf["ytd_spx"], True))}</tr>'
                      f'<tr><td style="font-size:13px;color:{SUB}">Worst fall</td>{cell(_pct(perf["dd_model"], True))}{cell(_pct(perf["dd_spx"], True))}</tr></table>')
            last3 = ''.join(f'<div style="font-size:12px;color:{SUB}">{_d(t["trade"]) if t["trade"][0].isdigit() else "next day"}: '
                            f'{_pct(t["frm"])} → {_pct(t["to"])}</div>' for t in T[-3:])
            sections += _card('Track record this year', perf_t + f'<div style="font-size:11px;color:{MUTED};margin-top:8px">Last trades</div>{last3}')
    dd = ''
    if data_dates:
        dd = ' · '.join(f'{k} {_d(v)}' for k, v in data_dates.items())
    foot = (f'<tr><td style="padding:12px 24px 20px;font-size:11px;color:{MUTED};line-height:1.5;border-top:1px solid {LINE}">'
            f'Signal at the close of {_d(asof)}. A trade happens at the close of the next trading day. Rules locked (spec 11e). '
            f'Equity = S&amp;P 500 with dividends; cash = ETF on T-Bills. 10 bp per trade.'
            + (f'<br>Data: {dd}' if dd else '') + '</td></tr>')
    html = (f'<!doctype html><html><body style="margin:0;background:{CANVAS};font-family:{FONT}">'
            f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:{CANVAS}"><tr><td align="center" style="padding:16px">'
            f'<table role="presentation" width="640" cellpadding="0" cellspacing="0" style="max-width:640px;width:100%;background:#fff;border:1px solid {LINE};border-radius:8px">'
            f'<tr><td style="background:{NAVY};padding:14px 24px;border-radius:8px 8px 0 0">'
            f'<span style="color:#fff;font-size:16px;font-weight:800;letter-spacing:.12em">KAIROS</span>'
            f'<span style="color:{GOLD};font-size:13px;font-weight:600"> · US equities</span>'
            f'<span style="float:right;color:#CBD5E1;font-size:12px;line-height:22px">{_d(asof)} close</span></td></tr>'
            f'{hero}{sections}{foot}</table></td></tr></table></body></html>')
    return subject, html
