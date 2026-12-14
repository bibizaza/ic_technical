import numpy as np
import pandas as pd
import pytest
from research.us_gauge import daily, data
from research.us_gauge.kairos_email import build_email


@pytest.mark.parametrize('now, expected', [
    ('2026-12-01 07:30', '2026-11-30'),   # Tuesday morning -> Monday close
    ('2026-11-28 07:30', '2026-11-27'),   # Saturday -> Friday
    ('2026-11-30 15:00', '2026-11-27'),   # Monday afternoon, New York not closed -> Friday
    ('2026-11-30 23:45', '2026-11-30'),   # Monday 17:45 New York -> Monday
])
def test_expected_day(now, expected):
    assert daily.expected_day(pd.Timestamp(now, tz='Europe/Zurich')) == pd.Timestamp(expected)


def _master(day, spx=1.0, new=1.0, others=60):
    row = {f'X{i} Index': 1.0 for i in range(others)}
    row.update({c: new for c in daily.TAIL.values()})
    row['SPX Index'] = spx
    return pd.DataFrame([row], index=pd.DatetimeIndex([day], name='date'))


def test_day_status():
    d = pd.Timestamp('2026-11-30')
    assert daily.day_status(_master(d), d) == 'ok'
    assert daily.day_status(_master(d), d + pd.Timedelta(days=1)) == 'wait'          # no row yet
    assert daily.day_status(_master(d, new=np.nan), d) == 'wait'                    # EPS / breadth not pulled
    assert daily.day_status(_master(d, spx=np.nan, new=np.nan), d) == 'holiday'     # Thanksgiving-type row
    assert daily.day_status(_master(d, spx=np.nan, others=3), d) == 'wait'          # nearly empty row


def test_join_tail_keeps_stored_values():
    i = pd.bdate_range('2026-11-02', periods=6)
    stored = pd.Series([1., 2, 3, 4], index=i[:4])
    tail = pd.Series([9., 9, 5, 6], index=i[2:])
    out = data.join_tail(stored, tail)
    assert list(out) == [1, 2, 3, 4, 5, 6]


def test_check_join_flags_mismatch_and_gap():
    i = pd.bdate_range('2026-11-02', periods=20)
    stored = pd.Series(360., index=i[:10])
    assert daily.check_join('BBG_SPX', stored, pd.Series(360.2, index=i[8:])) == []                # 0.06% < 0.1%
    bad = daily.check_join('BBG_SPX', stored, pd.Series(370., index=i[8:]))
    assert len(bad) == 1 and 'differs' in bad[0]
    gap = daily.check_join('BBG_SPX', stored, pd.Series(360., index=i[15:]))
    assert len(gap) == 1 and 'gap' in gap[0]


def test_live_tail_is_empty_for_research():
    assert data.LIVE_TAIL == {}


def test_no_signal_email_has_no_weight():
    D = {'asof': '2026-11-30', 'now': {'weight': np.nan, 'desired': np.nan, 'sigma21': np.nan}}
    subject, html = build_email(D, problems=['EPS missing'])
    assert subject == 'KAIROS US Mon 30 Nov: NO SIGNAL'
    assert 'nan' not in html and 'EPS missing' in html


def test_ratio_join_continues_the_stored_level():
    i = pd.bdate_range('2026-11-16', periods=8)
    stored = pd.Series([363.4, 363.3, 363.3, 363.34], index=i[:4])
    tail = pd.Series([355.25, 355.16, 355.16, 355.39, 355.25, 355.48, 355.39, 355.40], index=i)
    adj, k = daily.ratio_join(stored, tail)
    assert abs(adj.loc[i[3]] - 363.34) < 1e-9
    out = data.join_tail(stored, adj)
    assert abs(out.pct_change().iloc[4] - (355.25 / 355.39 - 1)) < 1e-12     # no jump at the join


def test_eps_is_checked_on_changes_not_levels():
    i = pd.bdate_range('2026-11-16', periods=6)
    stored = pd.Series([363.4, 363.3, 363.3, 363.34], index=i[:4])
    assert daily.check_join('BBG_SPX_EPS_FY1', stored, stored * .977) == []          # 2.3% lower level, same changes
    moved = stored * .977
    moved.iloc[-1] *= 1.01
    assert 'changes differ' in daily.check_join('BBG_SPX_EPS_FY1', stored, moved)[0]
    assert 'no day in common' in daily.check_join('BBG_SPX_EPS_FY1', stored, pd.Series(1., index=i[4:]))[0]


def test_plain_text_copy():
    t = daily.html_to_text('<div>HOLD</div><div>50% <b>S&amp;P</b></div>')
    assert t.splitlines() == ['HOLD', '50% S&P']


def test_retry_heals_a_passing_error(monkeypatch):
    monkeypatch.setattr(daily.time, 'sleep', lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError(11, 'Resource deadlock avoided')       # the Dropbox lock of 9-10 Dec 2026
        return 'ok'
    assert daily.retry(flaky, 'test', tries=5, pause=0) == 'ok'
    assert len(calls) == 3


def test_retry_gives_up_and_raises(monkeypatch):
    monkeypatch.setattr(daily.time, 'sleep', lambda s: None)
    calls = []

    def dead():
        calls.append(1)
        raise OSError(8, 'nodename nor servname provided')
    with pytest.raises(OSError):
        daily.retry(dead, 'test', tries=4, pause=0)
    assert len(calls) == 4


def test_retry_does_not_repeat_a_wrong_password(monkeypatch):
    import smtplib
    monkeypatch.setattr(daily.time, 'sleep', lambda s: None)
    calls = []

    def bad_login():
        calls.append(1)
        raise smtplib.SMTPAuthenticationError(535, b'bad')
    with pytest.raises(smtplib.SMTPAuthenticationError):
        daily.retry(bad_login, 'test', tries=5, pause=0, errors=(OSError, smtplib.SMTPException),
                    never=(smtplib.SMTPAuthenticationError,))
    assert len(calls) == 1


def test_read_master_retries_the_dropbox_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(daily.time, 'sleep', lambda s: None)
    real = pd.read_csv
    n = {'k': 0}

    def locked_once(*a, **k):
        n['k'] += 1
        if n['k'] == 1:
            raise OSError(11, 'Resource deadlock avoided')
        return real(*a, **k)
    p = tmp_path / 'm.csv'
    _master(pd.Timestamp('2026-12-09')).to_csv(p)
    monkeypatch.setattr(daily, 'MASTER_PATH', p)
    monkeypatch.setattr(daily.pd, 'read_csv', locked_once)
    assert len(daily.read_master()) == 1 and n['k'] == 2


def test_pc_mail_settings_come_from_the_env(monkeypatch):
    monkeypatch.setenv('SMTP_USER', 'sender@example.com')
    monkeypatch.setenv('SMTP_PASS', 'app-pw')
    monkeypatch.setenv('RECIPIENT', 'a@example.com, b@example.com')
    assert daily.mail_settings() == ('sender@example.com', ['a@example.com', 'b@example.com'], 'app-pw')


def test_eodhd_key_from_the_env(monkeypatch):
    from research.us_gauge import refresh_canary
    monkeypatch.setenv('EODHD_API_KEY', 'k123')
    assert refresh_canary.eodhd_key() == 'k123'


def test_paths_follow_kairos_dropbox_and_master(tmp_path):
    import os, subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, KAIROS_DROPBOX=str(tmp_path), KAIROS_MASTER_CSV=str(tmp_path / 'm.csv'), PYTHONPATH=str(root))
    code = ('from research.us_gauge import daily, data;'
            'print(data.STORE); print(daily.MASTER); print(daily.OUT)')
    out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True).stdout.split('\n')
    assert out[:3] == [str(tmp_path / 'data' / 'market_store'), str(tmp_path / 'm.csv'), str(tmp_path / 'kairos' / 'daily')]
