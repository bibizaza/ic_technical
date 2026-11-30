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
    assert daily.check_join('BBG_SPX_EPS_FY1', stored, pd.Series(360.5, index=i[8:])) == []        # 0.14% < 0.5%
    bad = daily.check_join('BBG_SPX_EPS_FY1', stored, pd.Series(370., index=i[8:]))
    assert len(bad) == 1 and 'differs' in bad[0]
    gap = daily.check_join('BBG_SPX_EPS_FY1', stored, pd.Series(360., index=i[15:]))
    assert len(gap) == 1 and 'gap' in gap[0]


def test_live_tail_is_empty_for_research():
    assert data.LIVE_TAIL == {}


def test_no_signal_email_has_no_weight():
    D = {'asof': '2026-11-30', 'now': {'weight': np.nan, 'desired': np.nan, 'sigma21': np.nan}}
    subject, html = build_email(D, problems=['EPS missing'])
    assert subject == 'KAIROS US Mon 30 Nov: NO SIGNAL'
    assert 'nan' not in html and 'EPS missing' in html
