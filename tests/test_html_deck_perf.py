"""HTML deck, performance part: the numbers must equal the pptx helpers."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from html_deck import perf_data as P


def _all_tickers():
    from performance import commodity_perf, corp_bonds_perf, crypto_perf, equity_perf, fx_perf, rates_perf
    t = set(equity_perf.FX_IMPACT_EUR_CONFIG)
    for conf in (equity_perf.FX_IMPACT_EUR_CONFIG, equity_perf.FX_IMPACT_CHF_CONFIG):
        t |= {c["fx_pair"] for c in conf.values() if c["fx_pair"]}
    t |= {c["ticker"] for c in fx_perf.CURRENCY_CONFIG}
    t |= {c["ticker"] for c in crypto_perf.CRYPTO_CONFIG} | set(crypto_perf.CRYPTO_YTD_CONFIG)
    for c in rates_perf.COUNTRY_CONFIG:
        t |= set(c["tickers"])
    t |= set(corp_bonds_perf.CORP_BOND_CONFIG)
    for cat in commodity_perf.COMMODITY_CATEGORIES:
        t |= {i["ticker"] for i in cat["items"]}
    t |= set(P.TICKER_BY_NAME.values())   # live tickers the deck uses by name (Manganese: IMR1 Comdty)
    return sorted(t)


@pytest.fixture(scope="module")
def excel(tmp_path_factory):
    """A small data_prices workbook in the same layout as the pipeline's temp Excel."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", "2026-11-25")
    cols = {}
    for t in _all_tickers():
        start = 3.0 if t.startswith(("USGG", "GECU", "GSWISS", "GJGB", "GCNY")) else 100.0
        cols[t] = start * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    df = pd.DataFrame(cols, index=dates)
    df.index.name = "DATES"
    body = df.reset_index()
    meta = pd.DataFrame([["meta"] + ["PX_LAST"] * len(cols)], columns=body.columns)
    out = pd.concat([meta, body], ignore_index=True)
    path = tmp_path_factory.mktemp("x") / "ic.xlsx"
    with pd.ExcelWriter(path) as w:
        out.to_excel(w, sheet_name="data_prices", index=False)
    return str(path), df


@pytest.fixture(scope="module")
def data(excel):
    return P.build_performance_data(excel[0], "Last Price")


def _cls(data, key):
    return next(c for c in data["classes"] if c["key"] == key)


def test_every_class_builds(data):
    assert [c["key"] for c in data["classes"]] == ["eq", "rt", "cb", "co", "fx", "cr"]  # pptx order
    assert all(not c.get("error") for c in data["classes"]), [c.get("error") for c in data["classes"]]
    assert data["asof"] == "2026-11-25"


def test_equities_match_pptx_table(excel, data):
    from performance import equity_perf as eq
    names = {t: c["name"] for t, c in eq.FX_IMPACT_EUR_CONFIG.items()}
    ref = eq._build_returns_table(eq._load_price_data(excel[0], list(names)), names)
    for r in _cls(data, "eq")["rows"]:
        for h in P.BASE:
            assert r["r"][h] == pytest.approx(ref.loc[r["ticker"], h], abs=1e-3)


def test_eur_return_is_fx_impact_formula(excel, data):
    from performance import equity_perf as eq
    df = excel[1]
    start = df.loc[df.index <= "2026-01-01"].iloc[-1]
    end = df.iloc[-1]
    pair = eq.FX_IMPACT_EUR_CONFIG["SPX Index"]["fx_pair"]
    want = ((end["SPX Index"] / start["SPX Index"]) * (start[pair] / end[pair]) - 1) * 100
    assert _cls(data, "eq")["ccy"]["EUR"]["SPX Index"]["YTD"] == pytest.approx(want, abs=1e-3)
    # DAX is already in EUR: same as local
    loc = next(r for r in _cls(data, "eq")["rows"] if r["ticker"] == "DAX Index")["r"]["1M"]
    assert _cls(data, "eq")["ccy"]["EUR"]["DAX Index"]["1M"] == pytest.approx(loc, abs=1e-6)
    # EUR / CHF live on the All periods table (the YTD lines page is gone)
    assert "ccy_paths" not in _cls(data, "eq")


def test_rates_are_basis_points(excel, data):
    df = excel[1]
    t = "USGG10YR Index"
    last = df[t].iloc[-1]
    wk = df.loc[df.index <= df.index[-1] - pd.Timedelta(days=7), t].iloc[-1]
    row = next(r for r in _cls(data, "rt")["rows"] if r["ticker"] == t)
    assert row["r"]["1W"] == pytest.approx((last - wk) * 100, abs=1e-3)
    assert _cls(data, "rt")["unit"] == "bp"


def test_ytd_path_starts_at_zero():
    dates = pd.to_datetime(["2025-12-31", "2026-01-02", "2026-01-05", "2026-01-06"])
    df = pd.DataFrame({"Date": dates, "A": [90.0, 100.0, 110.0, np.nan], "Y": [1.0, 2.0, 2.5, 2.25]})
    p = P.ytd_paths(df, {"A": "a"})
    assert p["dates"][0] == "2026-01-02"
    assert p["series"]["a"] == [0.0, 10.0, 10.0]  # gap holds the last price
    assert P.ytd_paths(df, {"Y": "y"}, mode="bp")["series"]["y"] == [0.0, 50.0, 25.0]


def test_json_safe(data):
    import json
    s = json.dumps(data)
    assert "NaN" not in s and "Infinity" not in s
    assert P._num(float("nan")) is None and P._num(math.inf) is None


def test_mtd_and_long_horizons(excel, data):
    df = excel[1]
    spx = next(r for r in _cls(data, "eq")["rows"] if r["ticker"] == "SPX Index")["r"]
    base = df.loc[df.index <= "2026-10-31", "SPX Index"].iloc[-1]
    assert spx["MTD"] == pytest.approx((df["SPX Index"].iloc[-1] / base - 1) * 100, abs=1e-3)
    assert spx["3Y"] is None and spx["5Y"] is None  # the test data starts in 2025
    assert list(spx) and set(P.HORIZONS) == set(spx)
    t = "USGG10YR Index"
    us10 = next(r for r in _cls(data, "rt")["rows"] if r["ticker"] == t)["r"]
    b = df.loc[df.index <= "2026-10-31", t].iloc[-1]
    assert us10["MTD"] == pytest.approx((df[t].iloc[-1] - b) * 100, abs=1e-3)  # bp


def test_move_z_uses_only_past_volatility():
    rng = np.random.default_rng(0)
    n = 400
    dates = pd.bdate_range("2025-01-01", periods=n)
    r = rng.normal(0, 0.01, n)
    r[-1] = 0.05                                   # a 5-sigma day at the end
    px = 100 * np.exp(np.cumsum(r))
    df = pd.DataFrame({"Date": dates, "A": px})
    z = P.move_z(df, "A")
    sd = pd.Series(r[1:]).iloc[-253:-1].std()      # the 252 days before the last one
    assert z.iloc[-1] == pytest.approx(0.05 / sd, rel=1e-6)
    assert z.iloc[:P.Z_MIN].isna().all()           # not enough history yet
    p = P.ytd_paths(df, {"A": "a"})
    assert len(p["z"]["a"]) == len(p["dates"]) and p["z"]["a"][-1] == pytest.approx(round(0.05 / sd, 2))


def test_move_z_bp_and_gaps():
    dates = pd.bdate_range("2025-01-01", periods=300)
    y = 4 + np.sin(np.arange(300)) * 0.05
    y[150] = np.nan                                # a missing day is not a move
    df = pd.DataFrame({"Date": dates, "Y": y})
    z = P.move_z(df, "Y", mode="bp")
    assert dates[150] not in z.index
    assert P.ytd_paths(df, {"Y": "y"}, mode="bp")["z"]["y"][-1] is not None


def test_move_z_skips_repeated_prices():
    """Weekend / holiday rows repeat the last price: they are not 0 moves."""
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2025-01-01", periods=300)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))), index=days)
    full = px.reindex(pd.date_range(days[0], days[-1])).ffill()      # weekends filled
    z_full = P.move_z(pd.DataFrame({"Date": full.index, "A": full.values}), "A")
    z_bd = P.move_z(pd.DataFrame({"Date": days, "A": px.values}), "A")
    assert z_full.dropna().round(10).equals(z_bd.dropna().round(10))


def test_default_date_skips_today(tmp_path):
    from datetime import date
    from html_deck.build import default_asof
    csv = tmp_path / "master_prices.csv"
    csv.write_text("DATES;SPX Index\n;#price\n30/11/2026;1\n01/12/2026;2\n02/12/2026;\n")
    assert default_asof(csv, today=date(2026, 12, 2)) == date(2026, 12, 1)   # partial day skipped
    assert default_asof(csv, today=date(2026, 12, 3)) == date(2026, 12, 2)   # yesterday is kept


HAS_SPOT = not P._spot_history().empty
needs_spot = pytest.mark.skipif(not HAS_SPOT, reason="local file html_deck/assets/metal_spot_history.csv missing")


@needs_spot
def test_gold_long_history_is_spliced():
    """GCA starts mid-2024: 3Y / 5Y are chained with spot gold and marked."""
    dates = pd.bdate_range("2024-06-03", "2026-12-01")
    df = pd.DataFrame({"Date": dates, "GCA Comdty": np.linspace(2500.0, 4000.0, len(dates))})
    r = {"3Y": None, "5Y": None}
    assert P.splice_long(df, "GCA Comdty", r) == ["3Y", "5Y"]
    h = P._spot_history()["XAU"].dropna()
    t1 = dates[0]
    for k, n in (("3Y", 3), ("5Y", 5)):
        a = h[h.index <= dates[-1] - pd.DateOffset(years=n)].iloc[-1]
        b = h[h.index <= t1].iloc[-1]
        assert r[k] == pytest.approx((4000.0 / 2500.0 * b / a - 1) * 100, abs=1e-3)
    assert P.splice_long(df, "LP1 Comdty", {"3Y": None}) == []   # only gold and silver


@needs_spot
def test_commodities_mark_spliced_rows(data):
    co = _cls(data, "co")
    sp = {r["name"]: r.get("spliced") for r in co["rows"]}
    assert sp["Gold"] == ["3Y", "5Y"] and sp["Silver"] == ["3Y", "5Y"]
    assert not any(v for k, v in sp.items() if k not in ("Gold", "Silver"))
    assert co["foot"] and next(r for r in co["rows"] if r["name"] == "Copper")["r"]["3Y"] is None


def test_stale_price_is_flagged():
    """A forward-filled dead ticker (flat for months) is flagged with its last real change."""
    dates = pd.date_range("2026-01-01", "2026-12-01")
    px = np.r_[np.linspace(100, 120, 50), np.full(len(dates) - 50, 120.0)]
    df = pd.DataFrame({"Date": dates, "A": px, "B": np.linspace(1, 2, len(dates))})
    assert P.stale_since(df, "A") == dates[49].strftime("%Y-%m-%d")
    assert P.stale_since(df, "B") is None


def test_two_pages_per_class_no_popup():
    """Only This week + All periods (like the PDF). No Enlarge pop-up: full screen (F) is used instead."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "· Year to date" not in t and "'y_'+c.key" not in t
    assert "slide('p_'+c.key" in t and "slide('t_'+c.key" in t   # week + all periods
    assert "Enlarge" not in t and "openLB" not in t and "enlarge" not in t
    assert "function openRow" in t   # a click on a name still opens the detail panel


def test_table_shows_3y_and_5y_columns():
    """All periods: 3Y and 5Y are two columns shown at the same time (no switch)."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "data-x" not in t and 'class="xt"' not in t
    assert "OPT=['3Y','5Y']" in t and "cols=[...FIX,...OPT]" in t


def test_crest_is_transparent_outside_the_circle():
    from PIL import Image
    from html_deck.build import HERE
    a = np.array(Image.open(HERE / "assets/herculis_crest_clean.png"))
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(xx + .5 - n / 2, yy + .5 - n / 2)
    assert a[..., 3][r > n / 2 + 0.5].max() == 0      # no shadow ring
    assert (a[..., 3][r < n / 2 - 1] == 255).all()    # the crest itself is solid


def test_date_only_in_source_lines():
    """No 'Prices to' label in the banner or the side menu; the source line keeps the date."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert 'class="meta"' not in t and 'id="cdate"' not in t
    assert "Source: Bloomberg, Herculis Partners. Prices to ${fmtD(c.asof)}" in t


def test_banner_label_replaces_eyebrow():
    """Banner reads 'Performance | Weekly | Equity' (PDF names); no gold line above the title."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "eyebrow" not in t
    assert "label('Performance','Weekly'" in t and "label('Performance','Historical'" in t
    assert "eq:'Equity'" in t and "fx:'Currency'" in t


def test_sorted_column_has_no_box():
    """The sorted column is shown with a bold header and arrow, not a gold box."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "outline:2px" not in t and "outline" not in t.split(".pt th.sel")[1].split("\n")[0]
    assert ".pt td.sel{font-weight:600}" in t and "'▲':'▼'" in t


def test_rates_bars_and_table_have_no_bp_suffix():
    """Weekly bars and the Historical table say 'bp' in the header, not after each value."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "change in yield (bp)" in t
    assert t.count("${fv(x,c.unit,o.dec,true)}") == 2 and "${fv(v,c.unit,undefined,true)}" in t
    assert "Change in yield, basis points." in t   # the Historical subtitle gives the unit


def test_no_internal_notes_in_visible_text():
    """No notes meant for us (pptx order, FX impact view, '(PDF)') in the text the committee sees."""
    import re
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    visible = re.sub(r"/\*.*?\*/", "", t, flags=re.S)      # code comments are not shown
    for note in ("pptx", "FX impact view", "Appendix (PDF)"):
        assert note not in visible, note
    assert "Show the PDF version" in visible


def test_no_ticker_names_in_notes():
    """The gold/silver footnote and the stale-price notes do not show Bloomberg tickers."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    stale_note = t[t.index("const stl=r=>"):].split("\n", 1)[0]
    stale_warn = t[t.index("Price not updated since"):].split("</p>", 1)[0]
    assert "${r.ticker}" not in stale_note and "${r.ticker}" not in stale_warn
    # the only place a ticker shows is the detail panel's identity line
    assert t.count("${r.ticker}") == 1 and "<p class=\"idn\">" in t
    src = (HERE / "perf_data.py").read_text()
    foot = src[src.index("foot = (\"* Gold"):].split("return", 1)[0]
    for tk in ("GCA", "SIA", "XAU", "XAG", "Comdty"):
        assert tk not in foot, tk


def test_rates_table_grouped_by_country_like_weekly():
    """Historical Rates: one flag + country line per group; rows show only the maturity."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "${RT?(r.tenor||r.name):icon(r.icon)+(r.region||r.name)}" in t     # row label: 2Y / 10Y / 30Y
    assert "<span class=\"rgl\">${gicon(c,r)}${r.group}</span>" in t  # group line: flag + country
    assert "GICON[r.group]&&D.icons[GICON[r.group]]?" in t and ":icon(r.icon);" in t  # rates fall back to the flag
    assert ".pt.bycty tr.grp td{border-top:1px solid var(--line)" in t   # thin line between groups


def test_rates_tenor_and_full_name(data):
    """Every rates row keeps the full name (detail panel title) and its maturity (table label)."""
    for r in _cls(data, "rt")["rows"]:
        assert r["tenor"] in ("2Y", "10Y", "30Y")
        assert r["name"].endswith(" " + r["tenor"]) and r["name"] != r["tenor"]


def test_flags_are_round_and_inline():
    """Flags (and the EM globe) are square data URIs drawn round with a thin light border."""
    import base64, io
    from PIL import Image
    from html_deck.build import icons, flag_keys, HERE
    ic = icons()
    for k in flag_keys():
        uri = ic[k]
        assert uri.startswith("data:image/")                  # inline: works offline
        if uri.startswith("data:image/png"):
            w, h = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).size
            assert w == h, k                                   # square, so the circle is not squashed
    t = (HERE / "template.html").read_text()
    assert "border-radius:50%;border:1px solid #d6d9d2" in t
    assert "FLAGS.has(k)?' fl':''" in t


def test_few_rows_fill_the_card():
    """Weekly rankings with 9 rows or less spread over the card (rates stay grouped and compact)."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "${!grp&&idx.length<=9?' roomy':''}" in t
    assert ".rk.roomy .rr{max-height:calc(var(--u)*80)}" in t


def test_credit_names_drop_corp(data):
    """The banner says Credit, so the names do not repeat 'Corp'; the chart lines use the same names."""
    cb = _cls(data, "cb")
    names = [r["name"] for r in cb["rows"]]
    assert "US IG" in names and "EM HY" in names
    assert not any("Corp" in n for n in names)
    assert set(names) <= set(cb["paths"]["series"])


def test_detail_panel_shows_ticker_line(data):
    """Each detail panel names what the line is: full name (when known) and ticker; spliced metals say so."""
    from html_deck.build import HERE, add_long_names
    t = (HERE / "template.html").read_text()
    assert "<p class=\"idn\">${r.full?r.full+' · ':''}${r.ticker}${r.spliced?' (older years: spot)':''}</p>" in t
    missing = add_long_names(data)
    n = sum(len(c["rows"]) for c in data["classes"])
    assert len(missing) + sum(1 for c in data["classes"] for r in c["rows"] if r.get("full")) == n


def test_credit_full_and_region_names(data):
    """Weekly ranking and panel title use the full name; the historical table (under IG / HY lines)
    shows the region only; the headline keeps the short name."""
    by = {r["name"]: r for r in _cls(data, "cb")["rows"]}
    assert by["EM HY"]["label"] == "Emerging Markets – High Yield" and by["EM HY"]["region"] == "Emerging Markets"
    assert by["CHF IG"]["label"] == "Swiss – Inv. Grade" and by["CHF IG"]["region"] == "Swiss"
    assert by["US IG"]["label"] == "US – Inv. Grade" and by["EUR HY"]["region"] == "Euro"
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "icon(r.icon)+(r.region||r.name)" in t and "icon(r.icon)+(r.label||r.name)" in t
    assert "<h3>${icon(r.icon)}${r.label||r.name}</h3>" in t


@pytest.mark.parametrize("font", ["", ":root{--sans:Arial,sans-serif}"])  # Inter, and a system-font fallback
def test_no_name_is_cut(data, tmp_path, font):
    """Every name on every slide fits its column (no '…'), with Inter and with a system-font fallback (Arial)."""
    from html_deck.build import render_html, check_names, add_long_names
    add_long_names(data)
    data["tech"] = _tech(tmp_path)   # the Technical slides are checked too (table fits, labels apart)
    data["kairos"] = _kairos(tmp_path)
    html = tmp_path / "deck.html"
    html.write_text(render_html(data), encoding="utf-8")
    assert check_names(html, extra_css=font) == []
    assert "text-overflow:ellipsis" not in html.read_text()  # names and values: check_names tests every cell


def test_commodities_grouped_with_round_icons(data):
    """Commodities: three groups like the pptx, one round inline icon per name (same size as the flags)."""
    from html_deck.build import icons, flag_keys
    co = _cls(data, "co")
    groups = list(dict.fromkeys(r["group"] for r in co["rows"]))
    assert groups == ["Energy", "Green Transition", "Precious Metals"]
    ic, fk = icons(), set(flag_keys())
    for r in co["rows"]:
        assert r["icon"] in ic and r["icon"] in fk, r["name"]      # drawn round, with the light ring
        assert ic[r["icon"]].startswith("data:image/svg+xml")       # inline: works offline
    import base64
    svgs = {k: base64.b64decode(ic[k].split(",", 1)[1]).decode() for k in {r["icon"] for r in co["rows"]}}
    assert not any("<text" in v or "<path" in v for v in svgs.values())   # plain dots: nothing inside
    wti, brent = (next(r["icon"] for r in co["rows"] if r["name"] == n) for n in ("Oil (WTI)", "Oil (Brent)"))
    assert svgs[wti] != svgs[brent]
    for g in ("g_energy", "g_green", "g_precious"):
        assert ic[g].startswith("data:image/svg+xml")


def test_commodities_weekly_ranks_inside_each_group():
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "grouped:c.key==='rt'||c.key==='co',rankIn:c.key==='co'" in t
    assert "gs.indexOf(c.rows[a].group)-gs.indexOf(c.rows[b].group)||by(a,b)" in t



def test_manganese_uses_live_imr1(data):
    """Manganese reads the live 1st generic IMR1 Comdty from the price file, like every other name."""
    from pathlib import Path
    from html_deck import perf_data as P
    co = _cls(data, "co")
    mn = next(r for r in co["rows"] if r["name"] == "Manganese")
    assert mn["ticker"] == "IMR1 Comdty" and mn["icon"] == "cm_mn"
    assert mn["r"]["1W"] is not None and "Manganese" in co["paths"]["series"]
    src = (Path(P.__file__)).read_text()
    assert "bloomberg_manual" not in src and "read_excel" not in src.split("def commodities", 1)[1].split("def ", 1)[0]


# --------------------------------------------------------------------------- technical section
def _history(tmp_path, change_dax_on_shared_day=False):
    """A small history.json like the pptx writes: one entry a week (Tuesdays), a few extra
    mid-week entries, and the DAX split over two keys ("Dax" until 17 Mar, "DAX" from 17 Mar)."""
    import json
    from html_deck import tech_data as T
    rng = np.random.default_rng(3)
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-02-10", "2026-12-01", freq="W-TUE")]
    days += ["2026-02-26", "2026-02-27", "2026-03-25"]   # extra mid-week runs, as in the real file
    h = {}
    for _, _, rows in T.GROUPS:
        for _, keys, _, _ in rows:
            ent = []
            for d in sorted(days):
                t, m = int(rng.integers(0, 101)), int(rng.integers(0, 101))
                ent.append({"date": d, "dmas": round((t + m) / 2), "technical_score": t, "momentum_score": m,
                            "rsi": int(rng.integers(20, 80)), "price_vs_50ma_pct": round(float(rng.normal(0, 5)), 1)})
            for e in ent:
                e["rating"] = T.outlook(e["dmas"])
            if keys == ["Dax", "DAX"]:
                h["Dax"] = [e for e in ent if e["date"] <= "2026-03-17"]
                h["DAX"] = [dict(e) for e in ent if e["date"] >= "2026-03-17"]
                if change_dax_on_shared_day:
                    h["DAX"][0]["dmas"] = 99
            else:
                h[keys[0]] = ent
    path = tmp_path / "history.json"
    path.write_text(json.dumps(h))
    return path


def _tech(tmp_path):
    from html_deck.tech_data import nutshell
    return nutshell(_history(tmp_path), "2026-12-01")


def test_outlook_bands_match_the_pptx():
    from html_deck.tech_data import outlook
    assert [outlook(v) for v in (100, 70, 69, 55, 54, 45, 44, 30, 29, 0)] == [
        "Bullish", "Bullish", "Constructive", "Constructive", "Neutral", "Neutral", "Cautious", "Cautious", "Bearish", "Bearish"]


def test_nutshell_rows_in_pptx_order(tmp_path):
    t = _tech(tmp_path)
    assert [g["title"] for g in t["groups"]] == ["Equity", "Commodity", "Crypto"]
    assert [len(g["rows"]) for g in t["groups"]] == [9, 6, 5]
    assert [r["name"] for r in t["groups"][0]["rows"]][:3] == ["S&P 500", "CSI 300", "Nikkei 225"]
    assert not any(r.get("missing") for g in t["groups"] for r in g["rows"])


def test_nutshell_this_week_and_last_week(tmp_path):
    t = _tech(tmp_path)
    assert (t["asof"], t["prev"]) == ("2026-12-01", "2026-11-24")
    r = t["groups"][0]["rows"][0]
    assert r["hist"][-1]["d"] == "2026-12-01" and r["prev"]["date"] == "2026-11-24"
    assert r["dmas"] == r["hist"][-1]["dmas"] and r["prev"]["dmas"] == r["hist"][-2]["dmas"]
    weeks = [pd.Timestamp(e["d"]).isocalendar()[:2] for e in r["hist"]]
    assert len(weeks) == len(set(weeks))   # one entry a week (extra mid-week runs dropped)
    assert r["hist"][0]["d"] == "2026-02-10"


def test_dax_two_keys_merged_dax_wins(tmp_path):
    from html_deck.tech_data import nutshell
    t = nutshell(_history(tmp_path, change_dax_on_shared_day=True), "2026-12-01")
    dax = next(r for r in t["groups"][0]["rows"] if r["name"] == "Dax")
    d = {e["d"]: e["dmas"] for e in dax["hist"]}
    assert "2026-02-10" in d and "2026-12-01" in d    # old key before March, new key after
    assert d["2026-03-17"] == 99                       # shared date: "DAX" wins


def test_technical_section_in_template():
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "<h4>Technical</h4>" in t and 'id="nav2"' in t
    assert "slide('tx_ns'" in t and "slide('tx_ytd'" in t
    assert "label('Technical','In a Nutshell')" in t and "label('Technical','Equity','Year to date')" in t
    assert "function openTech" in t   # a click on a nutshell name opens its DMAS history


def test_equity_ytd_lines_end_on_the_ytd_return(data):
    eq = _cls(data, "eq")
    for r in eq["rows"]:
        s = [x for x in eq["paths"]["series"][r["name"]] if x is not None]
        assert abs(s[-1] - r["r"]["YTD"]) < 0.01, r["name"]


# --------------------------------------------------------------------------- KAIROS gauge
def _kairos_dir(tmp_path, last="2026-12-02"):
    """A small copy of the KAIROS daily folder: json (newer than the deck date), csv, and an older json."""
    import json
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-02", last)]
    w = [0.95 if d < "2026-11-24" else 0.5 for d in days]
    trades = [{"signal": "2026-11-05", "trade": "2026-11-06", "frm": 1.0, "to": 0.75},
              {"signal": "2026-11-16", "trade": "2026-11-17", "frm": 0.75, "to": 0.65},
              {"signal": "2026-11-23", "trade": "2026-11-24", "frm": 0.65, "to": 0.5},
              {"signal": "2026-12-02", "trade": "2026-12-03", "frm": 0.5, "to": 0.4}]   # after the deck date
    perf = {"since": "2026-01-02", "ytd_model": 0.07, "ytd_spx": 0.09, "dd_model": -0.095, "dd_spx": -0.115}
    j = {"asof": last, "dates": days, "px": [6000 + k for k in range(len(days))], "w": w, "tgt": w,
         "trades": trades, "now": {}, "perf": perf}
    d = tmp_path / "kairos"
    (d / "test").mkdir(parents=True, exist_ok=True)
    (d / "kairos_us.json").write_text(json.dumps(j))
    (d / "test/kairos_us.json").write_text(json.dumps({**j, "asof": "2026-11-30", "perf": {**perf, "ytd_model": 0.064}}))
    (d / "signals_history.csv").write_text(
        "date,held,target,target_raw,sigma21,dmas,rev_z,canary,trade,written\n"
        "2026-11-30,0.5,0.45,0.472,0.3177,23.0,0.6264,0.5,,x\n"
        "2026-12-01,0.5,0.5,0.4776,0.31405,28.0,0.7148,0.0,,x\n"
        "2026-12-02,0.5,0.4,0.37,0.40,25.0,-0.2,0.0,0.4,x\n")
    return d


def _kairos(tmp_path):
    from html_deck.kairos_data import kairos
    return kairos(_kairos_dir(tmp_path), "2026-12-01", code_dir=None)


def test_kairos_trade_levels_same_as_kairos_email():
    """Copied from research/us_gauge/kairos_email.py: 50% held -> 40% above 35.3%, 60% below 26.1%."""
    from html_deck.kairos_data import trade_levels
    L = trade_levels(0.5)
    assert (L["cut_to"], L["raise_to"]) == (0.4, 0.6)
    assert round(L["cut_above"] * 100, 1) == 35.3 and round(L["raise_below"] * 100, 1) == 26.1
    assert trade_levels(1.0)["raise_to"] is None and trade_levels(0.1)["cut_to"] is None
    assert trade_levels(0.0) == {"cut_to": None, "cut_above": None, "raise_to": None, "raise_below": None}


def test_kairos_cut_at_the_deck_date(tmp_path):
    k = _kairos(tmp_path)
    assert k["asof"] == "2026-12-01" and k["dates"][-1] == "2026-12-01"
    assert len(k["px"]) == len(k["w"]) == len(k["dates"])
    n = k["now"]
    assert (n["held"], n["target"], n["sigma21"], n["dmas"], n["rev_z"]) == (0.5, 0.5, 0.31405, 28.0, 0.7148)
    assert n["light"] == "Red" and k["new"] is None
    assert [t["trade"] for t in k["trades"]][-1] == "2026-11-24"   # the 3 Dec trade is not shown
    assert k["perf"]["asof"] == "2026-11-30" and k["perf"]["ytd_model"] == 0.064   # newest file not after the deck date


def test_kairos_new_signal_on_the_deck_date(tmp_path):
    from html_deck.kairos_data import kairos
    k = kairos(_kairos_dir(tmp_path), "2026-12-02", code_dir=None)
    assert k["new"]["to"] == 0.4 and k["now"]["after"] == 0.4 and k["levels"]["cut_to"] == 0.3


def test_kairos_slide_in_template():
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    assert "slide('tx_kairos'" in t and "label('Technical','Equity','S&amp;P 500 gauge (KAIROS)')" in t
    assert "Model signal for discussion, not advice" in t
    i, j = t.index("slide('tx_ytd'"), t.index("kairosSlide();")
    assert i < j   # right after Equity: year to date


def test_kairos_clean_view_and_details_on_click():
    """One clean view (ring, 3 tiles, 2 charts); the details open on a click and print on an appendix page."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    for k in ("openK('trade')", "openK('perf')", "openK('${k}')", "tile('dmas'", "tile('rev'", "tile('vol'"):
        assert k in t
    assert "slide('ap_kairos'" in t and "kTradeHTML()" in t and "kPerfHTML()" in t
    assert "KAIROS · US equity gauge" in t and "DRAFT · for discussion" in t
    body = t[t.index("function kairosSlide"):t.index("else kairosSlide();")]
    assert "kTradeHTML()" not in body and "kPerfHTML()" not in body   # not in the clean view


def test_kairos_inputs_history_and_backtest_periods(tmp_path):
    k = _kairos(tmp_path)
    assert k["inputs"]["src"] == "signals_history.csv" and k["inputs"]["dates"] == ["2026-11-30", "2026-12-01"]
    assert k["inputs"]["why"] == "no KAIROS code folder"
    assert k["check_month"] == "January" and k["ma200"] is None   # the small test file has no ma200


def test_kairos_inputs_from_the_kairos_code_only_if_the_last_point_matches(tmp_path, monkeypatch):
    """The KAIROS code's own history is used when its last point equals the KAIROS file of the deck date."""
    import html_deck.kairos_data as K
    hist = {"dates": ["2025-01-02", "2026-11-30", "2026-12-01"], "dmas": [60.0, 23.0, 28.0],
            "rev_z": [0.06, 0.6264, 0.71482], "sigma21": [0.14, 0.3177, 0.314053], "problems": []}
    monkeypatch.setattr(K, "_from_code", lambda code_dir, day, start: hist)
    k = K.kairos(_kairos_dir(tmp_path), "2026-12-01", code_dir=tmp_path)
    assert k["inputs"]["src"] == "kairos code" and k["inputs"]["dates"][0] == "2025-01-02"
    assert k["inputs"]["dmas"][-1] == k["now"]["dmas"] == 28.0
    monkeypatch.setattr(K, "_from_code", lambda code_dir, day, start: {**hist, "dmas": [60.0, 23.0, 27.0]})
    k = K.kairos(_kairos_dir(tmp_path), "2026-12-01", code_dir=tmp_path)
    assert k["inputs"]["src"] == "signals_history.csv" and "different value" in k["inputs"]["why"]


def test_kairos_panels_checked_and_cash_check_day():
    from html_deck.build import HERE, PANEL_CHECK_JS
    t = (HERE / "template.html").read_text()
    assert "openK(k)" in PANEL_CHECK_JS and "runs out of its cell" in PANEL_CHECK_JS
    assert ".dt .kx table{table-layout:auto}" in t and 'table class="per"' in t
    assert "cash_day" not in t and t.count("on the first trading day of ${KA.check_month}") == 2


def test_kairos_chart_click_opens_technical_analysis():
    """A click on the S&P 500 chart opens the pop-up of the first pilot: 50/100/200-day lines, and one lower
    panel (Invested, RSI 14, MACD 12/26/9), each with a plain-English read. The pop-up is also fit-checked."""
    from html_deck.build import HERE, PANEL_CHECK_JS
    t = (HERE / "template.html").read_text()
    assert 'onclick="openK(\'chart\')" title="Click to add technical analysis"' in t
    assert "if(kind==='chart'||kind==='bt')return openKT(kind==='bt'?'bt':null);" in t
    assert "const KTS={ma50:false,ma100:false,ma200:true,lower:'inv',view:'ta',per:'Full',rng:'All'}" in t
    for k in ('data-l="inv"', 'data-l="rsi"', 'data-l="macd"', "'#287451'", "'#4f7bb5'", "'#97752c'"):
        assert k in t
    assert "'chart', 'bt']" in PANEL_CHECK_JS


def _bt(proof_shift=0.0, end="2026-12-02"):
    proof = {"end": end, "core_total": 12.577 + proof_shift, "core_sharpe": .704, "core_dd": -.2005,
             "bh_total": 8.438, "bh_sharpe": .413, "bh_dd": -.5525}
    per = [{"key": "Full", "label": "Full 1999–2026", "start": "1999-02-01", "end": "2026-12-01", "core_total": 12.57,
            "core_cagr": .098, "core_sharpe": .70, "core_dd": -.2, "bh_total": 8.43, "bh_cagr": .084, "bh_sharpe": float("nan"), "bh_dd": -.55}]
    return {"proof": proof, "dates": ["1999-02-01", "2026-12-01"], "core": [101.0, 1357.0], "bh": [100.5, 943.0], "periods": per}


def test_kairos_backtest_kept_only_if_it_proves_against_the_kairos_file(tmp_path, monkeypatch):
    """Backtest chart: the KAIROS code's own series, kept only if total, Sharpe and worst fall of the full
    window equal kairos_us.json periods[0] within 0.001 for the same end date."""
    import html_deck.kairos_data as K
    j = {"asof": "2026-12-02", "periods": [{"window": "Full", "core_total": 12.577, "core_sharpe": .704, "core_dd": -.2005,
                                             "bh_total": 8.438, "bh_sharpe": .413, "bh_dd": -.5525}]}
    monkeypatch.setattr(K, "_backtest_code", lambda code_dir, end, day: _bt())
    b = K.backtest(j, "2026-12-01", tmp_path)
    assert b["dates"][-1] == "2026-12-01" and b["proof"]["file"]["core_total"] == 12.577
    assert b["periods"][0]["bh_sharpe"] is None                          # NaN -> None
    monkeypatch.setattr(K, "_backtest_code", lambda code_dir, end, day: _bt(proof_shift=.002))
    assert "core_total" in K.backtest(j, "2026-12-01", tmp_path)["why"]
    monkeypatch.setattr(K, "_backtest_code", lambda code_dir, end, day: _bt(end="2026-12-01"))
    assert "ends 2026-12-01" in K.backtest(j, "2026-12-01", tmp_path)["why"]
    assert K.backtest(j, "2026-12-01", None)["why"] == "no KAIROS code folder"


def test_kairos_backtest_proof_with_the_real_kairos_code():
    """Real run (read only) of the KAIROS code: same numbers as the kairos_us.json of the same end date."""
    import json
    import os
    from pathlib import Path
    from html_deck.build import DEFAULT_DROPBOX
    import html_deck.kairos_data as K
    f = Path(os.environ.get("KAIROS_DIR", Path(DEFAULT_DROPBOX).parent / "kairos/daily")) / "kairos_us.json"
    if not K.KAIROS_CODE.exists() or not f.exists():
        pytest.skip("no KAIROS code folder or no kairos_us.json")
    j = json.loads(f.read_text())
    ref = j["periods"][0]
    b = K._backtest_code(K.KAIROS_CODE, j["asof"], j["asof"])
    got = b["proof"]
    assert got["end"] == j["asof"]
    for k in ("core_total", "core_sharpe", "core_dd", "bh_total", "bh_sharpe", "bh_dd"):
        assert abs(got[k] - ref[k]) < .001, k
    # By year: one row per calendar year; the yearly returns compound to the full total
    full = next(q for q in b["periods"] if q["key"] == "Full")
    Y = b["years"]
    assert [y["year"] for y in Y] == list(range(int(full["start"][:4]), int(full["end"][:4]) + 1))
    assert Y[0]["start"] == full["start"] and Y[-1]["end"] == full["end"]
    for nm in ("core", "bh"):
        g = 1.0
        for y in Y:
            g *= 1 + y[f"{nm}_total"]
        assert abs(g - 1 - full[f"{nm}_total"]) < .001, nm
        # Calmar of the full period: return a year / |worst fall|, same in the Backtest table and the KAIROS file table
        assert abs(full[f"{nm}_calmar"] - full[f"{nm}_cagr"] / abs(full[f"{nm}_dd"])) < 1e-12
        assert abs(b["windows"][0][f"{nm}_calmar"] - full[f"{nm}_calmar"]) < .001


def test_kairos_calmar_rule():
    """Calmar = return a year / |worst fall|. Over 250 days: main()'s return a year; about one year (225-250 days,
    a calendar year): the return itself; shorter: none. None when there was no fall."""
    from html_deck.kairos_backtest import calmar
    assert abs(calmar(12.577, 7002, -.2005) - ((13.577 ** (252 / 7002) - 1) / .2005)) < 1e-12
    assert abs(calmar(.0683, 230, -.0947) - .0683 / .0947) < 1e-12
    assert calmar(.0159, 253, -.0077) == ((1.0159 ** (252 / 253) - 1) / .0077)
    assert calmar(.21, 110, -.05) is None and calmar(.05, 240, 0.0) is None and calmar(.05, 240, float("nan")) is None


def test_kairos_calmar_added_to_the_kairos_file_periods(tmp_path, monkeypatch):
    import json
    import html_deck.kairos_data as K
    d = _kairos_dir(tmp_path)
    j = json.loads((d / "kairos_us.json").read_text())
    j["periods"] = [{"window": "Full 1999-02 → 2026-12-02", "core_total": 12.577, "core_sharpe": .704, "core_dd": -.2005,
                     "bh_total": 8.438, "bh_sharpe": .413, "bh_dd": -.5525},
                    {"window": "COVID fall", "core_total": -.089, "core_sharpe": None, "core_dd": -.115,
                     "bh_total": -.338, "bh_sharpe": None, "bh_dd": -.338}]
    j["asof"] = "2026-12-02"
    (d / "kairos_us.json").write_text(json.dumps(j))
    b = _bt()
    b["windows"] = [{"window": "Full 1999-02 → 2026-12-02", "core_calmar": .491, "bh_calmar": .152},
                    {"window": "COVID fall", "core_calmar": None, "bh_calmar": None}]
    monkeypatch.setattr(K, "_backtest_code", lambda code_dir, end, day: b)
    P = K.kairos(d, "2026-12-01", code_dir=tmp_path)["periods"]
    assert (P[0]["core_calmar"], P[0]["bh_calmar"]) == (.491, .152) and P[1]["core_calmar"] is None


def test_kairos_by_year_view_and_calmar_columns():
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    for k in ('data-p="By year"', "function ktBYDraw", "function ktBYSummary", "` (from ${fmtD(y.start)", "` (to ${fmtD(y.end)", "type:'bar'", 'class="yr"', "tr.dy",
              "Calmar = return a year ÷ worst fall. Sharpe = return above T-bills ÷ volatility. Backtest, not live results.",
              "In a year with a loss, Sharpe is not a good comparison: a lower volatility makes it more negative.", "<th>Calmar</th>", "${sh(q.core_calmar)}", "${sh(q.bh_calmar)}"):
        assert k in t, k


def test_kairos_chart_popup_layout():
    """The chart pop-up breathes: 32 px padding, a header with the last price and 1-day / YTD chips, quiet controls
    (line chips, segmented lower panel and range), a Signals rail of cards (under the chart below 1000 px), price
    axis on the right with end tags, a crosshair on both charts and a white tooltip card. Layout and style only."""
    from html_deck.build import HERE
    t = (HERE / "template.html").read_text()
    for k in (".drawer:has(.kta){width:min(92vw,1320px);height:min(90vh,1000px);padding:32px}", ".kta{gap:24px;overflow-y:auto",
              "const KRNG=['3M','6M','YTD','All']", 'data-r="${r}"', '<div class="seg">', 'class="tg kcp"', '<aside class="ksr"><h6>Signals</h6>',
              "@media (max-width:1000px){.kta .ktg{grid-template-columns:minmax(0,1fr)}", "id:'kcross'", "id:'kttags'", "external:ktTip",
              "y:{position:'right'", "plugins:[ktTags,kcross]", "plugins:[falls,ktTags,kcross]", "chip(P[L]/P[L-1]-1,'1 day')", "'YTD, price'):''", "S&amp;P 500 (with dividends)", "S&amp;P 500 with dividends (KAIROS too).", "const KTYC=", "beforeDraw(ch){ch.$tags=ktTagPos(ch)}",
              "b:up?'Above':'Below'", "b:'Overbought'", "b:'Oversold'", "b:'Neutral'", "b:up?'Improving':'Fading'", '<div class="kys" id="ktys">'):
        assert k in t, k
    assert "TT," not in t.split("function ktSig")[1].split("function kairosSlide")[0]    # no dark tooltip left in the pop-up


def test_kairos_backtest_view_and_build_fails_on_script_errors():
    from html_deck.build import HERE, check_names
    import inspect
    t = (HERE / "template.html").read_text()
    for k in ('data-v="ta"', 'data-v="bt"', "function ktBTCfg", "type:'logarithmic'", "Past results do not predict future results",
              "ktBTCfg('Full',13)", "['2008','2007-10-09','2009-03-09']"):
        assert k in t
    src = inspect.getsource(check_names)
    assert '"pageerror"' in src and "the page shows no slide" in src


def test_kairos_track_record_this_year_is_the_backtest_this_year(tmp_path, monkeypatch):
    """Track record "this year" = the Backtest view's "This year" period (same series, same end day).
    Without a backtest, the KAIROS file's perf stays (see test_kairos_cut_at_the_deck_date)."""
    import json
    import html_deck.kairos_data as K
    d = _kairos_dir(tmp_path)
    j = json.loads((d / "kairos_us.json").read_text())
    j["periods"] = [{"window": "Full", "core_total": 12.577, "core_sharpe": .704, "core_dd": -.2005,
                     "bh_total": 8.438, "bh_sharpe": .413, "bh_dd": -.5525}]
    j["asof"] = "2026-12-02"
    (d / "kairos_us.json").write_text(json.dumps(j))
    b = _bt()
    b["periods"].append({"key": "This year", "label": "This year 2026", "start": "2026-01-02", "end": "2026-12-01",
                         "core_total": .0683, "core_cagr": None, "core_sharpe": .33, "core_dd": -.0947,
                         "bh_total": .0926, "bh_cagr": None, "bh_sharpe": .47, "bh_dd": -.115})
    monkeypatch.setattr(K, "_backtest_code", lambda code_dir, end, day: b)
    k = K.kairos(d, "2026-12-01", code_dir=tmp_path)
    q = next(q for q in k["backtest"]["periods"] if q["key"] == "This year")
    P = k["perf"]
    assert (P["since"], P["asof"], P["file"]) == (q["start"], q["end"], "backtest") and P["asof"] == k["asof"]
    assert (P["ytd_model"], P["ytd_spx"], P["dd_model"], P["dd_spx"]) == (q["core_total"], q["bh_total"], q["core_dd"], q["bh_dd"])
    assert K.kairos(d, "2026-12-01", code_dir=None)["perf"]["asof"] == "2026-11-30"   # fallback: the KAIROS file


# ---------- MIDAS gold gauge (html_deck/midas_data.py) ----------
def _midas_root(tmp_path, rows):
    """A fake gold_positioning root: the history CSV + the real factsheet library (read only)."""
    from html_deck import midas_data as M
    lib = M.DEFAULT_ROOT / "scripts" / "_factsheet_lib.py"
    if not lib.exists():
        pytest.skip("gold_positioning factsheet library not on this machine")
    (tmp_path / "outputs").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "_factsheet_lib.py").write_text(lib.read_text())
    pd.DataFrame(rows).to_csv(tmp_path / "outputs" / "midas_daily_history.csv", index=False)
    return tmp_path


def _midas_rows(n=300, z_hi=()):
    days = pd.bdate_range("2025-06-02", periods=n)
    rng = np.random.default_rng(3)
    px = 3000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    z = np.where(np.isin(np.arange(n), z_hi), 2.5, 0.5)
    long_ = z <= 2.0
    return [{"date": d.strftime("%Y-%m-%d"), "gold_spot": p, "position": "LONG" if l else "CASH",
             "allocation_v2_pct": 10.0 if l else 0.0, "z_score": zz, "fv_pca": p * 1.05, "fv_pca_ema21": p * 1.04,
             "deviation_pct": -4.76, "fv_status": "CHEAP", "mars_score_ema": 40.0, "mars_grade": "C",
             "trend_quality": "LOW", "bubble_status": "CLEAR", "lppls_ci": 0.0, "narrative": "Stay long."}
            for d, p, zz, l in zip(days, px, z, long_)]


def test_midas_cut_at_deck_date_trades_and_stale(tmp_path):
    from html_deck.midas_data import midas_gold
    rows = _midas_rows(z_hi=range(100, 110))
    m = midas_gold(_midas_root(tmp_path, rows), rows[200]["date"])
    assert m["asof"] == rows[200]["date"] and m["dates"][-1] == rows[200]["date"]   # nothing after the deck date
    assert m["stale_days"] == 0 and m["now"]["position"] == "LONG"
    assert [t["to"] for t in m["trades"]] == ["CASH", "LONG"]
    assert m["trades"][0]["date"] == rows[100]["date"] and m["trades"][1]["date"] == rows[110]["date"]
    assert m["dates"][0] == "2025-06-02"                                               # from 1 Jan of last year on
    late = midas_gold(_midas_root(tmp_path / "b", rows[:150]), rows[200]["date"])
    assert late["asof"] == rows[149]["date"] and late["stale_days"] > 3


def test_midas_track_record_is_plain_compounding(tmp_path):
    from html_deck.midas_data import midas_gold
    rows = _midas_rows(z_hi=range(150, 170))
    m = midas_gold(_midas_root(tmp_path, rows), rows[-1]["date"])
    h = pd.DataFrame(rows)
    h = h[pd.to_datetime(h["date"]).dt.year == 2026]
    all_ = pd.DataFrame(rows)
    r = all_["gold_spot"].pct_change()
    pos = all_["allocation_v2_pct"] / 10.0
    lag = pos.shift(1).fillna(0)
    net = lag * r - (pos - lag).abs() * 0.001                       # 10 bp per full switch, cash at 0%
    yr = pd.to_datetime(all_["date"]).dt.year == 2026
    assert m["perf"]["this_year"]["midas"]["total"] == pytest.approx((1 + net[yr]).prod() - 1, abs=1e-4)
    assert m["perf"]["this_year"]["gold"]["total"] == pytest.approx((1 + r[yr]).prod() - 1, abs=1e-4)
    assert "selected on 2019-2026 data" in m["perf"]["window_note"]


def test_midas_history_from_dropbox(tmp_path):
    """The deck reads the PC's Dropbox copy when it exists; the factsheet library stays in the repo."""
    from html_deck.midas_data import HISTORY_IN_DROPBOX, history_csv, midas_gold
    rows = _midas_rows()
    root = _midas_root(tmp_path / "repo", rows[:150])                  # the Mac's old copy
    tools = tmp_path / "Tools_In_Construction"
    assert history_csv(root, tools) == root / "outputs" / "midas_daily_history.csv"   # no Dropbox copy yet
    (tools / HISTORY_IN_DROPBOX).parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tools / HISTORY_IN_DROPBOX, index=False)
    csv = history_csv(root, tools)
    assert csv == tools / HISTORY_IN_DROPBOX
    assert history_csv(root, tools, "/x/h.csv") == Path("/x/h.csv")   # MIDAS_HISTORY wins
    m = midas_gold(root, rows[-1]["date"], csv)
    assert m["asof"] == rows[-1]["date"] and m["stale_days"] == 0


def test_midas_columns_must_agree(tmp_path):
    from html_deck.midas_data import midas_gold
    rows = _midas_rows()
    rows[5]["allocation_v2_pct"] = 0.0                                # position says LONG
    assert "disagree" in midas_gold(_midas_root(tmp_path, rows), rows[-1]["date"])["error"]
