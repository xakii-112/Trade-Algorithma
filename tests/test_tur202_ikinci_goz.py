"""Tur-202 — ikinci gözün (Antigravity) bulgularından yeniden üretilip düzeltilenler."""
from __future__ import annotations

import math
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nihai.execution import backtest as bt
from nihai.web import api_quant as aq


def _df(n=140, tohum=3, bas="2025-01-02"):
    c = 100 * np.exp(np.cumsum(np.random.default_rng(tohum).normal(0.001, 0.02, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004, "low": np.minimum(o, c) * 0.996, "close": c,
                         "volume": 1e6}, index=pd.bdate_range(bas, periods=n))


# ------------------------------------------------------------------ 202-7 Sharpe tabanı
@pytest.mark.parametrize("sira", [True, False])
@pytest.mark.parametrize("tohum", [3, 7, 11])
def test_202_7_portfoy_ve_tek_sembol_sharpe_ayni(sira, tohum):
    d = _df(tohum=tohum)
    from contextlib import nullcontext
    with nullcontext() if sira else bt.onkayit_boyutu():          # eski sıra yolu boyutu kayma öncesi açılışla sorar
        a = bt.backtest_symbol("AAA", "1d", df=d, strategy_mode="event_breakout")
        b = bt.backtest_portfolio(["AAA"], "1d", data={"AAA": d}, strategy_mode="event_breakout", sira_bagimsiz=sira)
    assert a.trades_count == b.trades_count and a.final_equity == pytest.approx(b.final_equity)
    assert b.sharpe_annualized == pytest.approx(a.sharpe_annualized, rel=1e-9)
    assert b.sortino_annualized == pytest.approx(a.sortino_annualized, rel=1e-9)


def test_202_7_kapanis_son_bara_islenir(monkeypatch):
    """Getiri sayısı = karar barı sayısı; getirilerin bileşiği = toplam getiri (dönem sonu kapanışı dahil)."""
    gorulen = []
    asil = bt.sharpe_annualized
    monkeypatch.setattr(bt, "sharpe_annualized", lambda r, p=252: gorulen.append(list(r)) or asil(r, p))
    acik = 0
    for tohum in range(12):
        d = _df(tohum=tohum)
        r = bt.backtest_symbol("AAA", "1d", df=d, strategy_mode="event_breakout")
        acik += len(r.equity_curve) > len(d) - 60
        assert len(gorulen[-1]) == len(d) - 1 - 60
        assert math.prod(1 + x for x in gorulen[-1]) == pytest.approx(r.final_equity / r.initial_equity)
        bt.backtest_portfolio(["AAA"], "1d", data={"AAA": d}, strategy_mode="event_breakout")
        assert len(gorulen[-1]) == len(d) - 1 - 60
    assert acik                                         # en az bir koşu açık pozisyonla bitti (sınama boş değil)


def test_202_7_kilit_payi_karar_barlarindan(monkeypatch):
    monkeypatch.setattr(bt, "kill_switch_adimi", lambda pencere, durum, pnl: True)      # ilk kapanışta kilitlenir
    d = _df()
    a = bt.backtest_symbol("AAA", "1d", df=d, strategy_mode="event_breakout", disable_kill_switch=False)
    b = bt.backtest_portfolio(["AAA"], "1d", data={"AAA": d}, strategy_mode="event_breakout", disable_kill_switch=False)
    assert a.kill_switch_idle_pct and a.kill_switch_idle_pct > 20
    assert b.kill_switch_idle_pct == pytest.approx(a.kill_switch_idle_pct, abs=100 / 79 + 0.01)    # ≤ 1 karar barı


# ------------------------------------------------------------------ 202-8 yürüyen verimlilik
@pytest.mark.parametrize("metrik", ["return", "expectancy", "sharpe"])
def test_202_8_verimlilik_pencere_ve_sermayeden_bagimsiz(monkeypatch, metrik):
    """Sabit kenar (bar başına %0,1; işlem başına sermayenin %0,5'i) aşırı uyum DEĞİLDİR → oran 1."""
    def sahte(symbol, interval, *, df, warmup_bars, initial_equity, strategy_mode):
        kb = len(df) - warmup_bars - 1
        return SimpleNamespace(trades_count=10, trade_pnls=[initial_equity * 0.05] * 10, expectancy=initial_equity * 0.005,
                               total_return_pct=0.1 * kb, sharpe_annualized=1.5)
    monkeypatch.setattr(bt, "backtest_symbol", sahte)
    r = bt.walk_forward("AAA", df=_df(480), metric=metrik, candidates=["event_breakout"])
    assert len(r.folds) == 5 and r.wf_efficiency == pytest.approx(1.0)


# ------------------------------------------------------------------ 202-9/10 opsiyon
@pytest.mark.parametrize("bid,beklenen", [(float("nan"), 4.9), (None, 4.9), (-1.0, 2.5), (0.0, 2.5), (4.8, 4.9)])
def test_202_9_eksik_bid_sifir_degildir(bid, beklenen):
    from nihai.risk.option_strategy import get_option_premium_now
    if bid == -1.0:
        beklenen = 4.9
    zincir = {"calls": pd.DataFrame([{"strike": 100.0, "bid": bid, "ask": 5.0, "lastPrice": 4.9}])}
    p = get_option_premium_now(SimpleNamespace(get_option_chain=lambda s, e: zincir), "X", "c", 100.0, "2027-01-15")
    assert p == pytest.approx(beklenen)


@pytest.mark.parametrize("s,k", [(float("nan"), 100.0), (105.0, float("nan"))])
def test_202_10_olculemeyen_dayanak_karsiliyor_denmez(s, k):
    from nihai.risk.options_analyzer import early_exercise_risk
    r = early_exercise_risk(option_type="c", strike=k, underlying=s, option_mid=5.0, days_to_ex_div=1, dividend=1.0)
    assert r["measured"] is False and r["extrinsic"] is None and r["reason"] == "UNDERLYING_UNMEASURED"


# ------------------------------------------------------------------ 202-12/13 kapılar
def test_202_12_aciklama_hatasi_kapiyi_susuyor_gostermez(monkeypatch):
    from nihai.signals import meta_gate as mg
    kapi = object.__new__(mg._MetaGate)
    kapi.kind, kapi._features = "logistic", ["a"]
    monkeypatch.setattr(mg, "get_gate", lambda: kapi)
    monkeypatch.setattr(mg, "extract_features", lambda *a, **k: 1 / 0)
    mg.reset_health()
    mg.note_call()                                        # başarılı bir olasılık sorusu
    kapi.explain(None, None)
    kapi.explain(None, None)
    h = mg.gate_health()
    mg.reset_health()
    assert (h["calls"], h["failures"], h["durum"]) == (3, 2, "KISMI_HATA") and h["failure_rate"] <= 1


@pytest.mark.parametrize("a,b,gecer", [(-0.25, 0.02, False), (0.02, -0.25, False), (0.01, 0.02, True), (0.01, 0.5, False)])
def test_202_13_bozuk_iflas_olasiligi_gizlenmez(a, b, gecer):
    from nihai.execution.gate import evaluate_backtest_dict
    r = evaluate_backtest_dict({"monte_carlo": {"ruin_probability": a, "ruin_probability_bootstrap": b}})
    assert next(c for c in r.checks if c.name == "MC_RUIN_LOW").passed is gecer


# ------------------------------------------------------------------ 202-14 vergi
def test_202_14_aciga_satista_edinme_tarihi_kapatma_gunudur(tmp_path):
    from nihai import tax_report as tr
    ortak = {"symbol": "AAPL", "asset_type": "stock", "quantity": 100, "entry_time": "2025-01-10 10:00:00",
             "exit_time": "2026-02-15 10:00:00", "entry_price": 200.0, "exit_price": 180.0}
    df = pd.DataFrame([{**ortak, "side": "SHORT", "realized_pnl": 2000.0}, {**ortak, "side": "LONG", "realized_pnl": -2000.0}])
    df.to_csv(tmp_path / "t.csv", index=False)
    s = {x["side"]: x for x in tr.build(tmp_path / "t.csv")["rows"]}
    assert s["SHORT"]["date_acquired"] == s["SHORT"]["date_sold"] == "2026-02-15"
    assert s["LONG"]["date_acquired"] == "2025-01-10" and s["LONG"]["part"].startswith("II")


# ------------------------------------------------------------------ 202-15..21 quant uçları
def _seri(monkeypatch, close, open_=None):
    n = len(close)
    monkeypatch.setattr(aq, "_ohlc", lambda *a, **k: {
        "dates": [str(x)[:19] for x in pd.bdate_range("2025-01-02", periods=n)], "open": open_, "high": None, "low": None,
        "close": np.asarray(close, float), "volume": None, "bosluk_kirpilan": 0})


def test_202_15_calmar_ve_yillik_getiri_log_tabaninda(monkeypatch):
    _seri(monkeypatch, [100.0 if i % 2 == 0 else 110.0 for i in range(253)])
    o = aq.quant_risk("X", interval="1d")["ratios"]
    assert o["calmar"] == pytest.approx(0.0, abs=1e-6)                     # eskiden −0,961
    _seri(monkeypatch, 100 * np.exp(0.005 * np.arange(253)))
    assert aq.quant_risk("X", interval="1d")["ratios"]["ann_return"] == pytest.approx(math.expm1(1.26), abs=1e-3)


def test_202_16_egarch_tasmasi_ucu_dusurmez(monkeypatch):
    from nihai.ai import quant_math as qm
    _seri(monkeypatch, _df(300)["close"])
    monkeypatch.setattr(aq, "_provider", lambda: SimpleNamespace(get_option_chain=lambda s, e: None, name="sahte"))
    asil = qm.egarch_fit
    monkeypatch.setattr(qm, "egarch_fit", lambda *a, **k: {**asil(*a, **k), "uncond_log_var": 1490.8, "uncond_var_median": None})
    d = aq.quant_vol("X", interval="1d")
    e = [v for v in d.values() if isinstance(v, dict) and "egarch" in v]
    assert d["ok"] and e and e[0]["egarch"]["news"] is None and e[0]["egarch"]["cond_vol"]


def _zincir(monkeypatch, exp, vadeler=None):
    k = np.arange(90.0, 111.0)
    b = pd.DataFrame({"strike": k, "bid": 1.0, "ask": 1.2, "lastPrice": 1.1, "openInterest": 500, "volume": 100,
                      "impliedVolatility": 0.2})
    istenen = []

    def getir(s, e):
        istenen.append(e)
        return {"calls": b, "puts": b, "underlying_price": 100.0, "expiry": e or exp, "all_expiries": vadeler or [exp]}
    return SimpleNamespace(get_option_chain=getir, name="sahte"), istenen


def test_202_17_gecmis_vade_reddedilir_vade_gunu_gercek_sure(monkeypatch):
    bugun = aq._bugun_et()
    for gun, kalan, ok in ((-1, 0.0, False), (0, None, False), (0, 2 / 8760, True)):
        exp = (bugun + pd.Timedelta(days=gun)).isoformat()
        prov, _ = _zincir(monkeypatch, exp)
        monkeypatch.setattr(aq, "_provider", lambda p=prov: p)
        monkeypatch.setattr(aq, "_expiry_years", lambda e, v=kalan: v)
        d = aq.quant_smile("X", expiry=exp, term=False)
        assert ("Vade geçmiş" in str(d)) is not ok
        if d.get("ok"):
            assert d["t_years"] == pytest.approx(2 / 8760, abs=1e-5)


def test_202_17_zincir_varsayilani_bugunku_vade_degil(monkeypatch):
    from nihai.web import api_extra as ae
    bugun = ae._bugun_et()
    vd = [(bugun + pd.Timedelta(days=g)).isoformat() for g in (0, 7)]
    prov, istenen = _zincir(monkeypatch, vd[0], vd)
    monkeypatch.setattr("nihai.data.event_calendar.ex_dividend_context", lambda s: (None, None))
    monkeypatch.setattr("nihai.risk.option_strategy.select_option_contract", lambda *a: (None, []))
    monkeypatch.setattr(ae, "_provider", lambda: prov)
    d = ae.options_chain("X")
    assert istenen == [None, vd[1]] and d["expiry"] == vd[1]
    # Açıkça vade günü istenirse Greek'ler kapanışa kalan süreyle çözülür (31 saniyeyle değil)
    monkeypatch.setattr(aq, "_expiry_years", lambda e: 6 / 8760)
    satir = next(r for r in ae.options_chain("X", expiry=vd[0])["calls"] if r["strike"] == 100.0)
    from nihai.risk.options_analyzer import compute_greeks
    bek = compute_greeks(option_type="c", S=100.0, K=100.0, T=6 / 8760, market_price=1.1)
    assert satir["theta"] == pytest.approx(bek.theta, abs=1e-3)
    monkeypatch.setattr(aq, "_expiry_years", lambda e: 0.0)
    assert all(r["delta"] is None for r in ae.options_chain("X", expiry=vd[0])["calls"])


def test_202_18_yfinance_saat_dilimi_taninir():
    assert aq._naive_index_tz("yfinance+cache45s") == "UTC" == aq._naive_index_tz("alpaca")
    assert aq._naive_index_tz("ibkr") is None


def test_202_19_gece_boslugu_gun_ici_sicrama_sayilmaz(monkeypatch):
    tar, o, c, son = [], [], [], 100.0
    for g in range(40):
        for b in range(7):
            ac = son * math.exp(0.03 * (-1) ** g) if b == 0 else son                 # gece ±%3, gün içi ±%0,1
            son = ac * math.exp(0.001 * (1 + 0.1 * math.sin(g + b)))
            tar.append(f"{pd.Timestamp('2026-01-05') + pd.Timedelta(days=g):%Y-%m-%d} {14 + b}:30:00")
            o.append(ac)
            c.append(son)
    c = np.array(c)
    r = np.diff(np.log(c))
    ham, temiz = aq._har_cj(r, tar[1:]), aq._har_cj(aq._gece_ayikla(r, tar, np.array(o), c), tar[1:])
    assert ham["sicrama_payi_ort"] > 0.8 and temiz["sicrama_payi_ort"] < 0.05
    monkeypatch.setattr(aq, "_ohlc", lambda *a, **k: {"dates": tar, "open": np.array(o), "high": None, "low": None, "close": c,
                                                      "volume": None, "bosluk_kirpilan": 0})
    monkeypatch.setattr(aq, "_bars_raw", lambda *a, **k: None)
    monkeypatch.setattr(aq, "_provider", lambda: SimpleNamespace(name="sahte"))
    assert aq.quant_micro("X", interval="1h")["har"]["cj"] == temiz                     # uç, ayıklanmış seriyi kullanır
    yok = aq._gece_ayikla(r, tar, None, c)
    assert np.isnan(yok).sum() == 39 and np.array_equal(yok[~np.isnan(yok)], r[~np.isnan(yok)])


def test_202_20_piyasa_degeri_bolunme_tabaninda(monkeypatch):
    from nihai.risk import bolunme
    b = pd.DataFrame({"close": [83.0]}, index=pd.to_datetime(["2024-05-01 04:00"]))
    monkeypatch.setattr(aq, "_bars_raw", lambda *a: b)
    monkeypatch.setattr(bolunme, "tum_bolunmeler", lambda s: [(date(2021, 7, 20), 4.0), (date(2024, 6, 10), 10.0)])
    v, k = aq._market_cap("NVDA", 2.46e9, "2024-05-01", date(2024, 2, 21))
    assert v == pytest.approx(2.0418e12) and k.endswith("_bolunme_duzeltmeli")
    assert aq._market_cap("NVDA", 2.46e10, "2024-05-01", date(2025, 2, 26))[0] == pytest.approx(2.0418e12)
    monkeypatch.setattr(bolunme, "tum_bolunmeler", lambda s: None)
    assert aq._market_cap("NVDA", 2.46e9, None, date(2024, 2, 21))[1].endswith("_bolunme_olculemedi")


def test_202_20_beyan_gunu_o_gun_bilinen_son_beyan():
    ham = pd.DataFrame({"kalem": "hisse_adedi", "form": ["10-K", "10-K/A", "10-Q"], "end": pd.to_datetime(["2024-01-28"] * 3),
                        "filed": pd.to_datetime(["2024-02-21", "2024-07-01", "2024-08-01"])})
    assert aq._adet_beyan_gunu(ham, "2024-01-28", "2024-05-01") == date(2024, 2, 21)
    assert aq._adet_beyan_gunu(ham, "2024-01-28", None) == date(2024, 7, 1)
    assert aq._adet_beyan_gunu(ham, "2023-01-28", None) is None


def test_202_21_as_of_gununun_bari_dahil(monkeypatch):
    b = pd.DataFrame({"close": [100.0, 110.0, 999.0]},
                     index=pd.to_datetime(["2024-06-13 04:00", "2024-06-14 04:00", "2024-06-17 04:00"]))
    monkeypatch.setattr(aq, "_bars_raw", lambda *a: b)
    assert aq._market_cap("X", 1.0, "2024-06-14")[0] == 110.0
    assert aq._market_cap("X", 1.0, "2024-06-14T21:00:00-04:00")[0] == 110.0            # UTC'de ertesi gün
    assert aq._market_cap("X", 1.0, "2024-06-16T21:00:00-04:00")[0] == 110.0            # UTC günü 17'si: gelecek bar sızmaz


def test_202_22_faizsiz_sette_fazlalik_iddiasi_yok():
    from nihai.data.factors import factor_attribution
    ix = pd.bdate_range("2025-01-02", periods=120)
    f = pd.DataFrame({"mom": np.random.default_rng(0).normal(0, 0.01, 120)}, index=ix)
    r = pd.Series(0.0002 + 0.001 * np.random.default_rng(1).normal(size=120), index=ix)
    assert factor_attribution(r, f)["fazlalik"] is False
    assert factor_attribution(r, f.assign(rf=0.0002))["fazlalik"] is True
