"""Tur-128 — Gemini'nin 3. (zorlayıcı) denetiminin doğrulanıp düzeltilen bulguları (BULGU-128-x).

Her test, Gemini'nin minimal yeniden üretimini (ya da bağımsız bir başvuruyu) DÜZELTME SONRASI davranışa bağlar.
Ağ yok; yan etkili dosyalar tmp_path altında.
"""
from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nihai.risk.position_manager import PositionManager, _dakika
from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition
from nihai.signals.strategy import Signal, SignalAction


def _pm(eq: float = 100_000.0):
    ps = PortfolioState(eq, eq, eq)
    return ps, PositionManager(ps, record_logs=False)


def _opsiyon_ac(pm, expiry: str, now=datetime(2026, 6, 1, 10, 0)):
    sig = Signal(SignalAction.LONG, "AAPL", 4.0, 2.0, 8.0, rr_ratio=2.0, quality_score=4.0)
    return pm.open_from_signal(sig, {"contracts": 1, "risk_dollars": 400.0}, now=now, asset_type="option",
                               option_type="c", strike=220.0, expiry=expiry)


class _ZincirsizSaglayici:
    def get_option_chain(self, *a, **k):
        return None

    def get_quote(self, s):
        return SimpleNamespace(last=200.0, bid=199.9, ask=200.1)

    def is_quote_healthy(self, q):
        return True, "OK"


# ----------------------------------------------------------------------------------------------- opsiyon yaşam döngüsü
def test_128_1_degersiz_biten_opsiyon_kapanir_ve_dongu_kirilmaz():
    ps, pm = _pm()
    pos = _opsiyon_ac(pm, "2026-06-19")
    pos.last_mark = 0.0
    ev = pm.update_all_with_quotes(_ZincirsizSaglayici(), datetime(2026, 6, 20, 10, 0))
    assert len(ev) == 1 and ev[0].exit_trigger == "DTE_GUARD_NO_QUOTE" and ev[0].exit_price == 0.0
    assert not ps.open_positions
    # Tur-130 (BULGU-130-64): değersiz itfada çıkış işlemi yok → yalnız giriş ücreti (0,75).
    assert ev[0].realized_pnl == pytest.approx(-(pos.entry_price * 100) - 0.75)


def test_128_2_zincir_backtestinde_vadesi_gecen_kontrat_icsel_degerden_uzlasir(monkeypatch):
    from nihai.execution import backtest as bt
    days = pd.bdate_range("2024-02-05", periods=15)
    bars = pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=1e6), index=days)
    satirlar = []
    for d in days[days <= pd.Timestamp("2024-02-16")]:
        bid, ask = (1.9, 2.0) if d <= pd.Timestamp("2024-02-06") else (0.0, 0.05)
        satirlar.append(dict(date=d, act_symbol="AAA", expiration="2024-02-16", strike=105., call_put="Call",
                             bid=bid, ask=ask, vol=.3, delta=.5, gamma=.02, theta=-.03, vega=.1))
    chain = pd.DataFrame(satirlar)

    def sinyal(symbol, data, **kw):
        return SimpleNamespace(action=SignalAction.LONG, is_actionable=lambda: len(data) == 1)
    monkeypatch.setattr(bt, "generate_signal", sinyal)
    monkeypatch.setattr(bt.RiskManager, "size_long_option",
                        lambda *a, **kw: SimpleNamespace(approved=True, sizing={"contracts": 1}))
    r = bt.backtest_option_chain("AAA", df=bars, chain_df=chain, warmup_bars=0, initial_equity=10000)
    sat = [f for f in r.option_data["fills"] if f["side"] == "settle"]
    assert len(sat) == 1 and sat[0]["price"] == 0.0              # 105 call, dayanak 100 → değersiz
    assert r.trades_count == 1 and r.option_data["settled_intrinsic"] == 1
    assert r.trade_pnls[0] < -190                                 # −%100 zarar artık defterde


def test_128_3_uzun_opsiyon_seans_sonunda_duzlestirilmez(monkeypatch):
    ps, pm = _pm()
    _opsiyon_ac(pm, "2026-07-17")
    monkeypatch.setattr(pm, "_check_ex_dividend_exit", lambda *a, **k: None)

    class P(_ZincirsizSaglayici):
        def get_option_chain(self, sym, expiry=None):
            df = pd.DataFrame([{"contractSymbol": "X", "strike": 220.0, "bid": 4.1, "ask": 4.2, "lastPrice": 4.15}])
            return {"calls": df, "puts": pd.DataFrame()}
    assert pm.update_all_with_quotes(P(), datetime(2026, 6, 1, 15, 55)) == []
    assert len(ps.open_positions) == 1


# ----------------------------------------------------------------------------------------------- risk / boyutlama
def _bayrak(monkeypatch, **alanlar):
    from nihai.risk import risk_manager as RMm
    cfg = RMm.CONFIG
    for grup, degerler in alanlar.items():
        cfg = replace(cfg, **{grup: replace(getattr(cfg, grup), **degerler)})
    monkeypatch.setattr(RMm, "CONFIG", cfg)


def test_128_7_kar_kilitli_stop_risk_sayilmaz_yalniz_bayrakla(monkeypatch):
    p = VirtualPosition("NVDA", "stock", "LONG", 100, 100.0, date(2026, 6, 1), stop=185.0, last_mark=200.0)
    assert p.risk_dollars == 8500.0                                   # varsayılan: eski (kilit koruması)
    _bayrak(monkeypatch, portfolio={"tavan_piyasa_degeri": True})
    assert p.risk_dollars == 0.0
    s = VirtualPosition("X", "stock", "SHORT", 10, 100.0, date(2026, 6, 1), stop=110.0)
    assert s.risk_dollars == 100.0                                    # SHORT riski yine sayılır


def test_128_8_yeniden_baslatmada_quant_izleyen_stop_donmaz_ve_ta_1r_korunur():
    ps, pm = _pm()
    q = VirtualPosition("SPY", "stock", "LONG", 10, 100.0, datetime(2026, 6, 1, 10, 0), stop=100.0,
                        strategy="quant_trend V1", izleyen_mesafe=10.0, en_iyi_fiyat=110.0, en_kotu_fiyat=99.0,
                        bar_sayisi=5)
    ta = VirtualPosition("TTT", "stock", "LONG", 10, 100.0, datetime(2026, 6, 1, 10, 0), stop=101.0, ilk_stop=95.0,
                         en_iyi_fiyat=111.0, en_kotu_fiyat=99.0, bar_sayisi=5)
    ps.open_positions += [q, ta]
    pm.rehydrate_trackers()
    pm.update_all_with_bars({"SPY": (110.0, 150.0, 110.0, 150.0)}, now=datetime(2026, 6, 2, 10, 0))
    assert q.stop == pytest.approx(140.0)
    t_ta = next(t for t in pm._trackers.values() if t.pos is ta)
    assert t_ta.initial_stop == 95.0 and t_ta.sizing["risk_dollars"] == pytest.approx(50.0)


def test_128_8b_ilk_stop_acilista_yazilir():
    ps, pm = _pm()
    sig = Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 110.0, rr_ratio=2.0, quality_score=4.0)
    pos = pm.open_from_signal(sig, {"shares": 10, "risk_dollars": 50.0}, now=datetime(2026, 6, 1, 10, 0))
    assert pos.ilk_stop == 95.0


def test_128_9_pdt_penceresi_simulasyon_gunune_gore(monkeypatch):
    p = PortfolioState(15_000.0, 15_000.0, 15_000.0)
    for _ in range(4):
        p.register_day_trade(date(2023, 5, 10))
    rm = RiskManager(p)
    _bayrak(monkeypatch, regulation={"pdt_enabled": True})
    rm.as_of = date(2023, 5, 11)
    assert rm.pdt_blocks_day_trade() is True
    rm.as_of = None                                                    # canlı: duvar saati → eski kayıtlar düşer
    assert rm.pdt_blocks_day_trade() is False


def test_128_10_dakika_saat_dilimli_girdiyi_et_ye_cevirir():
    assert _dakika(datetime(2026, 6, 1, 14, 30, 45, tzinfo=UTC)) == datetime(2026, 6, 1, 10, 30)
    assert _dakika(datetime(2026, 6, 1, 10, 30, 45)) == datetime(2026, 6, 1, 10, 30)      # naive ET: aynen


def test_128_11_boyutlama_girdi_dogrulamasi_ve_piyasa_degeri_alim_gucu(monkeypatch):
    ps = PortfolioState(25000.0, 25000.0, 25000.0)
    ps.open_positions.append(VirtualPosition("AAPL", "stock", "LONG", 250, 100.0, date(2026, 6, 1), stop=95,
                                             last_mark=20.0))
    _bayrak(monkeypatch, risk={"daily_max_loss_pct": 0.0})      # Tur-204: `.env`siz klonda günlük fren AÇIK
    rm = RiskManager(ps)
    assert rm.size_stock(0.0, 10.0).reason == "INVALID_PRICE"
    assert rm.size_stock(100.0, 110.0, side="LONG").reason == "STOP_WRONG_SIDE"
    assert rm.size_stock(100.0, 90.0, side="SHORT").reason == "STOP_WRONG_SIDE"
    assert rm.size_stock(100.0, 95.0, confidence_multiplier=float("nan")).reason == "INVALID_CONFIDENCE"
    eski = rm.size_stock(100.0, 98.5, "TECH", symbol="MSFT")
    _bayrak(monkeypatch, portfolio={"tavan_piyasa_degeri": True})
    yeni = rm.size_stock(100.0, 98.5, "TECH", symbol="MSFT")
    assert eski.sizing["notional"] > yeni.sizing["notional"] == pytest.approx(5000.0)   # NLV 5 k$ → brüt 2× NLV


def test_128_11b_opsiyon_boyutu_gidis_donus_ucretiyle():
    from nihai.config import CONFIG
    from nihai.risk.options_analyzer import GreekSet
    from nihai.risk.risk_manager import OPTION_FEES
    rm = RiskManager(PortfolioState(100_000.0, 100_000.0, 100_000.0))
    r = rm.size_long_option(0.10, GreekSet(0.0, 0.0, 0.0, 0.0, 0.3))
    butce = 100_000.0 * rm._current_risk_pct(CONFIG.risk.per_trade_risk_pct)
    assert r.approved and r.sizing["contracts"] == int(butce // (10.0 + 2 * sum(OPTION_FEES.values())))


def test_128_12_quant_stop_hedef_negatife_dusmez():
    from nihai.signals import quant as Q
    s, t = Q.stop_hedef(100.0, "LONG", 0.35)
    assert s == pytest.approx(1.0) and t > 100
    s2, t2 = Q.stop_hedef(100.0, "SHORT", 0.12)
    assert t2 == pytest.approx(1.0) and s2 > 100
    assert Q.stop_hedef(100.0, "LONG", 0.02) == pytest.approx((94.0, 118.0))   # olağan σ: bit-denk


def test_128_13_quant_portfoy_bilinmeyen_grup_ve_iflas():
    from nihai.signals import quant_portfoy as QP
    w, b = QP.hedef_agirlik(np.ones(10), np.full(10, 0.01), np.eye(10), QP.Ayar())
    assert float(np.abs(w).sum()) == pytest.approx(2.0) and "grup:_" not in b["baglayan"]
    O = np.array([[100.], [100.], [160.], [160.]])
    C_ = np.array([[100.], [100.], [176.], [176.]])
    W = np.full((4, 1), -2.0)
    r = QP.simule(O, C_, W, QP.Ayar(bant=0, maliyet=0))["r"]
    assert r.min() >= -1.0 and r[1] == -1.0 and np.all(r[2:] == 0.0)


# ----------------------------------------------------------------------------------------------- sinyal / gösterge
def _saatlik(n=35, son="2026-06-02 10:30"):
    idx = pd.date_range(end=pd.Timestamp(son), periods=n, freq="h")
    return pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e5}, index=idx)


def test_128_14_olay_detektorleri_saatlik_barda_ateslemez():
    from nihai.signals import strategy as S
    S._PEAD_CACHE["FAKE_PEAD"] = pd.DataFrame({"surprise": [15.0]}, index=[date(2026, 6, 2)])
    try:
        act, why = S.detect_pead(_saatlik(), "FAKE_PEAD")
        assert act == SignalAction.WAIT and why == ["DAILY_BAR_REQUIRED"]
        for f in (S.detect_insider, S.detect_sentiment, S.detect_llm_event):
            assert f(_saatlik(), "AAPL") == (SignalAction.WAIT, ["DAILY_BAR_REQUIRED"])
    finally:
        S._PEAD_CACHE.pop("FAKE_PEAD", None)


def test_128_15_nan_rr_kapilari_gecemez():
    from nihai.signals.strategy import compute_rr, reanchor_to_live
    assert compute_rr(100.0, 95.0, float("nan"), SignalAction.LONG) == 0.0
    sig = Signal(SignalAction.LONG, "X", 100.0, 95.0, float("nan"), rr_ratio=2.0, quality_score=4.0)
    yeni, neden = reanchor_to_live(sig, 100.5, min_rr=1.2)
    # Tur-131 (BULGU-131-H4): pozitif-olmayan/NaN seviye artık RR'dan ÖNCE `INVALID_LEVELS` ile reddedilir.
    assert yeni is None and neden.startswith("INVALID_LEVELS")
    # Sonsuz hedef seviye kapısını geçer ama RR = inf sonlu değil → STALE_RR (Tur-128 kapısı hâlâ işler).
    sig_inf = Signal(SignalAction.LONG, "X", 100.0, 95.0, float("inf"), rr_ratio=2.0, quality_score=4.0)
    yeni, neden = reanchor_to_live(sig_inf, 100.5, min_rr=1.2)
    assert yeni is None and neden.startswith("STALE_RR")


def test_128_16_td_sequential_yalniz_tamamlanan_sayimda_oy_verir():
    from nihai.signals.indicators_ext import td_sequential

    def df(c):
        c = np.asarray(c, float)
        return pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1e5})
    assert td_sequential(df([100, 100, 100, 100, 100, 101]))["vote"] == 0
    assert td_sequential(df(np.arange(100, 108)))["vote"] == 0               # 4/9 sell setup: oy yok
    assert td_sequential(df(np.arange(100, 114)))["vote"] == -1              # 9/9 tamam → ayı dönüşü
    assert td_sequential(df(np.arange(114, 100, -1)))["vote"] == 1
    assert td_sequential(df(np.arange(110, 101, -1)))["vote"] == 0               # 5/9 buy setup: oy yok


def test_128_17_dpo_dogrusal_trendi_arindirir():
    from nihai.signals.indicators_ext import dpo
    s = pd.Series(100.0 + np.arange(80.0))
    assert float(dpo(s, 20).iloc[-1]) == pytest.approx(-1.5)


def test_128_18_vwap_ve_ultimate_tek_sifirda_silinmez():
    from nihai.signals.indicators import ultimate_oscillator, vwap
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(0, 1, 40))
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": np.full(40, 1e5)})
    df.loc[25, "volume"] = 0.0
    assert vwap(df, 20).iloc[25:].notna().all()
    df2 = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e5})
    df2.loc[25, ["open", "high", "low", "close"]] = df2.loc[24, "close"]
    assert ultimate_oscillator(df2).iloc[30:].notna().all()


def test_128_19_aroon_esitlikte_en_yeni_zirveyi_secer():
    from nihai.signals.indicators import aroon
    h = np.full(30, 99.0)
    h[4] = h[29] = 100.0
    lo = np.full(30, 98.0)
    lo[24] = 97.0
    up, dn = aroon(pd.DataFrame({"high": h, "low": lo}), 25)[:2]
    assert float(up.iloc[-1]) == 100.0 and float(dn.iloc[-1]) == 80.0


def test_128_20_meta_kapi_sabit_ozellik_nan_uretmez(tmp_path, monkeypatch):
    import json

    from nihai.signals import meta_gate as MG
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"kind": "logistic", "features": ["a", "b"], "w": [0.0, 1.0, 1.0],
                             "mu": [0.0, 5.0], "sd": [1.0, 0.0], "threshold": 0.5}), encoding="utf-8")
    g = MG._MetaGate.__new__(MG._MetaGate)
    g.kind = "logistic"
    g._log = None
    sd = np.array([1.0, 0.0])
    g._log = (np.array([0.0, 1.0, 1.0]), np.array([0.0, 5.0]), np.where(sd > 0, sd, 1.0))
    assert math.isfinite(g._prob_from_vector([1.0, 5.0]))


def test_128_21_setup_score_olculemeyen_bilesen_odullendirilmez():
    from nihai.signals.setup_score import compute_setup_score
    c = 100 + np.arange(60) * 0.1
    df = pd.DataFrame({"open": c, "high": np.nan, "low": c - 1, "close": c, "volume": 1e5})
    sc = compute_setup_score(df)
    assert sc.components.get("pullback") == 0.0
    df_nan = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.nan, "volume": 1.0}, index=range(35))
    assert compute_setup_score(df_nan).components == {"reason": "yetersiz_veri"}


def test_128_22_beta_sifir_fiyat_ve_yinelenen_damga():
    from nihai.signals.market_regime import beta_vs_benchmark
    rng = np.random.default_rng(1)
    idx = pd.date_range("2026-01-01", periods=80, freq="D")
    a = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80))), index=idx)
    b = a.copy()
    a.iloc[40] = 0.0
    beta = beta_vs_benchmark(a, b)
    assert beta is not None and abs(beta - 1.0) < 0.05
    a2 = pd.concat([b, b.iloc[[10]]]).sort_index()
    assert beta_vs_benchmark(a2, b) is not None


def test_128_23_genislik_degismeyen_hisseyi_dusen_saymaz():
    from nihai.signals.breadth import breadth
    st = [{"above_sma50": True, "advanced": False, "declined": False} for _ in range(15)]
    assert breadth(st)["br_adv_ratio"] is None
    st2 = st[:5] + [{"above_sma50": True, "advanced": True, "declined": False}] * 5 + \
        [{"above_sma50": True, "advanced": False, "declined": True}] * 5
    assert breadth(st2)["br_adv_ratio"] == pytest.approx(0.5)


# ----------------------------------------------------------------------------------------------- opsiyon hesapları
def test_128_24_greek_iv_rank_ve_prim_kenarlari():
    from nihai.risk.option_strategy import get_option_premium_now
    from nihai.risk.options_analyzer import compute_greeks, iv_rank
    assert compute_greeks(option_type="c", S=100, K=100, T=0.1, sigma=-0.3) is None
    assert iv_rank(0.3, pd.Series([np.nan, np.nan])) == 50.0

    class P:
        def __init__(self, row):
            self.row = row

        def get_option_chain(self, sym, exp):
            return {"calls": pd.DataFrame([self.row]), "puts": pd.DataFrame()}
    assert get_option_premium_now(P({"strike": 100.0, "bid": 10.0, "ask": 1.0, "lastPrice": np.nan, "last": 3.5}),
                                  "X", "c", 100.0, "2026-01-01") == 3.5


def test_128_25_erken_kullanim_temettuyu_cift_saymaz():
    from nihai.risk.options_analyzer import early_exercise_risk
    tut = early_exercise_risk(option_type="c", strike=100, underlying=105, option_mid=5.50, days_to_ex_div=1,
                              dividend=2.0)
    assert tut["risk"] is False
    kullan = early_exercise_risk(option_type="c", strike=100, underlying=105, option_mid=5.0, days_to_ex_div=1,
                                 dividend=2.0)
    assert kullan["risk"] is True
    assert early_exercise_risk(option_type="c", strike=100, underlying=105, option_mid=5.0, days_to_ex_div=0,
                               dividend=2.0)["risk"] is False


# ----------------------------------------------------------------------------------------------- portföy / quant matematiği
def test_128_26_tarihsel_replay_log_getiriyi_dogru_bilestirir():
    from nihai.ai import portfolio as pf
    d = np.array(["2020-03-01", "2020-03-02"])
    r = pf._historical_window_replay(d, np.array([[math.log(0.5)], [math.log(2.0)]]), np.array([1.0]))
    assert r["2020_covid"]["total_return"] == pytest.approx(0.0)
    r2 = pf._historical_window_replay(d, np.array([[math.log(0.3)], [0.0]]), np.array([1.0]))
    assert r2["2020_covid"]["total_return"] == pytest.approx(-0.7)


def test_128_27_mc_stres_bar_parametresini_yilliga_cevirir():
    from nihai.ai import portfolio as pf
    from nihai.ai import quant_math as qm
    rng = np.random.default_rng(123)
    r = rng.normal(0.10 / 252, 0.25 / math.sqrt(252), size=(299, 2))
    mu, sg = r.mean(0), np.sqrt(np.diag(qm.ledoit_wolf_cov(r)))
    m = pf._mc_stress(mu, sg, np.array([0.5, 0.5]), seed=42, horizon=63, n_paths=5000)
    # 63 günlük eşit ağırlık, σ_yıl ≈ 0,25: p5 yaklaşık −%9..−%14 (eskiden −%0,9)
    assert -0.20 < m["p5"] < -0.06


def test_128_28_hrp_nco_butce_oranlari_korur():
    from nihai.ai import portfolio as pf
    np.testing.assert_allclose(pf.hrp_weights(np.diag([1.0, 4.0]), budget=0.5), [0.4, 0.1], atol=1e-9)
    np.testing.assert_allclose(pf.nco_weights(np.diag([1.0, 4.0, 9.0]), budget=0.5),
                               [0.367347, 0.091837, 0.040816], atol=1e-5)


def test_128_29_cdar_baslangic_tepesi_sifir():
    from nihai.ai import portfolio as pf
    r = np.zeros((30, 2))
    r[0, 0] = -0.50
    r[:, 1] = 0.01
    r[10, 1] = -0.005
    w = pf.cdar_lp_weights(r, alpha=0.05)
    assert w[0] < 0.1
    assert pf.cdar(r, [1.0, 0.0], alpha=0.05)["max_dd"] == pytest.approx(0.5)
    assert pf.cdar(r, [0.0, 1.0], alpha=0.05)["cdar"] == pytest.approx(0.005 / 1.5)


def test_128_30_cvar_kesirli_kuyruk_ve_evar_siralamasi():
    from nihai.ai import quant_math as qm
    e = qm.evar([-0.50, 0.0, 0.01, 0.02, 0.03], alpha=0.24)
    assert e["cvar"] == pytest.approx(0.5 / 1.2) and e["evar"] >= e["cvar"] - 1e-9
    e2 = qm.evar([0.05, 0.06, 0.07, 0.08, 0.09], alpha=0.20)
    assert e2["evar"] >= e2["cvar"] >= e2["var"] >= 0.0
    assert qm.var_cornish_fisher([-0.05] * 10) == pytest.approx(0.05)
    assert qm.cvar_historical([-0.50, -0.10, 0.01, 0.02, 0.03], 0.24) == pytest.approx((0.5 + 0.2 * 0.1) / 1.2)


def test_128_31_variance_ratio_rastgele_yuruyuste_yansiz():
    from nihai.ai import quant_math as qm
    rng = np.random.default_rng(42)
    v = [qm.variance_ratio(np.r_[100.0, 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 40)))], 20) for _ in range(600)]
    assert abs(float(np.mean(v)) - 1.0) < 0.06


def test_128_32_welch_toplam_guc_parseval():
    from nihai.ai import quant_math as qm
    for n, fs in ((256, 1.0), (256, 252.0)):
        x = math.sqrt(2.0) * np.sin(2 * math.pi * 0.1 * np.arange(n))
        assert qm.welch_psd(x, fs=fs)["total_power"] == pytest.approx(1.0, abs=0.05)


def test_128_33_garch_m_lr_negatif_olamaz():
    from nihai.ai import quant_math as qm
    for s in range(30):
        g = qm.garch_m_fit(np.random.default_rng(s).normal(0.0, 0.01, size=100))
        if g is not None:
            assert g["loglik"] >= g["loglik_garch11"] - 1e-6


def test_128_34_heston_charfn_martingale_noktasi():
    from nihai.ai import advanced_math as am
    hp = {"kappa": 0.5, "theta": 0.04, "sigma": 1.0, "rho": 0.8, "v0": 0.04}
    assert abs(am.heston_charfn(-1j, hp, s0=100.0, r=0.05, T=1.0) - 100 * math.exp(0.05)) < 1e-9


def test_128_35_carr_madan_olcek_ve_moment_patlamasi():
    from nihai.ai import advanced_math as am
    hp2 = {"kappa": 2.0, "theta": 0.04, "sigma": 0.3, "rho": -0.5, "v0": 0.04}
    p100 = float(am.carr_madan_fft_price(100.0, [100.0], 0.05, 1.0, hp2)[0])
    assert float(am.carr_madan_fft_price(5e5, [5e5], 0.05, 1.0, hp2)[0]) == pytest.approx(p100 * 5000, rel=1e-6)
    hp1 = {"kappa": 1.0, "theta": 0.09, "sigma": 1.5, "rho": 0.5, "v0": 0.09}
    assert float(am.carr_madan_fft_price(100.0, [100.0], 0.03, 2.0, hp1)[0]) == pytest.approx(15.30, abs=0.1)


def test_128_36_bocpd_tavanda_sahte_kirilma_yok():
    from nihai.ai import advanced_math as am
    res = am.bocpd(np.zeros(350), hazard=1.0 / 250.0)
    assert res["changepoint_prob"][290:350].max() < 0.05


def test_128_37_parcacik_filtresi_kalmana_yakinsar():
    from nihai.ai import advanced_math as am
    y = np.concatenate([0.8 * np.sin(np.linspace(0, 2 * math.pi, 20)), np.full(40, 0.30)])
    pf = am.particle_filter_light(y, n_particles=5000, seed=42)
    assert abs(float(pf["filtered_mean"][35]) - 0.2971) < 0.03


def test_128_38_merton_poisson_kesimi_kutleyi_korur():
    from scipy.stats import poisson
    assert poisson.cdf(45, 20.0) > 1 - 1e-5


def test_128_39_43_opsiyon_yuzeyi_kenarlari():
    from nihai.ai import options_math as om
    from nihai.ai import quant_math as qm
    assert om.svi_no_arbitrage({"a": 0.2, "b": 1.5, "rho": 0.5, "m": 0.0, "sigma": 1.0})["butterfly_free"] is False
    ks = np.array([-0.3, -0.15, 0.0, 0.15, 0.3, 0.45])
    ws = om.svi_total_variance(ks, {"a": 0.04, "b": 0.15, "rho": -0.5, "m": 0.02, "sigma": 0.15}) + \
        np.array([2, -3, 4, -2, 3, -2]) * 1e-3
    for wt in (np.ones(6), np.full(6, 0.01)):          # RMSE ağırlık ÖLÇEĞİNDEN bağımsız (Σw paydası)
        f = om.svi_fit(ks, ws, weights=wt)
        hata = om.svi_total_variance(ks, f) - ws
        assert f["rmse"] == pytest.approx(math.sqrt(float(np.sum(wt * hata ** 2)) / float(np.sum(wt))), rel=1e-6)
    k1 = np.array([-0.2, -0.1, 0.1, 0.2])
    assert om.smile_metrics(k1, 0.2 + 0.5 * k1 ** 2, 100.0, 0.5)["curvature"] == pytest.approx(1.0)
    assert om.risk_neutral_density([80., 90., 100., 110., 120.], [30., 25., 19., 12., 4.], t=1.0, r=0.0)["mean"] is None
    pk = np.array([50., 60., 70., 80., 90., 95., 100.])
    pm_ = [qm.bs_price(100., k, 0.25, 0., 0.25, "p") for k in pk]
    ck = np.array([100., 101.])
    cm = [qm.bs_price(100., k, 0.25, 0., 0.25, "c") for k in ck]
    assert om.variance_swap_strike(ck, cm, pk, pm_, 100.0, 0.25, 0.0)["kanat_kirpimi"] == pytest.approx(1 / 1.01)


# ----------------------------------------------------------------------------------------------- ML / kalibrasyon / karar
def test_128_44_noral_olcekleme_dogrulama_dilimini_gormez():
    pytest.importorskip("torch")
    from nihai.ai.neural import NeuralCapacity
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 4))
    y = (X[:, 0] > 0).astype(float)
    X2 = X.copy()
    X2[85:] += 50.0
    m1 = NeuralCapacity("deep_mlp", ["f0", "f1", "f2", "f3"], seed=42).fit(X, y, max_epochs=2, val_frac=0.15)
    m2 = NeuralCapacity("deep_mlp", ["f0", "f1", "f2", "f3"], seed=42).fit(X2, y, max_epochs=2, val_frac=0.15)
    np.testing.assert_allclose(m1._feat_mu, m2._feat_mu)
    np.testing.assert_allclose(m1._feat_mu, X[:85].mean(axis=0))


def test_128_45_47_learning_sonsuz_platt_ve_drift():
    from nihai.ai import learning
    assert learning._f(float("inf")) is None
    assert learning.brier_score([(float("inf"), 1), (0.5, 1)]) == pytest.approx(0.25)
    learning.reliability_bins([(float("inf"), 1), (0.4, 0)])
    rng = np.random.default_rng(42)
    p_tr = np.clip(rng.normal(0.50, 0.07, 2000), 0.05, 0.95)
    y_tr = (rng.random(2000) < p_tr).astype(int)
    cal = learning.fit_calibrator(list(zip(p_tr.tolist(), y_tr.tolist(), strict=True)), method="platt")
    assert cal["girdi"] == "logit"
    for p in (0.3, 0.5, 0.7):                     # kusursuz kalibre modelde özdeşliğe yakın
        assert learning.apply_calibration(p, cal) == pytest.approx(p, abs=0.06)
    eski = {"method": "platt", "coef": 2.0, "intercept": -1.0}         # "girdi"siz eski artefakt: ham p
    assert learning.apply_calibration(0.5, eski) == pytest.approx(0.5)
    hits, days = [], []
    for d in range(5):
        hits += [1, 0] * 5
        days += [f"2026-01-{d + 1:02d}"] * 10
    for d, k in enumerate([6, 7, 8, 9, 10]):
        hits += [1] * k + [0] * (10 - k)
        days += [f"2026-01-{d + 6:02d}"] * 10
    dr = learning.drift_testi_seans(hits, days, alfa=0.01)
    if dr.get("esik") is not None:
        assert dr["drift"] is False and dr["esik"] > 4.0


def test_128_48_karar_motoru_nan_ile_yon_uretmez(monkeypatch):
    from nihai.ai import decision, learning
    monkeypatch.setattr(learning, "load_state", lambda: {"strategies": {"GLOBAL": {
        "n": 500, "win": 300, "loss": 200, "post_mean": 0.60, "lo95": 0.55, "hi95": 0.65}}})
    d = decision.decide("SPY", "mean_reversion", {"ret_20": float("nan")}, p_win=float("nan"),
                        neural_pwin=(float("nan"), float("nan")), conformal_interval=(float("nan"), float("nan")),
                        persist=False)
    assert d.action == "ABSTAIN"
    d2 = decision.decide("SPY", "mean_reversion", {"ret_20": 0.01}, p_win=float("nan"), persist=False)
    assert any("p_win sonlu değil" in e for e in d2.evidence)


# ----------------------------------------------------------------------------------------------- ekonometri / hijyen
def test_128_49_johansen_gecikmesiz_yerel_yol():
    from nihai.ai import statarb
    rng = np.random.default_rng(1)
    T = 5000                                     # statsmodels k_ar_diff=0 burada trace₂ 5,40 > 3,84 (sahte rank 2)
    e1 = rng.normal(size=T)
    e2 = 0.8 * e1 + 0.6 * rng.normal(size=T)
    y1 = np.cumsum(e1)
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = 0.5 * s[t - 1] + e2[t]
    r = statarb.johansen_test(np.column_stack([y1, 2.0 * y1 + s]), det_order=0, k_ar_diff=0)
    assert r["rank_trace"] == 1


def test_128_50_53_ekonofizik_ve_hijyen():
    from scipy.signal import lfilter

    from nihai.ai import econometrics, econophysics, ml_hygiene
    c = econometrics._figarch_weights(d=0.4, beta=0.6, phi=0.1, trunc=1000)
    assert float(lfilter([1.0], [1.0, -0.6], c).sum()) > 0.85
    corr = np.full((4, 4), 0.50)
    np.fill_diagonal(corr, 1.0)
    assert econophysics.percolation_profile(corr)["critical_threshold"] == pytest.approx(0.50)
    assert econophysics._var_ols(np.random.default_rng(0).normal(size=(22, 2)), 7) is None
    rng = np.random.default_rng(0)
    x1, x3 = rng.normal(size=400), rng.normal(size=400)
    y = (x1 > 0).astype(float)
    cm = ml_hygiene.clustered_mda(np.column_stack([x1, -x1 + rng.normal(scale=1e-6, size=400), x3]), y,
                                  n_clusters=2, n_repeats=5, seed=0)
    kumeler = cm["clusters"] if isinstance(cm, dict) and "clusters" in cm else None
    if kumeler is not None:
        assert list(kumeler)[0] == list(kumeler)[1]


def test_128_54_purge_ustune_embargo():
    from nihai.ai import ml_hygiene
    from research.purged_cv import purged_folds
    f0 = list(purged_folds(100, 5, embargo=0, purge=10))
    f10 = list(purged_folds(100, 5, embargo=10, purge=10))
    assert int(f10[0][0][0]) == 40 and int(f0[0][0][0]) == 30
    tr0 = ml_hygiene.cpcv_splits(100, n_groups=5, n_test=1, embargo=0, purge=10)[1][0]
    tr5 = ml_hygiene.cpcv_splits(100, n_groups=5, n_test=1, embargo=5, purge=10)[1][0]
    assert len(tr5) < len(tr0)


def test_128_55_56_mikroyapi_yanliliklari():
    from nihai.ai import microstructure as ms
    js = [ms.jump_split(np.random.default_rng(s).normal(0, 0.01, 7)) for s in range(1500)]
    oran = np.mean([j["bv"] for j in js]) / np.mean([j["rv"] for j in js])
    assert abs(oran - 1.0) < 0.06
    ts = [ms.two_scale_rv(100 * np.exp(np.r_[0.0, np.cumsum(np.random.default_rng(s).normal(0, 0.01, 15))]),
                          k=5)["tsrv"] for s in range(800)]
    assert abs(float(np.mean(ts)) / 0.0015 - 1.0) < 0.08


# ----------------------------------------------------------------------------------------------- araştırma kapıları
def _satirlar_rej():
    rows = []
    for i in range(120):
        day = f"2025-{1 + i // 56:02d}-{(i // 2) % 28 + 1:02d}"
        match = (i % 2 == 1)
        ret = (-0.10 if match else +0.10) if i < 72 else (+3.00 if match else -3.00)
        rows.append({"hit": "1", "logged_at": f"{day}T10:{i % 60:02d}:00", "symbol": f"S{i % 12}",
                     "direction": "+", "dir_bar": "+" if match else "-",
                     "fwd_ret_pct": str(ret), "bar_close": "100.0", "fwd_price": str(100.0 + ret)})
    return rows


def test_128_57_golge_terfi_is_reject_ve_anlamsiz_oos_terfi_etmez():
    from research import shadow_promote as sp
    s = sp.run(_satirlar_rej(), min_side=10, oos_frac=0.4)["surfaces"]["dir_bar_agree"]
    assert s["label"] != "PROMOTE"
    rows = []
    for i in range(140):
        d_idx = i // 2
        day = f"2025-{1 + d_idx // 28:02d}-{(d_idx % 28) + 1:02d}"
        match = (i % 2 == 1)
        ret = (+4.0 if match else -4.0) if i < 84 else ((0.01 if match else 0.0) + (1.5 if ((i // 2) % 2 == 0) else -1.5))
        rows.append({"hit": "1", "logged_at": f"{day}T10:{i % 60:02d}:00", "symbol": f"S{i % 14}",
                     "direction": "+", "dir_bar": "+" if match else "-",
                     "fwd_ret_pct": str(ret), "bar_close": "100.0", "fwd_price": str(100.0 + ret)})
    assert sp.run(rows, min_side=10, oos_frac=0.4)["surfaces"]["dir_bar_agree"]["label"] != "PROMOTE"


def test_128_57b_taraf_yuzeyi_kayma_kontrolu_tarafla_isaretli():
    from research import shadow_promote as sp
    r = {"pwin_side": "LONG", "direction": "-", "fwd_price": "102", "bar_close": "100"}
    assert sp._side_bar_return(r) == pytest.approx(2.0) and sp._bar_return(r) == pytest.approx(-2.0)


def test_128_58_dsr_h0_varyansi():
    from research.deflated import dsr, sharpe_estimator_var
    n, N, sr, sk, ku = 80, 100, 0.30, 2.8, 3.0
    assert dsr(sr, n, N, sharpe_estimator_var(0.0, n, sk, ku), sk, ku) < 0.95
    assert sharpe_estimator_var(0.0, n, sk, ku) == pytest.approx(1 / (n - 1))


def test_128_59_60_holm_ve_auc_nan():
    from research.train_meta import _auc
    from research.tur121_quant_portfoy import holm
    assert holm({"bad": float("nan"), "s1": 6.0, "s2": 5.0}) == {"bad": False, "s1": True, "s2": True}
    assert math.isnan(_auc(np.array([0, 1, 0, 1]), np.array([0.1, np.nan, 0.2, 0.9])))


# ----------------------------------------------------------------------------------------------- canlı servisler
def test_128_61_ufuk_icinde_bar_yoksa_cozulmez():
    from nihai.execution import prediction_tracker as PT
    idx = pd.DatetimeIndex([pd.Timestamp("2026-06-01 19:59"), pd.Timestamp("2026-06-02 13:30")])
    df = pd.DataFrame({"close": [100.0, 101.0]}, index=idx)
    pos_map = {PT._canon_ts(idx[0]): 0, PT._canon_ts(idx[1]): 1}
    assert PT._forward_price(df, pos_map, idx[0], 5, interval="1m") is None


def test_128_62_nan_kova_ve_tum_beraberlik_hukmu():
    from nihai.execution import prediction_tracker as PT
    v = PT.verdict({"resolved": 600, "hit_rate": 0.0, "tie_share": 1.0, "hit_rate_excl_ties": None,
                    "days_span": 20.0})
    assert v["label"] == "INSUFFICIENT"


def test_128_63_kovalama_sapmasi_capa_oncesi_fiyattan():
    from nihai.execution import shadow_bridge
    s0 = Signal(SignalAction.LONG, "AAPL", 100.0, 98.0, 106.0, rr_ratio=3.0, quality_score=8.0)
    assert shadow_bridge._chase_drift_bps(shadow_bridge._FiyatGorunumu(s0, 100.0), 100.5) == pytest.approx(50.0)


def test_128_64_iv_rank_gelecegi_okumaz(tmp_path, monkeypatch):
    from nihai.data import iv_history as IH
    from nihai.data import market_calendar as MC
    monkeypatch.setattr(IH, "_path", lambda s: tmp_path / f"{s}.csv")
    gun = pd.bdate_range("2025-01-01", periods=300)
    iv = np.r_[np.full(150, 0.2), np.full(150, 0.8)]
    pd.DataFrame({"date": gun.strftime("%Y-%m-%d"), "iv": iv}).to_csv(tmp_path / "AAPL.csv", index=False)
    monkeypatch.setattr(MC, "now_et_naive", lambda: datetime(2025, 7, 1))
    r = IH.get_iv_rank("AAPL", 0.2)
    assert r.sample_size < 252 and r.confidence == "NO_RANGE"          # 0,8'lik GELECEK satırlar görülmedi
    assert IH.get_iv_rank("AAPL", float("nan")).measured is False


def test_128_65_yan_etkili_get_token_ister(monkeypatch):
    from starlette.requests import Request

    from nihai.web import web_dashboard as wd

    def istek(yol, sorgu=b""):
        return Request({"type": "http", "method": "GET", "path": yol, "query_string": sorgu, "headers": []})
    assert wd._get_yan_etkili(istek("/api/predictions/accuracy")) is True
    assert wd._get_yan_etkili(istek("/api/predictions/accuracy", b"resolve=false")) is False
    assert wd._get_yan_etkili(istek("/api/tearsheet")) is False
    assert wd._get_yan_etkili(istek("/api/tearsheet", b"refresh=1")) is True
    assert wd._get_yan_etkili(istek("/api/status")) is False


def test_128_66_telegram_markdown_kacis_ve_deadman_eszamanli(monkeypatch):
    from nihai.notifier import telegram_bot as TB
    assert TB.md_kac("predictions_log DTE_GUARD") == "predictions\\_log DTE\\_GUARD"
    gonderilen = []
    monkeypatch.setattr(TB, "is_enabled", lambda: True)
    monkeypatch.setattr(TB, "_post", lambda m: gonderilen.append(m) or True)
    monkeypatch.setattr(TB, "send", lambda m: pytest.fail("bekle=True eşzamanlı göndermeli"))
    TB.notify_alert("KRITIK", "predictions_log=15dk", bekle=True)
    assert gonderilen and "predictions\\_log" in gonderilen[0]


def test_128_67_denetim_zinciri_sema_sira_ve_okunamaz_son_halka(tmp_path, monkeypatch):
    import json

    from nihai import audit_chain as ac
    p = tmp_path / "z.jsonl"
    for i in range(3):
        ac.append({"i": i}, p)
    assert ac.verify(p)["ok"] is True
    satirlar = p.read_text(encoding="utf-8").splitlines()
    k = json.loads(satirlar[1])
    k["enjekte"] = True
    p.write_text("\n".join([satirlar[0], json.dumps(k), satirlar[2]]) + "\n", encoding="utf-8")
    assert ac.verify(p)["reason"] == "SEMA_UYUSMUYOR"
    q = tmp_path / "q.jsonl"
    ac.append({"a": 1}, q)
    monkeypatch.setattr(ac, "tail_lines", lambda *a, **k: (_ for _ in ()).throw(OSError("geçici")))
    assert ac.append({"a": 2}, q) is None                      # GENESIS'ten çatallanmaz
    assert len(q.read_text(encoding="utf-8").splitlines()) == 1


def test_128_68_vergi_tutma_suresi_ve_wash_penceresi():
    import nihai.tax_report as TR
    assert TR._uzun_vade(datetime(2024, 1, 10, 10), datetime(2025, 1, 10, 15)) is False
    assert TR._uzun_vade(datetime(2025, 1, 10, 15), datetime(2026, 1, 11, 10)) is True
    assert TR._uzun_vade(datetime(2024, 2, 29), datetime(2025, 3, 1)) is True
    df1 = pd.DataFrame([{"symbol": "AAPL", "_pnl": -100., "_entry": pd.Timestamp("2026-04-01 14:00"),
                         "_exit": pd.Timestamp("2026-05-01 15:00")},
                        {"symbol": "AAPL", "_pnl": 50., "_entry": pd.Timestamp("2026-04-01 13:00"),
                         "_exit": pd.Timestamp("2026-04-10 15:00")}])
    assert TR._wash_adaylari(df1) == {0}
    df2 = pd.DataFrame([{"symbol": "AAPL", "_pnl": -100., "_entry": pd.Timestamp("2026-04-10 10:00"),
                         "_exit": pd.Timestamp("2026-05-01 15:00")},
                        {"symbol": "AAPL", "_pnl": 50., "_entry": pd.Timestamp("2026-06-01 14:00"),
                         "_exit": pd.Timestamp("2026-06-10 15:00")}])
    assert TR._wash_adaylari(df2) == set()
    df3 = pd.DataFrame([{"symbol": "AAPL", "_pnl": -100., "_entry": pd.Timestamp("2026-01-10"),
                         "_exit": pd.Timestamp("2026-01-20")},
                        {"symbol": "AAPL", "_pnl": 50., "_entry": pd.Timestamp("2026-01-10"),
                         "_exit": pd.Timestamp("2026-02-28")}])
    assert TR._wash_adaylari(df3) == {0}


def test_128_71_tearsheet_seyrek_seri_ve_negatif_ozkaynak():
    from nihai.web.tearsheet import build_daily_returns
    df_neg = pd.DataFrame({"exit_time": ["2025-01-02 15:00:00", "2025-01-03 15:00:00"],
                           "realized_pnl": [-10100.0, -50.0], "nlv_after": [-100.0, -150.0]})
    r = build_daily_returns(df_neg)
    assert not (r > 0).any()
    df = pd.DataFrame({"exit_time": ["2025-01-06 15:00:00", "2025-01-10 15:00:00"],
                       "realized_pnl": [100.0, 100.0], "nlv_after": [10100.0, 10200.0]})
    r2 = build_daily_returns(df)
    # Tur-139 (BULGU-139-2): ızgara NYSE seanslarıdır — 2025-01-09 borsa KAPALIYDI (ulusal yas günü); eski `bdate_range`
    # onu sahte sıfır getirili gün sayıyordu (5 satır). Seans günleri: 06, 07, 08, 10 → kapanışsız seanslar (07, 08) 0.
    assert [str(d.date()) for d in r2.index] == ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-10"]
    assert (r2 == 0.0).sum() == 2


def test_128_73_takas_edilmemis_bakiye_hemen_guncellenir():
    from nihai.execution.state import StateStore
    st = StateStore.__new__(StateStore)
    st.unsettled_lots = []
    st.portfolio = PortfolioState(equity=100_000, ath_equity=100_000, cash_balance=100_000)
    st.add_unsettled_proceeds(80_000.0, date(2026, 11, 25), "LONG")
    assert st.portfolio.unsettled_cash == 80_000.0
    assert st.good_faith_warning(50_000.0)[0] is True


def test_128_74_75_golge_kasa_ve_noral_golge_nan():
    from nihai.execution import golge_kasalar as GK
    from nihai.execution.neural_shadow import _NeuralShadow
    assert GK.karar("noral", GK.Olcum(noral_p=float("nan")), meta_esik=0.45, noral_esik=0.50)[0] is False
    df = pd.DataFrame({"close": [100.]}, index=pd.DatetimeIndex([pd.Timestamp("2026-10-01 14:00:00")]))
    assert len(GK.kapali_barlar(df, simdi=datetime(2026, 10, 1, 14, 5, tzinfo=UTC))) == 1
    sh = object.__new__(_NeuralShadow)
    sh._mu, sh._sigma = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    assert sh._abs_z_max([0.0, float("inf")]) == float("inf")


def test_128_76_80_kotasyon_sagligi_nan_ve_ters():
    from nihai.data.data_provider import Quote, YFinanceProvider
    q = Quote("AAPL", 100.0, 100.1, float("nan"), datetime.now())
    assert YFinanceProvider.is_quote_healthy(None, q)[0] is False


def test_128_77_son_kismi_saat_bari_kapanistan_sonra_silinmez():
    from nihai.data.data_provider import bar_bitis_utc
    assert bar_bitis_utc(pd.Timestamp("2026-06-01 19:30"), 60) == pd.Timestamp("2026-06-01 20:00")
    assert bar_bitis_utc(pd.Timestamp("2026-11-27 17:30"), 60) == pd.Timestamp("2026-11-27 18:00")   # yarım gün
    assert bar_bitis_utc(pd.Timestamp("2026-06-01 15:30"), 60) == pd.Timestamp("2026-06-01 16:30")   # seans dışı


def test_128_78_tarih_yalniz_uc_son_gunu_kapsar(monkeypatch):
    from nihai.data import alpaca_history as AH
    df = pd.DataFrame({"open": [100., 101.], "high": [102., 103.], "low": [99., 100.], "close": [101., 102.],
                       "volume": [1e5, 1e5]},
                      index=pd.DatetimeIndex([pd.Timestamp("2024-06-03 04:00:00"), pd.Timestamp("2024-06-04 04:00:00")]))
    monkeypatch.setattr(AH, "_fetch", lambda *a, **k: df)
    got = AH.get_history("AAPL", "1d", start="2024-06-03", end="2024-06-04", use_cache=False)
    assert pd.Timestamp("2024-06-04 04:00:00") in got.index


def test_128_81_tarayici_nan_metrik_elenir_ve_z_bozulmaz():
    from nihai.execution import auto_screener as AS
    assert AS._passes_filters({"trades": 10 ** 6, "expectancy": float("nan")}) is False
    z = AS._zscores([1.0, 2.0, float("nan"), 3.0])
    assert all(math.isfinite(v) for v in z) and z[2] == 0.0


def test_128_82_85_emir_akisi_dikis_kirpik_plan_flip():
    from nihai.data import orderflow as OF
    OF._HISSE_DEPO.clear()

    def fake_cek(sym, bas, son, feed, limit):
        ts = np.arange(int(bas.timestamp() * 1000), int(son.timestamp() * 1000) + 1, 1000, dtype=np.int64)
        return OF.Islemler(ts, np.full(ts.size, 100.0), np.ones(ts.size))
    t1 = datetime(2026, 11, 25, 16, 0, 0, tzinfo=UTC)
    OF._karma_islemleri("TEST", t1 - timedelta(minutes=60), t1, fake_cek)
    OF._HISSE_DEPO[("TEST", "sip")].cekim -= 5.0
    OF._HISSE_DEPO[("TEST", "iex")].cekim -= 5.0
    t2 = t1 + timedelta(seconds=5)
    x2, _, _ = OF._karma_islemleri("TEST", t2 - timedelta(minutes=60), t2, fake_cek)
    assert int(np.diff(x2.t).max()) <= 1000
    OF._HISSE_DEPO.clear()
    plan, _ = OF.parca_plani([(datetime(2026, 11, 25, 15, 0, 0, tzinfo=UTC), 500_000)],
                             datetime(2026, 11, 25, 14, 0, 0, tzinfo=UTC),
                             datetime(2026, 11, 25, 15, 0, 30, tzinfo=UTC), limit=300_000)
    assert all(a <= b for a, b, _ in plan)
    assert OF.gex_flip([90.0, 100.0, 110.0], [-100.0, 0.0, -50.0], 100.0) is None
    assert OF.gex_flip([90.0, 100.0, 110.0], [-100.0, -10.0, 30.0], 100.0) == pytest.approx(102.5)


def test_128_87_hmm_indirgenebilir_zincirde_duragan_yok():
    from nihai.ai import regime_hmm
    m = {"means": [-0.01, 0.01], "stds": [0.01, 0.01], "transition": [[1., 0.], [0., 1.]], "start": [0.5, 0.5]}
    assert regime_hmm.hmm_transition_summary(m)["stationary"] is None


def test_128_kaynak_baglari():
    """Düzeltmelerin üretim çağıranı var mı (bağlanmamış onarım bu depoda bitmemiş sayılır)."""
    from pathlib import Path
    kok = Path(__file__).resolve().parents[1]
    main = (kok / "nihai/execution/main.py").read_text(encoding="utf-8")
    assert "signal_price=signal_price" in main and "shadow_bridge.evaluate(" in main
    bt = (kok / "nihai/execution/backtest.py").read_text(encoding="utf-8")
    # Tur-130: + iki fazlı portföy + iki opsiyon motoru · Tur-166 (12K): opsiyon zinciri döngüsünün her günü başında da
    # ayarlanır (Tur-167: sayım kilidi Tur-166'da güncellenmemişti).
    assert bt.count("risk_mgr.as_of =") == 6
    assert "bekle=True" in (kok / "nihai/notifier/deadman.py").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------------------------- Gemini ikinci inceleme
def test_128_g1_heston_kappa_esit_rho_sigma_limiti():
    from nihai.ai import advanced_math as am
    hp = {"kappa": 0.5, "theta": 0.04, "sigma": 1.0, "rho": 0.5, "v0": 0.04}
    assert abs(am.heston_charfn(-1j, hp, s0=100.0, r=0.05, T=1.0) - 100 * math.exp(0.05)) < 1e-9


def test_128_g2_carr_madan_kapali_form_patlama_zamani():
    from nihai.ai import advanced_math as am
    assert am._heston_patlama_T(2.5, 1.0, 1.0, 0.5) == pytest.approx(1.501, abs=2e-3)
    assert am._heston_patlama_T(2.5, 2.0, 0.3, -0.5) == math.inf
    hp = {"kappa": 1.0, "theta": 1.0, "sigma": 1.0, "rho": 0.5, "v0": 0.04}
    p = am.carr_madan_fft_price(100.0, [100.0], 0.0, 3.0, hp)       # α = 1,5 patlıyor → küçük α seçilir
    p_dusuk = am.carr_madan_fft_price(100.0, [100.0], 0.0, 3.0, hp, alpha=0.5)
    assert p is not None and float(p[0]) == pytest.approx(float(p_dusuk[0]), rel=1e-6)


def test_128_g3_ikili_yuzey_aile_bonferronisi():
    from research import shadow_promote as sp
    rows = []
    for i in range(400):
        d = i // 4
        day = f"2025-{1 + d // 28:02d}-{d % 28 + 1:02d}"
        match = i % 2 == 1
        ret = (0.25 if match else -0.25) + (0.5 if (d % 2) else -0.5)
        rows.append({"hit": "1", "logged_at": f"{day}T10:{i % 60:02d}:00", "symbol": f"S{i % 9}", "direction": "+",
                     "dir_bar": "+" if match else "-", "fwd_ret_pct": str(ret), "bar_close": "100.0",
                     "fwd_price": str(100.0 + ret)})
    s = sp.run(rows, min_side=10, oos_frac=0.0)["surfaces"]["dir_bar_agree"]
    assert s["best"]["p_adj"] == pytest.approx(min(1.0, s["best"]["p"] * len(sp.SURFACES)), abs=1e-5)


def test_128_g4_yarim_gun_telafi_kapanisi():
    from nihai.risk.position_manager import _gun_kapanis_ani
    assert _gun_kapanis_ani(date(2026, 11, 27)) == datetime(2026, 11, 27, 12, 59)
    assert _gun_kapanis_ani(date(2026, 6, 1)) == datetime(2026, 6, 1, 15, 59)


def test_128_g5_erken_kullanim_buyuk_temettude_sabit_tik():
    from nihai.risk.options_analyzer import early_exercise_risk
    r = early_exercise_risk(option_type="c", strike=100, underlying=110, option_mid=10.20, days_to_ex_div=1,
                            dividend=5.0)
    assert r["risk"] is False and r["tutma_zaman_degeri"] == pytest.approx(5.20)


def test_128_8c_quant_izleyen_stop_risk_sifirken_de_calisir():
    """Savunma katmanı: başlangıç riski 0 görünse bile (ilk_stop = giriş) kalıcı mesafe izleyen stopu yürütür."""
    ps, pm = _pm()
    q = VirtualPosition("SPY", "stock", "LONG", 10, 100.0, datetime(2026, 6, 1, 10, 0), stop=100.0, ilk_stop=100.0,
                        strategy="quant_trend V1", izleyen_mesafe=10.0, en_iyi_fiyat=110.0, en_kotu_fiyat=99.0,
                        bar_sayisi=5)
    ps.open_positions.append(q)
    pm.rehydrate_trackers()
    pm.update_all_with_bars({"SPY": (110.0, 150.0, 110.0, 150.0)}, now=datetime(2026, 6, 2, 10, 0))
    assert q.stop == pytest.approx(140.0)


def test_128_57c_oos_onayi_anlamlilik_ister():
    from research import shadow_promote as sp
    spec = next(s for s in sp.SURFACES if s["key"] == "dir_bar_agree")
    rng = np.random.default_rng(0)
    rows = []
    for i in range(140):
        d = i // 2
        day = f"2025-{1 + d // 28:02d}-{d % 28 + 1:02d}"
        match = i % 2 == 1
        ret = (0.01 if match else 0.0) + float(rng.normal(0, 1.5))     # pozitif ama anlamsız (t ≈ 1,5)
        rows.append({"hit": "1", "logged_at": f"{day}T10:{i % 60:02d}:00", "symbol": f"S{i % 14}", "direction": "+",
                     "dir_bar": "+" if match else "-", "fwd_ret_pct": str(ret), "bar_close": "100.0",
                     "fwd_price": str(100.0 + ret)})
    o = sp._apply_rule(rows, spec, {"thr": None, "keep": "rule", "uplift_pp": 0.0}, sp._dir_return, min_side=10)
    assert o["uplift_pp"] > 0 and o["label"] == "FAILED"


def test_128_g3b_ikili_yuzey_p_adj_aile_carpani_ile():
    from research import shadow_promote as sp
    rng = np.random.default_rng(7)
    rows = []
    for i in range(600):
        d = i // 6
        day = f"2025-{1 + d // 28:02d}-{d % 28 + 1:02d}"
        match = i % 2 == 1
        ret = (0.2 if match else -0.2) + float(rng.normal(0, 1.0))
        rows.append({"hit": "1", "logged_at": f"{day}T10:{i % 60:02d}:00", "symbol": f"S{i % 9}", "direction": "+",
                     "dir_bar": "+" if match else "-", "fwd_ret_pct": str(ret), "bar_close": "100.0",
                     "fwd_price": str(100.0 + ret)})
    best = sp.run(rows, min_side=10, oos_frac=0.0)["surfaces"]["dir_bar_agree"]["best"]
    assert 0 < best["p"] < 1.0 / len(sp.SURFACES)                    # çarpan gözlenebilir aralıkta
    # Tur-130 (BULGU-130-43): aile tek ve sabit — eşikli yüzey 12 + ikili yüzey 1 test (`_aile_boyu`).
    assert best["p_adj"] == pytest.approx(min(1.0, best["p"] * sp._aile_boyu()), abs=1e-5)
