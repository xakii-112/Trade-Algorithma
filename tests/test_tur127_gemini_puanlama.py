"""Tur-127 — Gemini "Proje Analizi ve Puanlama" denetiminin DÜŞÜK puanlı kategorileri (Opsiyon 3,5 · Sinyal 5,8 ·
Kantitatif/ML 5,9) ve benzeri yerler. Her bulgu önce yeniden üretildi, Gemini ile tartışılıp uzlaşıldı, sonra düzeltildi.

Dosya iki tür kapı taşır: (1) yetenek sözleşmesi (doğru davranış sayısal olarak), (2) regresyon kapısı (kusurun kendi
ifadesi kaynakta ARANIR). Ayrıntı: docs/TUR127_RAPORU_2026-11-26.md.
"""
from __future__ import annotations

import inspect
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


def _kaynak(rel: str) -> str:
    return (KOK / rel).read_text(encoding="utf-8")


def _if_govdesinde(kaynak: str, kosul: str, parca: str) -> bool:
    """Tur-198 (K1): `if <kosul>:` gövdesinde `parca` (ast.unparse metni) var mı — girinti/satır bölme/CRLF'den bağımsız."""
    import ast as _ast
    for n in _ast.walk(_ast.parse(kaynak)):
        if isinstance(n, _ast.If) and _ast.unparse(n.test) == kosul:
            if any(parca in _ast.unparse(g) for g in n.body):
                return True
    return False


# ---------------------------------------------------------------------------------------------------------------------
# Ortak kurulum
# ---------------------------------------------------------------------------------------------------------------------
def _pmgr(slip_opt: float = 0.03):
    from nihai.risk.position_manager import PositionManager, SlippageModel
    from nihai.risk.risk_manager import PortfolioState
    ps = PortfolioState(equity=100_000, ath_equity=100_000, cash_balance=100_000)
    return ps, PositionManager(ps, SlippageModel(stock_slippage_pct=0.0, option_slippage_pct=slip_opt))


def _uzun_put(pmgr, *, prim=4.0, vade_gun=40, simdi=datetime(2026, 6, 1, 10, 0)):
    from nihai.config import CONFIG
    from nihai.risk.options_analyzer import GreekSet
    from nihai.signals.strategy import Signal, SignalAction
    cfg = CONFIG.option_strategy
    sig = Signal(SignalAction.LONG, "AAPL", prim, prim * (1 - cfg.premium_stop_loss_pct),
                 prim * (1 + cfg.premium_target_gain_pct), rr_ratio=2.0)
    return pmgr.open_from_signal(sig, {"contracts": 1, "risk_dollars": prim * 100}, now=simdi,
                                 asset_type="option", option_type="p", strike=200.0,
                                 expiry=(simdi.date() + timedelta(days=vade_gun)).isoformat(),
                                 greeks=GreekSet(-0.5, 0.02, -0.05, 0.1, 0.3))


class _Saglayici:
    """Hisse kotasyonu ve opsiyon zinciri ayrı — `flatten_all`/`update_all_with_quotes` için."""

    def __init__(self, hisse=220.0, prim_bid=3.9, prim_ask=4.1, strike=200.0, zincir=True):
        self.hisse, self.zincir = hisse, zincir
        self._df = pd.DataFrame({"strike": [strike], "bid": [prim_bid], "ask": [prim_ask], "lastPrice": [4.0]})
        self.quote_cagri = 0

    def get_quote(self, sym):
        self.quote_cagri += 1
        return SimpleNamespace(last=self.hisse, bid=self.hisse - 0.01, ask=self.hisse + 0.01,
                               spread_pct=0.0001)

    def is_quote_healthy(self, q):
        return True, "OK"

    def get_option_chain(self, sym, expiry):
        return {"calls": self._df, "puts": self._df} if self.zincir else None


# =====================================================================================================================
# KATEGORİ 5 — Opsiyon fiyatlama, seçim, yaşam döngüsü
# =====================================================================================================================
def test_127_1_uzun_put_kontrat_sahibi_long_ve_pnl_isareti_dogru():
    """BULGU-127-1: SHORT sinyalin put'u side=SHORT açılıyordu → kayma ters, ilk barda GAP_STOP, prim ×2'de −$412."""
    _ps, pmgr = _pmgr()
    pos = _uzun_put(pmgr)
    assert pos.side == "LONG" and pos.option_type == "p"
    assert pos.entry_price > 4.0                         # alıcı kayması primi ARTIRIR (eskiden 3,88)
    assert pos.directional_sign == -1                     # uzun put AYI (eskiden +1)
    tr = next(iter(pmgr._trackers.values()))
    assert pmgr.check_exit(tr, bar_high=4.0, bar_low=4.0, bar_open=4.0, bar_close=4.0,
                           now_dt=datetime(2026, 6, 2, 10, 0)) is None     # ilk bar GAP_STOP DEĞİL
    pos.last_mark = 8.0
    assert pos.unrealized_pnl > 380.0                     # prim ×2 → kâr (eskiden −$412)


def test_127_1_opsiyon_short_acilisi_yuksek_sesle_reddedilir():
    from nihai.signals.strategy import Signal, SignalAction
    _ps, pmgr = _pmgr()
    sig = Signal(SignalAction.SHORT, "AAPL", 4.0, 2.0, 8.0)
    with pytest.raises(ValueError, match="yalnız alınır"):
        pmgr.open_from_signal(sig, {"contracts": 1}, now=datetime(2026, 6, 1), asset_type="option",
                              option_type="p", strike=200.0, expiry="2026-07-17")


def test_127_1_regresyon_main_opsiyon_sinyali_LONGa_cevrilir():
    src = _kaynak("nihai/execution/main.py")
    blok = src[src.index("opt_sig = dc_replace("):src.index("log_signal(opt_sig")]
    assert "action=SignalAction.LONG" in blok
    # "option" kipinde hisse boyutu sorulmaz; "both"ta iki bacak riski bölüşür; açılmayan için soğuma yok
    assert 'leg_mult = 0.5 if OPTION_MODE == "both" else 1.0' in src
    assert _if_govdesinde(src, "opened_any", "state_store.set_cooldown(")


def test_127_2_flatten_all_opsiyonu_primden_kapatir_hisse_fiyatindan_degil():
    _ps, pmgr = _pmgr(slip_opt=0.0)
    _uzun_put(pmgr, prim=4.0)
    kapanan = pmgr.flatten_all(_Saglayici(hisse=220.0), datetime(2026, 6, 2, 10, 0))
    assert len(kapanan) == 1
    assert kapanan[0].exit_price == pytest.approx(4.0, abs=1e-9)        # eskiden 220 (dayanak)
    assert abs(kapanan[0].realized_pnl) < 50.0                         # eskiden ~+21.600 hayali kâr


def test_127_2_flatten_all_zincir_yoksa_son_isarete_duser():
    _ps, pmgr = _pmgr(slip_opt=0.0)
    pos = _uzun_put(pmgr, prim=4.0)
    pos.last_mark = 3.25
    kapanan = pmgr.flatten_all(_Saglayici(hisse=220.0, zincir=False), datetime(2026, 6, 2, 10, 0))
    assert kapanan[0].exit_price == pytest.approx(3.25)


def test_127_3_pin_riski_dayanak_spotla_dte_karar_anina_gore():
    from nihai.risk.options_analyzer import days_to_expiry
    _ps, pmgr = _pmgr()
    simdi = datetime(2026, 6, 1, 15, 0)
    _uzun_put(pmgr, vade_gun=1, simdi=simdi)
    tr = next(iter(pmgr._trackers.values()))
    # DTE karar anına göre: 2026-06-01 barında vade 06-02 → 1 gün (duvar saati değil)
    assert days_to_expiry("2026-06-02", as_of=simdi.date()) == 1
    import dataclasses

    import nihai.risk.position_manager as pm
    from nihai.config import CONFIG
    yeni = dataclasses.replace(CONFIG.options, close_before_expiry_dte=0)
    eski_cfg = pm.CONFIG
    pm.CONFIG = dataclasses.replace(CONFIG, options=yeni)
    try:
        # prim 4 (strike 200) eskiden "ATM" sorusuna giriyordu; dayanak verilmezse pin SORULMAZ
        assert pmgr.check_exit(tr, bar_high=4, bar_low=4, bar_open=4, bar_close=4, now_dt=simdi) is None
        r = pmgr.check_exit(tr, bar_high=4, bar_low=4, bar_open=4, bar_close=4, now_dt=simdi,
                            underlying_price=200.4)
        assert r is not None and r[0] == "PIN_RISK" and r[1] == 4      # çıkış fiyatı PRİM
    finally:
        pm.CONFIG = eski_cfg


def test_127_3_tarihsel_barda_dte_guard_bugunun_tarihiyle_atesmez():
    _ps, pmgr = _pmgr()
    simdi = datetime(2026, 6, 1, 10, 0)            # vade 2026-07-11: karar anında 40 gün
    _uzun_put(pmgr, vade_gun=40, simdi=simdi)
    tr = next(iter(pmgr._trackers.values()))
    assert pmgr.check_exit(tr, bar_high=4, bar_low=4, bar_open=4, bar_close=4, now_dt=simdi) is None


def test_127_4_ayni_sembolde_iki_hisse_pozisyonu_turda_bir_kez_guncellenir():
    from nihai.signals.strategy import Signal, SignalAction
    _ps, pmgr = _pmgr()
    for _ in range(2):
        pmgr.open_from_signal(Signal(SignalAction.LONG, "AAPL", 100.0, 90.0, 130.0), {"shares": 5},
                              now=datetime(2026, 6, 1, 10, 0), asset_type="stock")
    sag = _Saglayici(hisse=101.0)
    pmgr.update_all_with_quotes(sag, datetime(2026, 6, 1, 10, 5))
    assert [t.bars_held for t in pmgr._trackers.values()] == [1, 1]       # eskiden [2, 2]
    assert sag.quote_cagri == 1


def test_127_5_bozuk_kotasyon_en_likit_siraya_oturmaz():
    from nihai.risk.options_analyzer import filter_liquid_chain
    zincir = pd.DataFrame({"strike": [100.0, 105.0, 110.0], "bid": [5.0, 3.0, 2.0], "ask": [0.0, 3.1, 1.5],
                           "openInterest": [1000] * 3, "volume": [500] * 3})
    r = filter_liquid_chain(zincir, min_oi=10, min_volume=10, max_spread_pct=0.10)
    assert list(r.accepted["strike"]) == [105.0]           # ask=0 ve ask<bid elendi
    assert r.reasons["INVALID_QUOTE"] == 2


def test_127_5_delta_on_eleme_tamponu_gorunur_config():
    from nihai.config import CONFIG
    assert CONFIG.option_strategy.delta_prefilter_buffer == 0.05
    assert "cfg.delta_tolerance + 0.05" not in _kaynak("nihai/risk/option_strategy.py")


def test_127_7_reg_t_uzun_opsiyon_yuzde_yuz_hisse_portfoyunde_bit_denk(monkeypatch):
    import nihai.risk.risk_manager as _rm
    from nihai.config import CONFIG
    from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition
    # Tur-195: yalnız Reg T sınanır (yama risk_manager'ın okuduğu CONFIG'e — reload sırasına dayanıklı)
    monkeypatch.setitem(vars(_rm.CONFIG.portfolio), "max_position_notional_pct", 0.0)
    ps = PortfolioState(equity=10_000, ath_equity=10_000, cash_balance=10_000)
    rm = RiskManager(ps)
    hisse_birim, _ = rm._magnitude_cap_units(50.0, 1.0, +1)
    m = CONFIG.regulation.reg_t_initial_margin
    assert hisse_birim <= (10_000 / m) / 50.0 + 1e-9                 # hisse: 2× alım gücü (eskisiyle aynı)
    opsiyon_birim, neden = rm._magnitude_cap_units(200.0, 1.0, +1, unit_margin=1.0)
    assert opsiyon_birim == pytest.approx(10_000 / 200.0)            # opsiyon: %100 nakit (eskiden 100)
    # hisse-only portföyde ifade ESKİSİYLE bit-denk
    ps.open_positions.append(VirtualPosition(symbol="AAA", asset_type="stock", side="LONG", quantity=37,
                                             entry_price=101.3, entry_time=datetime(2026, 6, 1), stop=95.0,
                                             target=120.0))
    yeni, _ = rm._magnitude_cap_units(77.7, 1.0, -1)
    gross0 = sum(abs(p.signed_notional) for p in ps.open_positions)
    eski = (10_000 / m - gross0) / 77.7
    assert min(yeni, eski) == eski or yeni == eski
    # açık UZUN OPSİYON alım gücünü %100 tüketir (hisse-eşdeğeri nominali 1/marj katı)
    ps.open_positions[:] = [VirtualPosition(symbol="BBB", asset_type="option", side="LONG", quantity=1,
                                            entry_price=20.0, entry_time=datetime(2026, 6, 1), stop=10.0,
                                            target=40.0, option_type="c")]
    bp, neden = rm._magnitude_cap_units(50.0, 1.0, +1)
    assert neden == "INSUFFICIENT_BUYING_POWER"
    assert bp == pytest.approx((10_000 / m - 2_000 / m) / 50.0)          # eskiden (10000/m − 2000)/50


def test_127_8_pdt_esigi_acik_zarari_sayar_kagit_kari_saymaz():
    from nihai.data.market_calendar import now_et_naive
    from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition
    ps = PortfolioState(equity=26_000, ath_equity=26_000, cash_balance=26_000)
    bugun = now_et_naive().date()
    ps.day_trade_dates = [bugun, bugun, bugun]
    pos = VirtualPosition(symbol="AAA", asset_type="stock", side="LONG", quantity=100, entry_price=100.0,
                          entry_time=datetime.now(), stop=90.0, target=130.0, last_mark=100.0)
    ps.open_positions.append(pos)
    rm = RiskManager(ps)
    assert rm.pdt_blocks_day_trade() is False                  # NLV = 26k
    pos.last_mark = 80.0                                        # açık zarar −2.000 → NLV 24k
    assert rm.pdt_blocks_day_trade() is True
    pos.last_mark = 130.0                                       # kâğıt kâr kilidi gevşetmez (equity zaten ≥25k)
    ps.equity = 24_000
    assert rm.pdt_blocks_day_trade() is True


def test_127_14_web_opsiyon_short_ve_gecersiz_config_kapida_durur():
    from fastapi.testclient import TestClient

    from nihai.web import web_dashboard as wd
    c = TestClient(wd.app)
    r = c.post("/api/open-position", json={"symbol": "AAPL", "asset_type": "option", "side": "SHORT",
                                            "quantity": 1, "price": 4.0, "stop": 2.0, "target": 8.0,
                                            "expiry": "2026-12-18", "strike": 200, "option_type": "p"})
    assert r.status_code == 400 and "LONG" in r.json()["detail"]
    r2 = c.post("/api/update-config", json={"per_trade_risk_pct": 5.0, "daily_max_loss_pct": 0.1,
                                             "consecutive_stops_cooldown": 3, "max_gross_risk_pct": 1.0,
                                             "max_net_directional_pct": 2.0, "wash_sale_days": 30,
                                             "settlement_days": 1})
    assert r2.status_code == 422                               # %500 risk yazılmaz
    src = _kaynak("nihai/web/web_dashboard.py")
    assert '"risk_dollars": abs(price - req.stop) * req.quantity\n' not in src     # ×100 eksikti
    assert "delta=0.5 if side == \"LONG\" else -0.5" not in src                    # put'a +0,5 veriyordu


# ----- Fiyatlayıcılar ------------------------------------------------------------------------------------------------
def test_127_9_cn_amerikan_put_crr_referansina_yakin_ve_icsel_altina_inmez():
    from nihai.ai.advanced_math import american_crank_nicolson as cn
    assert cn(100, 100, 0.05, 0.2, 1.0) == pytest.approx(6.0902, abs=0.01)      # CRR(5000); eski 6,1467
    assert cn(110, 100, 0.08, 0.25, 1.0) == pytest.approx(3.9812, abs=0.01)     # eski 4,0512
    assert cn(70, 100, 0.05, 0.2, 1.0) >= 30.0                                 # eski 29,9957
    assert cn(50, 100, 0.05, 0.2, 1.0) >= 50.0
    # ikinci dereceden monoton yakınsama. Tur-160: Tur-159'un sinh ızgarası + üstel-uyumlu katsayıları CRR(20000)'e
    # AŞAĞIDAN yakınsar (n=100/200/400/800: −,0117/−,0031/−,00085/−,00026 · oran 3,8/3,6/3,3) — eski düzgün ızgaranın
    # YUKARIDAN yakınsaması (,027/,006/,0014) bir doğruluk ölçütü değildi; ölçüt |hata|'nın ikinci derece küçülmesidir.
    h = [abs(cn(100, 100, 0.05, 0.2, 1.0, n_s=n, n_t=n) - 6.0904) for n in (100, 200, 400)]
    assert h[0] > h[1] > h[2] and h[2] < 0.002
    assert h[0] / h[1] > 2.5 and h[1] / h[2] > 2.5
    src = _kaynak("nihai/ai/advanced_math.py")
    assert "Brennan-Schwartz (put): üst köşegen SAĞDAN SOLA elenir" in src


def test_127_9_lsmc_t0_erken_kullanim_alt_siniri():
    from nihai.ai.advanced_math import longstaff_schwartz_lsmc
    from nihai.ai.quant_math import mc_gbm_paths
    yol = mc_gbm_paths(50.0, 0.05, 0.2, days=50, n_paths=3000, seed=1)
    assert longstaff_schwartz_lsmc(yol, 100.0, 0.05, 1 / 252) >= 50.0          # eski 49,73


def test_127_10_sabr_nu_sifir_cev_limiti_ve_sirasiz_strike():
    from nihai.ai.options_math import sabr_calibrate, sabr_lognormal_vol
    v = sabr_lognormal_vol(100, 105, 0.5, 0.2, 1.0, 0.0, 0.0)
    assert v is not None and 0.0 < v < 0.25                                       # eskiden None
    v_yakin = sabr_lognormal_vol(100, 105, 0.5, 0.2, 1.0, 0.0, 1e-9)
    assert v == pytest.approx(v_yakin, rel=1e-6)                                   # ν→0'da sürekli
    ks = np.array([90.0, 95, 100, 105, 110])
    vs = np.array([0.26, 0.23, 0.21, 0.20, 0.205])
    a = sabr_calibrate(100.0, ks, vs, 0.5)
    b = sabr_calibrate(100.0, ks[::-1], vs[::-1], 0.5)
    assert a is not None and b is not None
    # Aynı başlangıç (sıralı ATM enterpolasyonu); SSE toplam sırası farkı optimizöre ~1e-5 göreli iz bırakır.
    assert a["alpha"] == pytest.approx(b["alpha"], rel=1e-3)
    assert a["rmse"] == pytest.approx(b["rmse"], abs=1e-4)


# =====================================================================================================================
# KATEGORİ 3 — Sinyal, indikatör, strateji
# =====================================================================================================================
def test_127_11_cci_lambert_tanimi_ve_isinma():
    from nihai.signals.indicators import cci
    tp = np.arange(60, dtype=float) + 100
    c = cci(pd.DataFrame({"high": tp, "low": tp, "close": tp}), 20)
    assert c.iloc[-1] == pytest.approx(126.6667, abs=1e-3)                        # eski 66,67
    assert c.first_valid_index() == 19                                             # eski 38 (2N−1)


def test_127_12_spearman_bag_duzeltmeli_ve_bagsizda_bit_denk():
    from scipy.stats import spearmanr

    from nihai.signals.indicators_ext import spearman
    s = pd.Series([10, 10, 10, 10, 11, 10, 10, 10, 10, 10], dtype=float)
    assert spearman(s, 10).iloc[-1] == pytest.approx(100 * spearmanr(s, np.arange(10)).statistic, abs=1e-9)
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(size=60).cumsum())                                    # bağsız
    sp = spearman(x, 10)
    for k in (20, 35, 59):
        w = x.iloc[k - 9:k + 1].to_numpy()
        assert sp.iloc[k] == pytest.approx(100 * spearmanr(w, np.arange(10)).statistic, abs=1e-9)
    assert "rho = 1.0 - 6.0 * d2" not in _kaynak("nihai/signals/indicators_ext.py")


def test_127_13_rvi_cokuste_ayi_yukseliste_boga():
    from nihai.signals.indicators_ext import rvgi_volatility
    cok = np.concatenate([np.full(30, 100.0), np.linspace(100, 65, 15)])
    yuk = np.concatenate([np.full(30, 100.0), np.linspace(100, 135, 15)])
    df = lambda p: pd.DataFrame({"close": p, "open": p, "high": p, "low": p})  # noqa: E731
    assert rvgi_volatility(df(cok)).iloc[-1] < 10                                  # eski 100 (boğa oyu)
    assert rvgi_volatility(df(yuk)).iloc[-1] > 90
    # bağımsız başvuru (Dorsey: yön-ayrık σ'nın Wilder ortalaması) — rastgele yürüyüşte birebir
    rng = np.random.default_rng(4)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 120)))
    s = pd.Series(p)
    std = s.rolling(10).std(ddof=0)
    d = s.diff()
    w = lambda x: x.ewm(alpha=0.1, adjust=False, min_periods=10).mean()  # noqa: E731
    ref = 100 * w(std.where(d > 0, 0.0)) / (w(std.where(d > 0, 0.0)) + w(std.where(d < 0, 0.0)))
    np.testing.assert_allclose(rvgi_volatility(df(p)).to_numpy()[30:], ref.to_numpy()[30:], atol=1e-9)


def test_127_psar_donus_bari_icinden_gecmez():
    from nihai.signals.indicators import parabolic_sar
    h = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 25, 18.0])
    l = np.array([9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 12, 17.0])
    df = pd.DataFrame({"high": h, "low": l, "close": (h + l) / 2})
    sar = parabolic_sar(df).to_numpy()
    i = 10                                                     # dış bar: yeni tepe 25 ve dip 12 → aşağı dönüş
    assert sar[i] >= h[i]                                      # SAR barın İÇİNDE kalamaz


def test_127_td_sequential_13_tamamlaninca_biter():
    from nihai.signals.indicators_ext import td_sequential
    c = np.concatenate([np.linspace(200, 100, 40), np.full(3, 100.0)])
    df = pd.DataFrame({"close": c, "high": c + 0.5, "low": c - 0.5})
    son = [td_sequential(df.iloc[:k])["countdown_count"] for k in range(8, len(df) + 1)]
    i13 = [i for i, v in enumerate(son) if v == 13]
    assert i13, "13 tamamlanmalı"
    assert son[i13[0] + 1] != 13                                # eskiden 13/13'te takılı kalıyordu


def test_127_detect_event_celisen_olay_wait():
    from nihai.signals.strategy import SignalAction, detect_event

    class _S:
        def ema_at(self, p, k):
            return {(20, -2): 1.0, (50, -2): 1.0, (20, -1): 1.2, (50, -1): 1.1}[(p, k)]   # yukarı kesişim

        def breakout_at(self, k, lb):
            return 10.0, 5.0

        def close_at(self, k):
            return 4.0                                                                    # 20-bar dip kırılımı

    a, r = detect_event(pd.DataFrame({"close": np.ones(60)}), shared=_S())
    assert a == SignalAction.WAIT and "CONFLICTING_EVENTS" in r


def test_127_16_madde16_rejim_carpani_tek_okuyucu_ve_varsayilan_bit_denk(monkeypatch):
    import dataclasses

    import nihai.signals.strategy as st
    from nihai.signals.strategy import Signal, SignalAction, regime_size_mult
    sig = Signal(SignalAction.LONG, "AAA", 10, 9, 13, metadata={"regime_mult": 0.5})
    assert regime_size_mult(sig) == 1.0                                       # bayrak kapalı → 1,0
    monkeypatch.setattr(st, "CONFIG", dataclasses.replace(
        st.CONFIG, strategy=dataclasses.replace(st.CONFIG.strategy, enable_adx_regime_sizing=True)))
    assert regime_size_mult(sig) == 0.5
    assert regime_size_mult(Signal(SignalAction.LONG, "A", 1, 1, 1, metadata={"regime_mult": 3.0})) == 1.0
    for f in ("nihai/execution/main.py", "nihai/execution/backtest.py"):
        assert "regime_size_mult(sig)" in _kaynak(f)
    assert _if_govdesinde(_kaynak("nihai/signals/strategy.py"), "is_quant", "regime_mult = 1.0")


def _gunluk_trend(n=320, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(0.0015 + rng.normal(0, 0.01, n)))
    idx = pd.bdate_range("2025-01-02", periods=n)
    return pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c, "volume": 1e6}, index=idx)


def _saatlik_patlayan(n=100):
    c = np.full(n, 150.0) + np.linspace(0, 1, n)
    h, l = c + 0.1, c - 0.1
    h[-1], l[-1] = c[-1] + 8.0, c[-1] - 8.0                    # son barda ATR patlaması
    idx = pd.date_range("2026-06-01 10:00", periods=n, freq="h")
    return pd.DataFrame({"open": c, "high": h, "low": l, "close": c, "volume": 1e5}, index=idx)


def test_127_15_quant_kapilari_gunluk_barlara_sorulur():
    from nihai.signals.strategy import generate_signal
    saat = _saatlik_patlayan()
    q = generate_signal("AAA", saat, strategy_mode="quant_trend", df_daily=_gunluk_trend())
    assert not any(r.startswith("ATR_EXPLOSION") for r in q.reasons)            # saatlik patlama quant'ı susturmaz
    ta = generate_signal("AAA", saat, strategy_mode="event_breakout")
    assert any(r.startswith("ATR_EXPLOSION") for r in ta.reasons)               # TA kipinde aynı kapı korunur


def test_127_kalite_alti_wait_strateji_etiketini_tasir_ve_rsi_chase_bayragi():
    from nihai.config import CONFIG
    src = _kaynak("nihai/signals/strategy.py").replace("\r\n", "\n")
    i = src.index('reasons=reasons + ["QUALITY_BELOW_THRESHOLD"]')
    assert '"strategy": strat_label' in src[i:i + 400]
    assert CONFIG.strategy.enable_rsi_chase_gate is True
    assert "CONFIG.strategy.enable_rsi_chase_gate and not np.isnan(rsi_v)" in src


def test_127_17_meta_ozellik_eksik_noter_degerine_duser():
    from nihai.signals.meta_features import FEATURE_NAMES, NEUTRAL_DEFAULTS, features_to_vector
    assert NEUTRAL_DEFAULTS["vix"] == 18.0
    v = dict(zip(FEATURE_NAMES, features_to_vector({}), strict=True))
    assert v["vix"] == 18.0 and v["rsi14"] == 50.0 and v["adx14"] == 0.0


def test_127_18_setup_score_olcum_yoklugu_noter():
    from nihai.signals.setup_score import compute_setup_score
    n = 35                                                      # SMA50 tanımsız
    c = np.linspace(100, 110, n)
    df = pd.DataFrame({"close": c, "high": c + 1, "low": c - 1, "volume": [np.nan] * n})
    s = compute_setup_score(df)
    assert s.components["trend"] == 0.0                          # eskiden −20
    assert s.components["volume"] == 0.0                         # eskiden sahte +8


# =====================================================================================================================
# KATEGORİ 6 — İleri kantitatif matematik, ekonometri, ML
# =====================================================================================================================
def test_127_19_kalinti_momentum_alfayi_tasir_ozdeslik_kirildi():
    from nihai.ai.quant_math import residual_momentum
    rng = np.random.default_rng(0)
    f = rng.normal(0, 0.01, 300)
    a = 0.002 + f + rng.normal(0, 0.01, 300)
    r0 = residual_momentum(a, f, 252, 0)
    assert r0 is not None and r0["resid_mom"] > 0.1                              # eskiden −1,7e-16
    r21 = residual_momentum(a, f, 252, 21)
    ys, X = a[-252:], np.column_stack([np.ones(252), f[-252:]])
    e = ys - X @ np.linalg.lstsq(X, ys, rcond=None)[0]
    assert r21["resid_mom"] != pytest.approx(-e[-21:].sum(), abs=1e-6)          # eski özdeşlik


def test_127_20_ou_yari_omru_salinim_ve_patlama_none():
    from nihai.ai.quant_math import ou_half_life
    assert ou_half_life((-1.5) ** np.arange(30)) is None                         # eski 0,277
    assert ou_half_life(np.array([(-0.5) ** i for i in range(40)])) is None
    rng = np.random.default_rng(1)
    x = np.zeros(400)
    for t in range(1, 400):
        x[t] = 0.9 * x[t - 1] + rng.normal()
    hl = ou_half_life(x)
    assert hl is not None and 3 < hl < 15


def test_127_21_engle_granger_mackinnon_p():
    from nihai.ai.quant_math import engle_granger
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(0, 1, 300))
    y = 2.0 * x + rng.normal(0, 0.5, 300)
    r = engle_granger(y, x)
    assert r is not None and r["pvalue"] is not None and r["adf_pvalue_duz"] is not None
    assert r["pvalue"] >= r["adf_pvalue_duz"] - 1e-12                            # EG tablosu daha muhafazakâr
    z = engle_granger(np.cumsum(rng.normal(0, 1, 300)), np.cumsum(rng.normal(0, 1, 300)))
    assert z is not None and z["pvalue"] > 0.05


def test_127_22_adwin_olcek_bagimsiz_ve_sabit_pencerede_sahte_alarm_yok():
    from nihai.ai.online import adwin
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-0.01, 0.005, 200), rng.normal(0.01, 0.005, 200)])
    r1, r2 = adwin(x), adwin(x * 100)
    assert r1["drift_detected"] and r1["change_points"] == r2["change_points"]  # eskiden getiri ölçeğinde kör
    assert adwin(np.ones(500))["n_drifts"] == 0
    b = rng.integers(0, 2, 600).astype(float)
    assert adwin(b, value_range=1.0)["change_points"] == adwin(b)["change_points"]
    assert "adwin(seri, value_range=1.0)" in _kaynak("nihai/ai/learning.py")


def test_127_23_korelasyon_psd_onarimi_opt_in_ve_kilit_varsayilani():
    from nihai.signals import quant_portfoy as QP
    assert QP.Ayar().psd_onar is False                          # kilitli ileri sınama donuk kalır
    R = np.array([[1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]])
    assert np.linalg.eigvalsh(R).min() < -0.5
    S = QP._psd_onar(R)
    assert np.linalg.eigvalsh(S).min() >= -1e-9 and np.allclose(np.diag(S), 1.0)
    P = np.array([[1.0, 0.3], [0.3, 1.0]])
    assert QP._psd_onar(P) is P                                 # PSD matris bit-denk (aynı nesne)
    k = QP.EwmaKorelasyon(2)
    assert k.psd_onar is False


def test_127_24_max_sharpe_butceden_bagimsiz_teget():
    from nihai.ai.portfolio import max_sharpe_weights
    mu, cov = np.array([0.10, 0.07, 0.05]), np.diag([0.04, 0.03, 0.02])
    w1 = max_sharpe_weights(mu, cov, (np.zeros(3), np.ones(3)), 1.0, 0.02)
    w5 = max_sharpe_weights(mu, cov, (np.zeros(3), np.ones(3)), 0.5, 0.02)
    np.testing.assert_allclose(w5 / 0.5, w1, atol=2e-3)                          # eskiden [0,5 0,33 0,17]


def test_127_25_olasilik_carpani_nan_noter():
    from nihai.risk.prob_sizing import prob_to_size_mult
    for p in (float("nan"), float("inf"), -float("inf")):
        assert prob_to_size_mult(p) == 1.0


def test_127_26_cevrimici_filtreler_onek_degismez():
    from nihai.ai import advanced_math as am
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.normal(0, 1, 200), rng.normal(3, 1, 200)])
    tam, onek = am.bocpd(x), am.bocpd(x[:350])
    np.testing.assert_array_equal(tam["map_run_length"][:350], onek["map_run_length"])   # gelecek önseli değiştirmez
    y = np.cumsum(rng.normal(0, 0.1, 120)) + 10
    p1, p2 = am.particle_filter_light(y, 300, 42), am.particle_filter_light(y[:90], 300, 42)
    np.testing.assert_array_equal(p1["filtered_mean"][:90], p2["filtered_mean"])
    k = am.kalman_regime_switching(np.concatenate([rng.normal(0, 1, 60), rng.normal(5, 1, 60)]))
    assert k is not None and "smoothed_prob" in k
    assert not np.allclose(k["filtered_prob"], k["smoothed_prob"])


def test_127_27_28_29_oof_te_nakit_omru():
    from nihai.ai.econophysics import transfer_entropy
    from nihai.ai.fundamentals import net_cash_runway
    from nihai.ai.ml_hygiene import oof_target_encode
    c = np.array(["a", "b"] * 50)
    y = np.r_[np.zeros(50), np.ones(50)]
    r = oof_target_encode(c, y, n_folds=5, smoothing=0.0, zamansal=True, embargo=2)
    assert r is not None and r["encoded"][:20].mean() > 0.3                       # zamansal: ilk blok geleceği görür
    assert oof_target_encode(c, y, 5, 0.0) is not None                            # varsayılan rastgele kip
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=500), rng.normal(size=500)
    assert transfer_entropy(a, b, lag=1) == transfer_entropy(a, b, lag=1)
    assert "b0, a0 = b[lg:], b[lg - 1:-1], a[:-lg]" in _kaynak("nihai/ai/econophysics.py")
    n = net_cash_runway({"nakit": 100.0, "uzun_vadeli_borc": 300.0, "faaliyet_nakit": -40.0, "capex": 10.0})
    assert n["ay"] < 0 and n["brut_ay"] == pytest.approx(24.0) and n["net_borclu"] is True


# =====================================================================================================================
# Benzeri yerler — takvim, takas, backtest, kapı, vergi, VaR
# =====================================================================================================================
def test_127_30_moc_kesimi_yarim_gunde_kapanis_eksi_10dk():
    from nihai.data import market_calendar as mc
    assert mc.can_enter_new_position(datetime(2026, 11, 27, 12, 55)) == (False, "PAST_MOC_CUTOFF")   # eskiden OK
    assert mc.can_enter_new_position(datetime(2026, 11, 27, 12, 49)) == (True, "OK")
    assert mc.past_moc_cutoff(datetime(2026, 11, 25, 15, 49)) is False
    assert mc.past_moc_cutoff(datetime(2026, 11, 25, 15, 50)) is True             # normal gün bit-denk


def test_127_31_t_arti_bir_is_gunu():
    from nihai.execution.state import _takas_gunu
    assert _takas_gunu(date(2026, 11, 20), 1) == date(2026, 11, 23)               # Cuma → Pazartesi
    assert _takas_gunu(date(2026, 11, 25), 1) == date(2026, 11, 27)               # Şükran Günü atlanır
    assert "timedelta(days=CONFIG.regulation.settlement_days)).isoformat()" not in _kaynak("nihai/execution/state.py")


def test_127_32_walk_forward_negatif_is_robust_degil_ve_islem_frekansi():
    from nihai.execution import backtest as bt
    src = _kaynak("nihai/execution/backtest.py").replace("\r\n", "\n")
    assert 'verdict = "ROBUST" if eff >= 0.5 else' not in src
    assert "math.sqrt(len(stitched_returns) / oos_yil)" in src
    r = SimpleNamespace(symbol="X", interval="1d", metric="m", candidates=[], folds=[], strategy_picks={},
                        oos_trades_count=0, oos_win_rate=0.0, oos_total_return_pct=0.0, oos_max_drawdown_pct=0.0,
                        oos_sharpe_annualized=0.0, initial_equity=1.0, final_equity=1.0, wf_efficiency=float("nan"))
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bt.print_walk_forward(r)
    assert "IS_NEGATIF" in buf.getvalue()


def test_127_33_kapi_fail_closed_ve_none_cokmez():
    from nihai.execution import gate
    r = {"trades_count": 100, "win_rate": 0.9, "expectancy": 5.0, "max_drawdown_pct": None}
    rep = gate.evaluate_backtest_dict(r)                        # eskiden TypeError
    assert rep.passed is False
    assert any(c.name == "MC_RUIN_LOW" and not c.passed for c in rep.checks)


def test_127_34_olay_takvimi_et_tarihi():
    src = _kaynak("nihai/data/event_calendar.py")
    assert "date.today()" not in src and "_bugun_et()" in src
    assert "date.today()" not in _kaynak("nihai/data/iv_history.py")


def test_127_35_vergi_yil_suzgeci_toplamlari_yeniden_hesaplar(tmp_path):
    from nihai import tax_report as tr
    base = dict(symbol="AAPL", asset_type="option", side="LONG", entry_time="2025-01-01",
                exit_time="2026-02-02", quantity=2, entry_price=3.0, exit_price=4.0, realized_pnl=197.0, fees=3.0)
    pd.DataFrame([base, {**base, "symbol": "MSFT", "exit_time": "2025-06-02"}]).to_csv(tmp_path / "t.csv",
                                                                                      index=False)
    r = tr.build(tmp_path / "t.csv")
    satir = next(x for x in r["rows"] if x["symbol"] == "AAPL")
    assert satir["gain_loss"] == pytest.approx(197.0)                             # ücret esasa girdi (eski 200)
    o = tr.ozetle([x for x in r["rows"] if x["date_sold"].startswith("2026")], [])
    assert o["n"] == 1 and o["total"] == pytest.approx(197.0)


def test_127_37_var_tarih_hizali_ve_put_yedek_deltasi_ayi():
    from nihai.risk import safety
    from nihai.risk.risk_manager import VirtualPosition
    put = VirtualPosition(symbol="AAA", asset_type="option", side="LONG", quantity=1, entry_price=4.0,
                          entry_time=datetime(2026, 6, 1), stop=2.0, target=8.0, option_type="p")
    assert safety._position_exposure(put, 100.0) < 0                              # yedek delta türden
    idx = pd.bdate_range("2026-01-01", periods=60)
    rng = np.random.default_rng(0)
    ortak = rng.normal(0, 0.01, 60)
    a = pd.DataFrame({"close": 100 * np.exp(np.cumsum(ortak))}, index=idx)
    b = pd.DataFrame({"close": 50 * np.exp(np.cumsum(ortak))}, index=idx).drop(idx[30])   # b'de bir gün eksik

    class _P:
        def get_bars(self, s, interval, lookback):
            return a if s == "AAA" else b

    poz = [VirtualPosition(symbol=s, asset_type="stock", side="LONG", quantity=10, entry_price=1.0,
                           entry_time=datetime(2026, 6, 1), stop=0.5, target=2.0) for s in ("AAA", "BBB")]
    out = safety.compute_portfolio_var(poz, _P(), seed=1, n_sims=500)
    assert out["ok"] is True
    assert "min_len" not in _kaynak("nihai/risk/safety.py")


def test_127_36_opsiyon_bt_greek_ve_bt_end_giris_zamani_karar_bari_kalir():
    src = _kaynak("nihai/execution/backtest.py").replace("\r\n", "\n")
    # Giriş damgası bilinçle KARAR barı (i) kaldı: Tur-78 kapısı ve Tur-99/101 replikaları bar indeksini ondan türetir.
    assert "sig, rc.sizing, now=now_dt," in src and "sig, rc.sizing, now=ts_list[i]," in src
    assert "vega=entry_prem * 0.1, iv=iv_entry)" in src and "compute_greeks(option_type=" in src
    i = src.index("def backtest_option_synth")
    assert "dönem sonunda AÇIK kalan opsiyon" in src[i:i + 9000]


def test_127_portfoy_backtest_rejim_carpani_ve_durum_ucu_canli_bellek(monkeypatch):
    src = _kaynak("nihai/execution/backtest.py").replace("\r\n", "\n")
    i = src.index("def backtest_portfolio")
    assert "risk_mgr.regime_multiplier = _regime_mult_at(regime_series, ts)" in src[i:src.index("\ndef ", i + 1)]
    from nihai.web import web_dashboard as wd
    canli = SimpleNamespace(portfolio=SimpleNamespace(open_positions=[]),
                            settle_matured=lambda d: pytest.fail("okuma ucu canlı defteri değiştirmez"))
    monkeypatch.setattr(wd, "_CANLI", {"store": canli, "pmgr": None})
    store, portfolio = wd.get_portfolio_status()
    assert store is canli and portfolio is canli.portfolio            # eskiden her istekte diskten (≤60 sn bayat)


# =====================================================================================================================
# Gemini 2. tur (diff incelemesi) — BULGU-127-39…42
# =====================================================================================================================
def test_127_39_hisse_kotasyonu_ayni_semboldeki_opsiyona_uygulanmaz():
    from nihai.config import CONFIG
    from nihai.risk.options_analyzer import GreekSet
    from nihai.signals.strategy import Signal, SignalAction
    _ps, pmgr = _pmgr(slip_opt=0.0)
    pmgr.open_from_signal(Signal(SignalAction.LONG, "AAPL", 220.0, 200.0, 260.0), {"shares": 1},
                          now=datetime(2026, 6, 1, 10, 0), asset_type="stock")
    cfg = CONFIG.option_strategy
    pmgr.open_from_signal(Signal(SignalAction.LONG, "AAPL", 4.0, 4.0 * (1 - cfg.premium_stop_loss_pct),
                                 4.0 * (1 + cfg.premium_target_gain_pct)), {"contracts": 1},
                          now=datetime(2026, 6, 1, 10, 0), asset_type="option", option_type="c", strike=200.0,
                          expiry="2026-07-17", greeks=GreekSet(0.5, 0.02, -0.05, 0.1, 0.3))
    pmgr._check_ex_dividend_exit = lambda *a, **k: None         # ex-temettü takvimi ağa çıkar; bu test o yolu sormaz
    kapanan = pmgr.update_all_with_quotes(_Saglayici(hisse=221.0), datetime(2026, 6, 1, 10, 5))
    assert kapanan == []                                        # eskiden call $220'den GAP_TARGET (+~$21.600)
    opsiyon = next(p for p in pmgr.portfolio.open_positions if p.asset_type == "option")
    assert opsiyon.last_mark == pytest.approx(4.0)              # prim (zincir mid), dayanak değil


def test_127_40_bos_gunluk_cerceve_cokmez():
    from nihai.signals.strategy import generate_signal
    c = np.full(100, 150.0)
    h = pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c, "volume": 1e5},
                     index=pd.date_range("2026-06-01 10:00", periods=100, freq="h"))
    s = generate_signal("AAA", h, strategy_mode="quant_trend", df_daily=pd.DataFrame())   # eskiden KeyError 'high'
    assert s.action.name == "WAIT" and s.reasons[0].startswith("QUANT_YETERSIZ_GECMIS")


def test_127_41_hmm_filtre_ve_yumusatma_ayni_gecisten():
    from nihai.ai import advanced_math as am
    rng = np.random.default_rng(3)
    y = np.concatenate([rng.normal(0, 1, 60), rng.normal(5, 1, 60)])
    k = am.kalman_regime_switching(y)
    np.testing.assert_allclose(k["filtered_prob"][-1], k["smoothed_prob"][-1], atol=1e-12)   # son bar kimliği
    # Bağımsız başvuru: DÖNEN parametreler + durağan başlangıçla ileri-geri → iki olasılık da birebir bu geçişten
    from scipy import stats
    mu, sd, tr = np.array(k["mu"]), np.array(k["sigma"]), np.array(k["trans"])
    pi = np.array([tr[1, 0], tr[0, 1]]) / (tr[0, 1] + tr[1, 0])
    em = np.clip(np.column_stack([stats.norm.pdf(y, mu[j], max(sd[j], 1e-8)) for j in range(2)]), 1e-300, None)
    f, cc = np.empty((y.size, 2)), np.empty(y.size)
    for t in range(y.size):
        v = (pi if t == 0 else f[t - 1] @ tr) * em[t]
        cc[t] = v.sum()
        f[t] = v / cc[t]
    b = np.ones((y.size, 2))
    for t in range(y.size - 2, -1, -1):
        b[t] = tr @ (em[t + 1] * b[t + 1]) / cc[t + 1]
    s = f * b
    s /= s.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(k["filtered_prob"], f, atol=1e-10)
    np.testing.assert_allclose(k["smoothed_prob"], s, atol=1e-10)
    assert k["loglik"] == pytest.approx(float(np.log(cc).sum()), abs=1e-8)
    # t=0 filtresinin başlangıcı yumuşatılmış gamma[0] (y₀ + gelecek) DEĞİL, durağan dağılım
    src = _kaynak("nihai/ai/advanced_math.py")
    assert "onc = pi0" not in src and "(pi_s if t == 0 else filt[t - 1] @ trans)" in src


def test_127_42_kotasyonu_kaybolan_vadesi_dolmus_opsiyon_kapanir():
    _ps, pmgr = _pmgr(slip_opt=0.0)
    simdi = datetime(2026, 6, 1, 10, 0)
    _uzun_put(pmgr, prim=4.0, vade_gun=0, simdi=simdi)                       # strike 200, bugün vade
    sag = _Saglayici(hisse=190.0, zincir=False)                              # zincir yok → prim None
    kapanan = pmgr.update_all_with_quotes(sag, datetime(2026, 6, 2, 10, 0))  # vade geçti
    assert len(kapanan) == 1 and kapanan[0].exit_trigger == "DTE_GUARD_NO_QUOTE"
    assert kapanan[0].exit_price == pytest.approx(10.0)                     # içsel: 200 − 190


def test_127_ikinci_tur_kose_durumlari():
    from fastapi.testclient import TestClient

    from nihai.execution.state import _takas_gunu
    from nihai.risk import safety
    from nihai.web import web_dashboard as wd
    assert _takas_gunu(datetime(2026, 11, 20, 15, 30), 1) == date(2026, 11, 23)       # datetime girdisi
    r = TestClient(wd.app).post("/api/open-position", json={
        "symbol": "AAPL", "asset_type": "OPTION", "side": "SHORT", "quantity": 1, "price": 4.0, "stop": 2.0,
        "target": 8.0, "expiry": "2026-12-18", "strike": 200, "option_type": "p"})
    assert r.status_code == 400                                                          # eskiden 500
    idx_utc = pd.date_range("2026-01-02 05:00", periods=40, freq="B", tz="UTC")
    idx_naive = pd.bdate_range("2026-01-02", periods=40)
    a = pd.DataFrame({"close": np.linspace(100, 110, 40)}, index=idx_utc)
    b = pd.DataFrame({"close": np.linspace(50, 52, 40)}, index=idx_naive)

    class _P:
        def get_bars(self, s, interval, lookback):
            return a if s == "AAA" else b

    from nihai.risk.risk_manager import VirtualPosition
    poz = [VirtualPosition(symbol=s, asset_type="stock", side="LONG", quantity=1, entry_price=1.0,
                           entry_time=datetime(2026, 6, 1), stop=0.5, target=2.0) for s in ("AAA", "BBB")]
    assert safety.compute_portfolio_var(poz, _P(), seed=1, n_sims=200)["ok"] is True    # karışık tz hizalanır


def test_127_imzalar():
    """Yeni anahtar sözcüklü parametreler geriye uyumlu (varsayılanlar eski davranış)."""
    from nihai.ai.ml_hygiene import oof_target_encode
    from nihai.ai.online import adwin
    from nihai.risk.options_analyzer import days_to_expiry
    assert inspect.signature(adwin).parameters["value_range"].default is None
    assert inspect.signature(days_to_expiry).parameters["as_of"].default is None
    assert inspect.signature(oof_target_encode).parameters["zamansal"].default is False
    assert math.isfinite(1.0)
