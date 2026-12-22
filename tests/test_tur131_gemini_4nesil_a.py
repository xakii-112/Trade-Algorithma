"""Tur-131 (A) — Gemini'nin 2 Aralık "4. nesil" denetiminin canlı motor / risk / backtest / sinyal / deney / nöral
bulguları (BULGU-131-1..4, H1..H10, M1..M8, C5, K1..K5, Y1..Y10, O1..O8).

Her test Gemini'nin (ya da doğrulama sırasında kurulan) minimal yeniden üretimini DÜZELTME SONRASI davranışa bağlar.
Ağ yok; yan etkili dosyalar tmp_path altında. Kırmızı takım (B1..B20) bulguları `test_tur131_gemini_4nesil_b.py`de.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import math
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from nihai.config import CONFIG
from nihai.risk.position_manager import PositionManager
from nihai.risk.risk_manager import PortfolioState, RiskManager
from nihai.signals.strategy import Signal, SignalAction


def _sig(stop: float, target: float, *, price: float = 100.0, action=SignalAction.LONG, sym: str = "AAPL"):
    return Signal(action, sym, price, stop, target, ["T"], 2.0, 2.0)


# =========================================================================== backtest / canlı döngü
def test_131_1_backtest_naive_utc_ani_et_duvar_saatine_cevrilir():
    from nihai.execution.backtest import _now_dizisi
    idx = pd.DatetimeIndex(["2026-06-01 19:50", "2026-06-01 15:50"])           # naive UTC (Alpaca/hub)
    df = pd.DataFrame({"close": [1.0, 2.0]}, index=idx)
    df.attrs["bar_tz"] = "UTC"
    anlar = _now_dizisi(df)
    assert [a.hour for a in anlar] == [15, 11]                                  # 19:50 UTC = 15:50 ET (yaz)
    assert anlar[0].tzinfo is None
    gunluk = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex(["2026-06-01"]))
    gunluk.attrs["bar_tz"] = "UTC"
    assert _now_dizisi(gunluk)[0] == datetime(2026, 6, 1)                       # 00:00 etiket bir önceki güne KAYMAZ
    eski = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex(["2026-06-01 15:50"]))
    assert _now_dizisi(eski)[0].hour == 15                                      # işaretsiz (yfinance ET) değişmez


def _fonksiyon_kaynagi(modul, ad: str) -> str:
    kaynak = inspect.getsource(modul)
    for dugum in ast.walk(ast.parse(kaynak)):
        if isinstance(dugum, (ast.FunctionDef, ast.AsyncFunctionDef)) and dugum.name == ad:
            return ast.get_source_segment(kaynak, dugum) or ""
    raise AssertionError(f"{ad} bulunamadı")


def test_131_2_gun_devri_turun_basinda_kilit_altinda():
    from nihai.execution import main as M
    govde = _fonksiyon_kaynagi(M, "run_loop")
    devir = govde.index("roll_session_if_new_day")
    assert devir < govde.index("update_all_with_1m_bars")                       # açılış stopları SONRA yazılır
    blok = govde[max(0, devir - 200):devir]
    assert "with PORTFOLIO_LOCK" in blok                                        # kilitsiz devir yok
    assert govde.count("roll_session_if_new_day") == 1                          # turun SONUNDAKİ kilitsiz devir silindi


def test_131_3_tarama_kontrolleri_kilit_icinde_yeniden_sinanir():
    from nihai.execution import main as M
    govde = _fonksiyon_kaynagi(M, "scan_symbol")
    kritik = govde[govde.index("with _crit:"):]
    for bekci in ("roll_session_if_new_day", "kill_switch_active", "cooldown_active", "QUANT_POZISYON_VAR",
                  "QUANT_AYNI_GUN"):
        assert bekci in kritik, bekci
    assert kritik.index("kill_switch_active") < kritik.index("breaker.can_emit")


def test_131_4_greek_nan_ve_inf_kapilari():
    from nihai.risk.options_analyzer import PortfolioGreeks, compute_greeks
    caps = CONFIG.options
    pg = PortfolioGreeks()
    pg.delta, pg.gamma, pg.theta, pg.vega = 1e9, 1e9, -1e9, float("nan")        # 3 tavan aşılmış + tek NaN
    ok, ihlal = pg.within_caps(caps)
    assert ok is False and "NET_VEGA_OLCULEMEDI" in ihlal                       # eskiden (True, [])
    assert compute_greeks(option_type="c", S=float("inf"), K=100.0, T=0.5, sigma=0.2) is None
    assert compute_greeks(option_type="c", S=100.0, K=100.0, T=0.5, r=float("inf"), sigma=0.2) is None
    assert compute_greeks(option_type="c", S=100.0, K=100.0, T=0.5, sigma=0.2) is not None


def test_131_4_greek_girdi_kapisi_vollibden_once(monkeypatch):
    """İLK savunma tek başına: sonlu olmayan/sayı olmayan S/K/T/r vollib'e HİÇ gitmez. İkinci katman (`_sonlu_greek`)
    NaN çıktıyı da None'a çevirdiği için yalnız sonucu sınayan test ilk kapının silinmesini görmüyordu (mutasyon kaçtı)."""
    from nihai.risk import options_analyzer as oa

    def cagrilmamali():
        raise AssertionError("sonlu olmayan girdi vollib'e ulaştı")
    monkeypatch.setattr(oa, "_vollib_fns", cagrilmamali)
    inf = float("inf")
    for bozuk in (dict(S=inf), dict(K=inf), dict(T=inf), dict(r=inf), dict(S=float("nan")), dict(r="x")):
        args: dict = dict(option_type="c", S=100.0, K=100.0, T=0.5, r=0.05, sigma=0.2) | bozuk
        assert oa.compute_greeks(**args) is None, bozuk


def test_131_c5_net_rr_kapisi_opt_in_ve_tek_fonksiyon(monkeypatch):
    from nihai.execution import golge_kasalar as gk
    from nihai.execution import main as M
    from nihai.risk import position_manager as pmod
    slip = pmod.SlippageModel()
    sig = _sig(99.80, 100.40)                                                   # 1m geometri: risk 20 bps, ödül 40 bps
    assert pmod.net_rr_red(slip, sig, 100.0) is None                            # varsayılan KAPALI → bit-denk
    yeni = dataclasses.replace(CONFIG, strategy=dataclasses.replace(CONFIG.strategy, rr_cikis_kaymasi=True))
    monkeypatch.setattr(pmod, "CONFIG", yeni)
    neden = pmod.net_rr_red(slip, sig, 100.0)
    assert neden is not None and neden.startswith("NET_RR")
    assert slip.net_rr(100.0, 99.80, 100.40, "LONG") < 2.0 < (100.40 - 100.0) / (100.0 - 99.80) + 1e-9
    assert pmod.net_rr_red(slip, _sig(90.0, 120.0), 100.0) is None              # geniş geometri kapıdan geçer
    assert "net_rr_red" in inspect.getsource(M) and "net_rr_red" in inspect.getsource(gk)


# =========================================================================== opsiyon / risk
def test_131_h1_sifir_bid_gecerli_kotasyon():
    from nihai.risk.option_strategy import get_option_premium_now
    zincir = {"calls": pd.DataFrame({"strike": [200.0], "bid": [0.0], "ask": [0.05], "lastPrice": [2.50]})}
    prov = MagicMock()
    prov.get_option_chain.return_value = zincir
    assert get_option_premium_now(prov, "AAPL", "c", 200.0, "2026-06-19") == pytest.approx(0.025)
    zincir["calls"].loc[0, "ask"] = 0.0                                         # iki taraf da 0 → son işlem
    assert get_option_premium_now(prov, "AAPL", "c", 200.0, "2026-06-19") == pytest.approx(2.50)


def test_131_h2_vade_gunu_kotasyonsuz_degersiz_opsiyon_icselden_kapanir():
    ps = PortfolioState(100_000., 100_000., 100_000.)
    pm = PositionManager(ps, record_logs=False)
    pos = pm.open_from_signal(_sig(1.0, 4.0, price=2.0), {"contracts": 1}, now=datetime(2026, 6, 1, 10, 0),
                              asset_type="option", option_type="c", strike=200., expiry="2026-06-19")
    pos.last_mark = 2.50                                                        # dünün bayat işareti
    prov = MagicMock()
    prov.get_quote.return_value = MagicMock(last=150.0)                         # derin OTM → içsel 0
    with patch("nihai.risk.option_strategy.get_option_premium_now", return_value=None):
        kapanan = pm.update_all_with_quotes(prov, datetime(2026, 6, 19, 15, 0))
    assert len(kapanan) == 1 and kapanan[0].exit_trigger == "DTE_GUARD_NO_QUOTE"
    assert kapanan[0].exit_price == pytest.approx(0.0)                          # eskiden 2,50'den kapanıyordu


def test_131_h4_h5_negatif_seviye_reddedilir():
    from nihai.signals.strategy import compute_rr, reanchor_to_live
    assert compute_rr(1.0, -4.0, 3.0, SignalAction.LONG) == 0.0                 # eskiden RR 1,0 · negatif stop
    assert compute_rr(1.0, 2.0, -2.5, SignalAction.SHORT) == 0.0
    assert compute_rr(100.0, 95.0, 110.0, SignalAction.LONG) == pytest.approx(2.0)
    yeni, neden = reanchor_to_live(_sig(-4.0, 3.0, price=1.0), 1.0, min_rr=1.0)
    assert yeni is None and neden.startswith("INVALID_LEVELS")


def test_131_m6_dd_freni_tam_esikte_tetiklenir(monkeypatch):
    from nihai.risk import risk_manager as rmod
    for esik, ozk in ((0.10, 90_000.), (0.20, 80_000.)):
        monkeypatch.setattr(rmod, "CONFIG", dataclasses.replace(
            CONFIG, risk=dataclasses.replace(CONFIG.risk, max_drawdown_halt=esik)))
        assert RiskManager(PortfolioState(ozk, 100_000., ozk))._entry_blocked() == f"MAX_DRAWDOWN_HALT_{esik*100:.0f}%"


def test_131_h9_negatif_ozkaynak_getirisi_patlamaz():
    from nihai.execution.backtest import _bar_getiri
    assert _bar_getiri(-100.0, -50.0) == 0.0                                    # eskiden +5e10
    assert _bar_getiri(100.0, -125.0) == -1.0                                   # iflası geçen bar −%100'e kırpılır
    assert _bar_getiri(100.0, 110.0) == pytest.approx(0.10)


def _m3_gunluk_barlar(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(7)                                              # test_tur80 ile aynı üreteç
    close = 100 + np.cumsum(rng.normal(.12, 1, n))
    op = close + rng.normal(0, .3, n)
    return pd.DataFrame(dict(
        open=op, high=np.maximum(op, close) + rng.uniform(.1, 1, n),
        low=np.minimum(op, close) - rng.uniform(.1, 1, n), close=close,
        volume=rng.integers(1_000_000, 5_000_000, n).astype(float),
    ), index=pd.bdate_range("2020-01-01", periods=n))


def _m3_zincir(bars: pd.DataFrame) -> pd.DataFrame:
    vadeler = pd.date_range(bars.index[0], bars.index[-1] + pd.Timedelta(days=60), freq="MS")
    return pd.DataFrame([
        dict(date=gun.normalize().tz_localize(None), act_symbol="AAA", expiration=vade,
             strike=strike, call_put=taraf, bid=1.4, ask=1.5, vol=vol,
             delta=.5 if taraf == "c" else -.5, gamma=.02, theta=-.03, vega=.1)
        for gun in bars.index
        for vade in vadeler if 0 <= (vade - gun.tz_localize(None).normalize()).days <= 60
        for taraf in ("c", "p")
        for strike, vol in ((95., 0.), (100., .3), (105., .3))
    ])


def test_131_m3_backtest_gun_devri_tarihsel_baslar(monkeypatch):
    """DAVRANIŞ: opsiyon motorlarında (zincir + sentetik) tarihsel gün devri GERÇEKTEN olur. İlk sürüm kaynakta
    `date.min` SAYIYORDU (≥ 2) — dört motordan birinde satır silinse de yeşil kalıyordu (Tur-131 mutasyonu kaçtı)."""
    from nihai.execution import backtest as bt
    from nihai.signals import strategy
    cfg = dataclasses.replace(strategy.CONFIG, strategy=dataclasses.replace(
        strategy.CONFIG.strategy, meta_gate_mode="off", enable_vix_regime_gate=False))
    monkeypatch.setattr(strategy, "CONFIG", cfg)
    devir: list[bool] = []
    asil = PortfolioState.roll_session_if_new_day

    def casus(self, today):
        r = asil(self, today)
        devir.append(r)
        return r
    monkeypatch.setattr(PortfolioState, "roll_session_if_new_day", casus)
    r = bt.backtest_option_synth("AAA", strategy_mode="event_breakout", initial_equity=10_000,
                                 df=_m3_gunluk_barlar(900))
    assert r.trades_count > 0 and devir and any(devir)                         # eskiden varsayılan BUGÜN → hep False
    devir.clear()
    bars = _m3_gunluk_barlar(220)
    zincir = _m3_zincir(bars)
    bars.index = (bars.index + pd.Timedelta(hours=16)).tz_localize("America/New_York")
    r = bt.backtest_option_chain("AAA", strategy_mode="event_breakout", initial_equity=10_000, df=bars,
                                 chain_df=zincir)
    assert r.trades_count > 0 and devir and any(devir)


def test_131_h10_sonsuz_ornek_var_uydurmaz():
    from nihai.risk.safety import historical_var
    r = historical_var([10.0, -20.0, float("-inf"), 5.0, -3.0])
    assert not r.var and "sonlu olmayan" in (r.note or "")                     # eskiden VaR 0 $
    assert historical_var([10.0, -20.0, 5.0, -3.0, 1.0]).var


def test_131_h7_meta_kapi_dosya_kilidinde_eldeki_kapiyi_korur(monkeypatch):
    from nihai.signals import meta_gate as mg
    eldeki = object()
    monkeypatch.setattr(mg, "_GATE", eldeki)
    monkeypatch.setattr(mg, "_GATE_STAMP", [("x", 1, 1)])

    def kilitli(self, *a, **k):
        raise PermissionError("OneDrive kilidi")
    with patch.object(Path, "stat", kilitli):
        assert mg.get_gate() is eldeki


def test_131_h7_tahmin_dongusu_korumali():
    from nihai.execution import live_predict_service as lps
    kaynak = inspect.getsource(lps)
    assert "döngü hatası (tur atlandı)" in kaynak


def test_131_m8_sabr_negatif_vol_none():
    from nihai.ai.options_math import sabr_lognormal_vol
    assert sabr_lognormal_vol(100.0, 100.0, 2.0, 2.0, 1.0, -0.9, 2.0) is None   # eskiden −1,89
    v = sabr_lognormal_vol(100.0, 100.0, 0.5, 0.2, 1.0, -0.3, 0.4)
    assert v is not None and v > 0


# =========================================================================== gölge kasalar
def test_131_m2_golge_nan_olcumleri():
    from nihai.execution import golge_kasalar as gk
    gir, _c, neden = gk.karar("golge_kopru", gk.Olcum(conf_bar=float("nan"), value_area_pos=2.0),
                              meta_esik=0.5, noral_esik=None)
    assert gir is False and "NaN" in neden                                      # eskiden geçiyordu
    gir, carpan, _ = gk.karar("olasilik_boyut", gk.Olcum(meta_p=0.6, guven=float("nan")), meta_esik=0.5,
                              noral_esik=None)
    assert gir is False and carpan == 0.0
    assert gk.kasa_adedi(100, 50.0, 100_000.0, float("nan"), 0.10) == 0         # eskiden int(nan) ValueError


def test_131_m2c_nan_noral_p_esik_kuyruguna_girmez(tmp_path):
    from nihai.execution import golge_kasalar as gk
    m = gk.Motor(kok=tmp_path, bakiye=100_000.)
    once = len(m._noral)
    m._aday_kaydet("AAPL", pd.Timestamp("2026-06-01 14:00"), _sig(95.0, 110.0), gk.Olcum(noral_p=float("nan")))
    assert len(m._noral) == once
    m._aday_kaydet("AAPL", pd.Timestamp("2026-06-01 14:01"), _sig(95.0, 110.0), gk.Olcum(noral_p=0.61))
    assert len(m._noral) == once + 1


def test_131_h8_gunluk_bar_ve_seans_sonu_bari_kapanisi():
    from nihai.execution import golge_kasalar as gk
    gunler = pd.DatetimeIndex(["2026-06-01", "2026-06-02", "2026-06-03"])
    df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=gunler)
    assert gk.bar_suresi(df) == pd.Timedelta(days=1)                            # eskiden 6 saat tavanı
    assert len(gk.kapali_barlar(df, simdi=datetime(2026, 6, 3, 6, 0, tzinfo=UTC))) == 2   # bugünün barı AÇIK
    saatlik = pd.DatetimeIndex([f"2026-06-01 {h}:30" for h in (17, 18, 19)])    # 13:30/14:30/15:30 ET
    df1 = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=saatlik)
    assert len(gk.kapali_barlar(df1, simdi=datetime(2026, 6, 1, 20, 1, tzinfo=UTC))) == 3   # 16:00 ET kapanışı


# =========================================================================== göstergeler (yalnız pano)
def test_131_m1_gosterge_kenar_durumlari():
    from nihai.signals import indicators_ext as ie
    bos = pd.Series([], dtype=float)
    for f in (ie.kama, ie.super_smoother):
        assert len(f(bos)) == 0                                                 # eskiden IndexError
    s = pd.Series(np.linspace(100, 120, 80))
    s_nan = s.copy()
    s_nan.iloc[40] = np.nan
    for f in (ie.kama, ie.super_smoother):
        out = f(s_nan)
        assert math.isfinite(float(out.iloc[-1]))                               # tek NaN kalıcı NaN yapmaz
    df = pd.DataFrame({"high": s + 1, "low": s - 1, "close": s, "open": s})
    df_nan = df.copy()
    df_nan.loc[40, "close"] = np.nan
    assert math.isfinite(float(ie.frama(df_nan).iloc[-1]))
    h = np.array([10, 11, 15, 11, 10], dtype=float)
    lo = np.array([9, 8, 5, 8, 9], dtype=float)
    dis = pd.DataFrame({"high": h, "low": lo, "close": (h + lo) / 2, "open": (h + lo) / 2})
    assert ie.williams_fractal(dis) == 0.0                                      # dış bar: hem tepe hem dip → yön yok


# =========================================================================== ileri defter (K1)
def test_131_k1_son_bar_gerceklesmeden_deftere_girmez(tmp_path, monkeypatch):
    from research import ileri_quant_portfoy as IQ
    idx = pd.date_range("2026-11-18", periods=4, freq="B")
    k = {"q0": pd.Series([0.01, 0.02, -0.01, 0.0], index=idx),
         "tw_ewmac": pd.Series([0.01, 0.02, -0.01, 0.005], index=idx)}
    g = IQ.ileri_gerceklesen(k)
    assert len(g["q0"]) == 3 and len(g["tw_ewmac"]) == 4                        # yalnız motor kolu kırpılır
    monkeypatch.setattr(IQ, "KOK", tmp_path)
    monkeypatch.setattr(IQ, "DEFTER", tmp_path / "defter.csv")
    monkeypatch.setattr(IQ, "DUZELTME", tmp_path / "duzeltmeler.jsonl")
    satirlar = [("2026-11-20", "q0", 0.01), ("2026-11-20", "tw_ewmac", 0.02),
                ("2026-11-23", "q0", 0.0), ("2026-11-23", "tw_ewmac", 0.005)]
    pd.DataFrame(satirlar, columns=["tarih", "kol", "getiri"]).to_csv(IQ.DEFTER, index=False)
    ham = IQ.DEFTER.read_bytes()
    bulunan = IQ.son_bar_duzelt(uygula=False)
    assert bulunan == [{"tarih": "2026-11-23", "kol": "q0", "getiri": 0.0}]
    assert IQ.DEFTER.read_bytes() == ham                                        # kuru koşu defteri DEĞİŞTİRMEZ
    IQ.son_bar_duzelt(uygula=True)
    assert len(pd.read_csv(IQ.DEFTER)) == 3 and list(tmp_path.glob("defter.yedek-*.csv"))
    assert IQ.DUZELTME.exists()


# =========================================================================== nöral (K2, K3, Y1, Y2, O2)
def test_131_k3_nan_egitim_reddi_ve_sigma_esigi():
    from nihai.ai.neural import TORCH_AVAILABLE, NeuralCapacity
    if not TORCH_AVAILABLE:
        pytest.skip("torch yok")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] > 0).astype(float)
    Xn = X.copy()
    Xn[5, 2] = np.nan
    with pytest.raises(ValueError, match="sonlu olmayan"):
        NeuralCapacity("deep_mlp", ["f0", "f1", "f2", "f3"], seed=42).fit(Xn, y, max_epochs=1)
    X[:, 3] = 1.0 + rng.normal(size=200) * 1e-12                                # 0 < σ ≤ 1e-9 "fiilen sabit"
    nc = NeuralCapacity("deep_mlp", ["f0", "f1", "f2", "f3"], seed=42).fit(X, y, max_epochs=1, val_frac=0.15)
    q = np.array([[0.1, 0.2, 0.3, np.nan]])
    assert np.isinf(nc.ood_zmax(q)[0])                                          # eskiden 0,198 → kapıyı geçiyordu
    # İkinci katman: Tur-131 öncesi kaydedilmiş artefakt σ ≤ 1e-9'u 1,0'a YÜKSELTMEDEN taşır (yükleme yolu σ'yı
    # olduğu gibi okur) → o kolon `live` dışında kalır; NaN yine de sonsuz uzak olmalı. Yeni fit kolonu zaten
    # "canlı" yaptığından yalnız yukarıdaki satır bu katmanı sınamıyordu (mutasyon kaçtı).
    nc._feat_sigma = np.array(nc._feat_sigma, dtype=float)
    nc._feat_sigma[3] = 1e-12
    assert np.isinf(nc.ood_zmax(q)[0])
    assert np.isfinite(nc.ood_zmax(np.array([[0.1, 0.2, 0.3, 1.0]]))[0])       # sonlu girdi cezalanmaz


def test_131_k2a_olcek_gommesi_opt_in():
    from nihai.ai import neural as N
    if not N.TORCH_AVAILABLE:
        pytest.skip("torch yok")
    import torch
    torch.manual_seed(0)
    m = N._build_torch_model("quant_transformer", ["f0", "f1", "f2"], 42)
    emb = getattr(getattr(m, "tokenizer", None), "scale_type_embed", None)
    if emb is None:
        pytest.skip("token'sız basamak")
    once = emb.weight.detach().clone()
    N._olcek_gommesi_olcekle(m, None)
    assert torch.equal(emb.weight, once)                                        # None = bit-denk
    N._olcek_gommesi_olcekle(m, 0.02)
    assert torch.allclose(emb.weight, once * 0.02)
    with pytest.raises(ValueError):
        N._olcek_gommesi_olcekle(m, float("nan"))


def test_131_k2b_maskeli_kodlama_denge_kaybini_saklar():
    from nihai.ai import neural as N
    kaynak = inspect.getsource(N)
    assert "self._maskeli_aux = (" in kaynak                                    # encode_masked üretir
    assert 'getattr(model, "_maskeli_aux"' in kaynak                           # pretrain eğitim adımı tüketir


def test_131_y1_y2_o2_kaynak_kilitleri():
    from nihai.ai import neural as N
    k = inspect.getsource(N.moe_routing_stats) if hasattr(N, "moe_routing_stats") else inspect.getsource(N)
    assert "members[0]" in k and "INFER_LOCK.acquire()" in k
    assert "enable_wide_path()" in inspect.getsource(N.NeuralCapacity.load)
    assert 'getattr(model, "layerscale_init"' in inspect.getsource(N)


# =========================================================================== karar / portföy (K4, Y9)
def test_131_k4_sonsuz_brier_ve_negatif_lambda(monkeypatch):
    from nihai.ai import decision as D
    for b in (float("-inf"), float("inf"), -0.5, 1.5, float("nan")):
        assert D._source_weight({"x": {"brier": b}}, "x", 0.3) == (0.3, None)
    assert D._source_weight({"x": {"brier": 0.2}}, "x", 0.3)[1] == 0.2
    for raw in ("-10", "inf", "nan"):
        monkeypatch.setenv(D._UTILITY_LAMBDA_ENV, raw)
        assert D._resolve_utility_lambda() == D._UTILITY_LAMBDA_DEFAULT
    monkeypatch.setenv(D._UTILITY_LAMBDA_ENV, "0.5")
    assert D._resolve_utility_lambda() == 0.5


def test_131_k4_bl_nan_guven_mutlak_kesinlik_vermez():
    from nihai.ai.portfolio import _build_bl_views, black_litterman
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    r = black_litterman(cov, np.array([0.5, 0.5]), views=[{"index": 0, "q": 0.5, "confidence": float("nan")}])
    assert r["n_views"] == 0                                                    # eskiden güven 1,0 (Ω=1e-10)
    v = _build_bl_views([{"symbol": "A", "posterior": 0.7, "conformal_interval": [float("nan"), 0.9]}], ["A", "B"])
    assert v and v[0]["confidence"] == 0.5


def test_131_y9_dolar_notr_maks_sharpe_sifir_donmez():
    from nihai.ai.portfolio import max_sharpe_weights
    mu = np.array([0.10, 0.02, -0.04])
    cov = np.diag([0.04, 0.03, 0.05])
    w = max_sharpe_weights(mu, cov, bounds=(np.full(3, -1.0), np.full(3, 1.0)), budget=0.0)
    assert w is not None and abs(float(w.sum())) < 1e-6 and float(np.abs(w).sum()) > 0.1   # eskiden [0,0,0]
    assert w[0] > 0 > w[2]


# =========================================================================== kalibrasyon / araştırma (Y3..Y6, O3)
def test_131_y3_paired_brier_t_gun_kumeli():
    from nihai.ai.learning import paired_brier_t
    rng = np.random.default_rng(3)
    a, b, gun = [], [], []
    for g in range(12):                                                         # 12 gün × 30 EŞZAMANLI sembol
        ortak = rng.normal(0.0, 0.08)                                           # günün ortak şoku (bağımsız değil)
        yy = int(rng.integers(0, 2))                                            # piyasa geneli yön: gün içinde ORTAK
        for _ in range(30):
            a.append((float(np.clip(0.5 + ortak + rng.normal(0, 0.01), 0, 1)), yy))
            b.append((0.5, yy))
            gun.append(g)
    fark, t = paired_brier_t(a, b)
    fark_k, t_k = paired_brier_t(a, b, kumeler=gun)
    assert fark == pytest.approx(fark_k) and t is not None and t_k is not None
    assert abs(t_k) < abs(t) / 2                                                # satır t'si ≈√30 şişiyordu
    assert paired_brier_t(a, b, kumeler=None) == (fark, t)                      # None = bit-denk


def test_131_y5_y6_ece_ve_t_esigi():
    from research.calibrate_forecast import _t_esik
    from research.train_meta import _ece
    assert math.isnan(_ece(np.array([1, 0, 1]), np.array([np.nan, 1.5, -0.5])))   # eskiden "kusursuz" 0,0
    assert _t_esik(5) == pytest.approx(2.132, abs=1e-3) and _t_esik(32) == pytest.approx(1.696, abs=1e-3)
    assert math.isinf(_t_esik(1))


def test_131_o3_tek_kume_tasarim_etkisi_n():
    from nihai.ai.learning import tasarim_etkisi
    assert tasarim_etkisi([1, 0, 1, 1, 0], ["b1"] * 5) == 5.0                  # eskiden 1,0 (sıfır kümeleme)


# =========================================================================== veri (K5, Y7, Y8, Y10, O6..O8)
@pytest.mark.parametrize("cagri", [
    lambda: __import__("nihai.data.insider", fromlist=["x"]).insider_events("../ai_learning_state"),
    lambda: __import__("nihai.data.alpaca_history", fromlist=["x"])._cache_path("AAPL", "/../../evil", "iex"),
    lambda: __import__("nihai.data.event_calendar", fromlist=["x"])._cache_path("../ai_learning_state"),
    lambda: __import__("nihai.data.iv_history", fromlist=["x"])._path("..\\x"),
    lambda: __import__("nihai.data.fred_data", fromlist=["x"]).get("../x", fetch=False),
    lambda: __import__("nihai.data.dolt_options", fromlist=["x"]).bulk_csv("../x", ref="master"),
    lambda: __import__("nihai.data.dolt_options", fromlist=["x"]).bulk_csv("option_chain", ref="a\\..\\b"),
    lambda: __import__("nihai.data.sentiment", fromlist=["x"])._path("AAPL\n"),
])
def test_131_k5_yol_gecisi_reddedilir(cagri):
    with pytest.raises(ValueError):
        cagri()


def test_131_k5_gecerli_semboller_kabul():
    from nihai.data import alpaca_history as AH
    from nihai.data import event_calendar as EC
    from nihai.data import iv_history as IVH
    from nihai.data.yol_guvenligi import guvenli_sembol
    assert AH._cache_path("BTC/USD", "1h").parent == AH._cache_path("AAPL", "1h").parent
    assert AH._cache_path("BRK.B", "1d").name and EC._cache_path("brk.b").name and IVH._path("AAPL").name
    for kotu in ("..", ".", "A/../B", "AAPL\n", "", "x" * 40):
        with pytest.raises(ValueError):
            guvenli_sembol(kotu)


def test_131_k5_insider_ttl(tmp_path, monkeypatch):
    from nihai.data import insider as INS
    kaynak = inspect.getsource(INS)
    assert "INSIDER_CACHE_TTL_DAYS" in kaynak and "INSIDER_NEG_TTL_HOURS" in kaynak
    assert "_get_hata_sayaci" in kaynak


def test_131_y7_alpaca_tz_farkinda_uc_utc_ye_cevrilir():
    from datetime import timedelta, timezone

    from nihai.data.alpaca_history import _clamp_end
    et = timezone(timedelta(hours=-4))
    uc = _clamp_end(datetime(2020, 6, 1, 9, 30, tzinfo=et))
    assert uc.tzinfo is not None and uc.hour == 13                              # eskiden duvar saati 09:30 UTC


def test_131_y8_iv_gecmisi_nan_yazmaz(tmp_path, monkeypatch):
    from nihai.data import iv_history as IVH
    monkeypatch.setattr(IVH, "IV_HIST_DIR", tmp_path)
    IVH.append_iv_today("AAPL", float("nan"))
    assert not (tmp_path / "AAPL.csv").exists()


def test_131_o1_har_log_jensen_h1_bit_denk():
    from nihai.ai.microstructure import har_rv_forecast
    model = {"coef": [0.4, 0.3, 0.2], "intercept": -0.5, "log_target": True, "resid_std": 0.4}
    rv = np.exp(np.random.default_rng(1).normal(-4, 0.3, 60))
    h1 = har_rv_forecast(model, rv, 1)
    h5 = har_rv_forecast(model, rv, 5)
    model0 = {**model, "resid_std": None}
    assert h1 == pytest.approx(har_rv_forecast(model0, rv, 1) * math.exp(0.5 * 0.4 ** 2))
    ham5 = har_rv_forecast(model0, rv, 5)
    assert h5 / ham5 > math.exp(0.5 * 0.4 ** 2) + 1e-6                          # Σψ² > 1 → yarı-varyans büyür


def test_131_o4_neutralize_sabit_kolon():
    from nihai.ai.ml_hygiene import neutralize
    rng = np.random.default_rng(0)
    E = rng.normal(size=(100, 1))
    F = np.column_stack([np.ones(100), E[:, 0] * 2 + rng.normal(size=100)])
    r = neutralize(F, E)
    assert r is not None
    acik = [v for kk, v in r.items() if kk not in ("neutral", "beta", "proportion")]
    assert all(not (isinstance(v, float) and v == 1.0) for v in acik)          # sabit kolon "tamamı açıklandı" saymaz


def test_131_o5_oi_sifir_en_ustte():
    from nihai.ai.option_flow import unusual_activity
    calls = {"strike": [100.0, 105.0], "volume": [500.0, 900.0], "oi": [0.0, 100.0]}
    r = unusual_activity(calls, None)
    assert r is not None and r["rows"][0]["strike"] == 100.0 and r["rows"][0]["vol_oi"] is None


def test_131_o6_fundamentals_gecersiz_mcap_ve_bos_sozluk():
    from nihai.ai.fundamentals import _gecerli_mcap, rd_intensity, shareholder_yield
    assert _gecerli_mcap(-5.0) is None and _gecerli_mcap(float("inf")) is None and _gecerli_mcap(10.0) == 10.0
    assert shareholder_yield({}, market_cap=1e9)["getiri"] is None             # eskiden 0,0 uyduruluyordu
    assert rd_intensity({"arge": 10.0}, yil=0)["yillik_itfa_vekili"] is None   # eskiden ZeroDivisionError


def test_131_o7_ftrl_nan_alpha_reddi():
    from nihai.ai.online import FTRLProximal
    with pytest.raises(ValueError):
        FTRLProximal(n_features=3, alpha=float("nan"))
