"""Tur-132 (B) — Gemini 5. denetimi: web uçları (K1 DoS, Y13–Y15, M18/M21/M22), veri yolları (K2, Y23, Y26, Y27),
istatistik (Y16–Y18, L2, M9), araştırma motorları (K7, Y19–Y22, M7) ve küçük modüller (M2/M5/M8/M10/M11/M16/M17/
M19/M20, Y24/Y25).

Testler düzeltme SONRASI davranışı kilitler; öbür savunma katmanı casus / AssertionError atan sahte ile atlatılır.
Ağ yok (her dış çağrı yamalı); dosya yan etkileri tmp_path altında.
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd
import pytest


def _istek(yol: str):
    url = type("U", (), {"path": yol})()
    return type("R", (), {"method": "GET", "url": url, "query_params": {}})()


# =========================================================================== K1 — kimliksiz GET hesap sınırları
def _panel(n: int = 1500, k: int = 5) -> dict:
    rng = np.random.default_rng(0)
    return {"rets": rng.normal(0.0, 0.01, (n, k)), "names": [f"S{i}" for i in range(k)],
            "dates": [str(i) for i in range(n + 1)], "missing": []}


def test_132_k1_tda_pencere_kmax_ve_butce(monkeypatch):
    from nihai.ai import tda as td
    from nihai.web import api_quant as aq
    monkeypatch.setattr(aq, "_symbol_panel", lambda *a, **k: (_panel(), None))
    gorulen: dict = {}

    def casus(rets, *, window, step, k_max, standardize):
        gorulen.update(window=window, step=step, k_max=k_max)
    monkeypatch.setattr(td, "sliding_window_tda", casus)
    monkeypatch.setattr(td, "rips_persistence", lambda x: None)
    out = aq.quant_tda(window=200, step=1, k_max=1_000_000)
    assert out["ok"] and gorulen["window"] == 100 and gorulen["k_max"] == 10      # eskiden 200 / 1e6 (16 GB)
    n_pencere = (1500 - 100) // gorulen["step"] + 1
    assert n_pencere * 0.05 * (100 / 50) ** 3.5 <= aq._TDA_BUTCE_SN + 1.0


def test_132_k1_y15_dcc_ufku_sinirli_ve_r_ileri_3b(monkeypatch):
    from nihai.ai import econometrics as ec
    from nihai.web import api_quant as aq
    monkeypatch.setattr(aq, "_symbol_panel", lambda *a, **k: (
        {"rets": np.zeros((300, 2)), "names": ["A", "B"], "dates": [str(i) for i in range(300)]}, None))
    monkeypatch.setattr(ec, "dcc_garch_fit", lambda r: {"corr_path": np.full((5, 1), 0.3), "R_last": np.eye(2),
                                                        "pairs": [(0, 1)], "a": 0.05, "b": 0.9, "n": 300, "N": 2})
    gorulen: dict = {}

    def ileri(fit, h):
        gorulen["h"] = h
        return {"R": np.stack([np.array([[1.0, 0.4], [0.4, 1.0]])] * h)}
    monkeypatch.setattr(ec, "dcc_forecast", ileri)
    monkeypatch.setattr(aq, "_ohlc", lambda *a, **k: None)
    out = aq.quant_econometrics(symbols="A,B", horizon=10_000_000)
    assert gorulen["h"] == 60 and out["horizon"] == 60                           # eskiden (1e7, N, N) ayırıyordu
    R = out["dcc"]["R_ileri"]
    assert len(R) == 60 and R[0] == [[1.0, 0.4], [0.4, 1.0]]                      # eskiden [[None, None], ...]


def test_132_k1_var_geritest_alt_sinir_ve_tek_agir_hesap(monkeypatch):
    from nihai.web import api_quant as aq
    assert aq.quant_var_geritest(yeniden=1)["ok"] is False                        # eskiden 2.270 uyum / 22 sn
    rng = np.random.default_rng(1)
    kapanis = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 900)))
    monkeypatch.setattr(aq, "_ohlc", lambda *a, **k: {"close": kapanis, "dates": [str(i) for i in range(900)]})
    monkeypatch.setattr(aq, "_geritest_onbellek", lambda *a: pytest.fail("kilit tutulurken ağır hesap koştu"))
    assert aq._AGIR_HESAP_KILIDI.acquire(blocking=False)
    try:
        out = aq.quant_var_geritest(pencere=250, yeniden=21)
    finally:
        aq._AGIR_HESAP_KILIDI.release()
    assert out["ok"] is False and out.get("mesgul") is True


def test_132_k1_y13_agir_ve_yan_etkili_getler_token_arkasinda():
    from nihai.web import web_dashboard as wd
    for yol in ("/api/quant/curve", "/api/intel/symbol", "/api/quant/var_geritest", "/api/quant/tda",
                "/api/quant/econometrics"):
        assert wd._get_yan_etkili(_istek(yol)) is True, yol
    assert wd._get_yan_etkili(_istek("/api/status")) is False


# =========================================================================== Y14 / M22 — HTTP 500 ve NaN girdi
def test_132_y14_m22_gecersiz_parametreler_500_degil_ok_false(monkeypatch):
    from nihai.web import api_quant as aq
    monkeypatch.setattr(aq, "_ohlc", lambda *a, **k: {"close": np.linspace(100, 110, 200),
                                                      "dates": [str(i) for i in range(200)]})
    assert aq.quant_mc(seed=-1)["ok"] is False                                    # eskiden ValueError
    assert aq.quant_options(s=float("nan"))["ok"] is False                        # eskiden {"ok": true} + null
    assert aq.quant_kelly(win_loss=float("nan"))["ok"] is False
    rng = np.random.default_rng(10)
    gun = pd.bdate_range("2024-01-01", periods=260)
    panel = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (260, 3)), axis=0)), index=gun, columns=list("ABC"))
    monkeypatch.setattr(aq, "_symbol_panel", lambda *a, **k: (
        {"panel": panel, "names": list("ABC"), "missing": [], "rets": np.diff(np.log(panel.to_numpy()), axis=0),
         "ppy": 252}, None))
    for ad, deger in (("max_weight", float("nan")), ("kelly_fraction", float("nan")), ("target_vol", float("inf"))):
        out = aq.quant_portfolio(symbols="A,B,C", **{ad: deger})
        assert out["ok"] is False and ad in out["reason"]                          # eskiden stress NaN → HTTP 500


def test_132_y14_smile_faiz_tasmasi(monkeypatch):
    from nihai.web import api_quant as aq
    calls = pd.DataFrame({"strike": [90.0, 95, 100, 105, 110], "impliedVolatility": [0.3] * 5,
                          "bid": [11.0, 6.5, 3.0, 1.0, 0.3], "ask": [11.2, 6.7, 3.2, 1.2, 0.4]})

    class _Prov:
        def get_option_chain(self, sym, expiry):
            return {"calls": calls, "puts": calls, "underlying_price": 100.0, "expiry": "2099-01-15",
                    "all_expiries": ["2099-01-15"]}
    monkeypatch.setattr(aq, "_provider", lambda: _Prov())
    out = aq.quant_smile(symbol="AAA", expiry="2099-01-15", r=10_000.0, term=False)
    assert out["ok"] is False                                                     # eskiden OverflowError (HTTP 500)


def test_132_y14_drift_dev_pencere_tasmaz(monkeypatch, tmp_path):
    from nihai.ai import drift_monitor as dm
    from nihai.web import api_quant as aq
    (tmp_path / "live_features_log.csv").write_text("x\n1\n", encoding="utf-8")
    monkeypatch.setattr("nihai.config.DATA_DIR", tmp_path)
    ham = pd.DataFrame({"bar_ts": pd.date_range("2026-11-01", periods=50, freq="h"), "quality_score": 1.0,
                        "symbol": "A", "f1": np.arange(50.0)})
    monkeypatch.setattr(dm, "load_live_features", lambda *a, **k: ham)
    try:
        aq.quant_drift(cur_gun=10**9, ref_gun=10**9)
    except pd.errors.OutOfBoundsTimedelta:
        pytest.fail("Timedelta taşması yakalanmadı (HTTP 500)")
    except Exception:  # noqa: BLE001 — sentetik log eksik kolon taşıyabilir; ölçülen yalnız taşma
        pass


def test_132_y14_opsiyon_zinciri_nan_satiri_tabloyu_silmez(monkeypatch):
    from nihai.web import api_extra as ae
    calls = pd.DataFrame({"strike": [95.0, 100.0, 105.0], "bid": [6.0, float("nan"), 1.0],
                          "ask": [6.2, 3.1, 1.2], "lastPrice": [6.1, 3.0, float("nan")],
                          "openInterest": [10, float("nan"), 5], "volume": [float("nan"), 3, 2],
                          "impliedVolatility": [0.3, float("nan"), 0.25]})

    class _Prov:
        def get_option_chain(self, sym, expiry):
            return {"calls": calls, "puts": calls, "underlying_price": 100.0, "expiry": "2099-01-15",
                    "all_expiries": ["2099-01-15"]}
    monkeypatch.setattr(ae, "_provider", lambda: _Prov())
    asil_safe = ae._safe
    # Ölçülen yalnız satır tablosu; ağa çıkan yan bloklar (IV rank, temettü, kontrat seçimi) devre dışı.
    monkeypatch.setattr(ae, "_safe", lambda fn, *a, **k: asil_safe(fn, *a, **k)
                        if getattr(fn, "__name__", "") == "_rows" else None)
    out = ae.options_chain("AAA", expiry="2099-01-15")
    assert isinstance(out["calls"], list) and len(out["calls"]) == 3              # eskiden {'ok': False, ValueError}
    json.dumps(out["calls"], allow_nan=False)                                    # eskiden HTTP 500 (nan)


def test_132_m21_et_gunu_yardimcilari(monkeypatch):
    import nihai.data.market_calendar as mc
    from nihai.web import api_extra as ae
    from nihai.web import api_quant as aq
    monkeypatch.setattr(mc, "now_et_naive", lambda: pd.Timestamp("2026-12-03 18:30").to_pydatetime())
    assert aq._bugun_et() == date(2026, 12, 3) and ae._bugun_et() == date(2026, 12, 3)


# =========================================================================== K2 — yol geçişi / SQL
def test_132_k2_arsiv_gunu_yol_gecisi(tmp_path):
    from nihai.data import option_archive as oa
    with pytest.raises(ValueError):
        oa.read_day("/../../secret", out_dir=tmp_path)                            # eskiden out_dir dışını okuyordu
    assert oa.read_day("2000-01-01", out_dir=tmp_path) == []


def test_132_k2_dolt_sql_ve_ref(monkeypatch):
    from nihai.data import dolt_options as do
    monkeypatch.setattr(do, "query", lambda *a, **k: pytest.fail("enjekte SQL sunucuya gitti"))
    with pytest.raises(ValueError):
        do.volatility_history("AAPL", start="2025-01-01' OR '1'='1")
    with pytest.raises(ValueError):
        do.volatility_history("AAPL", as_of="HEAD' UNION SELECT 1--")
    with pytest.raises(ValueError):
        do.option_chain("AAPL", date="2025-01-02' --")
    assert do._as_of("t", "HEAD~50") == "t AS OF 'HEAD~50'"
    monkeypatch.setattr(do.requests, "get", lambda *a, **k: pytest.fail("kötü ref ile indirme denendi"))
    with pytest.raises(ValueError):
        do.bulk_csv("volatility_history", ref="x/../../../attacker/evil_repo/main", force=True)


def test_132_k2_llm_olay_onbellegi_satir_sonu():
    from nihai.data import llm_event as le
    with pytest.raises(ValueError):
        le._cache_path("AAPL\n")                                                  # eskiden `AAPL\n.json`
    assert le._cache_path("brk.b").name == "BRK.B.json"


# =========================================================================== Y23 / Y26 / Y27 — veri yolları
def test_132_y23_bos_yukleyici_basarili_sayilmaz(monkeypatch, tmp_path):
    from nihai.data import cboe_data
    from nihai.data import onbellek_tazele as ot
    monkeypatch.setattr(cboe_data, "term_structure", lambda **k: pd.DataFrame())
    assert ot._cboe()["ok"] is False
    kayit = ot.tazele({"cboe": ot._cboe}, yol=tmp_path / "durum.json")
    assert kayit["son_basarili"] is None                                         # eskiden ok=True → 6 gün atlama


def test_132_y26_bozuk_zip_cokmez_ve_sirasiz_hac(monkeypatch, tmp_path):
    from nihai.data import factors as fa
    monkeypatch.setattr(fa, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(fa, "_indir", lambda dosya: b"<html>hata sayfasi</html>")
    assert fa.french_factors("ff5_daily", fetch=True).empty                       # eskiden BadZipFile
    rng = np.random.default_rng(2)
    gun = pd.bdate_range("2020-01-01", periods=300)
    f = pd.DataFrame({"mkt_rf": rng.normal(0, 0.01, 300), "rf": 0.0}, index=gun)
    r = pd.Series(0.0002 + 0.9 * f["mkt_rf"].to_numpy() + rng.normal(0, 0.003, 300), index=gun)
    sirali = fa.factor_attribution(r, factors=f)
    karisik = fa.factor_attribution(r.iloc[rng.permutation(300)], factors=f)
    assert karisik["alpha_t"] == pytest.approx(sirali["alpha_t"])                 # eskiden −1,91 ↔ −3,27
    cift = pd.concat([r, pd.Series(0.0, index=r.index[:5])])                       # aynı güne ikinci (sıfır) getiri
    assert fa.factor_attribution(cift, factors=f)["alpha_t"] == pytest.approx(sirali["alpha_t"])  # bileşik = aynı gün


def test_132_y27_read_bulk_kucuk_harf_ve_eksik_suzme_kolonu(tmp_path):
    from nihai.data import dolt_options as do
    yol = tmp_path / "volatility_history__main.csv"
    pd.DataFrame({"date": ["2025-01-02"] * 3, "act_symbol": ["AAPL", "aapl", "MSFT"],
                  "iv_current": [0.2, 0.21, 0.3]}).to_csv(yol, index=False)
    csv_yolu = do.read_bulk(yol, symbols=["AAPL"], build_cache=False)
    yan = do.read_bulk(yol, symbols=["AAPL"], build_cache=True)                   # parquet yan dosyası
    assert len(csv_yolu) == len(yan) == 2                                         # eskiden yan dosyada 1
    dar = do.read_bulk(yol, cols=["iv_current"], symbols=["AAPL"], build_cache=False)
    assert list(dar.columns) == ["iv_current"] and len(dar) == 2                  # eskiden sessiz boş


# =========================================================================== Y16 / M2 / M5 — matematik
def test_132_y16_carr_madan_yuksek_alfa_tutarlilik_kapisi():
    from nihai.ai.advanced_math import carr_madan_fft_price as cm
    hp = {"kappa": 2.0, "theta": 0.04, "sigma": 1e-4, "rho": 0.0, "v0": 0.04}
    ks = [10.0, 20.0, 50.0, 100.0, 150.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert cm(100.0, ks, 0.05, 1.0, hp, alpha=9.0) is None                    # eskiden K=10'da +9,51
        dusuk, orta = cm(100.0, ks, 0.05, 1.0, hp, alpha=1.5), cm(100.0, ks, 0.05, 1.0, hp, alpha=4.0)
    assert dusuk is not None and orta is not None and np.max(np.abs(orta - dusuk)) < 1e-3 * 100


def test_132_m2_har_patlayan_model_none():
    from nihai.ai.microstructure import har_rv_forecast
    model = {"coef": [0.5, 0.3, 0.3], "intercept": 1.0, "log_target": True, "resid_std": 1.0}
    assert har_rv_forecast(model, np.ones(30), horizon=200) is None               # eskiden OverflowError


def test_132_m5_hawkes_yedegi_uyarisiz_nan():
    from nihai.ai.advanced_math import _hawkes_a_py
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _hawkes_a_py(np.array([1000.0, 0.0, 1000.0]), 1.0)
    assert out[1] == math.inf and math.isnan(out[2])                              # C çekirdeğiyle aynı IEEE sonucu


# =========================================================================== Y17 / Y18 / L2 / M9 — istatistik
def test_132_y17_brier_farki_ile_t_ayni_isaret():
    from nihai.ai import learning as L
    a, b, k = [], [], []
    for g in range(15):
        a.append((0.6, 1))
        b.append((0.5, 1))
        k.append(f"g{g}")
    for _ in range(25):
        a.append((0.95, 0))
        b.append((0.5, 0))
        k.append("yogun")
    fark, t = L.paired_brier_t(a, b, kumeler=k)
    assert fark > 0 and t is not None and t > 0                                   # eskiden fark +0,23, t −4,07


def test_132_y18_prequential_negatif_isinma_ve_bar_siniri(monkeypatch):
    from nihai.ai import adaptive_calibration as ac
    from nihai.ai import calibration_loop
    rng = np.random.default_rng(4)
    gun = pd.date_range("2026-07-01 14:00", periods=30, freq="D")
    uclu = [(g.to_pydatetime(), float(rng.uniform(0.3, 0.7)), int(rng.integers(0, 2))) for g in gun
            for _ in range(10)]                                                    # her bar 10 eşzamanlı sembol
    monkeypatch.setattr(calibration_loop, "_load_pairs", lambda *a, **k: list(uclu))
    with pytest.raises(ValueError):
        ac.prequential_eval("pwin", warmup=-20)                                   # eskiden tüm gelecek geçmişte
    tarih_sinirlari = {10 * i for i in range(31)}
    gorulen: list[int] = []
    asil = ac._fit_window

    def casus(history, window, method):
        gorulen.append(len(history))
        return asil(history, window, method)
    monkeypatch.setattr(ac, "_fit_window", casus)
    kumeli: list = []
    asil_t = ac._paired_brier_t

    def casus_t(a, b, kumeler=None):
        kumeli.append(kumeler)
        return asil_t(a, b, kumeler=kumeler)
    monkeypatch.setattr(ac, "_paired_brier_t", casus_t)
    ac.prequential_eval("pwin", warmup=25, refit_every=7, window=None, min_eval=10)
    assert gorulen and all(n in tarih_sinirlari for n in gorulen)                 # aynı bar iki tarafa bölünmez
    assert kumeli and kumeli[0] is not None and len(set(kumeli[0])) < len(kumeli[0])


def test_132_l2_fuzyon_kumeli_t(monkeypatch):
    from nihai.ai import learning as L
    gorulen: list = []
    asil = L.paired_brier_t

    def casus(a, b, kumeler=None):
        gorulen.append(kumeler)
        return asil(a, b, kumeler=kumeler)
    monkeypatch.setattr(L, "paired_brier_t", casus)
    rng = np.random.default_rng(5)
    n = 300
    L.source_fusion(list(rng.uniform(0.3, 0.7, n)), list(rng.uniform(0.3, 0.7, n)),
                    [int(x) for x in rng.integers(0, 2, n)], kumeler=[f"g{i // 30}" for i in range(n)])
    assert gorulen and gorulen[0] is not None


def test_132_m9_drift_sirasiz_girdide_isaret_donmez():
    from nihai.ai import learning as L
    gunler = [f"2026-08-{d:02d}" for d in range(1, 21)]
    hits = [1.0] * 10 + [0.0] * 10                                                 # %100 → %0 çöküş
    duz = L.drift_testi_seans(hits, gunler)
    ters = L.drift_testi_seans(hits[::-1], gunler[::-1])
    assert duz["fark"] == ters["fark"] == -1.0                                     # eskiden ters sırada +1


# =========================================================================== K7 / Y19–Y22 / M7 — araştırma
def test_132_k7_vrp_vix_ozellikleri_de_gecikir(monkeypatch, tmp_path):
    from research.edge_lab import build_vrp_dataset as V
    gun = pd.bdate_range("2021-01-01", periods=40)
    px = pd.DataFrame({"symbol": "AAA", "date": gun, "rv_fwd": 0.1})
    monkeypatch.setattr(V, "_load_prices", lambda h: px)
    monkeypatch.setattr(V, "_load_vol", lambda syms: pd.DataFrame({"symbol": ["AAA"], "date": [gun[0]]}))
    monkeypatch.setattr(V, "_to_price_calendar", lambda vol, p: vol)
    ozellik = pd.DataFrame({"symbol": "AAA", "date": gun, "iv_current": 0.2,
                            **{c: 0.1 for c in V.FEATURE_COLS[:8]}})
    monkeypatch.setattr(V, "_add_features", lambda vol, m: ozellik.copy())
    vix = pd.DataFrame({"date": gun, "f_vix": np.arange(40) / 100.0, "f_vix_ts": 0.0})
    monkeypatch.setattr(V, "_load_vix", lambda: vix.copy())
    out = V.build(horizon=21, cost_volpts=1.0, feature_lag=1, min_rank_obs=0, non_overlap=False,
                  out_csv=str(tmp_path / "o.csv"))
    satir = out.set_index("ts")
    assert satir.loc[gun[10], "f_vix"] == pytest.approx(9 / 100.0)                # eskiden t'nin VIX'i (0,10)


def test_132_m7_mdd_baslangic_sermayesini_icerir():
    from research import coklu_piyasa as C
    from research import noral_282m_backtest as N
    from research import tur121_quant_portfoy as T
    r = np.array([-0.5] + [0.0] * 30)
    assert C.seri_metrik(r, 252)["mdd_pct"] == pytest.approx(50.0)                # eskiden %0
    assert N.seri_ozet(r * 100)["mdd_pct"] == pytest.approx(-50.0)
    seri = pd.Series(np.r_[-0.5, np.random.default_rng(6).normal(0, 0.05, 60)])
    assert T.olcekli_mdd(seri, 5.0) == pytest.approx(100.0)                        # özkaynak 0'da durur (eskiden >%100)


def test_132_y20_nfci_yayin_gecikmesi(monkeypatch):
    from research.edge_lab import build_babmacro_dataset as B
    cumalar = pd.date_range("2024-05-03", periods=8, freq="W-FRI")
    gunluk = pd.bdate_range("2024-05-01", "2024-06-30")
    ham = pd.DataFrame({"NFCI": pd.Series(np.arange(8, dtype=float), index=cumalar),
                        "T10Y2Y": pd.Series(0.5, index=gunluk)})
    monkeypatch.setattr(B.fred_data, "get_all", lambda *a, **k: ham)
    d = B.makro_gunluk(gunluk, "2024-01-01")
    pazartesi = cumalar[3] + pd.Timedelta(days=3)
    assert d.loc[pazartesi, "NFCI"] == 2.0                                        # eskiden 3,0 (Cuma, yayımlanmadan)
    assert d.loc[cumalar[3] + pd.Timedelta(days=5), "NFCI"] == 3.0                 # Çarşamba yayımlandı


def test_132_y21_forward_harness_nan_olasilik_auc_sisirmez():
    from research import forward_harness as fh
    satir = [{"p": "0.9", "hit": "0"}] * 15 + [{"p": "nan", "hit": "1"}] * 15 + \
        [{"p": "0.2", "hit": "1"}] * 15 + [{"p": "0.8", "hit": "1"}] * 15
    y, p = fh._col(satir, "p")
    assert np.all(np.isfinite(p)) and len(p) == 45                                 # NaN satırı düşer
    assert fh._auc(np.array([1.0, 0.0, 1.0]), np.array([np.nan, 0.9, 0.2])) == 0.0  # eskiden 1,0'a şişerdi


def test_132_y22_purged_gate_tek_foldla_dayanikli_olmaz(monkeypatch):
    from nihai.signals.meta_features import FEATURE_NAMES
    from research import live_retrain as LR
    n = 400
    rng = np.random.default_rng(7)
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    y = (X[:, 0] > 0).astype(float)
    pnl = np.where(y > 0, 1.0, -1.0)

    class _Model:
        def predict_proba(self, Xt):
            return np.full(len(Xt), 0.5)                                           # eşiği hiçbir fold geçmez...
    sayac = {"i": 0}

    def _kur(kind, Xtr, ytr, l2=None):
        sayac["i"] += 1

        class _M(_Model):
            def predict_proba(self, Xt, _ilk=sayac["i"] == 1):
                if _ilk:                                                           # ...yalnız ilk fold geçer
                    return np.where(Xt[:, 0] > 0, 0.99, 0.0)                       # ve yalnız kazananları tutar
                return np.full(len(Xt), 0.1)
        return _M()
    monkeypatch.setattr(LR, "_build_model", _kur)
    monkeypatch.setattr(LR, "null_auc_baseline", lambda *a, **k: None)
    monkeypatch.setattr(LR, "_auc", lambda yy, pp: 0.8)
    df = pd.DataFrame(X, columns=list(FEATURE_NAMES)).assign(
        label=y, pnl=pnl, entry_time=pd.date_range("2026-01-01", periods=n, freq="h"))
    out = LR._purged_gate(df, "logistic", thr=0.85, folds=5)
    assert out["n_folds"] == 1 and out["pos_folds"] == 1
    assert out["durable"] is False                                                # eskiden 1/5 fold'la True


# =========================================================================== Y24 / Y25 — rejim ve özellikler
def _bench(n: int = 260) -> pd.DataFrame:
    return pd.DataFrame({"close": np.linspace(100.0, 200.0, n)}, index=pd.bdate_range("2024-01-01", periods=n))


def test_132_y24_rejim_canli_backtest_paritesi():
    from nihai.config import CONFIG
    from nihai.signals.market_regime import compute_regime, regime_multiplier_series
    sifir = _bench()
    sifir.iloc[-1 - CONFIG.regime.recent_return_bars, 0] = 0.0
    nan = _bench()
    nan.iloc[100, 0] = np.nan
    for df in (sifir, nan, _bench(CONFIG.regime.sma_long)):
        assert regime_multiplier_series(df).iloc[-1] == pytest.approx(compute_regime(df).multiplier)


def test_132_y24_sirasiz_beta():
    from nihai.signals.market_regime import beta_vs_benchmark
    rng = np.random.default_rng(8)
    gun = pd.bdate_range("2025-01-01", periods=120)
    b = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 120))), index=gun)
    a = pd.Series(100 * np.exp(np.cumsum(2 * np.diff(np.log(np.r_[100, b.to_numpy()])) +
                                         rng.normal(0, 0.002, 120))), index=gun)
    assert beta_vs_benchmark(a.iloc[::-1], b) == pytest.approx(beta_vs_benchmark(a, b))


def test_132_y25_sifir_kapanis_ve_sonsuz_ozellik():
    from nihai.signals.meta_features import FEATURE_NAMES, ensure_feature_columns, extract_features
    from nihai.signals.strategy import Signal, SignalAction
    c = np.linspace(100.0, 110.0, 60)
    c[-6] = 0.0
    df = pd.DataFrame({"open": c, "high": c + 1, "low": np.maximum(c - 1, 0), "close": c, "volume": 1e6},
                      index=pd.bdate_range("2025-01-01", periods=60))
    feats = extract_features(df, Signal(SignalAction.LONG, "A", 110.0, 105.0, 120.0, ["T"], 2.0, 2.0))
    assert feats["ret_5"] == 0.0                                                   # eskiden ZeroDivisionError
    tablo, _ = ensure_feature_columns(pd.DataFrame({FEATURE_NAMES[0]: [1.0, np.inf, -np.inf]}))
    assert np.isfinite(tablo[FEATURE_NAMES[0]].to_numpy()).all()


# =========================================================================== M8 / M10 / M11 / M16
def test_132_m8_hacim_profili_hassasiyet_ve_duzensiz_girdi():
    from nihai.ai import volume_profile as vp
    rng = np.random.default_rng(0)
    c = 1e5 + rng.normal(0, 1e-4, 200)
    r = vp.anchored_vwap(c + 1e-5, c - 1e-5, c, np.ones(200))
    tp = ((c + 1e-5) + (c - 1e-5) + c) / 3
    assert r["sigma"][-1] == pytest.approx(tp.std(), rel=1e-3)                    # eskiden 73× yanlış
    assert vp.tpo_profile([[1, 2], [1]], [[0, 1], [0]]) is None                   # eskiden ValueError
    assert vp.cumulative_volume_delta(np.array([[1.0, 2, 3, 2, 4]]), np.ones((1, 5))) is not None


def test_132_m10_sandbox_stdout_kacirmaz():
    from nihai.ai import lab
    once = sys.stdout
    r = lab.run_sandbox("print('merhaba'); result = 7", timeout_s=5)
    assert r["ok"] and "merhaba" in r["output"] and r["result"] == 7
    lab.run_sandbox("while True:\n    x = 1", timeout_s=0.05)
    assert sys.stdout is once and not isinstance(sys.stdout, io.StringIO)          # eskiden StringIO kalıyordu


def test_132_m10_olay_etudu_nan_pencere_atlanir():
    from nihai.ai import lab
    rng = np.random.default_rng(9)
    kapanis = list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200))))
    kapanis[120] = float("nan")
    r = lab._run_olay_etudu(kapanis, [60, 121], 5, 5)
    assert r["n_events"] == 1 and math.isfinite(r["car_mean"])                    # eskiden car_mean = nan


def test_132_m11_bellek_limit_sifir_ve_kirpma_hatasi(monkeypatch, tmp_path):
    from nihai.ai import memory
    monkeypatch.setattr(memory, "MEM_FILE", tmp_path / "m.jsonl")
    for i in range(3):
        memory.append("t", {"i": i})
    assert memory.recent(limit=0) == [] and len(memory.recent(limit=2)) == 2      # eskiden limit=0 → hepsi
    monkeypatch.setattr(memory, "MAX_BYTES", 1)
    monkeypatch.setattr(memory, "KEEP_LINES", 1)

    def kilit(*a, **k):
        raise PermissionError("OneDrive kilidi")
    monkeypatch.setattr(memory, "atomic_write_text", kilit)
    memory.append("t", {"i": 99})                                                 # eskiden PermissionError


def test_132_m16_sonsuz_kapanis_sahte_skor_uretmez():
    from nihai.signals.breadth import rel_return
    from nihai.signals.setup_score import _pct_return
    assert rel_return([np.inf] + [100.0] * 20, window=20) is None or \
        rel_return([np.inf] + [100.0] * 20, window=20) == pytest.approx(0.0)       # eskiden −1,0 (sahte −%100)
    assert rel_return([100.0, 110.0, 120.0], window=0) is None
    assert _pct_return(pd.Series([np.inf, 100.0, 101.0]), 2) is None


# =========================================================================== M17 / M19 / M20
def test_132_m17_replay_1m_once_yuklenir(monkeypatch):
    from nihai.data import alpaca_history
    from nihai.execution import replay
    sira: list[str] = []
    monkeypatch.setattr(alpaca_history, "get_history",
                        lambda sym, iv, **k: sira.append(iv) or pd.DataFrame())
    replay.load_history(["AAPL"], "2026-09-11", "2026-09-11", ("1h", "1m"))
    assert sira[0] == "1m"                                                         # eskiden ham uzatılmış 1h önce


def test_132_m19_dosya_silinince_strateji_eski_degerine_doner(monkeypatch, tmp_path):
    from nihai import config
    from nihai import runtime_strategy as rs
    monkeypatch.setattr(rs, "PATH", tmp_path / "runtime_strategy.json")
    monkeypatch.setattr(rs, "_stamp", None)
    monkeypatch.setattr(rs, "_overrides", {})
    monkeypatch.setattr(rs, "_ilk", None)
    eski = (config.CONFIG.strategy, config.CONFLUENCE_MIN_VOTES)
    try:
        stop0 = config.CONFIG.strategy.trend_stop_atr
        rs.save({"strategy": config.ACTIVE_STRATEGY, "min_votes": 3, "stop_atr": 9.5, "target_atr": 30.0})
        rs.apply()
        assert config.CONFIG.strategy.trend_stop_atr == 9.5
        rs.PATH.unlink()
        rs.apply()
        assert config.CONFIG.strategy.trend_stop_atr == stop0                     # eskiden 9,5'te takılı
    finally:
        object.__setattr__(config.CONFIG, "strategy", eski[0])
        config.CONFLUENCE_MIN_VOTES = eski[1]
    with pytest.raises(ValueError):
        rs.validate(["strategy", "min_votes", "stop_atr", "target_atr"])           # eskiden TypeError


def test_132_m20_bos_defter_bos_cerceve(tmp_path):
    from nihai.web import tearsheet as ts
    yol = tmp_path / "trades.csv"
    yol.write_bytes(b"")
    assert ts._load_closed_trades(yol).empty                                      # eskiden EmptyDataError


# =========================================================================== D1 — defter düzeltmesi kalan satırları korur
def test_132_d1_son_bar_duzelt_silinmeyen_satirlari_bayt_bayt_korur(tmp_path, monkeypatch):
    """Canlı defterde ölçüldü: varsayılan `read_csv` 17 haneli getirileri tam geri döndürmüyordu → `--uygula` iki satırı
    silerken kalan 25 satırın 23'ünü ≤ 1e-16 kaydırıyordu. Yeniden yazım, silinen satırlar dışında BAYT-EŞ olmalı."""
    from research import ileri_quant_portfoy as IQ
    monkeypatch.setattr(IQ, "KOK", tmp_path)
    monkeypatch.setattr(IQ, "DEFTER", tmp_path / "defter.csv")
    monkeypatch.setattr(IQ, "DUZELTME", tmp_path / "duzeltmeler.jsonl")
    kalan = [b"tarih,kol,getiri",
             b"2026-11-20,q0,-0.0035736388613405445", b"2026-11-20,tw_ewmac,-0.012270811743607335",
             b"2026-11-20,tw_kirilim,-0.014569778003641232", b"2026-11-23,tw_ewmac,0.005789900532004566",
             b"2026-11-23,tw_donus,0.03234533979095988"]
    ham = kalan[:5] + [b"2026-11-23,q0,0.0"] + kalan[5:]
    ss = os.linesep.encode()                                                    # to_csv'nin satır sonu
    IQ.DEFTER.write_bytes(ss.join(ham) + ss)
    varsayilan = pd.read_csv(IQ.DEFTER)
    assert (varsayilan.getiri.to_numpy() != [float(s.split(b",")[2]) for s in ham[1:]]).any()   # kurgu kusuru üretir
    assert IQ.son_bar_duzelt(uygula=True) == [{"tarih": "2026-11-23", "kol": "q0", "getiri": 0.0}]
    assert IQ.DEFTER.read_bytes() == ss.join(kalan) + ss
