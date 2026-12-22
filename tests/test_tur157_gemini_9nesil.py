"""Tur-157 — Gemini'nin 6 Aralık 15:37 "9. nesil kırmızı takım" denetiminin (33 bulgu: 5 K · 10 Y · 11 O · 7 D; 9O-2 Tur-156'da
kapandı) kilitleri.

Her test Gemini'nin minimal yeniden üretimini düzeltme sonrası davranışa bağlar; düzeltme geri alınırsa kırmızı verir
(mutasyon koşucusu `scratchpad/t136/mutasyon157.py`). Ağ yok; yan etkiler tmp_path altında; kök conftest `NIHAI_DATA_DIR`/
`NIHAI_LOG_DIR`i geçici dizine yönlendirir ve `PositionManager` varsayılanı deftere yazmaz (Tur-156).
"""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


def _oku(yol: str) -> str:
    return (KOK / yol).read_bytes().decode("utf-8-sig")


def _istemci(**kw):
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app
    return TestClient(app, **kw)


def _pm_ve_pozisyon(fiyat: float = 100.0, stop: float = 95.0, hedef: float = 120.0, adet: int = 1000):
    from nihai.risk.position_manager import PositionManager
    from nihai.risk.risk_manager import PortfolioState
    from nihai.signals.strategy import Signal, SignalAction
    pf = PortfolioState(equity=100_000.0, ath_equity=100_000.0, cash_balance=100_000.0)
    pm = PositionManager(pf)
    pm.open_from_signal(Signal(SignalAction.LONG, "AAPL", fiyat, stop, hedef, ["T"], 2.0, 2.0),
                        {"shares": adet, "notional": fiyat * adet}, now=datetime(2026, 12, 1, 10, 0), asset_type="stock")
    pf.last_session_date = date(2026, 12, 1)              # pozisyon dün açıldı (kurucu varsayılanı bugünün tarihi)
    return pf, pm


# =========================================================================== 9K-1 / 9K-2 — MTM günlük zarar freni
@pytest.mark.parametrize("dun_isaret,telafi_bar", [
    (105.0, (94.0, 94.5, 93.5, 94.0)),       # zararlı telafi (GAP_STOP) — eskiden −11.000 $ hayalet zarar
    (95.5, (121.0, 122.0, 120.5, 121.0)),     # kârlı telafi (hedef) — eskiden hayalet kâr tamponu
])
def test_157_k1_telafi_kapanisi_bugunku_mtm_tabanini_bozmaz(dun_isaret, telafi_bar):
    pf, pm = _pm_ve_pozisyon()
    pos = pf.open_positions[0]
    pos.last_mark = dun_isaret
    pf.roll_session_if_new_day(date(2026, 12, 2))            # gün başı tabanı = dünkü (bayat) işaret
    tracker = pm._trackers[pm._key(pos)]
    ce = pm._bar_uygula(pos, tracker, telafi_bar, datetime(2026, 12, 1, 15, 31), None)   # DÜNÜN kaçırılan barı
    assert ce is not None and pf.open_positions == []
    assert abs(pf.gun_basi_acik_kz) < 1e-6 and abs(pf.gunluk_kz(True)) < 1e-6


def test_157_k1_bugunden_onceki_bar_yasayan_pozisyonda_tabani_kaydirir():
    pf, pm = _pm_ve_pozisyon(stop=80.0, hedef=150.0)
    pos = pf.open_positions[0]
    pos.last_mark = 100.0
    pf.roll_session_if_new_day(date(2026, 12, 2))
    taban0 = pf.gun_basi_acik_kz
    tracker = pm._trackers[pm._key(pos)]
    assert pm._bar_uygula(pos, tracker, (103.0, 104.0, 102.0, 103.0), datetime(2026, 12, 1, 14, 0), None) is None
    assert pf.gun_basi_acik_kz == pytest.approx(taban0 + 3000.0)          # dünün hareketi düne yazılır
    assert pf.gunluk_kz(True) == pytest.approx(0.0, abs=1e-6)
    assert pm._bar_uygula(pos, tracker, (103.0, 104.0, 101.0, 101.0), datetime(2026, 12, 2, 10, 0), None) is None
    assert pf.gunluk_kz(True) == pytest.approx(-2000.0)                   # bugünün hareketi bugüne


def test_157_k2_nan_isaret_diger_pozisyonlarin_zararini_maskelemez():
    from nihai.risk.risk_manager import PortfolioState  # noqa: F401
    from nihai.signals.strategy import Signal, SignalAction
    pf, pm = _pm_ve_pozisyon(stop=80.0, hedef=150.0)
    pm.open_from_signal(Signal(SignalAction.LONG, "MSFT", 50.0, 40.0, 70.0, ["T"], 2.0, 2.0), {"shares": 10, "notional": 500.0},
                        now=datetime(2026, 12, 1, 10, 5), asset_type="stock")
    pf.roll_session_if_new_day(date(2026, 12, 2))
    a, b = pf.open_positions
    pm._bar_uygula(a, pm._trackers[pm._key(a)], (88.0, 88.5, 87.5, 87.9), datetime(2026, 12, 2, 10, 0), None)
    kayip = pf.gunluk_kz(True)
    assert kayip < -12_000
    pm._bar_uygula(b, pm._trackers[pm._key(b)], (float("nan"),) * 4, datetime(2026, 12, 2, 10, 1), None)
    assert math.isfinite(b.last_mark) and pf.gunluk_kz(True) == pytest.approx(kayip)     # NaN işaret yazılmaz
    b.last_mark = float("nan")                                                            # eski state.json'dan gelirse
    assert pf.gunluk_kz(True) < -12_000                                                   # eskiden daily_pnl = 0


# =========================================================================== 9K-3 — Crank-Nicolson
def test_157_k3_crank_nicolson_cokmez_dos_yok_avrupa_alti_yok_sureksizlik_yok():
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm
    assert am.american_crank_nicolson(100, 100, 0.05, 1e-200, 1.0) == pytest.approx(0.0, abs=1e-9)   # ZeroDivisionError yok
    t0 = time.perf_counter()
    am.american_crank_nicolson(100, 100, 0.05, 1e-5, 1.0)
    am.american_crank_nicolson(100, 100, 0.05, 0.003, 1.0)                 # Péclet sıklaştırması (~770 düğüm)
    am.american_crank_nicolson(100, 100, 0.05, 0.0005, 1.0)                # gereken ~21.600 düğüm → tavan 1.000
    assert time.perf_counter() - t0 < 3.0                                   # eskiden tek çağrı ~7 sn
    for v in ((150, 100, 1e-6, 0.8, 5.0), (100, 100, 1e-9, 0.5, 10.0)):
        assert am.american_crank_nicolson(*v) >= qm.bs_price(v[0], v[1], v[4], v[2], v[3], "p") - 1e-12
    a, b = am.american_crank_nicolson(100, 100, 0.5, 0.099, 1.0), am.american_crank_nicolson(100, 100, 0.5, 0.101, 1.0)
    assert abs(a - 0.3558) < 0.01 and abs(b - 0.3696) < 0.02 and abs(b - a) < 0.03     # eskiden 0,3508 → 0,4500
    assert abs(am.american_crank_nicolson(100, 100, 0.05, 0.2, 1.0) - 6.0902) < 0.004    # CRR; eskiden +0,006


# =========================================================================== 9K-4 — Heston BS köprüsü
def test_157_k4_heston_kucuk_volvol_bs_kopruusu():
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm
    bs = np.array([qm.bs_price(100, k, 1.0, 0.05, 0.2, "c") for k in (80.0, 100.0, 120.0)])
    for s in (1e-7, 1e-8, 1e-9):
        cm = am.carr_madan_fft_price(100.0, [80.0, 100.0, 120.0], 0.05, 1.0,
                                     {"kappa": 2.0, "theta": 0.04, "sigma": s, "rho": 0.0, "v0": 0.04})
        assert cm is not None and np.max(np.abs(np.asarray(cm) - bs)) < 2e-3, (s, cm)    # eskiden None / −%39,8
    p = {"kappa": 1.5, "theta": 0.05, "sigma": 0.4, "rho": -0.6, "v0": 0.04}
    assert am.heston_charfn(-1j, p, 100.0, 0.03, 1.5) == pytest.approx(100.0 * math.exp(0.03 * 1.5), rel=1e-12)
    assert am.heston_charfn(0.0, p, 100.0, 0.03, 1.5) == pytest.approx(1.0, abs=1e-14)


# =========================================================================== 9K-5 / 9O-7 — portföy
def test_157_k5_dolar_notr_max_div_platoya_saplanmaz():
    from nihai.ai import portfolio as pf
    cov = 0.04 * np.array([[1, 0.9, 0], [0.9, 1, 0], [0, 0, 1]])
    w = pf.max_diversification_weights(cov, bounds=(-np.ones(3), np.ones(3)), budget=0.0)
    std = np.sqrt(np.diag(cov))
    assert w.sum() == pytest.approx(0.0, abs=1e-9)
    assert float(np.abs(w) @ std) / math.sqrt(w @ cov @ w) > 4.4                       # eskiden 1,43


def test_157_o7_simpleks_buyukluk_ve_bl_kovaryans_dogrulamasi():
    from nihai.ai import portfolio as pf
    for args in ((np.zeros(2), np.full(2, -1e308), np.full(2, 1e308), 1.0),
                 (np.array([1e308, 0.0]), np.zeros(2), np.full(2, np.inf), 1.0)):
        with pytest.raises(pf._GecersizKisit):
            pf._project_capped_simplex(*args)
    assert pf.black_litterman(np.array([[-0.04, 0.0], [0.0, 0.04]]), np.array([0.5, 0.5])) is None
    assert pf.black_litterman(np.array([[0.04, 0.03], [0.0, 0.04]]), np.array([0.5, 0.5])) is None
    assert pf.black_litterman(np.array([[0.04, 0.01], [0.01, 0.09]]), np.array([0.5, 0.5])) is not None


# =========================================================================== 9Y-7 / 9Y-8 — Almgren / Kalman
def test_157_y7_almgren_ince_adimda_twap_a_cokmez():
    from nihai.ai import quant_math as qm
    a = qm.almgren_chriss_cost(1000, 0.02, 1e-4, 1.0, 1.0, 200_000)
    b = qm.almgren_chriss_cost(1000, 0.02, 1e-4, 1.0, 1.0, 2_000_000)
    assert b["kappa"] == pytest.approx(2.0, rel=1e-6)                                   # eskiden None (TWAP)
    assert b["trajectory"][1_000_000] == pytest.approx(a["trajectory"][100_000], rel=1e-4)   # orta nokta ~324
    assert b["risk_adjusted_cost"] == pytest.approx(a["risk_adjusted_cost"], rel=1e-4)


def test_157_y8_kalman_tasan_varyans_sessiz_sifir_dondurmez():
    from nihai.ai import quant_math as qm
    assert qm.kalman_beta(np.array([2e160] * 4), np.array([1e160] * 4)) is None
    yol = qm.kalman_beta(2.0 * np.arange(1, 50.0), np.arange(1, 50.0))
    assert yol is not None and yol[-1] == pytest.approx(2.0, rel=1e-2)


# =========================================================================== 9Y-1 / 9Y-2 — web
def test_157_y1_kardes_uclar_token_ve_koken_arkasinda(monkeypatch):
    from nihai.web import web_dashboard as wd
    for yol in ("/api/orderflow", "/api/system/audit-chain", "/api/quant/smile"):
        assert wd._GET_YAN_ETKI[yol] == (None, True)
    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    r = _istemci().get("/api/orderflow?symbol=ETHUSDT", headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403


def test_157_y1_hisse_islem_onbellegi_sinirli():
    from nihai.data import orderflow as of
    of._HISSE_DEPO.clear()
    try:
        bas, son = datetime(2026, 12, 4, 15, 0), datetime(2026, 12, 4, 15, 5)
        for i in range(of._HISSE_DEPO_TAVAN + 10):
            of.hisse_islemleri(f"S{i}", "iex", bas, son, cek=lambda *a, **k: of._bos())
        assert len(of._HISSE_DEPO) <= of._HISSE_DEPO_TAVAN
    finally:
        of._HISSE_DEPO.clear()


def test_157_y2_dns_rebinding_host_reddedilir(monkeypatch):
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "WEB_TOKEN", "gizli-token")
    kotu = _istemci(base_url="http://rebind.evil.test:8765")
    r = kotu.get("/")
    assert r.status_code == 400 and "gizli-token" not in r.text and r.json()["reason"] == "GECERSIZ_HOST"
    assert kotu.post("/api/flatten", json={}, headers={"Origin": "http://rebind.evil.test:8765"}).status_code == 400
    for iyi in ("http://127.0.0.1:8765", "http://localhost:8765", "http://testserver"):
        assert _istemci(base_url=iyi).get("/metrics").status_code == 200, iyi
    from starlette.requests import Request
    for host, red in (("[::1]:8765", False), ("10.0.0.5:8765", False), ("app.localhost", False), ("evil.test", True)):
        rq = Request({"type": "http", "method": "GET", "path": "/", "query_string": b"", "root_path": "", "scheme": "http",
                      "server": ("x", 80), "headers": [(b"host", host.encode())]})
        assert wd._host_red(rq) is red, host
    monkeypatch.setenv("WEB_ALLOWED_HOSTS", "pano.lan")
    assert _istemci(base_url="http://pano.lan:8765").get("/metrics").status_code == 200


# =========================================================================== 9Y-3 / 9O-1 — günlük özet
def test_157_y3_ileri_satiri_bozuk_tarihte_cokmez_bom_ve_donuk(tmp_path):
    from nihai.notifier import daily_summary as ds
    satir = ds._ileri_satiri([{"ad": "T", "kayit_gunu": "BAD-DATE", "defter_son": "NOT-A-DATE", "donuk": False},
                              {"ad": "U", "kayit_gunu": "BAD", "defter_son": None, "donuk": False}], "2026-12-06")
    assert satir is not None and "okunamadı" in satir
    k = tmp_path / "k"
    k.mkdir()
    (k / "kilit.json").write_text(json.dumps({"kayit_gunu": "2026-11-20"}), encoding="utf-8")
    (k / "defter.csv").write_bytes(b"\xef\xbb\xbftarih,kol\n2026-12-01,a\nNone,b\n")
    (k / "uyusmazlik_teshisi.json").write_text(json.dumps({"zaman": "2026-12-02T00:00"}), encoding="utf-8")
    d = ds._ileri_durum(((("BOM"), k / "defter.csv", k / "kilit.json", k),))
    assert d == [{"ad": "BOM", "kayit_gunu": "2026-11-20", "defter_son": "2026-12-01", "donuk": True}]


def test_157_o1_fren_uyarisi_yalniz_hepsi_kapaliyken_fren_yok_der(monkeypatch):
    import nihai.config as cfg
    from nihai.notifier import daily_summary as ds
    for kapali, beklenen, yasak in ((["RISK_DD_DURDUR"], "diğer yeni-giriş frenleri açık", "fren yok"),
                                    (["A", "B", "C", "D"], "yeni girişi durduracak fren yok", "diğer yeni-giriş")):
        monkeypatch.setattr(cfg, "risk_freni_durumu", lambda k=kapali: {"canli": True, "kapali": k, "toplam": 4})
        uy = [w for w in cfg.validate_config()[1] if w.startswith(cfg.RISK_FRENI_ONEKI)]
        assert uy and beklenen in uy[0] and yasak not in uy[0], uy
        ozet = ds.build_summary({"risk_frenleri": {"canli": True, "kapali": kapali, "toplam": 4}})
        fren = [s for s in ozet.splitlines() if s.startswith("Risk frenleri")]
        assert fren and beklenen.split(";")[0] in fren[0] and yasak not in fren[0]
    html = _oku("nihai/web/web_dashboard.html")
    assert "rfKapali.length >= (rf.toplam || 4) ?" in html


# =========================================================================== 9Y-4 / 9Y-5 / 9Y-6 — backtest
def test_157_y4_y5_opsiyon_motorlari_canli_kurali_ve_dolum_gunu():
    import inspect

    from nihai.execution import backtest as bt
    s = _oku("nihai/execution/backtest.py")
    assert "deque(maxlen=50)" not in s and "len(recent) >= 30" not in s and "len(recent_pnls) >= 30" not in s
    assert "kill = kill_switch_adimi(recent_pnls, kill, pnl)" in s and 'kill_z["v"] = kill_switch_adimi(recent' in s
    for fn in (bt.backtest_option_chain, bt.backtest_option_synth):
        assert "disable_kill_switch" in inspect.signature(fn).parameters
    assert '"entry_date": _bar_date(i + 1),' in s and 'entry = pos["entry_fill"]' in s


def test_157_y6_monte_carlo_iflas_emici_ve_gecersiz_girdi():
    from nihai.execution.backtest import monte_carlo_paths as M
    r = M([-1500.0, 3000.0], 1000.0, n_iters=500, seed=42)
    assert r["max_drawdown_p95"] <= 100.0 and r["max_drawdown_bootstrap_p95"] <= 100.0      # eskiden %300
    assert r["final_equity_p05"] == 0.0 and r["ruin_probability"] > 0.4
    n = M([100.0, float("nan"), -50.0], 1000.0, n_iters=50)
    assert n["gecersiz_pnl_atlanan"] == 1 and math.isfinite(n["final_equity_p50"])
    assert M([100.0, -50.0], 1000.0, n_iters=0) == {} and M([100.0, -50.0], 0.0, n_iters=50) == {}
    ok = M([100.0, -50.0, 30.0], 1000.0, n_iters=20, seed=1)                # iflassız yol: bit-denk
    assert ok["final_equity_p50"] == 1080.0


# =========================================================================== 9Y-9 / 9Y-10 — araştırma kapıları
@pytest.mark.parametrize("deger", [False, "FAIL", [], 0])
def test_157_y9_tur133_sozluk_disi_denetim_reddedilir(tmp_path, deger):
    import hashlib

    from research import tur133_backtest as B
    p = np.array([0.4, 0.6], dtype=np.float32)
    np.save(tmp_path / "p_bt.npy", p)
    (tmp_path / "tahmin.json").write_text(json.dumps({"md5_p_bt": hashlib.md5(p.tobytes()).hexdigest(),
                                                       "d_denetim_tam": deger, "kalibrator": None}), encoding="utf-8")
    np.savez(tmp_path / "bt.npz", y=np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="d_denetim_tam"):
        B.backtest(tmp_path, tmp_path / "bt.npz", "yok")


def test_157_y10_bozuk_kayit_tarihi_sozluksel_max_ile_kazanmaz():
    from nihai.execution import prediction_tracker as PT
    from research import forward_harness as FH
    from research import shadow_promote as SP
    for kotu in ("None", "invalid_date", "2026-13-40"):
        rows = [{"pwin": "0.6", "logged_at": "2026-12-05T10:00:00", "bar_ts": "2026-12-05T15:00:00-05:00", "hit": "1",
                 "fwd_ret_pct": "0.5"}, {"pwin": "0.6", "logged_at": kotu, "bar_ts": "", "hit": "1", "fwd_ret_pct": "0.5"}]
        assert PT._son_pwin_gunu(rows) == "2026-12-05"
        assert FH._son_dolu_gun(rows, "pwin") == "2026-12-05"
        assert SP._cluster(rows[1]) == "" and max(SP._cluster(r) for r in rows) == "2026-12-05"


# =========================================================================== 9O-3..9O-6 — canlı/veri
def test_157_o3_vergi_mutabakati_sonlu_olmayan_ve_eksik_pnl():
    from nihai.tax_report import _mutabakat
    df = pd.DataFrame({"entry_price": [10.0, float("inf"), 10.0, 10.0], "exit_price": [11.0, 11.0, 11.0, 11.0],
                       "quantity": [100.0, 100.0, 100.0, 100.0],
                       "_entry": pd.to_datetime(["2026-01-02"] * 4), "_exit": pd.to_datetime(["2026-01-05"] * 4),
                       "_pnl": [100.0, 500.0, float("inf"), float("nan")]})
    m = _mutabakat(df, {"total": 200.0, "total_1256": 0.0})
    assert m["defter_realized_pnl"] == 100.0 and math.isfinite(m["fark"]) and m["pnl_eksik_satir"] == 2


def test_157_o4_tahmin_servisi_nan_son_kapanis():
    s = _oku("nihai/execution/live_predict_service.py")
    assert '"last_close": _sonlu_ya_da_sifir(_last_valid(close)),' in s
    from nihai.execution import live_predict_service as L
    assert L._sonlu_ya_da_sifir(L._last_valid(pd.Series([100.0, 101.0, float("nan")]))) == 101.0


def test_157_o5_kapanmis_gunluk_coklu_ve_gelecek_bar():
    from nihai.data.market_calendar import kapanmis_gunluk
    idx = pd.DatetimeIndex(["2026-12-04", "2026-12-07", "2026-12-08"])
    df = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx)
    gun = lambda s: [str(x.date()) for x in kapanmis_gunluk(df, datetime.fromisoformat(s)).index]   # noqa: E731
    assert gun("2026-12-07T08:00:00-05:00") == ["2026-12-04"]                # seans öncesi
    assert gun("2026-12-07T12:00:00-05:00") == ["2026-12-04"]                # seans içi (eskiden 12-07 kalıyordu)
    assert gun("2026-12-07T16:05:00-05:00") == ["2026-12-04", "2026-12-07"]  # kapanış sonrası (yarın kesilir)
    tek = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2026-12-04", "2026-12-07"]))
    assert len(kapanmis_gunluk(tek, datetime.fromisoformat("2026-12-07T12:00:00-05:00"))) == 1   # bit-denk


def test_157_o6_basabas_islem_pf_yi_olculemez_yapmaz(monkeypatch, tmp_path):
    from nihai.web import web_dashboard as wd
    (tmp_path / "trades.csv").write_text("exit_time,symbol,realized_pnl,entry_time\n2026-06-01T10:00,A,500,x\n"
                                         "2026-06-02T10:00,B,0.0,x\n", encoding="utf-8")
    monkeypatch.setattr(wd, "DATA_DIR", tmp_path)
    st = wd.parse_trade_log()["stats"]
    # sayım backtest paritesi (Tur-138): K/Z ≤ 0 kayıp; başabaş ayrıca sayılır ve brüt zarar 0
    assert st["wins"] == 1 and st["losses"] == 1 and st["breakeven"] == 1 and st["total_trades"] == 2
    assert st["profit_factor"] is None and st["gross_loss"] == 0.0
    assert "(stats.losses === 0 || stats.gross_loss === 0) ? '∞'" in _oku("nihai/web/web_dashboard.html")


# =========================================================================== 9O-8..9O-12 — araştırma
def test_157_o8_o9_binom_ve_dsr_nan():
    from research import deflated
    from research import train_neural as TN
    assert math.isnan(deflated.binom_p_value(5, 10, float("nan")))
    r = TN.dsr_report([1.0, float("nan"), -1.0, 1.0, 1.0], 5)
    assert r["sharpe"] is None and r["psr"] is None
    json.dumps(r, allow_nan=False)


def test_157_o10_uc_ece_ayni_kural():
    from nihai.ai.learning import expected_calibration_error, kova_indeksi
    from research.forward_harness import _ece as fh
    from research.train_meta import _ece as tm
    ps, ys = np.array([0.1, 0.2]), np.array([1.0, 1.0])
    lrn = expected_calibration_error(list(zip(ps.tolist(), [1, 1], strict=True)), 0)
    assert lrn == pytest.approx(fh(ys, ps, 0)) == pytest.approx(tm(ys, ps, bins=0)) == pytest.approx(0.85)
    pn, yn = np.array([0.2, np.nan, 0.8, 0.6]), np.array([0.0, 1.0, 1.0, 0.0])
    pairs = [(0.2, 0), (float("nan"), 1), (0.8, 1), (0.6, 0)]
    assert expected_calibration_error(pairs) == pytest.approx(fh(yn, pn)) == pytest.approx(tm(yn, pn))
    po, yo = np.array([-0.5, 0.5, 1.5, 2.0]), np.array([0.0, 1.0, 1.0, 0.0])
    assert expected_calibration_error(list(zip(po.tolist(), [0, 1, 1, 0], strict=True))) is None
    assert math.isnan(fh(yo, po)) and math.isnan(tm(yo, po))
    assert math.isnan(tm(np.array([]), np.array([])))
    assert kova_indeksi(0.5, 0) == 0
    with pytest.raises(ValueError):
        kova_indeksi(float("nan"), 10)


def test_157_o11_tur138_iflas_ve_yil_sayisi():
    from research import tur138_hayatta_kalan as T
    idx = list(pd.bdate_range(T.DEG_BAS, periods=300))
    neg = list(np.linspace(100_000, -5_000, 300))
    r = T._olcu_egri([100_000.0, *neg], idx)
    assert r["iflas"] is True and r["sharpe"] is None and r["cagr"] == -1.0 and r["mdd"] == 1.0
    iki = list(100.0 * 2.0 ** (np.arange(253) / 252))
    assert T._olcu_egri([100.0, *iki], idx[:253])["cagr"] == pytest.approx(1.0, abs=1e-3)   # eskiden 0,9945


def test_157_o12_colab_bozuk_hedefte_yedek_kurtarilir_ve_platt_nan(tmp_path):
    pytest.importorskip("torch")
    from research import tur117_colab as C

    def kayit(d: Path, saglam: bool = True) -> None:
        d.mkdir()
        if saglam:
            (d / "rng.pt").write_bytes(b"x")
        (d / "meta.json").write_text(json.dumps({"parcalar": [], "rng_bayt": 1}), encoding="utf-8")
        (d / C.TAMAM).write_text("ok", encoding="utf-8")
    kayit(tmp_path / ".eski_000000010")
    kayit(tmp_path / "kayit_000000010", saglam=False)                       # Drive yarım eşitledi
    assert C.son_kayit(tmp_path) == tmp_path / "kayit_000000010"           # eskiden None
    assert C.kayit_saglam(tmp_path / "kayit_000000010") and list(tmp_path.glob(".bozuk_kayit_000000010_*"))
    k = C.platt_ogren(np.array([0.2, np.nan, 0.8, 0.9, 0.3, 0.7]), np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0]))
    assert math.isfinite(k["a"]) and math.isfinite(k["b"]) and k["n"] == 5.0


# =========================================================================== 9D-1 — watchdog token = python-dotenv
_ENV = {"duz": "WEB_TOKEN=abc123\n", "yorum": "WEB_TOKEN=secret123 # comment\n", "sq_esc": "WEB_TOKEN='abc\\'def'\n",
        "dq_nl": 'WEB_TOKEN="abc\\ndef"\n', "dq_var": 'OTHER=xyz\nWEB_TOKEN="${OTHER}_tok"\n',
        "sq_var": "OTHER=xyz\nWEB_TOKEN='${OTHER}_tok'\n", "var_def": 'WEB_TOKEN="${YOK157:-dflt}"\n',
        "bom": "﻿WEB_TOKEN=bom_secret\n", "utf8": "WEB_TOKEN=şifre\n"}


@pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="PowerShell yok")
def test_157_d1_watchdog_tokeni_python_dotenv_ile_ayni(tmp_path):
    from dotenv import dotenv_values
    fn = re.search(r"function Get-WebToken \{.*?\n\}", _oku("predict-watchdog.ps1"), re.S).group(0)
    fn = fn.replace("$PSScriptRoot", "$global:TESTKOK")
    satirlar, beklenen = [], {}
    for ad, metin in _ENV.items():
        d = tmp_path / ad
        d.mkdir()
        (d / ".env").write_bytes(metin.encode("utf-8"))
        beklenen[ad] = (dotenv_values(d / ".env", encoding="utf-8-sig").get("WEB_TOKEN") or "").encode("utf-8").hex()
        satirlar.append(f"$global:TESTKOK = '{d}'; $t = Get-WebToken; "
                        f"Write-Output ('{ad}=' + ([BitConverter]::ToString([Text.Encoding]::UTF8.GetBytes($t)) -replace '-',''))")
    betik = tmp_path / "t.ps1"
    betik.write_text(f"$script:venvPy = '{sys.executable}'\n" + fn + "\n$env:WEB_TOKEN = $null\n" + "\n".join(satirlar) + "\n",
                     encoding="utf-8-sig")
    r = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(betik)],
                       capture_output=True, text=True, encoding="utf-8", timeout=180)
    ps = {k: v.lower() for k, v in re.findall(r"^(\w+)=([0-9A-Fa-f]*)$", r.stdout, re.M)}
    assert ps == beklenen, r.stderr


# =========================================================================== 9D-2..9D-7
def test_157_d2_veri_sagligi_yinelenen_zaman_damgasi():
    from nihai.ai.data_health import health_check
    idx = pd.date_range("2026-12-01 14:30", periods=60, freq="min")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0}, index=idx)
    temiz = health_check(df, "AAPL")
    yarim = health_check(df.set_axis(idx[np.arange(60) // 2]), "AAPL")
    assert yarim["score"] < temiz["score"] and yarim["quarantine"] is True
    assert any(i.get("type") == "yinelenen_zaman" for i in yarim["issues"])
    ters = health_check(df.iloc[::-1], "AAPL")
    assert ters["quarantine"] is True and ters["score"] == 0.0


def test_157_d3_tearsheet_karisik_saat_dilimi():
    from nihai.web.tearsheet import _zaman_et
    s = _zaman_et(pd.Series(["2026-11-10T10:00:00", "2026-11-10T15:00:00Z", "2026-11-10T10:00:00-05:00", "bozuk"]))
    assert s.notna().sum() == 3 and str(s.iloc[1]) == "2026-11-10 10:00:00" and str(s.iloc[2]) == "2026-11-10 10:00:00"


def test_157_d4_d6_kucuk_harf_asset_type_pano_anahtari_ve_tur140():
    s = _oku("nihai/web/web_dashboard.py")
    assert 'req.asset_type = (req.asset_type or "").strip().lower()' in s
    assert "`<li>${escapeHtml(p)}: ${escapeHtml(v.aday)}" in _oku("nihai/web/web_dashboard.html")
    t = _oku("research/tur140_isaret_cikisi.py")
    assert 'gun = pd.Timestamp(kw["now_dt"])\n' in t.replace("\r\n", "\n") and "(v >= 0) if kisa else (v <= 0)" in t


def test_157_d5_birebir_ortak_bar_sahte_bolunme_indirmez(monkeypatch, tmp_path):
    from research import veri_deposu as vd
    eski = pd.DataFrame({"close": [100.0] * 4}, index=pd.date_range("2026-11-30 15:56", periods=4, freq="min"))
    yeni = pd.DataFrame({"close": [100.0, 100.0] + [145.0] * 3},
                        index=pd.date_range("2026-11-30 15:58", periods=5, freq="min"))     # 2 birebir ortak + %45 sıçrama
    monkeypatch.setattr(vd, "son_dolu", lambda kok, sym, yillar: (2026, eski))
    monkeypatch.setattr(vd, "hisse_yeniden", lambda *a, **k: {"yeniden": True})
    monkeypatch.setattr(vd, "yaz", lambda *a, **k: None)
    monkeypatch.setattr(vd, "hisse_sembol", lambda *a, **k: {"yazilan": 0, "bar": 0, "hata": None, "noral": False})
    r = vd.hisse_guncelle("AAPL", pd.Timestamp("2026-12-01 12:00"), kok=tmp_path, noral_dir=tmp_path, cek=lambda *a, **k: yeni)
    assert r != {"yeniden": True}                                           # eskiden 10 yıllık yeniden indirme


def test_157_d7_simule_nan_agirlik_ve_panel_karisik_tz():
    from nihai.signals import quant_portfoy as QP
    O = C = np.full((5, 2), 100.0)
    W = np.array([[0.5, np.nan], [0.5, np.inf], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    assert np.all(np.isfinite(QP.simule(O, C, W, QP.Ayar(maliyet=0.0))["r"]))
    a = pd.DataFrame({"open": [1.0, 2.0], "close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2026-12-01", "2026-12-02"]))
    b = pd.DataFrame({"open": [3.0, 4.0], "close": [3.0, 4.0]},
                     index=pd.DatetimeIndex(["2026-12-01 05:00", "2026-12-02 05:00"], tz="UTC"))
    idx, sem, Oa, Ca = QP.panel_kur({"A": a, "B": b})
    assert len(idx) == 2 and np.all(np.isfinite(Ca))                        # eskiden TypeError
    idx2, _, _, _ = QP.panel_kur({"A": a, "B": a.copy()})
    assert idx2.equals(a.index)                                             # tek tür: dokunulmaz


_ = (csv, SimpleNamespace)
