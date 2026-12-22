"""Tur-159 — 10. nesil kırmızı takım (Paket B: Web, Güvenlik, Risk, Vergi, Takvim, Veri ve Operasyon) kilitleri.

Tüm testler geçici dizinde çalışır; canlı data/ ve logs/ klasörlerine dokunmaz.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


# =========================================================================== 10K-1 — NLV & daily_pnl NaN fail-open
def test_158_10k1_nan_last_mark_ve_daily_pnl_frenleri_kapatamaz():
    from nihai import config as cfg
    from nihai.risk import risk_manager as rm
    from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition

    pf = PortfolioState(equity=100_000.0, cash_balance=100_000.0, ath_equity=100_000.0)
    p1 = VirtualPosition("NVDA", "stock", "LONG", 1000, 100.0, date(2026, 12, 1), last_mark=70.0)
    p2 = VirtualPosition("AAPL", "stock", "LONG", 10, 200.0, date(2026, 12, 1), last_mark=float("nan"))
    pf.open_positions = [p1, p2]
    assert p2.unrealized_pnl == 0.0
    assert pf.open_pnl == pytest.approx(-30_000.0)

    eski_cfg = rm.CONFIG
    try:
        rc = replace(cfg.CONFIG.risk, max_drawdown_halt=0.20, daily_max_loss_pct=0.05)
        tp = replace(cfg.CONFIG.portfolio, tavan_piyasa_degeri=True)
        rm.CONFIG = replace(cfg.CONFIG, risk=rc, portfolio=tp)
        rmgr = RiskManager(pf)
        assert rmgr._entry_blocked() == "MAX_DRAWDOWN_HALT_20%"
        assert rmgr._current_risk_pct(0.02) == pytest.approx(0.01)

        # PDT < $25k açık zararda bile NaN işaretle atlanamaz
        pf_pdt = PortfolioState(equity=26_000.0, cash_balance=26_000.0, ath_equity=26_000.0)
        pf_pdt.open_positions = [
            VirtualPosition("NVDA", "stock", "LONG", 500, 100.0, date(2026, 12, 1), last_mark=90.0),
            VirtualPosition("AAPL", "stock", "LONG", 10, 200.0, date(2026, 12, 1), last_mark=float("nan")),
        ]
        pf_pdt.day_trade_dates = [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)]
        pf_pdt.day_trades_count = 3
        reg = replace(cfg.CONFIG.regulation, pdt_enabled=True, pdt_threshold_equity=25_000.0, pdt_max_day_trades_under_threshold=3)
        rm.CONFIG = replace(cfg.CONFIG, risk=rc, portfolio=tp, regulation=reg)
        rmgr_pdt = RiskManager(pf_pdt)
        rmgr_pdt.as_of = date(2026, 12, 4)
        assert rmgr_pdt.pdt_blocks_day_trade() is True

        # Bozuk daily_pnl / gun_basi_acik_kz = NaN günlük zarar freninde fail-closed olmalı
        pf.daily_pnl = float("nan")
        assert math.isnan(pf.gunluk_kz(True))
        assert rmgr.daily_loss_breach() is True
    finally:
        rm.CONFIG = eski_cfg


# =========================================================================== 10K-2 — _bar_uygula NaN crash & telafi kayması
def test_158_10k2_gecersiz_bar_cikisi_dusurmez_ve_diger_pozisyonlari_korur():
    from nihai.risk.position_manager import PositionManager
    from nihai.risk.risk_manager import PortfolioState
    from nihai.signals.strategy import Signal, SignalAction

    pf = PortfolioState(equity=100_000.0, cash_balance=100_000.0, ath_equity=100_000.0)
    pm = PositionManager(pf, record_logs=False)
    p1 = pm.open_from_signal(Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 120.0, ["T"], 2.0, 2.0),
                             {"shares": 100, "notional": 10_000.0}, now=datetime(2026, 12, 1, 10, 0), asset_type="stock")
    pm.open_from_signal(Signal(SignalAction.LONG, "MSFT", 200.0, 190.0, 220.0, ["T"], 2.0, 2.0),
                        {"shares": 100, "notional": 20_000.0}, now=datetime(2026, 12, 1, 10, 5), asset_type="stock")
    closed = pm.update_all_with_bars(
        {"AAPL": (100.0, 101.0, 99.0, float("nan")), "MSFT": (189.0, 189.5, 188.0, 188.5)},
        now=datetime(2026, 12, 1, 15, 59),
    )
    assert len(closed) == 1 and closed[0].pos.symbol == "MSFT"
    assert math.isfinite(p1.last_mark) and p1.last_mark == pytest.approx(100.1)

    # Eski state'ten last_mark=NaN geldiğinde telafi kapanışı hayalet K/Z bırakmaz
    pf2 = PortfolioState(equity=100_000.0, cash_balance=100_000.0, ath_equity=100_000.0)
    pm2 = PositionManager(pf2, record_logs=False)
    p3 = pm2.open_from_signal(Signal(SignalAction.LONG, "NVDA", 100.0, 95.0, 120.0, ["T"], 2.0, 2.0),
                              {"shares": 100, "notional": 10_000.0}, now=datetime(2026, 12, 1, 10, 0), asset_type="stock")
    p3.last_mark = float("nan")
    pf2.roll_session_if_new_day(date(2026, 12, 2))
    ce = pm2._bar_uygula(p3, pm2._trackers[pm2._key(p3)], (121.0, 122.0, 120.5, 121.0), datetime(2026, 12, 1, 15, 30), None)
    assert ce is not None and pf2.open_positions == []
    assert abs(pf2.gun_basi_acik_kz) < 1e-6 and abs(pf2.gunluk_kz(True)) < 1e-6


# =========================================================================== 10K-3 — _yazma_oturumu kilit / StateStore aynı dizin
def test_158_10k3_yazma_oturumu_kilidin_dizinindeki_state_dosyasina_baglanir(monkeypatch, tmp_path):
    from nihai.execution import state as st_mod
    from nihai.signals import signal_engine as se
    from nihai.web import web_dashboard as wd

    prod_dir = tmp_path / "prod"
    pano_dir = tmp_path / "pano"
    prod_dir.mkdir()
    pano_dir.mkdir()
    monkeypatch.setattr(wd, "_CANLI", {})
    monkeypatch.setattr(st_mod, "STATE_FILE", prod_dir / "state.json")
    monkeypatch.setattr(wd, "DATA_DIR", pano_dir)
    monkeypatch.setattr(se, "TRADES_CSV", prod_dir / "trades.csv")

    with wd._yazma_oturumu() as (store, _pf, pmgr, canli):
        assert canli is False
        assert pmgr.record_logs is False
        assert store.path == pano_dir / "state.json"
        store.save()
    assert not (prod_dir / "state.json").exists()
    assert (pano_dir / "state.json").exists()


# =========================================================================== 10Y-1 — _GET_YAN_ETKI tam kapsama
def test_158_10y1_get_yan_etki_yeni_uclar_korunuyor(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web import web_dashboard as wd

    client = TestClient(wd.app)
    for yol in ("/api/quant/portfolio", "/api/options/chain", "/api/quant/flow", "/api/system/health", "/api/quant/statarb"):
        assert wd._GET_YAN_ETKI[yol] == (None, True)
        monkeypatch.setattr(wd, "WEB_TOKEN", "")
        assert client.get(yol, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        monkeypatch.setattr(wd, "WEB_TOKEN", "gizli-tok")
        assert client.get(yol).status_code == 401


# =========================================================================== 10Y-2 — Host header DNS rebinding sertleştirme + api_lab
def test_158_10y2_host_dogrulamasi_atlatmalari_ve_api_lab(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web import web_dashboard as wd

    monkeypatch.setattr(wd, "WEB_TOKEN", "gizli-tok")
    c = TestClient(wd.app)
    for kotu_host in (".:8765", "...:8765", "evil.com@localhost:8765", "evil.com:badport", "[invalid:8765",
                      "1.2.3.4:8765", "[2001:db8::1]:8765", "0.0.0.0:8765"):
        r = c.get("/", headers={"Host": kotu_host})
        assert r.status_code == 400, (kotu_host, r.status_code)
        assert "gizli-tok" not in r.text

    # Çift Host başlığı doğrudan Request üzerinden
    from starlette.requests import Request
    rq_dup = Request({"type": "http", "method": "GET", "path": "/", "query_string": b"", "root_path": "", "scheme": "http",
                      "server": ("127.0.0.1", 8765), "headers": [(b"host", b"localhost:8765"), (b"host", b"evil.com:8765")]})
    assert wd._host_red(rq_dup) is True

    # WEB_ALLOWED_HOSTS şema/port/trailing dot normalizasyonu + api_lab CORS uyumu
    monkeypatch.setenv("WEB_ALLOWED_HOSTS", "myhost.local:8765, https://other.local:8765, trailing.local.")
    for iyi in ("myhost.local:8765", "other.local:8765", "trailing.local:8765"):
        assert c.get("/metrics", headers={"Host": iyi}).status_code == 200, iyi

    monkeypatch.setattr(wd, "WEB_CORS_ORIGINS", ["https://trusted.local"])
    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    r_lab = c.post("/api/lab/backtest", json={}, headers={"Origin": "https://trusted.local", "Host": "localhost:8765"})
    assert r_lab.status_code != 403


# =========================================================================== 10Y-3 — tax_report mutabakat eksik realized_pnl
def test_158_10y3_tax_report_mutabakat_bos_ve_metin_pnl_sayar(tmp_path):
    from nihai.tax_report import build

    csv_p = tmp_path / "t.csv"
    csv_p.write_text(
        "exit_time,entry_time,symbol,side,asset_type,quantity,entry_price,exit_price,realized_pnl\n"
        "2026-06-01T15:00:00,2026-05-01T10:00:00,AAPL,LONG,stock,10,100.0,110.0,100.0\n"
        "2026-06-02T15:00:00,2026-05-02T10:00:00,MSFT,LONG,stock,10,100.0,120.0,\n"
        "2026-06-03T15:00:00,2026-05-03T10:00:00,NVDA,LONG,stock,10,100.0,130.0,badtext\n",
        encoding="utf-8",
    )
    rep = build(csv_p)
    m = rep["defter_mutabakati"]
    assert m["defter_realized_pnl"] == 100.0
    assert m["pnl_eksik_satir"] == 2
    assert m["fark"] == 500.0


# =========================================================================== 10Y-4 — predict-watchdog.ps1 stderr NativeCommandError
@pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="PowerShell yok")
def test_158_10y4_watchdog_bozuk_env_uyarisinda_yedege_dusmez(tmp_path):
    ps_src = (KOK / "predict-watchdog.ps1").read_text(encoding="utf-8-sig")
    fn = re.search(r"function Get-WebToken \{.*?\n\}", ps_src, re.S).group(0)
    fn = fn.replace("$PSScriptRoot", "$global:TESTKOK")
    (tmp_path / ".env").write_text("BAD LINE WITHOUT EQUALS\nBASE=prod\nWEB_TOKEN=\"${BASE}_secret\"\n", encoding="utf-8")
    betik = tmp_path / "run.ps1"
    betik.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f"$script:venvPy = '{sys.executable}'\n"
        f"$global:TESTKOK = '{tmp_path}'\n"
        "$env:WEB_TOKEN = $null\n" + fn + "\nWrite-Output ('TOK=' + (Get-WebToken))\n",
        encoding="utf-8-sig",
    )
    r = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(betik)],
                       capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    assert "TOK=prod_secret" in r.stdout


# =========================================================================== 10Y-5 — update_env_file duplicate key
def test_158_10y5_update_config_env_yinelenen_ve_export_anahtarlari_tekil_gunceller(monkeypatch, tmp_path):
    import os

    from fastapi.testclient import TestClient

    from nihai.web import web_dashboard as wd

    env_p = tmp_path / ".env"
    env_p.write_text("PER_TRADE_RISK_PCT=0.02\nOTHER=1\nexport PER_TRADE_RISK_PCT=0.02\n", encoding="utf-8")
    # web_dashboard.py:2044 Path(__file__).resolve().parents[2] / ".env" → fake module path
    fake_file = tmp_path / "nihai" / "web" / "web_dashboard.py"
    fake_file.parent.mkdir(parents=True)
    fake_file.touch()
    eski_file = wd.__file__
    eski_env = {k: os.environ.get(k) for k in (
        "PER_TRADE_RISK_PCT", "DAILY_MAX_LOSS_PCT", "CONSECUTIVE_STOPS_COOLDOWN",
        "MAX_GROSS_RISK_PCT", "MAX_NET_DIRECTIONAL_PCT", "WASH_SALE_DAYS", "SETTLEMENT_DAYS")}
    eski_cfg = (
        wd.CONFIG.risk.per_trade_risk_pct,
        wd.CONFIG.risk.daily_max_loss_pct,
        wd.CONFIG.risk.consecutive_stops_cooldown,
        wd.CONFIG.portfolio.max_gross_risk_pct,
        wd.CONFIG.portfolio.max_net_directional_pct,
        wd.CONFIG.regulation.wash_sale_days,
        wd.CONFIG.regulation.settlement_days,
    )
    try:
        monkeypatch.setattr(wd, "__file__", str(fake_file))
        monkeypatch.setattr(wd, "WEB_TOKEN", "")
        r = TestClient(wd.app).post("/api/update-config", json={
            "per_trade_risk_pct": 0.005, "daily_max_loss_pct": 0.03, "consecutive_stops_cooldown": 3,
            "max_gross_risk_pct": 1.0, "max_net_directional_pct": 0.5, "wash_sale_days": 30, "settlement_days": 1,
        })
        assert r.status_code == 200
        from dotenv import dotenv_values
        assert float(dotenv_values(env_p)["PER_TRADE_RISK_PCT"]) == pytest.approx(0.005)
        lines = env_p.read_text(encoding="utf-8").splitlines()
        assert sum(1 for ln in lines if "PER_TRADE_RISK_PCT=" in ln) == 1
    finally:
        monkeypatch.setattr(wd, "__file__", eski_file)
        for k, v in eski_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        object.__setattr__(wd.CONFIG.risk, "per_trade_risk_pct", eski_cfg[0])
        object.__setattr__(wd.CONFIG.risk, "daily_max_loss_pct", eski_cfg[1])
        object.__setattr__(wd.CONFIG.risk, "consecutive_stops_cooldown", eski_cfg[2])
        object.__setattr__(wd.CONFIG.portfolio, "max_gross_risk_pct", eski_cfg[3])
        object.__setattr__(wd.CONFIG.portfolio, "max_net_directional_pct", eski_cfg[4])
        object.__setattr__(wd.CONFIG.regulation, "wash_sale_days", eski_cfg[5])
        object.__setattr__(wd.CONFIG.regulation, "settlement_days", eski_cfg[6])


# =========================================================================== 10O-1 — orderflow caches bounded + LRU + lock
def test_158_10o1_orderflow_yardimci_onbellekleri_sinirli_ve_inflight_korunur():
    from nihai.data import orderflow as of
    from nihai.web import api_orderflow as aof

    of._HISSE_DEPO.clear()
    with of._AUX_KILIT:
        of._CAPA.clear()
        of._BOS_YOKLAMA.clear()
    try:
        t0 = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
        with of._HISSE_KILIT:
            for i in range(of._HISSE_DEPO_TAVAN):
                of._HISSE_DEPO[(f"OLD{i}", "iex")] = of._Depo(cekim=100.0 + i, son_erisim=100.0 + i)
            of._HISSE_DEPO[("INFLIGHT", "iex")] = of._Depo(cekim=0.0, son_erisim=time.monotonic() + 10.0)
            of._HISSE_DEPO.pop(min(of._HISSE_DEPO.items(), key=lambda kv: kv[1].son_erisim)[0], None)
            assert ("INFLIGHT", "iex") in of._HISSE_DEPO
        for i in range(of._AUX_DEPO_TAVAN + 20):
            of._son_islem_capasi(f"Z{i}", "iex", t0, lambda *a: of.Islemler(np.array([1700000000000]), np.array([10.0]), np.array([1.0])))
        assert len(of._CAPA) <= of._AUX_DEPO_TAVAN
        assert hasattr(aof, "_GEX_KILIT") and isinstance(aof._GEX_KILIT, type(threading.Lock()))
    finally:
        of._HISSE_DEPO.clear()
        with of._AUX_KILIT:
            of._CAPA.clear()
            of._BOS_YOKLAMA.clear()


# =========================================================================== 10O-2 — daily_summary + api_quant corrupt bytes/JSON
def test_158_10o2_bozuk_defter_ve_bozuk_teshis_cokertmez_donukluk_gizlemez(tmp_path):
    from nihai.notifier import daily_summary as ds
    from nihai.web import api_quant as aq

    k = tmp_path / "q"
    k.mkdir()
    (k / "kilit.json").write_text('{"kayit_gunu": "2026-11-20"}', encoding="utf-8")
    (k / "defter.csv").write_bytes(b"\xff\xfe\x00tarih\n")
    (k / "rapor.json").write_text('{"uretim": "2026-11-24 23:36"}', encoding="utf-8")
    (k / "uyusmazlik_teshisi.json").write_text("{corrupt", encoding="utf-8")
    d = ds._ileri_durum((("Quant", k / "defter.csv", k / "kilit.json", k),))
    assert d[0]["donuk"] is True
    ozet = aq._ileri_sinama_ozeti(k)
    assert ozet is not None and "donuk" in ozet


# =========================================================================== 10O-3 — market_calendar NaT & TZ-aware ET mapping
def test_158_10o3_kapanmis_gunluk_nat_ve_tz_aware():
    from nihai.data.market_calendar import kapanmis_gunluk

    df_nat = pd.DataFrame({"close": [100.0, 101.0]}, index=pd.DatetimeIndex(["2026-12-04", pd.NaT]))
    res_nat = kapanmis_gunluk(df_nat, datetime.fromisoformat("2026-12-07T10:00:00-05:00"))
    assert len(res_nat) == 1

    df_tz = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2026-12-04 01:00:00+00:00", "2026-12-05 01:00:00+00:00"]))
    res_tz = kapanmis_gunluk(df_tz, datetime.fromisoformat("2026-12-05T10:00:00-05:00"))
    assert len(res_tz) == 2   # 2026-12-05 01:00 UTC = 2026-12-04 20:00 ET → kapanmış bar düşürülmez


# =========================================================================== 10O-4 — CachingProvider copy & fresh cap & rth_mask horizon
def test_158_10o4_data_provider_copy_buda_ve_rth_ufku():
    from nihai.data.data_provider import CachingProvider, rth_mask

    sayac = {"n": 0}
    df_src = pd.DataFrame({"open": [1.0, 2.0], "high": [1.0, 2.0], "low": [1.0, 2.0], "close": [1.0, 2.0], "volume": [10, 20]},
                          index=pd.date_range("2026-12-01", periods=2, freq="1d"))
    prov = CachingProvider(SimpleNamespace(name="dummy", get_bars=lambda *a, **k: sayac.__setitem__("n", sayac["n"] + 1) or df_src.copy()), ttl_sec=60.0)
    a = prov.get_bars("AAPL", "1d", 2)
    a.iloc[0, a.columns.get_loc("close")] = -999.0
    b = prov.get_bars("AAPL", "1d", 2)
    assert float(b.iloc[0]["close"]) == 1.0 and sayac["n"] == 1

    for i in range(CachingProvider._BUDAMA_ESIGI + 20):
        with prov._lock:
            prov._buda(time.monotonic())
            prov._cache[("bars", f"SYM{i}", "1d")] = (time.monotonic(), df_src, 2)
    assert len(prov._cache) <= CachingProvider._BUDAMA_ESIGI

    assert bool(rth_mask(pd.DatetimeIndex(["2028-01-05 14:30:00+00:00"]), 5)[0]) is True


# =========================================================================== 10O-5 / 10D-1 / 10D-2 — tearsheet, deadman, safety
def test_158_10o5_10d1_10d2_uc_durumlar():
    from nihai.notifier.deadman import check
    from nihai.risk.safety import historical_var, monte_carlo_var
    from nihai.web.tearsheet import _normalize_trades, build_daily_returns

    df_ts = _normalize_trades(pd.DataFrame({
        "exit_time": ["2026-11-02T10:00", "2026-11-03T10:00", "2026-11-04T10:00"],
        "realized_pnl": [100.0, 100.0, 100.0],
        "nlv_after": [100_100.0, float("inf"), 100_300.0],
    }))
    assert len(build_daily_returns(df_ts)) >= 2

    res_dm = check(grace_min=float("nan"))
    assert isinstance(res_dm["verdict"], str)

    r_hv = historical_var([-1e308, -1e308, 1.0], horizon_days=10)
    assert r_hv.var == {} and "ölçülemedi" in r_hv.note
    r_mc = monte_carlo_var([[1e200, 0.0], [-1e200, 0.0], [1e200, 0.0]], [100.0, 100.0], seed=1)
    assert r_mc.var == {} and "ölçülemedi" in r_mc.note


def test_159_10y1_get_quant_portfolio_diske_proposal_yazmaz(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from nihai.ai import portfolio as pf_mod
    from nihai.web import api_quant as aq
    from nihai.web import web_dashboard as wd

    prop_log = tmp_path / "ai_portfolio_proposals.jsonl"
    monkeypatch.setattr(pf_mod, "PORTFOLIO_PROPOSALS_FILE", prop_log)
    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    idx = pd.date_range("2026-06-01", periods=80, freq="B")
    rng = np.random.default_rng(7)
    panel = pd.DataFrame({
        "AAPL": 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(idx)))),
        "MSFT": 200.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.014, len(idx)))),
    }, index=idx)
    rets = np.log(panel / panel.shift(1)).dropna().to_numpy()
    monkeypatch.setattr(aq, "_symbol_panel", lambda *a, **k: ({"panel": panel, "names": ["AAPL", "MSFT"],
                                                               "missing": [], "rets": rets, "ppy": 252}, None))
    monkeypatch.setattr(aq, "_sepet_agirliklari", lambda *a, **k: None)
    r = TestClient(wd.app).get("/api/quant/portfolio?symbols=AAPL,MSFT")
    assert r.status_code == 200 and r.json().get("ok") is True
    assert not prop_log.exists()

