"""Tur-166 (12. Nesil Kırmızı Takım) — Paket B (Web, Risk, Yürütme, Veri ve Operasyon) testleri.

Tüm testler canlı `data/` veya `logs/` dosyalarına dokunmadan `tmp_path` + `monkeypatch` yalıtımıyla koşar.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import replace
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nihai.config import CONFIG
from nihai.data.data_provider import Quote


def _htf_df(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-06-01 10:00", periods=n, freq="1h")
    c = np.linspace(98.0, 101.0, n)
    return pd.DataFrame(
        {"open": c - 0.2, "high": c + 1.0, "low": c - 1.0, "close": c, "volume": np.full(n, 50_000.0)},
        index=idx,
    )


# --------------------------------------------------------------------------- 12K-1
def test_166_12k1_devre_kesici_ve_hiz_siniri_signal_alert_always(tmp_path, monkeypatch):
    from nihai.execution import main as emain
    from nihai.execution.state import StateStore
    from nihai.risk.position_manager import PositionManager
    from nihai.risk.risk_manager import RiskManager
    from nihai.risk.safety import CircuitBreaker
    from nihai.signals.strategy import Signal, SignalAction

    st = StateStore(tmp_path / "state.json")
    pf = st.load_or_init(100_000.0)
    rm = RiskManager(pf)
    pm = PositionManager(pf, record_logs=False)
    br = CircuitBreaker()
    br.trip("MANUEL")

    df = _htf_df()
    sig = Signal(SignalAction.LONG, "AAPL", 101.0, 99.0, 106.0, ["TEST"], 3.0, 2.5,
                 metadata={"strategy": "event_breakout"})
    prov = MagicMock()
    prov.get_bars.return_value = df
    prov.get_quote.return_value = Quote("AAPL", 100.99, 101.01, 101.0, datetime(2026, 6, 5, 10, 0))
    prov.is_quote_healthy.return_value = (True, "OK")

    tg_sent, logged, blocks = [], [], []
    monkeypatch.setattr(emain, "SIGNAL_ALERT_ALWAYS", True)
    monkeypatch.setattr(emain, "_alert_once", lambda *a: True)
    monkeypatch.setattr(emain, "can_enter_new_position", lambda: (True, "OK"))
    monkeypatch.setattr(emain, "event_guard", lambda s: (False, ""))
    monkeypatch.setattr(emain, "corporate_action_guard", lambda s: (False, ""))
    monkeypatch.setattr(emain, "halt_or_luld_guard", lambda d: (False, ""))
    monkeypatch.setattr(emain, "generate_signal", lambda *a, **kw: sig)
    monkeypatch.setattr(emain.shadow_bridge, "evaluate", lambda *a, **kw: None)
    monkeypatch.setattr(emain.ai_advisor, "advise", lambda *a, **kw: None)
    monkeypatch.setattr(emain.telegram_bot, "notify_signal", lambda *a, **kw: tg_sent.append(a))
    monkeypatch.setattr(emain, "log_signal", lambda *a, **kw: logged.append(kw))
    monkeypatch.setattr(emain, "log_block", lambda k, m="": blocks.append((k, m)))

    emain.scan_symbol("AAPL", prov, rm, st, br, pm, strategy_mode="event_breakout")
    assert tg_sent == [] and logged == []
    assert any(k == "CIRCUIT_BREAKER" for k, _ in blocks)

    # Hız sınırı: risk reddetse bile SIGNAL_ALERT_ALWAYS bildirimi 1 emisyon sayar; 2. sinyal kesilir
    br.reset()
    monkeypatch.setattr(rm, "size_stock", lambda **kw: SimpleNamespace(approved=False, reason="CAP", sizing={}))
    with patch("nihai.risk.safety.CONFIG", replace(CONFIG, safety=replace(CONFIG.safety, max_signals_per_minute=1, max_signals_per_hour=10))):
        blocks.clear()
        emain.scan_symbol("AAPL", prov, rm, st, br, pm, strategy_mode="event_breakout")
        assert len(tg_sent) == 1
        emain.scan_symbol("MSFT", prov, rm, st, br, pm, strategy_mode="event_breakout")
        assert len(tg_sent) == 1
        assert any(k == "CIRCUIT_BREAKER" for k, _ in blocks)


# --------------------------------------------------------------------------- 12K-2
def test_166_12k2_buyuk_harf_option_type_ve_negatif_oi():
    from nihai.risk import option_strategy as ostr
    from nihai.risk.position_manager import PositionManager
    from nihai.risk.risk_manager import PortfolioState, VirtualPosition

    class FakeProv:
        def get_option_chain(self, s, e=None):
            return {
                "expiry": "2026-12-18",
                "calls": pd.DataFrame([{"strike": "150.0", "bid": 10.0, "ask": 10.4, "lastPrice": 10.2}]),
                "puts": pd.DataFrame([{"strike": "150.0", "bid": 1.0, "ask": 1.2, "lastPrice": 1.1}]),
            }

        def get_quote(self, s):
            return Quote(s, 199.9, 200.1, 200.0, datetime(2026, 12, 18, 15, 0))

    assert ostr.get_option_premium_now(FakeProv(), "AAPL", "C", 150.0, "2026-12-18") == pytest.approx(10.2)
    pick = ostr.OptionPick(
        symbol="AAPL", option_type="C", strike=150.0, expiry="2026-12-18",
        bid=10.0, ask=10.4, mid=10.2, last_price=10.2, open_interest=100, volume=10,
        spread_pct=0.04, greeks=None, iv=0.3, dte=10, underlying_price=200.0,
    )
    assert "Call" in pick.label
    assert ostr._sayi(-5) == 0.0
    sc = ostr._score_contract(target_delta=0.5, contract_delta=0.5, open_interest=-5, spread_pct=0.01)
    assert math.isfinite(sc)

    class EmptyChain(FakeProv):
        def get_option_chain(self, s, e=None):
            return {}

    pf = PortfolioState(100_000.0, 100_000.0, 100_000.0)
    pm = PositionManager(pf, record_logs=False)
    pos = VirtualPosition(
        "AAPL", "option", "LONG", 1, 10.0, datetime(2026, 12, 1, 10, 0),
        option_type="C", strike=150.0, expiry="2026-12-18", last_mark=50.0,
    )
    pf.open_positions.append(pos)
    pm.rehydrate_trackers()
    ce = pm.update_all_with_quotes(EmptyChain(), now=datetime(2026, 12, 18, 15, 30))[0]
    assert ce.exit_price == pytest.approx(50.0 * (1 - pm.slip.option_slippage_pct))
    assert ce.realized_pnl > 3000.0

    # Ex-div guard "C" harfini atlamamalı
    with patch("nihai.data.event_calendar.ex_dividend_context", return_value=(1, 2.0)), \
         patch("nihai.risk.options_analyzer.early_exercise_risk", return_value={
             "risk": True, "measured": True, "extrinsic": 0.1, "dividend": 2.0, "reason": "TEST",
         }) as mocked_ee, \
         patch.dict(os.environ, {"EXDIV_GUARD": "block"}):
        res = pm._check_ex_dividend_exit(pos, 50.5, FakeProv())
        assert res is not None and res[0] == "EXDIV_EARLY_EXERCISE" and mocked_ee.called


# --------------------------------------------------------------------------- 12Y-1
@pytest.mark.parametrize("url", [
    "/api/quant/options?s=100&k=100&t=0.5&sigma=0.25",
    "/api/quant/risk?symbol=AAPL&lookback=100",
    "/api/quant/micro?symbol=AAPL&lookback=100",
])
def test_166_12y1_quant_agir_uclar_token_ve_csrf_arkasinda(monkeypatch, url):
    from nihai.web import api_quant as aq
    from nihai.web import web_dashboard as wd

    monkeypatch.setattr(wd, "WEB_TOKEN", "secret-token-165")
    monkeypatch.setattr(aq, "_ohlc", lambda *a, **kw: None)
    tc = TestClient(wd.app, raise_server_exceptions=False)

    r_csrf = tc.get(url, headers={"Origin": "https://evil.example"})
    assert r_csrf.status_code in (401, 403)
    r_no_tok = tc.get(url)
    assert r_no_tok.status_code == 401


# --------------------------------------------------------------------------- 12Y-2
def test_166_12y2_opsiyon_backtest_risk_frenleri_ve_mtm(monkeypatch):
    from nihai.execution import backtest as bt
    from nihai.risk.risk_manager import PortfolioState
    from nihai.signals.strategy import Signal, SignalAction

    closes = [100.0] * 5 + [100.0, 75.0, 100.0, 75.0, 100.0, 75.0, 100.0, 75.0]
    idx = pd.date_range("2026-01-05 09:45", periods=len(closes), freq="15min")
    df = pd.DataFrame(
        {"open": closes, "high": [c * 1.01 for c in closes], "low": [c * 0.99 for c in closes],
         "close": closes, "volume": [1e5] * len(closes)},
        index=idx,
    )
    sig = Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 110.0, ["TEST"], 2.0, 3.0)
    strict = replace(
        CONFIG,
        risk=replace(CONFIG.risk, consecutive_stops_cooldown=1, daily_max_loss_pct=0.001),
        regulation=replace(CONFIG.regulation, pdt_enabled=True, pdt_threshold_equity=1e6,
                           pdt_max_day_trades_under_threshold=1),
    )
    monkeypatch.setattr(bt, "CONFIG", strict)
    monkeypatch.setattr("nihai.risk.risk_manager.CONFIG", strict)
    monkeypatch.setattr(bt, "generate_signal", lambda *a, **kw: sig)

    r = bt.backtest_option_synth("AAPL", interval="15m", df=df, warmup_bars=5,
                                 initial_equity=100_000.0, disable_kill_switch=True)
    assert r.trades_count == 1 and r.losses == 1

    # MTM kontrolü: açık opsiyon varken ara barlarda realized equity'den farklı MTM görünmeli
    c2 = [100.0] * 5 + [100.0, 108.0, 114.0, 118.0]
    df2 = pd.DataFrame(
        {"open": c2, "high": [x * 1.01 for x in c2], "low": [x * 0.99 for x in c2],
         "close": c2, "volume": [1e5] * len(c2)},
        index=pd.bdate_range("2026-02-02", periods=len(c2)),
    )
    loose = replace(
        CONFIG,
        option_strategy=replace(CONFIG.option_strategy, premium_target_gain_pct=10.0, premium_stop_loss_pct=0.99),
    )
    monkeypatch.setattr(bt, "CONFIG", loose)
    monkeypatch.setattr("nihai.risk.risk_manager.CONFIG", loose)
    r_mtm = bt.backtest_option_synth("AAPL", interval="1d", df=df2, warmup_bars=5,
                                     initial_equity=100_000.0, disable_kill_switch=True)
    assert len(r_mtm.equity_curve) >= 4
    assert any(abs(v - 100_000.0) > 1e-6 for v in r_mtm.equity_curve[1:-1])

    # Doğrudan ortak yardımcı + zincir motoru günlük sayaç tutarlılığı
    pf = PortfolioState(100_000.0, 100_000.0, 100_000.0)
    d0 = date(2026, 2, 2)
    monkeypatch.setattr(bt, "CONFIG", strict)
    bt._opsiyon_kapanis_risk_guncelle(pf, -250.0, d0, d0)
    assert pf.daily_pnl == pytest.approx(-250.0)
    assert pf.consecutive_stops == 1
    assert pf.pdt_refresh(d0, 5) == 1


# --------------------------------------------------------------------------- 12Y-3
def test_166_12y3_gate_ve_auto_screener_fail_closed(monkeypatch):
    from nihai.execution import auto_screener as asc
    from nihai.execution import gate as gt

    gecerli = {
        "trades_count": 50, "expectancy": 10.0, "win_rate": 0.55,
        "max_drawdown_pct": 10.0,
        "monte_carlo": {"ruin_probability": 0.01, "ruin_probability_bootstrap": 0.02},
    }
    assert gt.evaluate_backtest_dict(gecerli).passed is True

    for bozuk in (
        {**gecerli, "win_rate": 5.0},
        {**gecerli, "max_drawdown_pct": -50.0},
        {**gecerli, "monte_carlo": {"ruin_probability": -0.5}},
        {**gecerli, "monte_carlo": {"ruin_probability": 0.01, "ruin_probability_bootstrap": float("nan")}},
        {"trades_count": 50, "expectancy": True, "win_rate": True, "max_drawdown_pct": False,
         "monte_carlo": {"ruin_probability": False}},
    ):
        assert gt.evaluate_backtest_dict(bozuk).passed is False

    monkeypatch.setattr(asc, "AUTO_SCREEN_MIN_TRADES", 1)
    monkeypatch.setattr(asc, "AUTO_SCREEN_MIN_EXPECTANCY", 0.0)
    monkeypatch.setattr(asc, "AUTO_SCREEN_MAX_RUIN", 0.05)
    assert asc._passes_filters({"trades": 20, "expectancy": 5.0, "ruin_prob": -0.5}) is False
    assert asc._passes_filters({"trades": 20, "expectancy": 5.0, "ruin_prob": float("nan")}) is False
    assert asc._passes_filters({"trades": 20, "expectancy": 5.0, "ruin_prob": True}) is False
    assert asc._passes_filters({"trades": True, "expectancy": 5.0, "ruin_prob": 0.01}) is False
    assert asc._passes_filters({"trades": 20, "expectancy": 5.0, "ruin_prob": None}) is True


# --------------------------------------------------------------------------- 12Y-4
def test_166_12y4_orderflow_asiri_kucuk_step_tasmiyor(monkeypatch):
    from nihai.data import orderflow as ofw
    from nihai.web import web_dashboard as wd

    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    tc = TestClient(wd.app, raise_server_exceptions=False)
    ts = np.arange(1_700_000_000_000, 1_700_000_060_000, 1000, dtype=np.int64)
    q = np.full(60, 10.0)

    r1 = tc.get("/api/orderflow?symbol=AAPL&step=1e-320").json()
    assert r1["ok"] is False and "OverflowError" not in r1["reason"]

    pkt = ofw._paketle(ts, np.full(60, 100.0), q, np.ones(60, dtype=np.int8), 60, 1e-18, 0.01, 10)
    assert pkt["profil"] is not None and pkt["profil"]["poc"] == pytest.approx(100.0)
    assert pkt["adim"] == pytest.approx(0.01)

    with patch.object(ofw, "hisse_islemleri",
                      return_value=(ofw.Islemler(ts, np.linspace(100.0, 101.0, 60), q), False)):
        pkt2 = ofw._paketle(ts, np.linspace(100.0, 101.0, 60), q, np.ones(60, dtype=np.int8), 60, 1e-320, 0.01, 10)
        assert pkt2["profil"] is not None and pkt2["uyari"]


# --------------------------------------------------------------------------- 12Y-5
def test_166_12y5_alpaca_history_bos_onbellek_end_denetimi(tmp_path, monkeypatch):
    from nihai.data import alpaca_history as ah

    monkeypatch.setattr(ah, "HIST_DIR", tmp_path)
    p = ah._cache_path("NEWIPO", "1d", "sip")
    pd.DataFrame(columns=["open", "high", "low", "close", "volume"]).to_csv(p)

    # Eski format ("end" yok) + end verilmiş → refetch (None)
    ah._empty_meta_path("NEWIPO", "1d", "sip").write_text(json.dumps({"start": "2020-01-01"}), encoding="utf-8")
    assert ah._read_cache("NEWIPO", "1d", datetime(2024, 1, 1), "sip", end=datetime(2026, 6, 1)) is None

    # Yeni format: boş aralık 2020..2022 → içi hit, sonrası miss
    ah._empty_meta_path("NEWIPO", "1d", "sip").write_text(
        json.dumps({"start": "2020-01-01", "end": "2022-01-01"}), encoding="utf-8",
    )
    hit_in = ah._read_cache("NEWIPO", "1d", datetime(2020, 6, 1), "sip", end=datetime(2021, 6, 1))
    assert hit_in is not None and hit_in.empty
    assert ah._read_cache("NEWIPO", "1d", datetime(2024, 1, 1), "sip", end=datetime(2026, 6, 1)) is None


# --------------------------------------------------------------------------- 12Y-6
def test_166_12y6_iv_history_sozluksel_min_max_ve_bozuk_stats(tmp_path, monkeypatch):
    from nihai.data import iv_history as ivh

    monkeypatch.setattr(ivh, "IV_HIST_DIR", tmp_path)
    lines = (
        ["date,iv"]
        + [f"2026-01-{k + 1:02d},{0.20 + k * 0.01:.2f}" for k in range(30)]
        + ["2026-02-01,bad", "2026-02-02,1.00", "2026-02-03,5e-1"]
    )
    (tmp_path / "TEST2.csv").write_text("\n".join(lines), encoding="utf-8")

    res = ivh.get_iv_rank("TEST2", 0.40)
    assert res.measured is True and res.iv_rank == pytest.approx(25.0)
    st = ivh.history_stats("TEST2")
    assert st["min"] == pytest.approx(0.20) and st["max"] == pytest.approx(1.00)

    (tmp_path / "EMPTY.csv").write_text("date,iv\n", encoding="utf-8")
    st_empty = ivh.history_stats("EMPTY")
    assert st_empty["days"] == 0 and st_empty["min"] is None and st_empty["max"] is None


# --------------------------------------------------------------------------- 12Y-7
def test_166_12y7_insider_bellek_onbellegi_ttl_asimi(tmp_path, monkeypatch):
    from nihai.data import insider as ins

    monkeypatch.setattr(ins, "INSIDER_DIR", tmp_path)
    monkeypatch.setattr(ins, "_events_cache", {})
    calls = {"n": 0}

    def fake_build(sym: str):
        calls["n"] += 1
        return pd.DataFrame({"buys": [calls["n"]]}, index=[date(2026, 6, 1)])

    monkeypatch.setattr(ins, "_build_events", fake_build)
    ins._events_cache["TESTSYM"] = (time.time() - 8 * 86400.0, pd.DataFrame({"buys": [99]}))
    df1 = ins.insider_events("TESTSYM")
    assert calls["n"] == 1 and int(df1["buys"].iloc[0]) == 1

    # Hemen sonra taze cache hit olmalı
    df2 = ins.insider_events("TESTSYM")
    assert calls["n"] == 1 and int(df2["buys"].iloc[0]) == 1

    # Negatif (None) cache 25 saat sonra yenilenmeli
    ins._events_cache["NEGSYM"] = (time.time() - 25 * 3600.0, None)
    df3 = ins.insider_events("NEGSYM")
    assert calls["n"] == 2 and df3 is not None


# --------------------------------------------------------------------------- 12O-1
def test_166_12o1_tax_report_inf_fees_sahte_wash_sale_yapmaz(tmp_path):
    from nihai import tax_report as tr

    p = tmp_path / "trades_inf.csv"
    p.write_text(
        "exit_time,entry_time,symbol,asset_type,side,quantity,entry_price,exit_price,realized_pnl,fees\n"
        "2026-06-10T15:00:00,2026-06-09T10:00:00,AAPL,stock,LONG,10,100.0,110.0,100.0,inf\n"
        "2026-06-15T15:00:00,2026-06-12T10:00:00,AAPL,stock,LONG,10,105.0,115.0,100.0,0.0\n",
        encoding="utf-8",
    )
    row0 = tr.build(trades_csv=p, lot_method="fifo")["rows"][0]
    assert row0["gain_loss"] == 100.0 and row0["wash_sale_candidate"] is False


# --------------------------------------------------------------------------- 12O-2
def test_166_12o2_yfinance_nan_bid_ask_sentetik_uretim_ve_inf_red():
    from nihai.data.data_provider import YFinanceProvider

    prov = YFinanceProvider()
    with patch("yfinance.scrapers.quote.FastInfo",
               return_value=SimpleNamespace(bid=float("nan"), ask=float("nan"), last_price=150.0)), \
         patch.object(prov, "_ticker", return_value=MagicMock()):
        q = prov.get_quote("AAPL")
        assert q is not None and q.last == 150.0
        assert prov.is_quote_healthy(q) == (True, "OK")

    with patch("yfinance.scrapers.quote.FastInfo",
               return_value=SimpleNamespace(bid=149.0, ask=151.0, last_price=float("inf"))), \
         patch.object(prov, "_ticker", return_value=MagicMock()):
        assert prov.get_quote("AAPL") is None


# --------------------------------------------------------------------------- 12O-3
def test_166_12o3_var_bos_motor_ok_false_ve_iv_rank_inf():
    from nihai.risk import options_analyzer as oa
    from nihai.risk import safety as sf
    from nihai.risk.risk_manager import VirtualPosition

    df = pd.DataFrame({"close": [1e-100, 1e205] * 20}, index=pd.bdate_range("2026-01-02", periods=40))
    prov = MagicMock()
    prov.get_bars.return_value = df
    pos = VirtualPosition("AAA", "stock", "LONG", 100, 100.0, datetime(2026, 1, 2), last_mark=100.0)
    res = sf.compute_portfolio_var([pos], prov)
    assert res["ok"] is False and res["historical"]["var"] == {} and res["monte_carlo"]["var"] == {}
    assert oa.iv_rank(0.30, pd.Series([float("inf")] * 30)) == 50.0


# --------------------------------------------------------------------------- 12O-4
def test_166_12o4_log_retention_compress_mtime_korur(tmp_path):
    from nihai import log_retention as lr

    f = tmp_path / "system.log.1"
    f.write_text("old log line\n", encoding="utf-8")
    old_ts = time.time() - 25 * 86400
    os.utime(f, (old_ts, old_ts))

    c = lr.compress(tmp_path, compress_days=7, days=30, apply=True)
    gz = tmp_path / "system.log.1.gz"
    assert c["sikistirilan"] == 1 and gz.exists()
    p = lr.purge(tmp_path, days=20, apply=True)
    assert p["silinen"] == 1 and not gz.exists()


# --------------------------------------------------------------------------- 12O-5
def test_166_12o5_close_position_asset_type_ve_sembol_normalize(tmp_path, monkeypatch):
    from nihai.execution.state import StateStore
    from nihai.risk.position_manager import PositionManager
    from nihai.risk.risk_manager import VirtualPosition
    from nihai.web import web_dashboard as wd

    st = StateStore(tmp_path / "state.json")
    pf = st.load_or_init(100_000.0)
    pf.open_positions.append(
        VirtualPosition("AAPL", "stock", "LONG", 10, 150.0, datetime(2026, 6, 1, 10, 0), 145.0, 160.0)
    )
    pm = PositionManager(pf, record_logs=False)
    pm.rehydrate_trackers()

    monkeypatch.setattr(wd, "_CANLI", {"store": st, "pmgr": pm})
    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    monkeypatch.setattr(wd, "_anlik_kapanis_fiyati", lambda *a: 155.0)
    r = TestClient(wd.app).post("/api/close-position", json={"symbol": " AAPL ", "asset_type": "STOCK"})
    assert r.status_code == 200
    assert pf.open_positions == []
