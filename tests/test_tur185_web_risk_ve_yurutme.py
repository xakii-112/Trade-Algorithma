"""Tur-185 (Paket B — 13. Nesil Denetim) web, risk, veri ve yürütme davranış kilitleri.

Kapsam: 13K-1, 13Y-1..10, 13O-1..3 (14 bulgu grubu). Ağ YOK, canlı disk/log YOK.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nihai.config import CONFIG, RiskConfig
from nihai.data.data_provider import CachingProvider, Quote
from nihai.execution.state import StateStore
from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition

KOK = Path(__file__).resolve().parents[1]


# =========================================================================== 13K-1
def test_185_13k1_state_null_nan_roundtrip_ve_risk_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import nihai.execution.state as state_mod
    import nihai.risk.risk_manager as RM

    monkeypatch.setattr(state_mod, "ENABLE_KILL_SWITCH", True)
    # Tur-186 (14Y-1 / T185-4): canlı .env DAILY_MAX_LOSS_PCT=0 olsa bile test fren mantığını sınar.
    monkeypatch.setattr(RM, "CONFIG", dataclasses.replace(
        CONFIG, risk=dataclasses.replace(CONFIG.risk, daily_max_loss_pct=0.10)))
    durum_yol = tmp_path / "state.json"
    st = StateStore(durum_yol)
    pf = st.load_or_init(25_000.0)
    pos = VirtualPosition(
        symbol="AAPL",
        asset_type="stock",
        side="LONG",
        quantity=10,
        entry_price=100.0,
        entry_time=date(2026, 12, 10),
        stop=95.0,
        target=115.0,
        last_mark=float("nan"),
        entry_signal_price=float("inf"),
    )
    pf.open_positions.append(pos)
    pf.equity = float("nan")
    pf.ath_equity = float("inf")
    pf.daily_pnl = float("nan")
    pf.unsettled_cash = float("-inf")
    st.kill_switch_active = True
    st.save()

    ham = json.loads(durum_yol.read_text(encoding="utf-8"))
    assert ham["portfolio"]["equity"] is None and ham["portfolio"]["daily_pnl"] is None

    st2 = StateStore(durum_yol)
    pf2 = st2.load_or_init(25_000.0)
    assert len(pf2.open_positions) == 1
    assert st2.kill_switch_active is True
    # Tur-186 (14Y-1 / T185-2): bozuk `equity: null` initial_equity'ye aklanmaz, fail-closed kilitlenir.
    assert pf2.equity == 0.0 and math.isfinite(pf2.unsettled_cash)
    assert RM.RiskManager(pf2)._entry_blocked() == "INVALID_PORTFOLIO_STATE"
    assert RM.RiskManager(pf2).daily_loss_breach() is True
    assert math.isfinite(pf2.open_positions[0].last_mark)
    assert math.isfinite(pf2.open_positions[0].unrealized_pnl)

    # Doğrudan None / bool korumaları
    pos_none = VirtualPosition(
        symbol="MSFT", asset_type="stock", side="LONG", quantity=5,
        entry_price=200.0, entry_time=date(2026, 12, 10), last_mark=None,  # type: ignore[arg-type]
    )
    assert pos_none.unrealized_pnl == 0.0
    pf_bad = PortfolioState(10_000.0, 10_000.0, 10_000.0, daily_pnl=None)  # type: ignore[arg-type]
    assert RM.RiskManager(pf_bad).daily_loss_breach() is True


# =========================================================================== 13Y-1
def test_185_13y1_directional_risk_pct_env_ve_tavan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_TRADE_RISK_PCT_DIRECTIONAL", "0.008")
    rc = RiskConfig()
    assert rc.per_trade_risk_pct_directional == pytest.approx(0.008)

    import nihai.risk.risk_manager as RM

    yeni_risk = dataclasses.replace(
        CONFIG.risk,
        per_trade_risk_pct_directional=0.015,
        per_trade_risk_pct=0.005,
    )
    monkeypatch.setattr(RM, "CONFIG", dataclasses.replace(CONFIG, risk=yeni_risk))
    pf = PortfolioState(100_000.0, 100_000.0, 100_000.0)
    res = RM.RiskManager(pf).size_stock(100.0, 90.0)
    assert res.approved is True
    assert res.sizing["shares"] == 50


# =========================================================================== 13Y-2
def test_185_13y2_sifir_negatif_quote_reddi() -> None:
    from nihai.data import alpaca_provider as AP

    assert AP.quote_diverges(0.0, 100.0) is True
    assert AP.quote_diverges(-1.0, 100.0) is True

    for b, a in ((0.0, 0.0), (-5.0, -4.0), (float("nan"), float("nan"))):
        aq = SimpleNamespace(bid_price=b, ask_price=a, timestamp=datetime(2026, 12, 11, 15, 0))
        assert AP._quote_from_alpaca(aq, "AAPL") is None

    ts = datetime(2026, 12, 11, 15, 0)
    assert CachingProvider._is_cacheable(Quote("AAPL", 0.0, 0.0, 0.0, ts)) is False
    assert CachingProvider._is_cacheable(Quote("AAPL", 100.0, 101.0, float("nan"), ts)) is False
    assert CachingProvider._is_cacheable(Quote("AAPL", 100.0, 101.0, 100.5, ts)) is True


# =========================================================================== 13Y-3
def test_185_13y3_get_csrf_yetki_ve_lab_download(monkeypatch: pytest.MonkeyPatch) -> None:
    import nihai.web.api_quant as aq
    import nihai.web.web_dashboard as wd
    from nihai.data import edgar_facts as ef

    assert wd._GET_YAN_ETKI.get("/api/quant/fundamentals") == ("fetch", False)
    for yol in (
        "/api/quant/drift",
        "/api/hub/streams",
        "/api/ai/episodes/similar",
        "/api/reports/tax-8949",
        "/api/reports/tax-8949/download",
    ):
        assert wd._GET_YAN_ETKI.get(yol) == (None, True)
    assert wd._GET_YAN_ETKI.get("/api/ai/learning") == ("tail", False)

    mcap_cagrilar: list[tuple[str, object, object]] = []
    monkeypatch.setattr(ef, "facts", lambda sym, fetch=False: pd.DataFrame({"tag": ["x"]}))
    yillik = pd.DataFrame(
        {
            "hisse_adedi": [1e9, 1e9],
            "hasilat": [100.0, 90.0],
            "net_kar": [20.0, 18.0],
            "faaliyet_nakit": [22.0, 19.0],
            "ozkaynak": [50.0, 45.0],
            "varliklar": [120.0, 110.0],
        },
        index=pd.to_datetime(["2025-09-30", "2024-09-30"]),
    )
    monkeypatch.setattr(ef, "annual_frame", lambda ham, as_of=None: yillik)
    monkeypatch.setattr(ef, "son_iki_yil", lambda ham, as_of=None, annual=None: ({"hisse_adedi": 1e9}, {"hisse_adedi": 1e9}))
    monkeypatch.setattr(ef, "median_snapshot", lambda as_of=None: {})
    monkeypatch.setattr(aq, "_market_cap", lambda sym, h, as_of=None, adet_tarihi=None: mcap_cagrilar.append((sym, h, as_of)) or (2e11, "test"))

    app = FastAPI()
    app.include_router(aq.router)
    client = TestClient(app)

    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    r_cross = client.get("/api/quant/fundamentals?symbol=AAPL", headers={"Sec-Fetch-Site": "cross-site"})
    assert r_cross.status_code == 200
    assert mcap_cagrilar == []

    monkeypatch.setattr(wd, "WEB_TOKEN", "gizli-185")
    r_unauth = client.get("/api/quant/fundamentals?symbol=AAPL")
    assert r_unauth.status_code == 200
    assert mcap_cagrilar == []

    r_ok = client.get("/api/quant/fundamentals?symbol=AAPL", headers={"X-Auth-Token": "gizli-185"})
    assert r_ok.status_code == 200 and len(mcap_cagrilar) == 1

    js_src = (KOK / "nihai" / "web" / "lab_dashboard.js").read_text(encoding="utf-8")
    dl_blok = js_src[js_src.index("function labTaxDownload"):js_src.index("function labTaxDownload") + 700]
    assert "X-Auth-Token" in dl_blok and "createObjectURL" in dl_blok and "window.location.href" not in dl_blok


# =========================================================================== 13Y-4
def test_185_13y4_api_extra_ve_options_analyzer_nan_korumasi(monkeypatch: pytest.MonkeyPatch) -> None:
    import nihai.web.api_extra as ae
    from nihai.data import event_calendar as ec
    from nihai.data import iv_history as ivh
    from nihai.data import sentiment as sent_mod
    from nihai.risk import options_analyzer as oa

    assert oa.estimate_atm_iv_forward(
        pd.DataFrame({"strike": [100.0], "bid": [2.0], "ask": [2.2]}),
        pd.DataFrame({"strike": [100.0], "bid": [2.0], "ask": [2.2]}),
        True, 30, r=0.04,  # type: ignore[arg-type]
    ) is None
    assert oa.estimate_atm_iv_forward(
        pd.DataFrame({"strike": [100.0], "bid": [2.0], "ask": [2.2]}),
        pd.DataFrame({"strike": [100.0], "bid": [2.0], "ask": [2.2]}),
        100.0, 365, r=1000.0,
    ) is None
    df_bad_strike = pd.DataFrame({"strike": ["bozuk", "100"], "bid": [float("nan"), 2.4], "ask": [1.0, 2.6], "lastPrice": [1.0, 2.5]})
    assert oa.estimate_atm_iv(True, df_bad_strike, 30) is None
    iv_val = oa.estimate_atm_iv(100.0, df_bad_strike, 30)
    assert iv_val is None or math.isfinite(iv_val)

    idx = pd.date_range("2026-12-10 09:30", periods=70, freq="1h")
    bars = pd.DataFrame(
        {"open": np.full(70, 100.0), "high": np.full(70, 102.0), "low": np.full(70, 99.0),
         "close": np.r_[np.full(69, 100.0), 0.0], "volume": np.full(70, 1000.0)},
        index=idx,
    )
    fake_prov = SimpleNamespace(get_bars=lambda sym, interval, lookback_bars=250: bars)
    monkeypatch.setattr(ae, "_provider", lambda: fake_prov)
    monkeypatch.setattr(sent_mod, "load_history", lambda s: pd.DataFrame({"score": [float("nan")]}, index=pd.to_datetime(["2026-12-10"])))
    monkeypatch.setattr(sent_mod, "sentiment_signal", lambda h, i: ("WAIT", ["test"]))
    monkeypatch.setattr(ec, "get_company_events", lambda s, **k: ec.CompanyEvents(symbol=s))
    import nihai.data.insider as insider_mod

    monkeypatch.setattr(insider_mod, "insider_events", lambda s: pd.DataFrame())
    monkeypatch.setattr(insider_mod, "insider_signal", lambda ev, idx: ("WAIT", ["yok"]))

    app = FastAPI()
    app.include_router(ae.router)
    client = TestClient(app)

    r_intel = client.get("/api/intel/symbol?symbol=AAPL&interval=1h")
    assert r_intel.status_code == 200
    d_intel = r_intel.json()
    json.dumps(d_intel, allow_nan=False)
    assert d_intel["sentiment"]["last_score"] == 0.0
    assert d_intel["market_structure"]["ssr_active"] is None

    r_ext = client.get("/api/indicators/extended?symbol=AAPL&interval=1h")
    assert r_ext.status_code == 200
    d_ext = r_ext.json()
    assert d_ext["ok"] is True and d_ext["price"] == pytest.approx(100.0)

    calls = pd.DataFrame({"strike": [100.0], "bid": [2.0], "ask": [2.4], "lastPrice": [2.2], "volume": [100], "openInterest": [500], "impliedVolatility": [0.25]})
    puts = pd.DataFrame(columns=["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"])
    chain = {"calls": calls, "puts": puts, "underlying_price": 100.0, "expiry": "2027-01-15", "all_expiries": ["2027-01-15"]}
    fake_prov_opt = SimpleNamespace(get_option_chain=lambda s, e=None: chain)
    monkeypatch.setattr(ae, "_provider", lambda: fake_prov_opt)
    monkeypatch.setattr(ivh, "get_iv_rank", lambda s, iv: SimpleNamespace(iv_rank=50.0, confidence="OK", sample_size=252))
    monkeypatch.setattr(ec, "ex_dividend_context", lambda s: (5, 1.0))

    r_opt = client.get("/api/options/chain?symbol=AAPL")
    assert r_opt.status_code == 200
    d_opt = r_opt.json()
    json.dumps(d_opt, allow_nan=False)
    assert "early_exercise" in d_opt and d_opt["early_exercise"]["atm_strike"] == pytest.approx(100.0)


# =========================================================================== 13Y-5
def test_185_13y5_bolunme_ters_bolunme_alpaca_ve_hata_temizligi(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.risk import bolunme as B

    B._ONBELLEK["ZOMBIE"] = (float("-inf"), (date(2025, 1, 1), 2.0))
    import yfinance as yf

    class _BadTicker:
        def __init__(self, s: str) -> None:
            pass

        @property
        def splits(self):
            raise RuntimeError("ag yok")

    monkeypatch.setattr(yf, "Ticker", _BadTicker)
    assert B.son_bolunme("ZOMBIE") is None
    assert "ZOMBIE" not in B._ONBELLEK

    pos = VirtualPosition(
        symbol="AAPL", asset_type="stock", side="LONG", quantity=1,
        entry_price=10.0, entry_time=date(2026, 12, 1), stop=9.0, target=12.0, last_mark=10.0,
    )
    assert B.bolunme_uygula(pos, None, date(2026, 12, 10), True) is None  # type: ignore[arg-type]
    oz = B.bolunme_uygula(pos, None, date(2026, 12, 10), 0.1)
    assert oz is not None and oz["tasfiye"] is True and pos.quantity == 1

    closed_calls: list[tuple[object, float, str, object]] = []

    class _FakePmgr:
        def __init__(self, positions: list[VirtualPosition]) -> None:
            self.portfolio = PortfolioState(10_000.0, 10_000.0, 10_000.0, open_positions=positions)
            self.trackers = {}

        def _close(self, p: VirtualPosition, px: float, trigger: str, now: object) -> None:
            closed_calls.append((p.symbol, px, trigger, now))
            if p in self.portfolio.open_positions:
                self.portfolio.open_positions.remove(p)

    pm = _FakePmgr([pos])
    pos.bolunme_uygulanan = ""
    uyg = B.acik_pozisyon_bolunmeleri(
        pm, datetime(2026, 12, 11, 10, 0),  # type: ignore[arg-type]
        getir=lambda s: [(date(2026, 12, 10), 0.1)],
    )
    assert len(uyg) == 1 and closed_calls and closed_calls[0][2] == "REVERSE_SPLIT_CASH_IN_LIEU"
    assert pm.portfolio.open_positions == []

    # Normal bölünmede eski 5-anahtar sözlük korunur
    pos2 = VirtualPosition(
        symbol="NVDA", asset_type="stock", side="LONG", quantity=10,
        entry_price=100.0, entry_time=date(2026, 12, 1), stop=90.0, target=120.0,
    )
    oz2 = B.bolunme_uygula(pos2, None, date(2026, 12, 10), 2.0)
    assert oz2 is not None and set(oz2.keys()) == {"symbol", "tarih", "oran", "adet", "kesir"}

    # _alpaca_bolunmeleri BRK-B ↔ BRK.B eşlemesi + datetime → date
    seen_req: list[object] = []

    class _FakeCli:
        def get_corporate_actions(self, req):
            seen_req.append(req.symbols)
            return SimpleNamespace(data={"forward_splits": [SimpleNamespace(symbol="BRK.B", ex_date=datetime(2026, 12, 10, 0, 0), new_rate=2.0, old_rate=1.0)]})

    monkeypatch.setattr(B, "_alpaca_istemci", lambda: _FakeCli())
    res = B._alpaca_bolunmeleri(["BRK-B"], date(2026, 12, 11))
    assert seen_req and "BRK.B" in seen_req[0]
    assert res is not None and res["BRK-B"] == [(date(2026, 12, 10), 2.0)]


# =========================================================================== 13Y-6
def test_185_13y6_main_bolunme_kontrol_ve_breaker_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.execution import main as M
    from nihai.risk import bolunme as B

    M._BOLUNME["t"] = float("-inf")
    pm_empty = SimpleNamespace(portfolio=PortfolioState(10_000.0, 10_000.0, 10_000.0))
    assert M._bolunme_kontrol(pm_empty) == []
    assert M._BOLUNME["t"] == float("-inf")

    pm_one = SimpleNamespace(
        portfolio=PortfolioState(
            10_000.0, 10_000.0, 10_000.0,
            open_positions=[VirtualPosition("AAPL", "stock", "LONG", 5, 100.0, date(2026, 12, 1))],
        ),
        trackers={},
    )
    monkeypatch.setattr(B, "bolunmeler_toplu", lambda a, b: (_ for _ in ()).throw(RuntimeError("ag")))
    with pytest.raises(RuntimeError):
        M._bolunme_kontrol(pm_one)
    assert M._BOLUNME["t"] == float("-inf")

    src_loop = inspect.getsource(M.run_loop)
    assert src_loop.index("_bolunme_kontrol(pmgr)") < src_loop.index("pmgr.update_all_with_quotes")

    # scan_symbol breaker=None ile çökmez
    idx = pd.date_range("2026-12-10 09:30", periods=40, freq="1h", tz="America/New_York")
    df_h = pd.DataFrame(
        {"open": np.full(40, 100.0), "high": np.full(40, 101.0), "low": np.full(40, 99.0),
         "close": np.full(40, 100.0), "volume": np.full(40, 1000.0)},
        index=idx,
    )
    from nihai.signals.strategy import Signal, SignalAction

    sig = Signal(
        action=SignalAction.LONG, symbol="AAPL", price=100.0, stop=95.0, target=110.0,
        rr_ratio=2.0, quality_score=0.9, reasons=["OK"],
    )
    prov = SimpleNamespace(
        get_bars=lambda s, iv, lookback_bars=120: df_h,
        get_quote=lambda s: Quote("AAPL", 99.9, 100.1, 100.0, datetime(2026, 12, 10, 12, 0)),
        is_quote_healthy=lambda q: (True, "OK"),
        get_option_chain=lambda s, e=None: None,
    )
    st_mock = SimpleNamespace(
        kill_switch_active=False,
        cooldown_active=lambda s, n: False,
        symbol_cooldowns={},
        good_faith_warning=lambda x: (False, ""),
        set_cooldown=lambda s, n: None,
        wash_sale_check=lambda s, n, k: (False, ""),
    )
    rm_cagrilar: list[float] = []
    rm_mock = SimpleNamespace(
        size_stock=lambda *a, **k: rm_cagrilar.append(1.0) or SimpleNamespace(approved=False, reason="TEST_CAP", sizing={}),
        regime_label="BULLISH",
        regime_multiplier=1.0,
    )
    pm_mock = SimpleNamespace(
        portfolio=PortfolioState(10_000.0, 10_000.0, 10_000.0),
        slip=SimpleNamespace(apply_entry=lambda px, *a, **k: px),
    )
    import nihai.data.data_provider as dp_mod

    monkeypatch.setattr(M, "can_enter_new_position", lambda *a, **k: (True, "OPEN"))
    monkeypatch.setattr(M, "event_guard", lambda s: (False, ""))
    monkeypatch.setattr(M, "corporate_action_guard", lambda s: (False, ""))
    monkeypatch.setattr(dp_mod, "asset_flags", lambda s, p: None)
    monkeypatch.setattr(M, "generate_signal", lambda *a, **k: sig)
    monkeypatch.setattr(M, "OPTION_MODE", "stock")
    monkeypatch.setattr(M, "log_signal", lambda *a, **k: None)
    monkeypatch.setattr(M, "log_block", lambda *a, **k: None)
    monkeypatch.setattr(M.shadow_bridge, "evaluate", lambda *a, **k: None)
    M.scan_symbol("AAPL", prov, rm_mock, st_mock, None, pm_mock)
    assert rm_cagrilar == [1.0]


# =========================================================================== 13Y-7
def test_185_13y7_short_ssr_ve_market_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.data import market_structure as MS
    from nihai.execution import main as M
    from nihai.signals.strategy import Signal, SignalAction

    assert MS.ssr_active(100.0, -5.0) is False
    assert MS.ssr_active(100.0, float("-inf")) is False
    assert MS.ssr_active(0.0, 0.0) is False

    df_nan = pd.DataFrame({"close": [100.0, 100.0, float("nan")]}, index=pd.date_range("2026-12-08", periods=3))
    blk, why = MS.halt_or_luld_guard(df_nan)
    assert blk is True and why == "BAR_NOT_FINITE"

    # scan_symbol SHORT SSR: df_d bugünkü kısmi barı atlamış olsa bile T-1 kapanışı (100) vs quote.last (88) yakalar
    htf_idx = pd.to_datetime(["2026-12-10 15:00", "2026-12-11 10:00"])
    df_h = pd.DataFrame(
        {"open": [100.0, 90.0], "high": [101.0, 90.5], "low": [99.5, 88.0], "close": [100.0, 88.5], "volume": [1000.0, 1000.0]},
        index=htf_idx,
    )
    df_d = pd.DataFrame(
        {"open": [119.0, 100.0], "high": [121.0, 101.0], "low": [118.0, 99.0], "close": [120.0, 100.0], "volume": [1e5, 1e5]},
        index=pd.to_datetime(["2026-12-09", "2026-12-10"]),
    )
    sig = Signal(
        action=SignalAction.SHORT, symbol="TSLA", price=88.0, stop=92.0, target=80.0,
        rr_ratio=2.0, quality_score=0.9, reasons=["SHORT_OK"],
    )
    blocks: list[str] = []
    prov = SimpleNamespace(
        get_bars=lambda s, iv, lookback_bars=120: df_d if iv == "1d" else df_h,
        get_quote=lambda s: Quote("TSLA", 87.9, 88.1, 88.0, datetime(2026, 12, 11, 10, 0)),
        is_quote_healthy=lambda q: (True, "OK"),
        get_option_chain=lambda s, e=None: None,
    )
    st_mock = SimpleNamespace(
        kill_switch_active=False, cooldown_active=lambda s, n: False,
        symbol_cooldowns={}, good_faith_warning=lambda x: (False, ""), set_cooldown=lambda s, n: None,
        wash_sale_check=lambda s, n, k: (False, ""),
    )
    rm_mock = SimpleNamespace(size_stock=lambda *a, **k: SimpleNamespace(approved=False, reason="STOP", sizing={}))
    pm_mock = SimpleNamespace(portfolio=PortfolioState(10_000.0, 10_000.0, 10_000.0), slip=SimpleNamespace(apply_entry=lambda px, *a, **k: px))
    import nihai.data.data_provider as dp_mod

    monkeypatch.setattr(M, "now_et_naive", lambda: datetime(2026, 12, 11, 10, 5))
    monkeypatch.setattr(M, "can_enter_new_position", lambda *a, **k: (True, "OPEN"))
    monkeypatch.setattr(M, "event_guard", lambda s: (False, ""))
    monkeypatch.setattr(M, "corporate_action_guard", lambda s: (False, ""))
    monkeypatch.setattr(dp_mod, "asset_flags", lambda s, p: None)
    monkeypatch.setattr(M, "generate_signal", lambda *a, **k: sig)
    monkeypatch.setattr(M, "OPTION_MODE", "stock")
    monkeypatch.setattr(M, "log_signal", lambda *a, **k: None)
    monkeypatch.setattr(M, "log_block", lambda k, m: blocks.append(k))
    monkeypatch.setattr(M.shadow_bridge, "evaluate", lambda *a, **k: None)
    M.scan_symbol("TSLA", prov, rm_mock, st_mock, None, pm_mock)
    assert "SSR_NOTICE" in blocks


# =========================================================================== 13Y-8
def test_185_13y8_api_quant_slots_dst() -> None:
    import nihai.web.api_quant as aq

    idx = pd.DatetimeIndex([
        pd.Timestamp("2026-01-15 14:30:00", tz=UTC),
        pd.Timestamp("2026-07-15 13:30:00", tz=UTC),
    ])
    slots = aq._slots(idx, "15m")
    assert list(slots) == [570, 570]


# =========================================================================== 13Y-9
def test_185_13y9_takvim_nbellek_ve_sembol_normalizasyonu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.data import event_calendar as ec
    from nihai.data import market_calendar as mc
    from nihai.data import nasdaq_calendar as nc

    eski = ec.CompanyEvents(symbol="AAPL", next_earnings=date(2026, 11, 1), source="old")
    ec._MEM["AAPL"] = (datetime.now(), eski)
    monkeypatch.setattr(ec, "_cache_path", lambda sym: tmp_path / f"{sym}.json")
    monkeypatch.setattr(ec, "_fetch_yfinance_events", lambda sym: (None, None, None, False, None))
    monkeypatch.setattr(ec, "_nasdaq_fallback", lambda sym: (None, None, False))

    ce = ec.get_company_events("AAPL", refresh=True)
    assert "AAPL" not in ec._MEM
    assert ce.next_earnings is None

    monkeypatch.setattr(mc, "now_et_naive", lambda: datetime(2026, 12, 13, 10, 0))
    monkeypatch.setattr(
        nc,
        "fetch_earnings_for_date",
        lambda d, **k: [nc.NasdaqEarnings(symbol="AAPL", date=d, timing="AMC")] if d == date(2026, 12, 14) else [],
    )
    durum: dict = {}
    kayit = nc.get_next_earnings("  aapl ", durum=durum)
    assert kayit is not None and kayit.date == date(2026, 12, 14) and durum.get("tam") is True


# =========================================================================== 13Y-10
def test_185_13y10_web_dashboard_html_guvenlik_ve_durum() -> None:
    html = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
    assert "escapeHtml(d.msg ||" in html
    assert "escapeHtml(c.feature)" in html
    assert 'title="${escapeHtml(m.n_folds_done' in html
    assert "escapeHtml(atm.iv_rank_confidence" in html
    assert '<div class="v" style="font-size:0.9rem;">${escapeHtml(text)}</div>' in html
    assert "encodeURIComponent(exp)" in html
    assert "sel.dataset.sym !== (d.symbol || '')" in html
    assert 'id="qm-flow-note"' in html and "d.notlar.map(escapeHtml)" in html


# =========================================================================== 13O-1..13O-3
def test_185_13o1_iv_history_sirali_kolon_ve_kilit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib

    import nihai.atomic_io as atomic_io
    import nihai.data.iv_history as ivh
    import nihai.data.market_calendar as mc

    monkeypatch.setattr(ivh, "IV_HIST_DIR", tmp_path)
    monkeypatch.setattr(mc, "now_et_naive", lambda: datetime(2026, 12, 11, 15, 0))

    (tmp_path / "BAD.csv").write_text("foo,bar\n1,2\n", encoding="utf-8")
    res_bad = ivh.get_iv_rank("BAD", 0.3)
    assert res_bad.confidence == "NO_HISTORY"

    (tmp_path / "SORT.csv").write_text("date,iv\n2026-12-10,0.90\n2026-12-01,0.10\n", encoding="utf-8")
    res_sort = ivh.get_iv_rank("SORT", 0.50)
    assert res_sort.sample_size == 2 and res_sort.iv_rank == pytest.approx(50.0)

    kilit_cagri: list[Path] = []
    orig_lock = atomic_io.dosya_kilidi

    @contextlib.contextmanager
    def _spy_lock(p: Path):
        kilit_cagri.append(p)
        with orig_lock(p):
            yield

    monkeypatch.setattr(atomic_io, "dosya_kilidi", _spy_lock)
    ivh.append_iv_today("LOCKED", 0.25)
    assert len(kilit_cagri) == 1 and kilit_cagri[0].name == "LOCKED.csv"


def test_185_13o2_fda_calendar_kimlik_ayrimi() -> None:
    from nihai.data import fda_calendar as fda

    mentions = [
        {"ticker": None, "company": "Alpha Bio", "file_date": "2026-12-01", "pdufa_date": "2026-12-20", "precision": "day", "revised": False},
        {"ticker": None, "company": "Beta Bio", "file_date": "2026-12-01", "pdufa_date": "2026-12-20", "precision": "day", "revised": False},
        {"ticker": None, "company": "Alpha Bio", "file_date": "2026-12-05", "pdufa_date": "2027-02-01", "precision": "day", "revised": True},
        {"ticker": None, "company": "", "file_date": "2026-12-01", "pdufa_date": "2026-12-20", "precision": "day", "revised": False},
    ]
    up = fda._upcoming(mentions, date(2026, 12, 13))["upcoming"]
    by_co = {(r["company"], r["pdufa_date"]): r for r in up}
    assert len(by_co) == 4
    assert by_co[("Alpha Bio", "2026-12-20")]["possibly_superseded"] is True
    assert by_co[("Beta Bio", "2026-12-20")]["possibly_superseded"] is False
    assert by_co[("", "2026-12-20")]["possibly_superseded"] is False


def test_185_13o3_indicators_pivot_points_nan() -> None:
    from nihai.signals.indicators import pivot_points

    df = pd.DataFrame({"high": [105.0, float("nan")], "low": [95.0, 96.0], "close": [100.0, 99.0]})
    assert pivot_points(df) == {}
