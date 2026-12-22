"""Tur-161 — 11. nesil kırmızı takım (Paket B: Web, Yürütme, Risk, Opsiyon ve Veri) kilitleri.

Tüm testler geçici dizinde çalışır; canlı data/ ve logs/ klasörlerine dokunmaz.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient


# =========================================================================== 11K-4 — Flatten / Close Atomikliği & NaN
def test_161_11k4_acil_fiyat_ve_anlik_kapanis_nan_inf_gecirmez():
    from nihai.data.data_provider import Quote
    from nihai.risk.position_manager import PositionManager
    from nihai.risk.risk_manager import VirtualPosition
    from nihai.web import web_dashboard as wd

    now = datetime(2026, 6, 15, 10, 0)
    pos_inf = VirtualPosition(
        "BADINF", "stock", "LONG", 10, 100.0, now,
        stop=95.0, target=110.0, last_mark=float("inf"),
    )

    class BadProv:
        def get_quote(self, _sym):
            return Quote("BADINF", 100.0, float("inf"), float("inf"), now)

    assert PositionManager._acil_fiyat(BadProv(), pos_inf) == 100.0

    pos_nan = VirtualPosition(
        "AAPL", "stock", "LONG", 10, 100.0, now,
        stop=95.0, target=110.0, last_mark=float("nan"),
    )
    assert wd._anlik_kapanis_fiyati(BadProv(), pos_nan) is None          # Tur-204: yedek kapanış anında seçilir
    assert PositionManager._acil_fiyat(None, pos_nan) == 100.0


def test_161_11k4_close_ve_flatten_all_bozuk_ekspiri_ve_kismi_hatada_korur(monkeypatch, tmp_path):
    from nihai.data.data_provider import Quote
    from nihai.execution import state as st_mod
    from nihai.risk.position_manager import PositionManager
    from nihai.risk.risk_manager import PortfolioState, VirtualPosition
    from nihai.signals import signal_engine as se
    from nihai.web import web_dashboard as wd

    now = datetime(2026, 6, 15, 10, 0)

    # 1) _close bozuk expiry ile pozisyonu silip callback/raporu kaybetmez
    pf_bad = PortfolioState(
        25_000.0, 25_000.0, 25_000.0,
        open_positions=[
            VirtualPosition(
                "AAPL", "option", "LONG", 1, 5.0, now,
                stop=2.5, target=10.0, option_type="c",
                expiry="NOT-A-DATE", strike=200.0,
            ),
        ],
    )
    pm_bad = PositionManager(pf_bad, record_logs=False)
    fired = []
    pm_bad._on_close_callbacks.append(fired.append)
    ce = pm_bad.force_close(pf_bad.open_positions[0], 6.0, "MANUAL", now)
    assert ce.pos.symbol == "AAPL"
    assert pf_bad.open_positions == []
    assert len(fired) == 1

    # 2) flatten_all ilk/orta pozisyon hata verse bile tüm pozisyonları kapatır
    pf_flat = PortfolioState(
        25_000.0, 25_000.0, 25_000.0,
        open_positions=[
            VirtualPosition("AAPL", "stock", "LONG", 10, 100.0, now, stop=95.0, target=110.0, last_mark=102.0),
            VirtualPosition("BADINF", "stock", "LONG", 10, 100.0, now, stop=95.0, target=110.0, last_mark=float("inf")),
            VirtualPosition("MSFT", "stock", "LONG", 10, 200.0, now, stop=190.0, target=220.0, last_mark=205.0),
        ],
    )

    class ProvInf:
        def get_quote(self, s):
            if s == "BADINF":
                return Quote(s, 100.0, float("inf"), float("inf"), now)
            return Quote(s, 101.9, 102.1, 102.0, now)

    pm_flat = PositionManager(pf_flat, record_logs=False)
    closed = pm_flat.flatten_all(ProvInf(), now)
    assert [c.pos.symbol for c in closed] == ["AAPL", "BADINF", "MSFT"]
    assert pf_flat.open_positions == []

    # 3) POST /api/flatten kısmi hata olsa bile finally ile kapananları kaydeder
    pano_dir = tmp_path / "pano"
    pano_dir.mkdir()
    store = st_mod.StateStore(path=pano_dir / "state.json")
    store.load_or_init(25_000.0)
    store.portfolio.open_positions = [
        VirtualPosition("AAPL", "stock", "LONG", 10, 100.0, now, stop=95.0, target=110.0, last_mark=102.0),
        VirtualPosition("MSFT", "stock", "LONG", 10, 200.0, now, stop=190.0, target=220.0, last_mark=205.0),
    ]
    store.save()

    monkeypatch.setattr(wd, "_CANLI", {})
    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    monkeypatch.setattr(st_mod, "STATE_FILE", pano_dir / "state.json")
    monkeypatch.setattr(wd, "DATA_DIR", pano_dir)
    monkeypatch.setattr(se, "TRADES_CSV", pano_dir / "trades.csv")
    monkeypatch.setattr(wd, "_analysis_provider", lambda: ProvInf())
    monkeypatch.setattr(wd, "_islem_saglayici", lambda: ProvInf())

    monkeypatch.setattr("nihai.risk.temettu.kurumsal_takvim", lambda *_a: ({}, {}))      # Tur-204: ağsız takvim
    eski_flatten = PositionManager.flatten_all

    def kismi_patlayan_flatten(self, provider, now_arg, reason="FLATTEN_ALL", fiyatlar=None):
        p0 = self.portfolio.open_positions[0]
        self.force_close(p0, 102.0, reason, now_arg)
        # İlk pozisyon kapandıktan sonra beklenmedik istisna simülasyonu
        raise RuntimeError("simule edilmis kismi ariza")

    monkeypatch.setattr(PositionManager, "flatten_all", kismi_patlayan_flatten)
    try:
        client = TestClient(wd.app, raise_server_exceptions=False)
        resp = client.post("/api/flatten")
        assert resp.status_code == 500
    finally:
        monkeypatch.setattr(PositionManager, "flatten_all", eski_flatten)

    reloaded = st_mod.StateStore(path=pano_dir / "state.json")
    reloaded.load_or_init(25_000.0)
    # finally bloğu store.save() çalıştırdığı için kapanan AAPL dirilmemelidir
    assert [p.symbol for p in reloaded.portfolio.open_positions] == ["MSFT"]


# =========================================================================== 11K-5 — RiskManager NaN & Opsiyon Tipi
def test_161_11k5_risk_manager_nan_ve_buyuk_harf_opsiyon_kilitli(monkeypatch):
    import nihai.risk.risk_manager as rm_mod
    from nihai.risk.options_analyzer import GreekSet
    from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition

    orig = rm_mod.CONFIG
    try:
        # 1) Büyük harfli "C" çağrısı long call (=+1) olarak işlenip yönsel tavanı aşamaz
        rm_mod.CONFIG = replace(orig, portfolio=replace(orig.portfolio, max_net_directional_pct=0.10))
        pf_dir = PortfolioState(
            25_000.0, 25_000.0, 25_000.0,
            open_positions=[
                VirtualPosition(
                    "SPY", "stock", "LONG", 25, 100.0, datetime(2026, 6, 15, 10, 0),
                    stop=95.0, target=110.0, last_mark=100.0,
                ),
            ],
        )
        vp_upper = VirtualPosition("QQQ", "option", "LONG", 1, 2.0, date(2026, 6, 15), option_type="C", last_mark=float("nan"))
        assert vp_upper.directional_sign == 1
        assert rm_mod._isaretli_nominal(vp_upper) == pytest.approx(200.0)

        gs = GreekSet(delta=0.5, gamma=0.02, theta=-0.05, vega=0.1, iv=0.25)
        rc_lower = RiskManager(pf_dir).size_long_option(2.0, gs, symbol="AAPL", option_type="c")
        rc_upper = RiskManager(pf_dir).size_long_option(2.0, gs, symbol="AAPL", option_type="C")
        assert rc_lower.approved is False
        assert rc_upper.approved is False

        # 2) equity=NaN iken daily_max_loss_pct=0 olsa bile fail-closed ve _magnitude_cap_units=0
        rm_mod.CONFIG = replace(orig, risk=replace(orig.risk, daily_max_loss_pct=0.0, max_drawdown_halt=0.10))
        rm_nan = RiskManager(PortfolioState(equity=float("nan"), cash_balance=25_000.0, ath_equity=25_000.0))
        assert rm_nan._entry_blocked() == "INVALID_PORTFOLIO_STATE"
        assert rm_nan._magnitude_cap_units(100.0, 1.0, 1)[0] == 0.0
        rc_eq = rm_nan.size_stock(entry=100.0, stop=95.0, symbol="AAPL")
        assert rc_eq.approved is False and rc_eq.reason == "INVALID_PORTFOLIO_STATE"

        # 3) cash_balance=NaN iken _entry_blocked & size_stock fail-closed
        rm_cash = RiskManager(PortfolioState(equity=25_000.0, cash_balance=float("nan"), ath_equity=25_000.0))
        assert rm_cash._entry_blocked() == "INVALID_PORTFOLIO_STATE"
        rc_cash = rm_cash.size_stock(100.0, 99.0, symbol="AAPL")
        assert rc_cash.approved is False and rc_cash.reason == "INVALID_PORTFOLIO_STATE"
    finally:
        rm_mod.CONFIG = orig


# =========================================================================== 11Y-7 — _GET_YAN_ETKI 10 Yeni Ağır GET Ucu
def test_161_11y7_get_yan_etki_on_uc_tokende_ve_csfr_de_engellenir(monkeypatch):
    from nihai.web import web_dashboard as wd

    client = TestClient(wd.app)
    yeni_uclar = (
        "/api/quant/vol",
        "/api/quant/vol_cone",
        "/api/quant/regime",
        "/api/quant/mc",
        "/api/var",
        "/api/analyze",
        "/api/intel/macro",
        "/api/indicators/extended",
        "/api/bars",
        "/api/quote",
    )
    for yol in yeni_uclar:
        assert wd._GET_YAN_ETKI[yol] == (None, True)
        monkeypatch.setattr(wd, "WEB_TOKEN", "")
        assert client.get(yol, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403, yol
        monkeypatch.setattr(wd, "WEB_TOKEN", "tur161-gizli")
        assert client.get(yol).status_code == 401, yol


# =========================================================================== 11Y-8 — AlpacaStreamProvider Sonlu/Pozitif Kotasyon & Bar Koruması
def test_161_11y8_alpaca_stream_nan_inf_negatif_bar_ve_kotasyon_atlar():
    from nihai.data.alpaca_stream_provider import AlpacaStreamProvider
    from nihai.data.data_provider import Quote

    now = datetime(2026, 6, 15, 10, 0)

    class NaNRest:
        name = "nan_rest"

        def get_bars(self, symbol, interval, lookback_bars=200):
            idx = pd.date_range("2026-06-01", periods=5, freq="1d")
            return pd.DataFrame({
                "open": 100.0, "high": 101.0, "low": 99.0,
                "close": [100.0, 100.0, 100.0, 100.0, float("inf")], "volume": 10.0,
            }, index=idx)

        def get_quote(self, symbol):
            return Quote(symbol=symbol, bid=float("nan"), ask=float("inf"), last=float("inf"), timestamp=now)

    prov = AlpacaStreamProvider(symbols=["AAPL"], rest=NaNRest())
    asyncio.run(prov._on_bar(SimpleNamespace(symbol="AAPL", timestamp=now, open=float("nan"), high=101.0, low=99.0, close=100.0, volume=10.0)))
    asyncio.run(prov._on_quote(SimpleNamespace(symbol="AAPL", timestamp=now, bid_price=float("nan"), ask_price=105.0)))
    asyncio.run(prov._on_quote(SimpleNamespace(symbol="AAPL", timestamp=now, bid_price=106.0, ask_price=105.0)))
    status = prov.stream_status()
    assert status["buffers"].get("AAPL", {}).get("used", 0) == 0
    assert prov._quotes.get("AAPL") is None
    assert prov._ref_close("AAPL") is None
    assert prov.get_quote("AAPL") is None


# =========================================================================== 11Y-9 — macro_regime.panel TZ & NaT
def test_161_11y9_macro_panel_tz_aware_grid_ve_nat_cokmez(monkeypatch):
    from nihai.data import macro_regime as mr

    g = ["2026-09-01", "2026-09-02"]
    s = pd.Series([-0.5, -0.4], index=pd.DatetimeIndex(g), name="NFCI", dtype=float)
    monkeypatch.setattr(mr.fred_data, "get", lambda series, **kw: s if series == "NFCI" else pd.Series(dtype=float))
    monkeypatch.setattr("nihai.data.alpaca_history.get_history", lambda *a, **k: pd.DataFrame())

    grid_utc = pd.DatetimeIndex(["2026-09-01", "2026-09-02", "NaT"], tz="UTC")
    out = mr.panel(lag=False, today=pd.Timestamp("2026-09-07", tz="UTC"), grid=grid_utc)
    assert "nfci" in out.columns
    assert out["nfci"].iloc[0] == pytest.approx(-0.5)


# =========================================================================== 11Y-10 — StateStore Ledger/Save/Cooldown/GoodFaith
def test_161_11y10_state_ledger_save_cooldown_ve_committed_nakit(tmp_path, monkeypatch):
    from nihai.execution import state as st_mod
    from nihai.risk.risk_manager import VirtualPosition
    from nihai.signals import signal_engine as se

    # 1) _day_trades_from_ledger bozuk tarih satırını atlayıp geçerli satırı tutar
    csv_path = tmp_path / "trades.csv"
    today_s = date.today().isoformat()
    csv_path.write_text(
        f"symbol,entry_time,exit_time,pnl\n"
        f"BAD,BOZUK-TARIH,BOZUK-TARIH,10\n"
        f"AAPL,{today_s}T10:00:00,{today_s}T11:00:00,25\n",
        encoding="utf-8",
    )
    store = st_mod.StateStore(path=tmp_path / "state.json")
    store.load_or_init(25_000.0)
    dts = store._day_trades_from_ledger()
    assert dts == [date.today()]

    # 2) save() NaN içeren state'i strict JSON (NaN tokensiz) yazar
    store.portfolio.daily_pnl = float("nan")
    store.save()
    raw = (tmp_path / "state.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    parsed = json.loads(raw)
    assert parsed["portfolio"]["daily_pnl"] is None

    # 3) cooldown_active karışık tz-aware (+03:00 / UTC) ve tz-naive nesnelerde TypeError atmaz
    ts_utc = datetime(2026, 6, 15, 10, 0, tzinfo=UTC)
    store.symbol_cooldowns["AAPL"] = ts_utc
    now_naive_et = datetime(2026, 6, 15, 6, 5)          # Tur-201: dilimsiz = ET (10:05 UTC)
    assert store.cooldown_active("AAPL", now_naive_et) is True
    now_far = datetime(2026, 6, 20, 10, 5)
    assert store.cooldown_active("AAPL", now_far) is False

    # 4) good_faith_warning açık LONG pozisyonlara bağlı nakdi düşer
    store2 = st_mod.StateStore(path=tmp_path / "state2.json")
    store2.load_or_init(20_000.0)
    store2.portfolio.unsettled_cash = 5_000.0
    store2.portfolio.open_positions = [
        VirtualPosition("AAPL", "stock", "LONG", 120, 100.0, datetime(2026, 6, 15, 10, 0), stop=95.0, target=110.0),
    ]
    # cash_balance=20_000, committed=12_000, unsettled=5_000 -> settled = 3_000; 4_000 alımda uyarı!
    warn, msg = store2.good_faith_warning(4_000.0)
    assert warn is True and "_settled_3000" in msg


# =========================================================================== 11Y-11 — Gölge Kasa / AI Advisor / Prob Sizing Sonluluk
def test_161_11y11_golge_kasalar_ve_prob_sizing_nan_inf_gecirmez(monkeypatch, tmp_path):
    from nihai.execution import ai_advisor
    from nihai.execution import golge_kasalar as gk
    from nihai.risk.prob_sizing import prob_to_size_mult
    from nihai.signals.strategy import Signal, SignalAction

    monkeypatch.setenv("TUR161_TEST_ENVF", "nan")
    assert gk._envf("TUR161_TEST_ENVF", 0.5) == 0.5
    assert ai_advisor._envf("TUR161_TEST_ENVF", 0.5) == 0.5
    monkeypatch.setenv("TUR161_TEST_ENVF", "inf")
    assert gk._envf("TUR161_TEST_ENVF", 0.5) == 0.5

    # NaN eşik / NaN posterior karar çekirdeğinde fail-closed
    ok, mult, _ = gk.karar("meta_kapi", gk.Olcum(meta_p=0.9), meta_esik=float("nan"), noral_esik=None)
    assert ok is False and mult == 0.0
    ok2, mult2, _ = gk.karar("ai_karar", gk.Olcum(ai_veto=0, ai_action="ABSTAIN", ai_post=float("nan")),
                             meta_esik=0.5, noral_esik=None)
    assert ok2 is False and mult2 == 0.0
    ok3, mult3, _ = gk.karar("noral", gk.Olcum(noral_p=0.9), meta_esik=0.5, noral_esik=float("nan"))
    assert ok3 is False and mult3 == 0.0

    # Motor._bar open=NaN geldiğinde Slippage.apply_entry öncesi rr_kapisi sayar
    idx = pd.date_range("2026-09-28 14:00", periods=3, freq="1min")
    df = pd.DataFrame({
        "open": [100.0, 100.0, float("nan")],
        "high": [100.2, 100.2, 100.2],
        "low": [99.8, 99.8, 99.8],
        "close": [100.0, 100.0, 100.0],
        "volume": [1000.0, 1000.0, 1000.0],
    }, index=idx)
    monkeypatch.setattr(
        gk, "aday",
        lambda sym, d, shared=None: Signal(SignalAction.LONG, sym, 100.0, 99.0, 103.0, reasons=["t"])
        if len(d) == 2 else None,
    )
    monkeypatch.setattr(gk, "olc", lambda *a, **kw: gk.Olcum(meta_p=0.9))
    motor = gk.Motor(kok=tmp_path, bakiye=1_000_000.0)
    for step in range(3):
        motor.bar_isle("AAA", df.iloc[: step + 1], simdi=(idx[step] + pd.Timedelta(seconds=61)).to_pydatetime())
    assert motor.sayac["rr_kapisi"] >= 1

    # prob_to_size_mult bozuk p_lo / p_hi / floor / cap ile daima sonlu döner
    res = prob_to_size_mult(0.55, p_lo=float("nan"), p_hi=float("inf"), floor=float("nan"), cap=float("nan"))
    assert math.isfinite(res) and 0.0 <= res <= 1.0


# =========================================================================== 11O-5..10 & 11D-1
def test_161_11o5_bayes_kelly_n_tavani():
    from nihai.web import api_quant as aq

    out = aq._bayes_kelly_ozet(0.55, 1.5, 20_000_000, 0.5)
    assert out is None


def test_161_11o6_telegram_loop_hata_ve_eksik_guncellemede_yasar(monkeypatch):
    from nihai.notifier import telegram_bot as tb

    cl = tb.CommandListener(chat_id="123", handlers={"ping": lambda _arg: "pong"})
    calls = {"n": 0}

    def sahte_updates(_offset):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("gecici ag hatasi")
        if calls["n"] == 2:
            cl.stop()
            return [
                "bozuk-oge",
                {"message": None},
                {"update_id": 99, "message": {"chat": None, "text": "/ping"}},
            ]
        cl.stop()
        return []

    monkeypatch.setattr(tb, "_get_updates", sahte_updates)
    cl._loop()
    assert calls["n"] >= 2 and cl._offset == 100


def test_161_11o7_ve_11o8_prediction_tracker_ve_live_predict(monkeypatch):
    from nihai.execution import live_predict_service as lps
    from nihai.execution import prediction_tracker as pt

    assert pt._ctx_cell("ratio", float("inf")) == ""
    assert pt._ctx_cell("ratio", float("-inf")) == ""
    assert pt._ctx_cell("ratio", float("nan")) == ""

    assert lps._apply_calibration([(0.1, 0.2), (0.9, 0.8)], float("nan")) is None
    assert lps._apply_calibration([(0.1, 0.2), (0.9, 0.8)], float("inf")) is None

    # PredictionService._bar_context son kapanış NaN iken sonlu ctx["last_close"] geçirir
    svc = lps.PredictionService.__new__(lps.PredictionService)
    svc._provider = None
    svc._htf_interval = "15m"
    svc._acilis_memo = {}
    svc._gunluk_memo = {}
    svc._sig_cache = {}
    svc._sig = {}
    svc._mkt_ctx = lps.MarketContext()
    svc._track = False
    svc._cycle_market_open = True
    svc._interval = "1h"
    svc.interval = "1h"

    yakalanan = []

    class DummyProv:
        def get_bars(self, *a, **kw):
            return pd.DataFrame()

    svc._provider = DummyProv()
    idx = pd.date_range("2026-06-15 10:00", periods=30, freq="1h")
    df = pd.DataFrame({
        "open": [100.0] * 30,
        "high": [101.0] * 30,
        "low": [99.0] * 30,
        "close": [100.0] * 29 + [float("nan")],
        "volume": [1000.0] * 30,
    }, index=idx)

    from nihai.execution import golge_kasalar as gk
    monkeypatch.setattr(gk, "isle", lambda sym, d, sh, *, conf_bar=None, getir=None: yakalanan.append(conf_bar))
    monkeypatch.setattr(svc, "_yon_guven", lambda ctx, px: yakalanan.append(("px", px)) or ("LONG", 0.7))

    svc._bar_context("AAPL", df)
    assert yakalanan and yakalanan[0][1] == pytest.approx(100.0)


def test_161_11o9_opsiyon_zinciri_ve_dolt_string_eksik_satir(monkeypatch):
    from nihai.data.dolt_options import prepare_option_history
    from nihai.risk import option_strategy as os_mod
    from nihai.risk.option_strategy import select_option_contract
    from nihai.risk.options_analyzer import filter_liquid_chain
    from nihai.signals.strategy import SignalAction

    monkeypatch.setattr(os_mod, "iv_crush_guard_for_option", lambda _s: (False, "OK"))

    # filter_liquid_chain metin bid/ask ve None değerle çökmez
    chain = pd.DataFrame({
        "strike": [100.0, 105.0],
        "bid": ["1.50", "bozuk"],
        "ask": ["1.70", "2.00"],
        "openInterest": ["500", None],
        "volume": [100, 50],
    })
    res = filter_liquid_chain(chain, min_oi=100, min_volume=10, max_spread_pct=0.5)
    assert len(res.accepted) == 1

    # select_option_contract NaN underlying ve bozuk expiry'yi güvenli reddeder
    class BadChainProv:
        def __init__(self, payload):
            self.payload = payload

        def get_option_chain(self, symbol, expiry=None):
            return self.payload

    p_nan = BadChainProv({"underlying_price": float("nan"), "all_expiries": ["2026-07-17"]})
    assert select_option_contract("AAPL", SignalAction.LONG, p_nan)[1] == ["NO_UNDERLYING_OR_EXPIRIES"]

    p_bad_exp = BadChainProv({"underlying_price": 100.0, "all_expiries": ["BOZUK-VADE"]})
    pick, reasons = select_option_contract("AAPL", SignalAction.LONG, p_bad_exp)
    assert pick is None and "NO_EXPIRY_IN_DTE" in reasons[0]

    # prepare_option_history all-NaN act_symbol ile çökmez ve boşluklu sembolü eşleştirir
    df_nan = pd.DataFrame({
        "act_symbol": [float("nan")],
        "date": ["2026-01-02"],
        "expiration": ["2026-02-20"],
        "strike": [100.0],
        "call_put": [" Call "],
        "bid": [1.0],
        "ask": [1.2],
    })
    assert prepare_option_history(df_nan, "AAPL").empty
    df_ok = df_nan.assign(act_symbol=[" aapl "])
    cleaned = prepare_option_history(df_ok, " aapl ")
    assert len(cleaned) == 1 and cleaned["call_put"].iloc[0] == "c"


def test_161_11o10_edgar_median_ve_lab_jobs_json(tmp_path, monkeypatch):
    from nihai.data import edgar_facts as ef
    from nihai.web import lab_jobs as jobs

    monkeypatch.setattr(ef, "CACHE_DIR", tmp_path)
    (tmp_path / "_medians_2026-06-01.json").write_text(json.dumps({"as_of": "2026-06-01", "val": 12.5}), encoding="utf-8")
    (tmp_path / "_medians_2026-06-05.json").write_text("{BOZUK JSON", encoding="utf-8")
    snap = ef.median_snapshot(as_of="2026-06-10")
    assert snap is not None and snap["as_of"] == "2026-06-01"

    cleaned = jobs.clean({"d": date(2026, 6, 1), "dec": Decimal("3.5"), "s": {1, 2}, "x": float("nan")})
    assert cleaned["d"] == "2026-06-01" and cleaned["dec"] == 3.5 and sorted(cleaned["s"]) == [1, 2] and cleaned["x"] is None

    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    jid = "a" * 32
    jdir = tmp_path / jid
    jdir.mkdir()
    (jdir / "request.json").write_text(json.dumps({"kind": "backtest", "created_at": time.time()}), encoding="utf-8")
    (jdir / "result.json").write_text("{CORRUPT", encoding="utf-8")
    st = jobs.status(jid)
    assert st["status"] == "failed"
    with pytest.raises(HTTPException) as exc:
        jobs.report(jid)
    assert exc.value.status_code == 500


def test_161_11d1_env_ve_clock_drift_sonluluk(monkeypatch):
    from nihai import audit_chain
    from nihai.execution import neural_shadow as ns_mod
    from nihai.web import api_operations as ops

    for bad in ("abc", "nan", "inf", "-5"):
        monkeypatch.setenv("DEADMAN_GRACE_MIN", bad)
        assert ops._deadman_grace_min() == 5.0

    for bad_z in ("nan", "inf", "-2.5", "abc"):
        monkeypatch.setenv("NEURAL_SHADOW_MAX_Z", bad_z)
        sh = ns_mod._NeuralShadow()
        assert math.isfinite(sh._max_z) and sh._max_z == 6.0

    class DummySock:
        def __init__(self, *a, **kw):
            self.timeout_val = None

        def settimeout(self, t):
            self.timeout_val = t
            if not math.isfinite(t):
                raise OverflowError("nan/inf")

        def sendto(self, *a, **kw):
            raise OSError("offline")

        def close(self):
            pass

    monkeypatch.setattr(audit_chain.socket, "socket", lambda *a, **kw: DummySock())
    out = audit_chain.clock_drift(timeout=float("inf"))
    assert out["measured"] is False
