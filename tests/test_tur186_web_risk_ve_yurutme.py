"""Tur-186 (Paket B + Tur-185 çapraz denetim) Web, Yürütme, Risk, Veri ve Bildirim kilitleri.

Kapsam: 14K-1..2, 14Y-1..12, 14O-1 (15 bulgu grubu). Ağ YOK, canlı disk/log YOK.
"""
from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nihai.config import CONFIG
from nihai.data.data_provider import Quote
from nihai.execution.state import StateStore, _tam_sayi
from nihai.risk.position_manager import PositionManager
from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition

KOK = Path(__file__).resolve().parents[1]


# =========================================================================== 14K-1
def test_186_14k1_ai_learning_tail_sifir_yetki_atlamaz(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.web import web_dashboard as wd

    monkeypatch.setattr(wd, "WEB_TOKEN", "cok-gizli-anahtar")
    c = TestClient(wd.app)
    assert c.get("/api/ai/learning").status_code == 200
    assert c.get("/api/ai/learning?tail=0").status_code == 401
    assert c.get("/api/ai/learning?tail=0", headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.get("/api/ai/learning?tail=0", headers={"X-Auth-Token": "cok-gizli-anahtar"}).status_code == 200


# =========================================================================== 14Y-1
def test_186_14y1_state_bozuk_alan_aklanmaz_ve_tam_sayi_overflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import nihai.execution.state as state_mod
    import nihai.risk.risk_manager as RM

    monkeypatch.setattr(state_mod, "ENABLE_KILL_SWITCH", True)
    monkeypatch.setattr(RM, "CONFIG", dataclasses.replace(
        CONFIG, risk=dataclasses.replace(CONFIG.risk, daily_max_loss_pct=0.10)))

    assert _tam_sayi(float("inf"), 0) == 0
    assert _tam_sayi(0.5, 0) == 0

    yol = tmp_path / "state.json"
    yol.write_text(json.dumps({
        "portfolio": {
            "equity": None,
            "ath_equity": 100000.0,
            "cash_balance": None,
            "daily_pnl": None,
            "open_positions": [
                {"symbol": "BADZ", "asset_type": "stock", "side": "LONG", "quantity": 0.5,
                 "entry_price": 100.0, "entry_time": "2026-12-10"},
                {"symbol": "BADQ", "asset_type": "stock", "side": "LONG", "quantity": "Infinity",
                 "entry_price": 100.0, "entry_time": "2026-12-10"},
                {"symbol": "GOOD", "asset_type": "stock", "side": "LONG", "quantity": 5,
                 "entry_price": 100.0, "entry_time": "2026-12-10"},
            ],
        },
        "kill_switch_active": True,
    }), encoding="utf-8")

    st = StateStore(yol)
    pf = st.load_or_init(25_000.0)
    assert pf.equity == 0.0
    assert pf.cash_balance == 0.0
    assert st.kill_switch_active is True
    assert [p.symbol for p in pf.open_positions] == ["GOOD"]
    assert RM.RiskManager(pf).daily_loss_breach() is True
    assert RM.RiskManager(pf)._entry_blocked() == "INVALID_PORTFOLIO_STATE"


# =========================================================================== 14Y-2
def test_186_14y2_tur139_ve_quant_cekirdek_risk_tavan_uyumu() -> None:
    src_139 = (KOK / "research" / "tur139_motor_ayrisma.py").read_text(encoding="utf-8")
    src_qc = (KOK / "research" / "quant_cekirdek.py").read_text(encoding="utf-8")
    assert '"per_trade_risk_pct", max(asil_genel, 0.03)' in src_139
    assert "min(CONFIG.risk.per_trade_risk_pct_directional, CONFIG.risk.per_trade_risk_pct)" in src_qc


# =========================================================================== 14Y-3
def test_186_14y3_risk_manager_bool_beta_nan_ve_gecersiz_side() -> None:
    from nihai.risk.risk_manager import _sonlu_pozitif

    assert _sonlu_pozitif(True) is False
    pf = PortfolioState(
        10_000.0, 10_000.0, 10_000.0,
        open_positions=[VirtualPosition("AAPL", "stock", "LONG", 300, 100.0, date(2026, 12, 10), beta=float("nan"))],
    )
    exp = pf.beta_exposure()
    assert math.isfinite(exp["net_beta_dollars"])
    assert exp["unmeasured"] == 1 and RiskManager(pf).beta_hedge_suggestion(bench_price=500.0) is None   # Tur-201: uydurma yok
    pf.open_positions[0].beta = 1.0
    sug = RiskManager(pf).beta_hedge_suggestion(bench_price=True)  # type: ignore[arg-type]
    assert sug is not None and sug["shares"] is None

    rc = RiskManager(PortfolioState(50_000.0, 50_000.0, 50_000.0)).size_stock(100.0, 95.0, side="WAIT")
    assert rc.approved is False and rc.reason == "INVALID_SIDE"


# =========================================================================== 14Y-4
def test_186_14y4_web_open_slippage_update_config_bool_ve_bom_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager

    from nihai.web import web_dashboard as wd

    st = StateStore(tmp_path / "state.json")
    pf = st.load_or_init(50_000.0)
    pm = PositionManager(pf, record_logs=False)

    @contextmanager
    def _oturum():
        yield st, pf, pm, False

    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    monkeypatch.setattr(wd, "_yazma_oturumu", _oturum)
    monkeypatch.setattr(wd, "StateStore", lambda: StateStore(tmp_path / "state.json"))
    monkeypatch.setattr(wd, "_CANLI", {})
    c = TestClient(wd.app)

    # Hedef kayma sonrası dolumun (100.1) altında -> 400
    r_open = c.post("/api/open-position", json={
        "symbol": "AAPL", "asset_type": "stock", "side": "LONG",
        "quantity": 10, "price": 100.0, "stop": 99.0, "target": 100.05,
    })
    assert r_open.status_code == 400 and pf.open_positions == []

    # update-config bool reddi (422)
    r_cfg = c.post("/api/update-config", json={
        "per_trade_risk_pct": 0.02, "daily_max_loss_pct": False, "consecutive_stops_cooldown": 3,
        "max_gross_risk_pct": 1.0, "max_net_directional_pct": 2.0, "wash_sale_days": 30, "settlement_days": 1,
    })
    assert r_cfg.status_code == 422

    # BOM'lu state.json ile /api/portfolio/timeline 200 döner
    (tmp_path / "state.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({
        "portfolio": {"equity": 50000.0},
        "unsettled_lots": [],
        "loss_history": [],
        "saved_at": "2026-12-10T10:00:00",
    }).encode("utf-8"))
    assert c.get("/api/portfolio/timeline").status_code == 200


# =========================================================================== 14Y-5
def test_186_14y5_position_manager_tz_now_ve_bozuk_bar_imleci() -> None:
    from zoneinfo import ZoneInfo

    from nihai.signals.strategy import Signal, SignalAction

    pf = PortfolioState(50_000.0, 50_000.0, 50_000.0)
    pm = PositionManager(pf, record_logs=False)
    sig = Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 110.0, rr_ratio=2.0)
    pos = pm.open_from_signal(sig, {"shares": 10, "contracts": 0, "risk_dollars": 50.0},
                              now=datetime(2026, 5, 1, 10, 0), asset_type="stock")
    assert pm._key(pos) in pm._trackers

    # TZ-aware now ile fetch_1m_bars TypeError atmaz
    seen_lb: list[int] = []

    class _Prov:
        def get_bars(self, sym, iv, lookback_bars=3):
            seen_lb.append(lookback_bars)
            return pd.DataFrame()

    pm.fetch_1m_bars(_Prov(), ["AAPL"], now=datetime(2026, 5, 1, 10, 15, tzinfo=ZoneInfo("America/New_York")))  # type: ignore[arg-type]
    assert seen_lb and seen_lb[0] >= 15

    # Bozuk 1m bar imleci ilerletmez; aynı dakika düzelmiş bar geldiğinde STOP yakalanır
    idx = pd.date_range("2026-05-01 14:01", periods=2, freq="1min", tz=UTC)
    df_bad = pd.DataFrame({
        "open": [100.0, float("nan")], "high": [101.0, 101.0],
        "low": [99.0, 99.0], "close": [100.0, 100.0], "volume": [1000.0, 1000.0],
    }, index=idx)
    res1 = pm.update_all_with_1m_bars(_Prov(), datetime(2026, 5, 1, 10, 5), prefetched={"AAPL": df_bad})  # type: ignore[arg-type]
    assert res1 == [] and pos.son_bar_ts == "2026-05-01T10:01:00"

    df_fix = pd.DataFrame({
        "open": [100.0, 99.0], "high": [101.0, 99.5],
        "low": [99.0, 90.0], "close": [100.0, 92.0], "volume": [1000.0, 1000.0],
    }, index=idx)
    res2 = pm.update_all_with_1m_bars(_Prov(), datetime(2026, 5, 1, 10, 5), prefetched={"AAPL": df_fix})  # type: ignore[arg-type]
    assert len(res2) == 1 and res2[0].exit_trigger == "STOP"


# =========================================================================== 14Y-6
def test_186_14y6_prediction_tracker_negatif_ufuk_ve_nan_kapanis() -> None:
    from nihai.execution import prediction_tracker as pt

    idx = pd.date_range("2026-05-01 14:00", periods=6, freq="1h", tz=UTC)
    df = pd.DataFrame({"close": [100.0, 101.0, 102.0, float("nan"), -5.0, float("inf")]}, index=idx)
    pmap = pt._pos_map(df)
    ts0 = idx[0].isoformat()
    ts2 = idx[2].isoformat()

    assert pt._forward_price(df, pmap, ts2, -2, "1d") is None
    assert pt._forward_price(df, pmap, ts0, 3, "1d") is None
    assert pt._forward_price(df, pmap, ts0, 4, "1d") is None
    assert pt._forward_price(df, pmap, ts0, 5, "1d") is None
    # Tur-188 (BULGU-188-5): yazım gövdesi `_record_yaz`a taşındı (kilit zaman aşımında `record` satırları bekletir)
    assert "_record_yaz(" in inspect.getsource(pt.record)
    assert "_dosya_kilidi(PRED_LOG)" in inspect.getsource(pt._record_yaz)
    assert "_dosya_kilidi(PRED_LOG)" in inspect.getsource(pt.resolve)


# =========================================================================== 14Y-7
def test_186_14y7_tax_report_fifo_opsiyon_wash_ve_negatif_fiyat(tmp_path: Path) -> None:
    from nihai import tax_report as TR

    csv_p = tmp_path / "trades.csv"
    csv_p.write_text(
        "symbol,asset_type,side,entry_time,exit_time,entry_price,exit_price,quantity,realized_pnl\n"
        "AAPL,stock,LONG,2026-03-01 10:00,2026-03-10 15:00,150.0,140.0,10,-100.0\n"
        "AAPL,option,LONG,2026-03-15 10:00,2026-03-20 15:00,5.0,6.0,1,100.0\n"
        "MSFT,stock,LONG,2026-03-01 10:00,2026-03-10 15:00,-150.0,-140.0,10,100.0\n",
        encoding="utf-8",
    )
    rep = TR.build(csv_p, lot_method="fifo")
    assert rep["n_wash_candidates"] == 1
    assert all("MSFT" not in r["description"] for r in rep["rows"])


# =========================================================================== 14Y-8
def test_186_14y8_stream_hub_ve_tv_provider() -> None:
    from nihai.data import hub_server as hs
    from nihai.data.alpaca_stream_provider import AlpacaStreamProvider
    from nihai.data.tv_provider import TradingViewProvider

    sp = AlpacaStreamProvider(symbols=["AAPL"], rest=SimpleNamespace(get_quote=lambda s: None, get_option_chain=lambda s, e=None: {}))  # type: ignore[arg-type]
    asyncio.run(sp._on_trade(SimpleNamespace(symbol="AAPL", price="bad", timestamp=None)))
    assert "AAPL" not in sp._trades

    sp._quotes["AAPL"] = Quote("AAPL", 99.0, 101.0, float("inf"), datetime.now())
    with patch.object(sp, "_ref_close", return_value=None):
        assert sp.get_quote("AAPL") is None

    # hub_server geçersiz sembol → 400
    tc = TestClient(hs.app)
    assert tc.get("/quote?symbol=../evil").status_code == 400
    assert tc.get("/bars?symbol=NUL&interval=1d&lookback=5").status_code == 400

    pytest.importorskip("tvDatafeed")          # isteğe bağlı paket (PyPI'de yok)
    tv = TradingViewProvider()
    with patch.object(tv, "get_bars", return_value=pd.DataFrame({"close": [float("nan")]}, index=pd.to_datetime(["2026-12-10 15:00"]))):
        assert tv.get_quote("AAPL") is None


# =========================================================================== 14Y-9
def test_186_14y9_option_strategy_last_nan_edgar_ve_sentiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.data import edgar_facts as ef
    from nihai.data import sentiment as sen
    from nihai.risk import option_strategy as os_mod
    from nihai.signals.strategy import SignalAction

    df_calls = pd.DataFrame({
        "strike": [100.0],
        "bid": [4.8],
        "ask": [5.2],
        "lastPrice": [float("nan")],
        "last": [5.0],
        "openInterest": [500],
        "volume": [100],
        "impliedVolatility": [0.3],
    })
    exp = (date.today() + timedelta(days=35)).isoformat()
    prov = SimpleNamespace(
        get_quote=lambda s: Quote("AAPL", 99.9, 100.1, 100.0, datetime.now()),
        get_option_chain=lambda s, e=None: {"expiry": exp, "all_expiries": [exp],
                                            "underlying_price": 100.0, "calls": df_calls, "puts": pd.DataFrame()},
    )
    with (
        patch.object(os_mod, "iv_crush_guard_for_option", return_value=(False, "")),
        patch.object(os_mod, "ex_dividend_context", return_value=(None, None)),
    ):
        pick, _ = os_mod.select_option_contract("AAPL", SignalAction.LONG, prov)  # type: ignore[arg-type]
    assert pick is not None and math.isfinite(pick.last_price) and pick.last_price == 5.0

    # edgar bilinen akşam ET sınırı + NUL/..
    d_ed = pd.DataFrame({"filed": pd.to_datetime(["2026-05-02"]), "val": [1.0]})
    with patch.object(pd.Timestamp, "now", return_value=pd.Timestamp("2026-05-01 22:00:00")):
        assert len(ef.bilinen(d_ed, as_of=None)) == 0
    monkeypatch.setattr(ef, "CACHE_DIR", tmp_path)
    assert ef.facts("NUL").empty
    monkeypatch.setattr(sen, "SENT_DIR", tmp_path)
    with pytest.raises(ValueError):
        sen._path("..")
    with pytest.raises(ValueError):
        sen._path("NUL")


# =========================================================================== 14Y-10
def test_186_14y10_golge_kasalar_ve_macro_regime(tmp_path: Path) -> None:
    from nihai.data import macro_regime as mr
    from nihai.execution import golge_kasalar as gk

    assert gk.kasa_adedi(100, 100.0, 100_000.0, 1.5, 0.5) == 100

    (tmp_path / "kararlar.csv").write_text("noral_p\n0.6\nCORRUPT\n0.7\n", encoding="utf-8")
    assert gk._noral_gecmisi(tmp_path / "kararlar.csv") == [0.6, 0.7]

    (tmp_path / "islemler.csv").write_text("kasa,kz\nkontrol,50\nkontrol,inf\nkontrol,-10\n", encoding="utf-8")
    ist = gk._islem_istatistik(tmp_path)
    assert ist["kontrol"]["n"] == 2 and ist["kontrol"]["brut_kar"] == 50.0

    ser = pd.Series([1.0, 2.0], index=pd.date_range("2026-01-03", periods=2, freq="D"))
    res = mr._bugune_kadar(ser, today=pd.Timestamp("2026-01-03 22:00-05:00"))
    assert list(res.index) == list(ser.index)

    with patch.object(mr, "_lagged", return_value=pd.Series(
        [-36.98, 10.0, 20.0, 16.0], index=pd.date_range("2020-04-17", periods=4, freq="D"), name="DCOILWTICO"
    )):
        os_df = mr.oil_shock(since="2020-04-01", lag=False, today=pd.Timestamp("2020-05-01"), fetch=False)
        assert not np.any(os_df["ret_3"].dropna().to_numpy() < -1.0)


# =========================================================================== 14Y-11
def test_186_14y11_lab_xss_ve_web_dashboard_cift_kacis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.web import lab_jobs as lj

    monkeypatch.setattr(lj, "JOBS_DIR", tmp_path)
    jid = "a" * 32
    d = tmp_path / jid
    d.mkdir()
    (d / "request.json").write_text(json.dumps({"job_id": '"><img src=x onerror=alert(1)>', "created_at": 1}), encoding="utf-8")
    assert lj.status(jid)["job_id"] == jid

    js = (KOK / "nihai" / "web" / "lab_dashboard.js").read_text(encoding="utf-8")
    assert "labEsc(j.job_id)" in js and "encodeURIComponent(jobId)" in js

    html = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
    assert "function qmMsg(model, text, hint = '')" in html
    assert "escapeHtml(fmtTs(r.ts))" in html
    assert "escapeHtml(String(t.entry_price" in html


# =========================================================================== 14Y-12
def test_186_14y12_dosya_kilidi_nan_ve_log_retention_atomik(tmp_path: Path) -> None:
    from nihai import atomic_io as ai
    from nihai import log_retention as lr

    with pytest.raises(ValueError):
        ai.dosya_kilidi(tmp_path / "x", bekle=float("nan"))
    with pytest.raises(ValueError):
        ai.dosya_kilidi(tmp_path / "x", bekle=True)  # type: ignore[arg-type]

    src_lr = inspect.getsource(lr.compress)
    assert ('tmp_path(hedef)' in src_lr and 'atomic_replace(ara, hedef)' in src_lr
            and 'dosya_kilidi(hedef.parent / ".retention.lock")' in src_lr)


# =========================================================================== 14O-1
def test_186_14o1_bildirim_ve_insider_korumalari(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.data import insider as ins
    from nihai.notifier import chart_analyst as ca
    from nihai.notifier import daily_summary as ds
    from nihai.notifier import telegram_bot as tb

    # daily_summary bool uplift + BOM csv
    bom_csv = tmp_path / "live_features_log.csv"
    bom_csv.write_bytes(b"\xef\xbb\xbflogged_at\n2026-05-01T10:00:00\n")
    assert ds._live_rows_today(bom_csv, "2026-05-01") == 1
    out = ds.build_summary({"gate_sim": {"label": "NO_EDGE", "uplift_pp": True}})
    assert "uplift +1.000pp" not in out

    # telegram_bot status eksik 'at' + 4096 kırpma
    (tmp_path / "telegram_status.jsonl").write_text(json.dumps({"kind": "poll", "ok": True}) + "\n", encoding="utf-8")
    monkeypatch.setattr(tb, "DATA_DIR", tmp_path)
    assert tb.status()["poll_fresh"] is False
    assert len(tb._kirp_telegram("x" * 6000)) <= 4096

    # insider NaN n_buy_filings
    ev = pd.DataFrame({"n_buy_filings": [float("nan")], "n_sell_filings": [0], "buy_shares": [10.0], "sell_shares": [0.0]},
                      index=["2026-05-01"])
    act, _ = ins.insider_signal(ev, "2026-05-01")
    assert act == "WAIT"

    # chart_analyst boş / md_kac
    assert "0 bar" in ca.numeric_context(pd.DataFrame(), "AAPL", "1h")
    txt = ca.format_telegram(ca.ChartRead("YUKARI", "GUCLU", [], [], "", "yok", "", "ok"), "A_B", "1_h")
    assert r"A\_B" in txt and r"1\_h" in txt


# =========================================================================== 14K-2
def test_186_14k2_backtest_option_expiry_bt_end_ve_metrik_sonluluk() -> None:
    from nihai.execution import backtest as B
    from research import postmortem as PM

    # 1) backtest_option_synth vadesi dolduğunda zombi kalmaz
    idx = pd.bdate_range("2026-01-02", periods=90)
    close = np.linspace(100.0, 104.0, 90)
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1e6}, index=idx)
    from dataclasses import replace as _dc_replace

    from nihai.signals.strategy import Signal, SignalAction

    monkeypatch = pytest.MonkeyPatch()
    try:
        new_cfg = _dc_replace(
            B.CONFIG,
            backtest=_dc_replace(
                B.CONFIG.backtest,
                option_bt_dynamic_iv=False,
                option_bt_dte_entry=10,
                option_bt_close_dte=0,
            ),
        )
        monkeypatch.setattr(B, "CONFIG", new_cfg)
        calls = {"n": 0}

        def _sig(sym, d, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                return Signal(SignalAction.LONG, sym, float(d["close"].iloc[-1]), 90.0, 120.0, rr_ratio=2.0)
            return Signal(SignalAction.WAIT, sym, float(d["close"].iloc[-1]), 0.0, 0.0)

        monkeypatch.setattr(B, "generate_signal", _sig)
        res = B.backtest_option_synth("AAPL", df=df, warmup_bars=10, initial_equity=25_000.0)
        assert res.trades_count >= 1
    finally:
        monkeypatch.undo()

    # 2) sharpe_annualized / postmortem NaN + walk_forward oos_bars=0
    assert math.isfinite(B.sharpe_annualized([0.01, float("nan"), 0.02]))
    assert B.sharpe_annualized([0.01, 0.02], periods_per_year=-252) == 0.0
    pm = PM.compute_metrics([{"realized_pnl": "nan"}, {"realized_pnl": "100"}], [])
    assert pm["n"] == 1 and pm["sharpe_trade"] == 0.0
    with pytest.raises(ValueError):
        B.walk_forward("AAPL", is_bars=100, oos_bars=0, warmup_bars=20, df=df)

    # 3) BT_END bar_returns ve backtest_option_chain TZ-normalize kaynak kontrolü
    src_bt = (KOK / "nihai" / "execution" / "backtest.py").read_text(encoding="utf-8")
    assert 'df.index.tz_convert("America/New_York")' in src_bt
    assert "bar_returns.append(_bar_getiri(equity_curve[-2], equity_curve[-1]))" in src_bt
