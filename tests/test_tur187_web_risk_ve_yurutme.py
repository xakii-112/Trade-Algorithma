"""Tur-187 (Paket B — 15K-1..2, 15Y-1..8, 15O-1..5) Web, Yürütme, Risk, Veri ve Bildirim kilitleri.

Kapsam: 15 bulgu grubunun tamamı. Ağ YOK, canlı disk/log YOK.
"""
from __future__ import annotations

import inspect
import json
import math
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nihai.config import CONFIG
from nihai.execution.state import StateStore
from nihai.risk.position_manager import PositionManager
from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition

KOK = Path(__file__).resolve().parents[1]


# =========================================================================== 15K-1
def test_187_15k1_metrics_budget_sisirmez_ve_main_rate_korumali() -> None:
    from nihai.execution import main as main_mod
    from nihai.observability import BUDGET
    from nihai.web import web_dashboard as wd

    client = TestClient(wd.app)
    onceki = (BUDGET._last_mono, BUDGET._last_total)
    assert client.get("/metrics").status_code == 200
    assert client.get("/metrics").status_code == 200
    sonraki = (BUDGET._last_mono, BUDGET._last_total)
    assert sonraki == onceki

    src = inspect.getsource(main_mod.run_loop)
    assert "OBS.BUDGET.observe()" in src
    assert "OBS.BUDGET.throttle_sleep(60.0)" in src
    assert "time_mod.sleep(60 + _extra)" in src
    assert "if _rate is not None" in src


# =========================================================================== 15K-2
def test_187_15k2_state_tekil_pozisyon_yalitimi_ve_cooldown_sozlesmesi(tmp_path: Path) -> None:
    yol = tmp_path / "state.json"
    p = PortfolioState(
        equity=102_500.0,
        ath_equity=103_000.0,
        cash_balance=90_000.0,
        open_positions=[
            VirtualPosition("AAPL", "stock", "LONG", 10, 150.0, date(2025, 1, 2), last_mark=155.0),
            VirtualPosition("MSFT", "stock", "LONG", 5, 300.0, date(2025, 1, 3), last_mark=305.0),
        ],
    )
    st = StateStore(yol)
    st.portfolio = p
    st.save()

    ham = json.loads(yol.read_text(encoding="utf-8"))
    ham["portfolio"]["open_positions"][1]["entry_time"] = "bozuk-tarih"
    yol.write_text(json.dumps(ham), encoding="utf-8")

    st2 = StateStore(yol)
    loaded = st2.load_or_init(100_000.0)
    assert loaded.equity == 102_500.0
    assert [pos.symbol for pos in loaded.open_positions] == ["AAPL"]

    ham["symbol_cooldowns"] = {"AAPL": "bozuk"}
    yol.write_text(json.dumps(ham), encoding="utf-8")
    loaded_reset = StateStore(yol).load_or_init(100_000.0)
    assert loaded_reset.equity == 100_000.0 and loaded_reset.open_positions == []


# =========================================================================== 15Y-1
def test_187_15y1_risk_manager_sonlu_ath_ve_beta_hedge_tasmasi() -> None:
    p = PortfolioState(equity=100_000.0, ath_equity=float("nan"), cash_balance=50_000.0)
    rm = RiskManager(p)
    assert rm._entry_blocked() == "INVALID_PORTFOLIO_STATE"
    assert rm._current_risk_pct(0.01) == pytest.approx(0.01 * CONFIG.risk.drawdown_risk_multiplier)

    pos = VirtualPosition("AAPL", "stock", "LONG", 1000, 200.0, date(2025, 1, 2), last_mark=200.0, beta=1.5)
    p2 = PortfolioState(equity=100_000.0, ath_equity=100_000.0, cash_balance=50_000.0, open_positions=[pos])
    rm2 = RiskManager(p2)
    hedge = rm2.beta_hedge_suggestion(bench_price=1e-320)
    assert hedge is not None and hedge["shares"] is None


# =========================================================================== 15Y-2
def test_187_15y2_position_manager_wait_exit_bool_ve_close_guvenligi() -> None:
    from nihai.signals.strategy import Signal, SignalAction

    p = PortfolioState(equity=100_000.0, ath_equity=100_000.0, cash_balance=100_000.0)
    pmgr = PositionManager(p)
    now = datetime(2025, 6, 1, 14, 30)

    for act in (SignalAction.WAIT, SignalAction.EXIT):
        sig = Signal(act, "AAPL", 100.0, 95.0, 110.0)
        with pytest.raises(ValueError):
            pmgr.open_from_signal(sig, {"shares": 5}, now=now)

    sig_ok = Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 110.0)
    with pytest.raises(ValueError):
        pmgr.open_from_signal(sig_ok, {"shares": True}, now=now)

    pos_yabanci = VirtualPosition("NVDA", "stock", "LONG", 5, 100.0, date(2025, 1, 2), stop=95.0, target=110.0)
    costs_once = dict(pmgr.execution_costs)
    with pytest.raises(ValueError):
        pmgr._close(pos_yabanci, 105.0, "TEST", now)
    assert pmgr.execution_costs == costs_once


# =========================================================================== 15Y-3
def test_187_15y3_main_bench_lock_giris_sirasi_ve_kilitli_save() -> None:
    from nihai.execution import main as main_mod

    assert hasattr(main_mod, "_BENCH_LOCK")
    scan_src = inspect.getsource(main_mod.scan_symbol)
    assert scan_src.index("pmgr.open_from_signal(") < scan_src.index('extra=f"sizing={rc.sizing}"')
    opt_src = inspect.getsource(main_mod._opsiyon_bacagi)                   # Tur-198 K3: opsiyon bacağı yardımcıda
    assert opt_src.rindex("pmgr.open_from_signal(") < opt_src.rindex("log_signal(opt_sig, accepted=True")
    import ast as _ast
    import textwrap as _tw
    agac = _ast.parse(_tw.dedent(inspect.getsource(main_mod.run_loop)))     # Tur-198 K1: girinti yerine AST
    assert any(isinstance(n, _ast.If) and _ast.unparse(n.test) == "_interrupted"
               and any(isinstance(g, _ast.With) and "PORTFOLIO_LOCK" in _ast.unparse(g.items[0].context_expr)
                       and "store.save()" in _ast.unparse(g) for g in n.body)
               for n in _ast.walk(agac))


# =========================================================================== 15Y-4
def test_187_15y4_hub_option_source(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.data import data_provider as dp

    hp = dp.HubProvider("http://127.0.0.1:9999")
    monkeypatch.setattr(
        hp,
        "_get",
        lambda path, params=None: SimpleNamespace(
            json=lambda: {
                "expiry": "2026-06-19",
                "calls": "",
                "puts": "",
                "option_source": "yfinance",
            }
        ),
    )
    chain = hp.get_option_chain("AAPL")
    assert chain["option_source"] == "yfinance"


# =========================================================================== 15Y-5
def test_187_15y5_deadman_js_bayat_verdict_korumasi() -> None:
    r = subprocess.run(["node", str(KOK / "tests" / "check_lab_dashboard.cjs")], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr + r.stdout

    js = (
        "const fs = require('node:fs'), vm = require('node:vm'), path = require('node:path');"
        "const root = path.resolve('nihai/web');"
        "const els = new Map();"
        "const el = id => { if (!els.has(id)) els.set(id, {id, value:'', innerHTML:'', textContent:'', appendChild(){}, addEventListener(){}, classList:{contains:()=>false}, elements:{strategy:{},min_votes:{},stop_atr:{},target_atr:{}}}); return els.get(id); };"
        "const ctx = vm.createContext({document:{getElementById:el,querySelector:()=>({addEventListener(){}}),querySelectorAll:()=>[]},Chart:function(){},apiCall:async()=>({}),showToast(){},setTimeout,clearTimeout,setInterval:()=>1});"
        "vm.runInContext(fs.readFileSync(path.join(root,'lab_dashboard.js'),'utf8'), ctx);"
        "const res = ctx.labDeadmanView({market_open:true,project_stopped:false,verdict:'BAYAT',stale:['predictions'],files:{predictions:{age_min:1,limit_min:5,stale:false}}}, 0);"
        "process.stdout.write(JSON.stringify(res));"
    )
    out = json.loads(subprocess.run(["node", "-e", js], cwd=str(KOK), capture_output=True, text=True, check=True).stdout)
    assert out["alarm"] is True and "predictions" in out["text"]


# =========================================================================== 15Y-6
def test_187_15y6_backtest_numpy_bool_ve_postmortem_best_worst() -> None:
    from nihai.execution import backtest as bt
    from research import postmortem as pm

    assert bt.sharpe_annualized([np.float64(0.01), np.float64(0.02), np.float64(-0.005)]) > 0.0
    assert bt.sharpe_annualized([np.bool_(True), np.bool_(False)]) == 0.0
    assert bt.sortino_annualized([np.bool_(True), np.bool_(False)]) == 0.0

    with pytest.raises(ValueError):
        bt.backtest_portfolio(["AAPL"], initial_equity=0.0, data={"AAPL": pd.DataFrame()})

    m = pm.compute_metrics(
        [{"realized_pnl": float("nan"), "symbol": "BAD"},
         {"realized_pnl": True, "symbol": "BOOL"},
         {"realized_pnl": 15.0, "symbol": "OK"}],
        [100.0, 115.0],
    )
    assert m["n"] == 1 and m["best"]["symbol"] == "OK" and m["worst"]["symbol"] == "OK"


# =========================================================================== 15Y-7
def test_187_15y7_tax_report_negatif_fiyat_reddi(tmp_path: Path) -> None:
    from nihai import tax_report as tr

    csv_p = tmp_path / "trades.csv"
    pd.DataFrame([
        {
            "symbol": "AAPL",
            "side": "LONG",
            "entry_time": "2025-01-02T10:00:00",
            "exit_time": "2025-01-10T10:00:00",
            "entry_price": -100.0,
            "exit_price": 110.0,
            "quantity": 10,
            "realized_pnl": 500.0,
        },
        {
            "symbol": "MSFT",
            "side": "LONG",
            "entry_time": "2025-02-02T10:00:00",
            "exit_time": "2025-02-10T10:00:00",
            "entry_price": 100.0,
            "exit_price": 120.0,
            "quantity": 5,
            "realized_pnl": 100.0,
        },
    ]).to_csv(csv_p, index=False)

    rapor = tr.build(csv_p, lot_method="fifo")
    assert [r["symbol"] for r in rapor["rows"]] == ["MSFT"]
    assert rapor["defter_mutabakati"]["defter_realized_pnl"] == 100.0


# =========================================================================== 15Y-8
def test_187_15y8_signal_engine_karma_tz_ve_sonlu_r_mult(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai import audit_chain
    from nihai.signals import signal_engine as se

    monkeypatch.setattr(se, "LOG_DIR", tmp_path)
    monkeypatch.setattr(se, "DATA_DIR", tmp_path)
    monkeypatch.setattr(se, "TRADES_CSV", tmp_path / "trades.csv")
    monkeypatch.setattr(audit_chain, "CHAIN_PATH", tmp_path / "audit.jsonl")

    rec = se.TradeRecord(
        asset_label="AAPL",
        strategy="quant_trend",
        entry_time=datetime(2025, 1, 2, 10, 0, tzinfo=UTC),
        entry_price=100.0,
        entry_greeks=None,
        entry_iv=None,
        entry_iv_rank=None,
        dte_at_entry=None,
        risk_dollars=float("nan"),
        planned_rr=2.0,
        contracts_or_shares=10,
        exit_time=datetime(2025, 1, 3, 12, 0),
        exit_price=105.0,
        exit_trigger="TARGET",
        realized_pnl=50.0,
        nlv_after=100_050.0,
    )
    se.log_trade_postmortem(rec)
    se.log_trade_csv(rec)
    assert "Pozisyon Suresi" in (tmp_path / "trade_log.txt").read_text(encoding="utf-8")
    df = pd.read_csv(tmp_path / "trades.csv")
    assert len(df) == 1 and pd.isna(df["r_multiple"].iloc[0])


# =========================================================================== 15O-1
def test_187_15o1_fred_meta_since_ve_cboe_timeout_atomik(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.data import cboe_data as cb
    from nihai.data import fred_data as fr

    monkeypatch.setattr(fr, "CACHE_DIR", tmp_path)
    calls: list[str] = []

    def _fake_get(url: str, *, params: dict, timeout: int):
        calls.append(params["cosd"])
        return SimpleNamespace(
            content=b"DATE,DFF\n2020-01-02,1.55\n2021-01-04,0.09\n",
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(fr, "requests", SimpleNamespace(get=_fake_get))
    fr.get("DFF", since="2020-01-01")
    assert json.loads((tmp_path / "DFF.meta.json").read_text(encoding="utf-8"))["since"] == "2020-01-01"
    fr.get("DFF", since="2015-01-01")
    assert calls == ["2020-01-01", "2015-01-01"]

    cboe_dir = tmp_path / "cboe"
    monkeypatch.setattr(cb, "CBOE_CACHE_DIR", cboe_dir)
    timeouts: list[int] = []
    monkeypatch.setitem(
        __import__("sys").modules,
        "requests",
        SimpleNamespace(
            get=lambda url, timeout=None: timeouts.append(timeout)
            or SimpleNamespace(text="DATE,CLOSE\n2025-01-02,15.2\n", raise_for_status=lambda: None)
        ),
    )
    df_c = cb.get_index("VIX", use_cache=False)
    assert timeouts == [cb.CBOE_TIMEOUT] and len(df_c) == 1 and (cboe_dir / "vix.csv").exists()


# =========================================================================== 15O-2
def test_187_15o2_alpaca_ve_dolt_atomik_tmp_temizligi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.data import alpaca_history as ah
    from nihai.data import dolt_options as do

    monkeypatch.setattr(ah, "HIST_DIR", tmp_path)
    idx = pd.bdate_range("2025-01-02", periods=3)
    df_ok = pd.DataFrame(
        {"open": [10.0, 11.0, 12.0], "high": [11.0, 12.0, 13.0],
         "low": [9.0, 10.0, 11.0], "close": [10.5, 11.5, 12.5], "volume": [100.0, 100.0, 100.0]},
        index=idx,
    )
    monkeypatch.setattr(ah, "_fetch", lambda *a, **kw: df_ok)
    monkeypatch.setattr("pandas.DataFrame.to_csv", lambda *a, **kw: (_ for _ in ()).throw(OSError("yazma hatası")))
    ah.get_history("AAPL", "1d", start="2025-01-01", end="2025-01-10")
    assert list(tmp_path.glob("*.tmp*")) == [] and not (tmp_path / "AAPL_1d_sip.csv").exists()

    csv_p = tmp_path / "opt.csv"
    csv_p.write_text("date,strike\n2025-01-02,100\n", encoding="utf-8")
    pq_p = do._sidecar_path(csv_p)
    assert do._build_sidecar(csv_p, pq_p, chunksize=10) in (True, False)
    assert list(tmp_path.glob("*.tmp*")) == []


# =========================================================================== 15O-3
def test_187_15o3_gate_mc_ruin_simetrik_ve_win_rate_siniri() -> None:
    from nihai.execution import gate

    r = {
        "symbol": "AAPL",
        "interval": "1h",
        "trades_count": 50,
        "profit_factor": 2.0,
        "expectancy": 25.0,
        "max_drawdown_pct": 10.0,
        "monte_carlo": {"ruin_probability": None, "ruin_probability_bootstrap": 0.01},
    }
    rep = gate.evaluate_backtest_dict(r)
    mc_check = [c for c in rep.checks if c.name == "MC_RUIN_LOW"][0]
    assert rep.passed is False and mc_check.passed is False

    par = gate.evaluate_parity({"expectancy": 10.0, "win_rate": 1.5}, {"expectancy": 10.0, "win_rate": 0.5})
    assert par.passed is False


# =========================================================================== 15O-4
def test_187_15o4_log_retention_tek_kilit_dosyasi(tmp_path: Path) -> None:
    from nihai import log_retention as lr

    assert ".retention.lock" in inspect.getsource(lr.compress)
    log_f = tmp_path / "decision_log_2025_01_01.txt"
    log_f.write_text("merhaba\n", encoding="utf-8")
    res = lr.compress(log_dir=tmp_path, compress_days=7, days=90, apply=True, today=date(2025, 2, 1))
    assert res["sikistirilan"] == 1
    assert (tmp_path / "decision_log_2025_01_01.txt.gz").exists()
    assert not list(tmp_path.glob("*.gz.lock"))
    assert not list(tmp_path.glob("decision_log_*.lock*"))


# =========================================================================== 15O-5
def test_187_15o5_telegram_photo_caption_1024_kirpilir(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.notifier import telegram_bot as tb

    monkeypatch.setattr(tb, "TELEGRAM_BOT_TOKEN", "tok")
    monkeypatch.setattr(tb, "TELEGRAM_CHAT_ID", "123")
    monkeypatch.setattr(tb, "_event", lambda *a, **kw: None)

    gorulen: list[str] = []

    class _FakeResp:
        def __init__(self, code: int, payload: dict) -> None:
            self.status_code = code
            self._payload = payload

        def json(self) -> dict:
            return self._payload

    def _post(url: str, *, data: dict, files: dict, timeout: int):
        gorulen.append(data["caption"])
        if len(gorulen) == 1:
            return _FakeResp(400, {"description": "Bad Request: can't parse entities"})
        return _FakeResp(200, {"ok": True})

    monkeypatch.setattr(tb, "_http", lambda: SimpleNamespace(post=_post))
    assert tb._post_photo(b"PNG", "X" * 2000) is True
    assert len(gorulen) == 2 and all(len(c) <= 1024 for c in gorulen)
