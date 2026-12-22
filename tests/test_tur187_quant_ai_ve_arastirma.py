"""Tur-187 (Paket A — 15K-3..5, 15Y-9..18, 15O-6..7) Sinyal, AI, Native C ve Araştırma Kilit Testleri."""
from __future__ import annotations

import ctypes
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


def _bar_df(n: int = 80, *, start_price: float = 100.0) -> pd.DataFrame:
    idx = pd.bdate_range("2025-06-01", periods=n)
    c = np.linspace(start_price, start_price + 10.0, n)
    return pd.DataFrame(
        {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": np.full(n, 1e6)},
        index=idx,
    )


# =========================================================================== 15K-3
def test_187_15k3_kovaryans_simetri_ve_psd_kapisi() -> None:
    from nihai.ai import portfolio as pf
    from nihai.ai import quant_math as qm

    asimetrik = np.array([[1.0, 5.0], [-5.0, 1.0]])
    belirsiz = np.array([[1.0, 2.0], [2.0, 1.0]])
    minik_belirsiz = 1e-12 * belirsiz
    mu = np.array([0.10, 0.20])

    for bad in (asimetrik, belirsiz, minik_belirsiz):
        assert pf._clean_cov(bad) is None
        assert pf.max_sharpe_weights(mu, bad) is None
        assert pf.multi_asset_kelly(mu, bad) is None
        assert pf.max_diversification_weights(bad) is None

    assert qm.marginal_risk_contributions([0.5, 0.5], minik_belirsiz) is None

    psd = np.array([[0.04, 0.01], [0.01, 0.09]])
    assert pf.max_sharpe_weights(mu, psd) is not None
    assert pf.multi_asset_kelly(mu, psd) is not None
    assert pf.max_diversification_weights(psd) is not None
    mrc = qm.marginal_risk_contributions([0.5, 0.5], psd)
    assert mrc is not None and math.isclose(float(np.sum(mrc["component_risk"])), mrc["portfolio_vol"], rel_tol=1e-12)


# =========================================================================== 15K-4
def test_187_15k4_model_promotion_off_ve_reviewed_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.signals import meta_gate as mg
    from nihai.signals import model_promotion as mp

    monkeypatch.setattr(mp, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mp, "PATH", tmp_path / "meta_activation.json")
    monkeypatch.setattr(mp, "_stamp", None)
    monkeypatch.setattr(mp, "_cached", None)
    monkeypatch.setattr(mp, "_ack_at", {})

    model_id = "a" * 64
    rev = "b" * 32
    mp.PATH.write_text(
        json.dumps({
            "mode": "enforce",
            "interval": "1h",
            "strategy": "quant_trend",
            "model_id": model_id,
            "revision": rev,
            "threshold": 0.55,
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(mg, "get_gate", lambda: SimpleNamespace(active=False, model_id=None))
    assert mp.live_policy("off", "1h", "quant_trend") == ("off", None)

    monkeypatch.setattr(mg, "get_gate", lambda: SimpleNamespace(active=True, model_id="c" * 64))
    assert mp.live_policy("off", "1h", "quant_trend") == ("shadow", None)

    with pytest.raises(ValueError):
        mp.activate({"eligible": True, "interval": "1h", "reviewed_at": True})
    with pytest.raises(ValueError):
        mp.activate({"eligible": True, "interval": "1h", "reviewed_at": float("nan")})

    ad1 = mp._bozugu_kenara_al()
    mp.PATH.write_text("{bozuk", encoding="utf-8")
    ad2 = mp._bozugu_kenara_al()
    assert ad1 is not None and ad2 is not None and ad1 != ad2


# =========================================================================== 15K-5
def test_187_15k5_meta_gate_explain_ve_strategy_inf_korumasi(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.signals import meta_gate as mg_mod
    from nihai.signals import strategy as ST

    gate = object.__new__(mg_mod._MetaGate)
    gate.kind = "logistic"
    gate._features = ["f1", "f2"]
    gate._log = (np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.0]), np.array([0.0, 1.0]))
    monkeypatch.setattr(mg_mod, "extract_features", lambda *a, **kw: {"f1": float("nan"), "f2": 1.0})
    monkeypatch.setattr(mg_mod, "features_to_vector", lambda *a, **kw: [float("nan"), 1.0])
    monkeypatch.setattr(gate, "_prob_from_vector", lambda x: 0.5)
    card = gate.explain(_bar_df(20), SimpleNamespace())
    assert card is not None and all(math.isfinite(c["effect"]) and math.isfinite(c["value"]) for c in card["contributions"])

    df = _bar_df(60)
    df_inf = df.copy()
    df_inf.iloc[-1, df_inf.columns.get_loc("close")] = float("inf")
    assert ST.detect_rsi_divergence(df_inf, lookback=True)[0] is ST.SignalAction.WAIT
    assert ST.detect_rsi_divergence(df_inf, lookback=30)[0] is ST.SignalAction.WAIT
    assert ST.detect_macd(df_inf)[0] is ST.SignalAction.WAIT

    fake_shared = SimpleNamespace(
        rsi14_np=lambda: np.array([20.0]),
        adx_last=lambda: 15.0,
        bb20_np=lambda: (np.array([100.0]), np.array([float("inf")]), np.array([float("inf")])),
        close_at=lambda i: 100.0,
    )
    assert ST.detect_mean_reversion(df, shared=fake_shared) == (ST.SignalAction.WAIT, ["BB_NA"])

    df_vol = df.copy()
    df_vol.iloc[-3, df_vol.columns.get_loc("volume")] = float("inf")
    assert ST.detect_vol_breakout(df_vol, lookback=True)[0] is ST.SignalAction.WAIT
    assert ST.detect_vol_breakout(df_vol, rvol_mult=True)[0] is ST.SignalAction.WAIT


# =========================================================================== 15Y-9
def test_187_15y9_quant_portfoy_nan_ve_negatif_varyans_korumasi() -> None:
    from nihai.signals import quant_portfoy as QP

    kor_bozuk = np.array([[1.0, -5.0], [-5.0, 1.0]])
    w, b = QP.hedef_agirlik(np.array([1.0, 1.0]), np.array([0.02, 0.02]), kor_bozuk)
    assert np.all(np.isfinite(w))
    assert math.isfinite(b["sigma_once"]) and math.isfinite(b["sigma_sonra"]) and math.isfinite(b["k"])

    w2, b2 = QP.hedef_agirlik(np.array([1e200, 1e200]), np.array([1e-100, 1e-100]), np.eye(2))
    assert np.all(np.isfinite(w2)) and b2["k"] == 0.0


# =========================================================================== 15Y-10
def test_187_15y10_data_health_buyuk_sabit_hacim_ve_nullable_na() -> None:
    from nihai.ai.data_health import _volume_anomaly_count, health_check

    v = np.full(60, 1e12)
    v[10] = 1e12 + 1e-3
    assert _volume_anomaly_count(v) == 0

    df = _bar_df(60)
    df["close"] = pd.Series(df["close"].to_numpy(), dtype="Float64", index=df.index)
    df.iloc[0, df.columns.get_loc("close")] = pd.NA
    res = health_check(df, symbol="TEST")
    assert isinstance(res["score"], float) and math.isfinite(res["score"])


# =========================================================================== 15Y-11
def test_187_15y11_option_flow_negatif_oi_bool_ve_tasma() -> None:
    from nihai.ai import option_flow as of

    neg_oi_only = {"strike": [100.0, 105.0], "oi": [-500.0, -200.0], "iv": [0.25, 0.25]}
    neg_oi = {**neg_oi_only, "volume": [1000.0, 500.0]}
    assert of.dealer_gamma_exposure(neg_oi, None, 100.0, 0.1) is None
    assert of.put_call_ratio(neg_oi_only, neg_oi_only) is None
    pcr_mix = of.put_call_ratio(neg_oi, neg_oi)
    assert pcr_mix is not None and pcr_mix["oi_pcr"] is None and pcr_mix["measured"]["oi"] is False
    assert of.max_pain(neg_oi, None) is None
    ua = of.unusual_activity(neg_oi, None, min_volume=10.0, ratio=1.0)
    assert ua is not None and ua["n_hit"] == 0

    valid = {"strike": [100.0], "oi": [500.0], "iv": [0.25], "volume": [1000.0]}
    assert of.dealer_hedging_clock(valid, None, 100.0, 0.1, hours=True) is None
    assert of.dealer_gamma_exposure(valid, None, 100.0, 0.1, contract_size=True) is None
    assert of.unusual_activity(valid, None, top=0) is None
    assert of.unusual_activity(valid, None, min_volume=True) is None

    dev_c = {"strike": [100.0], "oi": [1e308], "iv": [0.25]}
    dev_p = {"strike": [100.0], "oi": [1e308], "iv": [0.25]}
    assert of.dealer_gamma_exposure(dev_c, dev_p, 100.0, 0.1) is None


# =========================================================================== 15Y-12
def test_187_15y12_consolidate_ve_memory_sinirlari(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.ai import consolidate as cs
    from nihai.ai import memory as mem

    assert math.isfinite(cs._std([1e200, -1e200]))
    assert cs.consolidate(days=True)["n_episodes"] == 0
    assert cs.consolidate(days=0)["n_episodes"] == 0

    gorulen: list[int] = []
    monkeypatch.setattr(cs.episodic, "recent_episodes", lambda days, limit=10_000: gorulen.append(days) or [])
    cs.consolidate(days=10**9)
    assert gorulen == [365_000]

    monkeypatch.setattr(cs, "SEMANTIC_MEMORY_FILE", tmp_path / "sem.jsonl")
    assert cs.semantic_recall({"x": 1.0}, k=True) == []
    assert cs.semantic_recall({"x": 1.0}, k=-3) == []

    monkeypatch.setattr(mem, "MEM_FILE", tmp_path / "mem.jsonl")
    mem.MEM_FILE.write_text(
        json.dumps({"ts": datetime.now(UTC).isoformat(), "kind": "note", "payload": {"a": 1}}) + "\n",
        encoding="utf-8",
    )
    assert mem.recent(days=True) == []
    assert mem.recent(limit=True) == []
    assert len(mem.recent(days=10**9, limit=5)) == 1


# =========================================================================== 15Y-13
def test_187_15y13_volume_profile_bool_ve_sabit_yuksek_olcek() -> None:
    from nihai.ai import volume_profile as vp

    h = np.linspace(101.0, 111.0, 30)
    lo = np.linspace(99.0, 109.0, 30)
    c = np.linspace(100.0, 110.0, 30)
    v = np.full(30, 1000.0)

    assert vp.volume_profile(h, lo, v, bins=True) is None
    assert vp.volume_profile(h, lo, v, value_area=True) is None
    assert vp.anchored_vwap(h, lo, c, v, anchor=True) is None
    assert vp.anchored_vwap(h, lo, c, v, anchor=1.5) is None
    assert vp.tpo_profile(h, lo, bars_per_bracket=True) is None
    assert vp.absorption_score(h, lo, v, window=True) is None
    assert vp.liquidity_sweep(h, lo, c, lookback=True) is None
    assert vp.fair_value_gaps(h, lo, min_size=True) is None

    v_sabit = np.full(30, 1e12) + np.linspace(0.0, 1e-4, 30)
    ab = vp.absorption_score(h, lo, v_sabit, window=20)
    assert ab is not None and ab["last"] is None and ab["n_measured"] == 0


# =========================================================================== 15Y-14
def test_187_15y14_learning_isotonic_ndarray_ve_monotonluk() -> None:
    from nihai.ai.learning import apply_calibration

    gecerli = {"method": "isotonic", "x_thresholds": np.array([0.0, 1.0]), "y_thresholds": np.array([0.1, 0.9])}
    assert math.isclose(apply_calibration(0.5, gecerli), 0.5)

    ters = {"method": "isotonic", "x_thresholds": np.array([0.9, 0.1]), "y_thresholds": np.array([0.1, 0.9])}
    assert apply_calibration(0.37, ters) == 0.37

    disi = {"method": "isotonic", "x_thresholds": np.array([0.0, 1.0]), "y_thresholds": np.array([0.1, 1.2])}
    assert apply_calibration(0.37, disi) == 0.37


# =========================================================================== 15Y-15
def test_187_15y15_indicators_ext_kenarlar_ve_td_isaret() -> None:
    from nihai.signals import indicators_ext as ie

    s = pd.Series([10.0, 20.0, 30.0, 40.0])
    assert ie.wma(s, 0).isna().all()
    assert ie.wma(s, True).isna().all()
    assert ie.hma(s, 1).isna().all()
    end, slp = ie._linreg(s, 1)
    assert end.isna().all() and slp.isna().all()
    assert ie._slope_last(pd.Series([10.0, 20.0, 30.0]), n=1) == 10.0

    df0 = pd.DataFrame(
        {"open": [0.0] * 40, "high": [0.0] * 40, "low": [0.0] * 40, "close": [0.0] * 40, "volume": [100.0] * 40}
    )
    assert not np.isinf(ie.ppo(df0["close"])).any()
    assert not np.isinf(ie.mass_index(df0)).any()
    assert (ie.swing_index(df0, limit=0.0) == 0.0).all()
    assert ie.historical_volatility(pd.Series([10.0, -5.0, 0.0, 12.0, 14.0] * 5), p=5).dropna().pipe(
        lambda ser: np.all(np.isfinite(ser))
    )

    df_sell = _bar_df(60)
    rows = {r["name"]: r for r in ie.extended_rows(df_sell, float(df_sell["close"].iloc[-1]))}
    if "TD Sequential" in rows and rows["TD Sequential"]["signal"] == 0:
        assert rows["TD Sequential"]["value"] < 0


# =========================================================================== 15Y-16
def test_187_15y16_market_regime_ve_breadth_korumalari() -> None:
    from nihai.signals import breadth as br
    from nihai.signals import market_regime as mr

    df = _bar_df(250)
    r_bool = mr.compute_regime(df, vix=True)
    assert "VIX" not in r_bool.detail
    assert mr.beta_vs_benchmark(df["close"], df["close"], window=True) is None
    assert mr.beta_vs_benchmark(df["close"], df["close"], min_obs=True) is None

    s_inf = pd.Series(np.r_[np.linspace(10.0, 20.0, 60), float("inf")])
    assert br.symbol_state(s_inf) is not None
    assert br.mcclellan([2.0] * 50) is None
    assert br.mcclellan([0.5] * 50, fast=True) is None
    assert br.rel_return(df["close"], window=True) is None


# =========================================================================== 15Y-17
def test_187_15y17_native_c_parite_ve_hawkes_siniri() -> None:
    from nihai import native as nt
    from nihai.ai.advanced_math import _hawkes_neg_loglik

    lib = nt._al()
    if lib is None:
        pytest.skip("yerel çekirdek derlenmemiş (python -m tools.build_native)")
    assert nt.garch_nll_grad("garch", np.array([0.1, 0.2]), np.array([0.1, 0.1, 0.8]), True) is None
    assert nt.garch_suz("egarch", np.array([0.1]), np.array([0.1, 0.1, 0.0, 0.8]), 1.0, eabs=True) is None
    assert nt.garch_nll_grad_py("garch", np.array([0.1]), np.array([0.1, 0.1, 0.8]), True) is None
    assert nt.garch_suz_py("garch", np.array([0.1]), np.array([0.1, 0.1, 0.8]), True) is None

    nll = ctypes.c_double(0.0)
    grad = np.zeros(4, dtype=np.float64)
    assert lib.nq_garch_nll_grad(99, None, 1, None, 1.0, 0.8, ctypes.byref(nll), grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) == 1
    assert lib.nq_garch_suz(0, None, 2, None, 1.0, 0.8, grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) == 1

    assert _hawkes_neg_loglik(np.array([0.5, 0.1, 1.0]), np.array([2.0, 1.0, 3.0]), 5.0) == 1e10
    assert _hawkes_neg_loglik(np.array([0.5, 0.1, 1.0]), np.array([1.0, float("nan"), 3.0]), 5.0) == 1e10


# =========================================================================== 15Y-18
def test_187_15y18_harness_auc_format_ve_quant_karar_getiri(tmp_path: Path) -> None:
    from research import quant_karar as qk
    from research.edge_lab import harness as hr

    csv_p = tmp_path / "ds.csv"
    csv_p.write_text(
        "timestamp,f1,label\n"
        "2025-01-02T12:00:00Z,0.2,1\n"
        "2025-01-01,0.1,0\n",
        encoding="utf-8",
    )
    df_loaded, err = hr._load_dataset(csv_p, ["f1"], "label", "timestamp")
    assert err is None and df_loaded is not None and len(df_loaded) == 2

    assert hr._auc(np.array([0.0, 1.0, float("nan"), 2.0]), np.array([0.1, 0.9, 0.4, 0.6])) == 1.0
    assert hr._auc(np.array([1.0, 1.0, float("nan")]), np.array([0.1, 0.9, 0.5])) is None

    idx = pd.bdate_range("2025-01-01", periods=3)
    ser = qk._getiri_seri(np.array([1.0, 0.0, 0.5, float("inf")]), idx)
    assert list(ser) == [-1.0, 0.0, 0.0]


# =========================================================================== 15O-6
def test_187_15o6_piyasalar_temizlik_olcekle_ve_atomik(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from research import piyasalar as py

    idx = pd.bdate_range("2025-01-01", periods=3)
    raw = pd.DataFrame(
        {"Open": [10.0, float("inf"), 12.0], "High": [11.0, 12.0, 13.0],
         "Low": [9.0, 10.0, 11.0], "Close": [10.5, 11.0, 12.5],
         "Volume": [100.0, 200.0, float("inf")]},
        index=idx,
    )
    temiz = py.temizle(raw)
    assert len(temiz) == 2 and temiz["volume"].iloc[-1] == 0.0

    with pytest.raises(ValueError):
        py.olcekle(temiz, hedef=True)
    with pytest.raises(ValueError):
        py.olcekle(temiz.assign(close=0.0), hedef=100.0)

    monkeypatch.setattr(py, "CACHE_DIR", tmp_path)
    monkeypatch.setattr("pandas.DataFrame.to_csv", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk dolu")))
    fake_yf = SimpleNamespace(download=lambda *a, **kw: raw.iloc[[0, 2]])
    monkeypatch.setitem(__import__("sys").modules, "yfinance", fake_yf)
    with pytest.raises(OSError):
        py.indir("TEST", "1d")
    assert list(tmp_path.glob("*")) == []


# =========================================================================== 15O-7
def test_187_15o7_panel_tekillestirme_ve_horizon_kontrolu(tmp_path: Path) -> None:
    from research.edge_lab import panel as pn

    dates = pd.bdate_range("2024-01-01", periods=305)
    rows = []
    for d in dates:
        rows.append((d.strftime("%Y-%m-%d"), 100.0 + len(rows) * 0.1, 1000.0))
    rows.append((dates[-1].strftime("%Y-%m-%d"), 150.0, 1200.0))
    rows.append(("2024-06-01", -5.0, 100.0))
    csv_f = tmp_path / "AAA_1d_all.csv"
    pd.DataFrame(rows, columns=["timestamp", "close", "volume"]).to_csv(csv_f, index=False)

    yuklu = pn.load_panel("2024-01-01", "2026-01-01", price_glob=str(tmp_path / "*_1d_all.csv"))
    assert "AAA" in yuklu and not yuklu["AAA"]["date"].duplicated().any()
    assert (yuklu["AAA"]["close"] > 0).all()

    with pytest.raises(ValueError):
        pn.market_forward(yuklu, True)
    with pytest.raises(ValueError):
        pn.market_forward(yuklu, 0)

    cift_df = pd.DataFrame(
        {"date": [dates[0], dates[0], dates[1], dates[2]], "close": [10.0, 20.0, 22.0, 24.0]}
    )
    fwd = pn.market_forward({"DUP": cift_df}, 1)
    assert math.isclose(float(fwd.iloc[0]), 0.10, rel_tol=1e-9)
