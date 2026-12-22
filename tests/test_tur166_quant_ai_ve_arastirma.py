"""Tur-166 (12. nesil kırmızı takım Paket A) — AI, Quant, Sinyal ve Araştırma davranış testleri.

Kapsam: 14 Paket A bulgusu (`12Y-8` .. `12Y-18`, `12O-6` .. `12O-8`).
Tamamı bellek-içi sentetik veri + `tmp_path` + `monkeypatch` izolasyonu ile çalışır;
canlı `data/` / `logs/` dosyalarına ve ağa dokunmaz.
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import nihai.signals.meta_gate as mg
import nihai.signals.strategy as st
from nihai.ai import (
    calibration_loop,
    decision,
    drift_monitor,
    econophysics,
    episodic,
    fundamentals,
    learning,
    ml_hygiene,
    registry,
)
from nihai.ai import (
    quant_math as qm,
)
from nihai.ai import (
    regime_hmm as hmm,
)
from nihai.ai import (
    volume_profile as vp,
)
from nihai.config import CONFIG
from nihai.signals import indicators as ind
from nihai.signals import indicators_ext as ind_ext
from nihai.signals import market_regime as mr
from nihai.signals.meta_features import FEATURE_NAMES
from nihai.signals.strategy import SignalAction
from research import deflated, live_retrain, purged_cv
from research import horizon_sweep as hs
from research.edge_lab import build_rebalance_dataset as brd


def _ohlcv(n: int = 120, seed: int = 11, *, tz: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, n)))
    vol = rng.uniform(1e5, 2e6, n)
    idx = pd.date_range("2025-01-02", periods=n, freq="B", tz=tz)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


# ---------------------------------------------------------------------------
# 12Y-8 — nihai/ai/decision.py (_prior_from_state ve conformal_interval)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "strat_entry",
    [
        {"post_mean": 1.5, "lo95": 0.6, "hi95": 0.9},
        {"post_mean": 0.75, "lo95": 0.85, "hi95": 0.65},
        {"post_mean": float("nan"), "lo95": 0.6, "hi95": 0.9},
        {"post_mean": 0.75, "lo95": -0.1, "hi95": 0.9},
    ],
)
def test_12y8_prior_aralik_ve_sonluluk_disindaysa_abstain(tmp_path, monkeypatch, strat_entry):
    monkeypatch.delenv("AI_DECISION_MODE", raising=False)
    monkeypatch.setattr(decision, "DECISIONS_FILE", tmp_path / "ai_decisions.jsonl")
    monkeypatch.setattr(episodic, "append_episode", lambda **kw: None)
    monkeypatch.setattr(
        learning,
        "load_state",
        lambda: {"strategies": {"event_breakout": strat_entry}},
    )
    d = decision.decide("AAPL", "event_breakout", {"ret_20": 0.01})
    assert d.action == "ABSTAIN"
    assert d.prior_mean == pytest.approx(0.5)


def test_12y8_ters_veya_sonsuz_conformal_interval_fail_closed_abstain(tmp_path, monkeypatch):
    monkeypatch.delenv("AI_DECISION_MODE", raising=False)
    monkeypatch.setattr(decision, "DECISIONS_FILE", tmp_path / "ai_decisions.jsonl")
    monkeypatch.setattr(episodic, "append_episode", lambda **kw: None)
    state = {"strategies": {"event_breakout": {"n": 50, "win": 40, "loss": 10, "post_mean": 0.8, "lo95": 0.7, "hi95": 0.9}}}
    monkeypatch.setattr(learning, "load_state", lambda: state)
    d_ok = decision.decide("AAPL", "event_breakout", {"ret_20": 0.01}, conformal_interval=(0.55, 0.95))
    d_inv_half = decision.decide("AAPL", "event_breakout", {"ret_20": 0.01}, conformal_interval=(0.9, 0.7))
    d_inv = decision.decide("AAPL", "event_breakout", {"ret_20": 0.01}, conformal_interval=(0.8, 0.2))
    d_inf = decision.decide("AAPL", "event_breakout", {"ret_20": 0.01}, conformal_interval=(float("inf"), 0.9))
    assert d_ok.action == "LONG_BIAS"
    assert d_inv_half.action == "ABSTAIN"
    assert d_inv.action == "ABSTAIN"
    assert d_inf.action == "ABSTAIN"
    assert math.isfinite(d_inv.posterior) and 0.0 <= d_inv.posterior <= 1.0


# ---------------------------------------------------------------------------
# 12Y-9 — nihai/ai/regime_hmm.py
# ---------------------------------------------------------------------------
def test_12y9_hmm_fit_hiperparametre_ve_filtre_sonluluk_korumasi():
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 0.01, 150)
    assert hmm.gaussian_hmm_fit(x, n_states=2, max_iter=0) is None
    assert hmm.gaussian_hmm_fit(x, n_states=2, max_iter=True) is None
    assert hmm.gaussian_hmm_fit(x, n_states=2, tol=float("nan")) is None
    assert hmm.gaussian_hmm_fit(x, n_states=2, tol=-1e-4) is None
    assert hmm.gaussian_hmm_fit(x, n_states=2, tol=True) is None

    bad_nan = {
        "n_states": 2,
        "means": [0.0, float("nan")],
        "stds": [0.01, 0.02],
        "trans": [[0.9, 0.1], [0.1, 0.9]],
        "pi": [0.5, 0.5],
    }
    bad_zero_row = {
        "n_states": 2,
        "means": [0.0, 0.01],
        "stds": [0.01, 0.02],
        "trans": [[0.0, 0.0], [0.5, 0.5]],
        "pi": [0.5, 0.5],
    }
    for m in (bad_nan, bad_zero_row):
        assert hmm.hmm_filter(x, m) is None
        assert hmm.hmm_smooth(x, m) is None


# ---------------------------------------------------------------------------
# 12Y-10 — research/purged_cv.py & research/live_retrain.py
# ---------------------------------------------------------------------------
def test_12y10_purged_cv_ve_live_retrain_tek_sinifli_kat_guvenligi():
    n_p = 30
    df_p = pd.DataFrame(
        {
            "bars_held": [float("inf"), float("nan")] + [6.0] * (n_p - 2),
            "entry_time": pd.date_range("2026-01-01", periods=n_p, freq="h"),
        }
    )
    assert purged_cv.suggest_purge(df_p) == 6
    assert purged_cv.suggest_purge(pd.DataFrame({"bars_held": [float("inf"), float("-inf")]})) is None

    rng = np.random.default_rng(3)
    n = 200
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    y_blk = np.array([0] * 170 + [1] * 30, dtype=float)
    nb = purged_cv.null_auc_baseline("logistic", X, y_blk, n, folds=5, embargo=2, reps=3)
    if nb is not None:
        assert all(math.isfinite(v) for v in nb)

    n_lr = 600
    X_lr = rng.normal(size=(n_lr, len(FEATURE_NAMES)))
    lbl_lr = np.array([0] * 460 + [1] * 140, dtype=int)
    df_lr = pd.DataFrame(X_lr, columns=FEATURE_NAMES)
    df_lr["label"] = lbl_lr
    df_lr["pnl"] = np.where(lbl_lr == 1, 1.0, -1.0)
    df_lr["symbol"] = [f"SYM{i % 15}" for i in range(n_lr)]
    df_lr["period"] = "live"
    df_lr["entry_time"] = pd.date_range("2026-01-01", periods=n_lr, freq="4h").astype(str)

    res = live_retrain.assess(df_lr, kinds=["logistic"], verbose=False)
    assert isinstance(res, dict) and "verdict" in res


# ---------------------------------------------------------------------------
# 12Y-11 — research/horizon_sweep.py
# ---------------------------------------------------------------------------
def test_12y11_horizon_sweep_tz_aware_ve_sabit_seri_kume_t():
    idx_utc = pd.date_range("2026-06-23 13:30:00", periods=30, freq="1min", tz="UTC")
    df_tz = pd.DataFrame(
        {"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 10.0},
        index=idx_utc,
    )
    grid = hs.to_rth_grid(df_tz)
    assert not grid.empty

    const = np.full(30, 0.1, dtype=float)
    clusters = np.repeat(np.arange(10), 3)
    t_kume, k = hs._cluster_t(const, clusters)
    assert k == 10 and t_kume is None

    st_res = hs._stats(const, const, clusters=clusters)
    assert st_res.get("t_kume") is None


# ---------------------------------------------------------------------------
# 12Y-12 — research/edge_lab/build_rebalance_dataset.py
# ---------------------------------------------------------------------------
def test_12y12_build_symbol_rows_tz_ve_gecersiz_kapanis_temizligi():
    df = _ohlcv(220, seed=5, tz="UTC")
    df.iloc[10, df.columns.get_loc("close")] = 0.0
    df.iloc[25, df.columns.get_loc("close")] = -5.0
    df.iloc[40, df.columns.get_loc("close")] = float("inf")
    tl = brd.IndexTimeline(
        base_date=pd.Timestamp("2024-01-01"),
        base_members=frozenset({"AAA"}),
        add_dates={},
        remove_dates={},
    )
    out = brd.build_symbol_rows("AAA", df, tl)
    assert out is not None and not out.empty
    feats = out[list(brd.FEATURE_COLS)].to_numpy(dtype=float)
    assert np.isfinite(feats).all()


# ---------------------------------------------------------------------------
# 12Y-13 — nihai/ai/fundamentals.py
# ---------------------------------------------------------------------------
def test_12y13_fundamentals_tasma_ve_gecersiz_yukumluluk():
    assert fundamentals._ort(1e308, 1e308) == pytest.approx(1e308)
    assert fundamentals._ort(float("inf"), 1.0) is None

    z0 = fundamentals.altman_z_score({"toplam_varlik": 0.0, "toplam_yukumluluk": 100.0})
    assert z0["z"] is None

    z_neg_liab = fundamentals.altman_z_score(
        {
            "toplam_varlik": 1000.0,
            "donen_varlik": 400.0,
            "kisa_vadeli_borc": 100.0,
            "dagitilmamis_kar": 100.0,
            "ebit": 50.0,
            "gelir": 500.0,
            "toplam_ozkaynak": 600.0,
            "toplam_yukumluluk": -50.0,
        },
        market_cap=800.0,
    )
    assert z_neg_liab["parcalar"]["x4_ozkaynak_yukumluluk"] is None
    assert z_neg_liab["z"] is None


# ---------------------------------------------------------------------------
# 12Y-14 — nihai/signals/market_regime.py
# ---------------------------------------------------------------------------
def test_12y14_market_regime_inf_neg_filtre_ve_cift_tarih():
    df = _ohlcv(270, seed=13)
    df.iloc[20, df.columns.get_loc("close")] = -10.0
    df.iloc[45, df.columns.get_loc("close")] = 0.0
    df.iloc[70, df.columns.get_loc("close")] = float("inf")
    reg = mr.compute_regime(df)
    assert math.isfinite(reg.multiplier)

    dup_idx = pd.Index([pd.Timestamp("2025-01-02")] * 5 + list(df.index[5:]))
    df_dup = df.copy()
    df_dup.index = dup_idx
    ser = mr.regime_multiplier_series(df_dup)
    assert len(ser) == len(df_dup)
    assert np.isfinite(ser.dropna().to_numpy(dtype=float)).all()


# ---------------------------------------------------------------------------
# 12Y-15 — nihai/signals/meta_gate.py & nihai/signals/strategy.py
# ---------------------------------------------------------------------------
class _AlwaysHighGate:
    threshold = 0.5

    def probability(self, df, sig, **_):
        return 0.95


def test_12y15_meta_gate_bozuk_model_ve_strategy_nan_bool_esik_fail_closed(tmp_path, monkeypatch):
    bad_model = {
        "model_id": "bad",
        "feature_names": list(FEATURE_NAMES),
        "weights": [float("nan")] * len(FEATURE_NAMES),
        "bias": 0.0,
        "mu": [0.0] * len(FEATURE_NAMES),
        "sd": [1.0] * len(FEATURE_NAMES),
        "threshold": 0.5,
    }
    (tmp_path / "meta_gate_model.json").write_text(json.dumps(bad_model), encoding="utf-8")
    monkeypatch.setattr(mg, "MODEL_FILE", tmp_path / "meta_gate_model.json", raising=False)
    assert mg._MetaGate._esik(float("nan")) is None
    assert mg._MetaGate._esik(True) is None

    df_sig = None
    mode_sig = None
    for mode in ("ensemble", "donchian", "macd", "vol_breakout"):
        df = _ohlcv(320, seed=17)
        cache = st._SharedIndicators(df)
        for i in range(80, len(df)):
            s0 = st.generate_signal("SYN", df.iloc[: i + 1], strategy_mode=mode, shared=cache.upto(i + 1))
            if s0.is_actionable():
                df_sig, mode_sig = df.iloc[: i + 1], mode
                break
        if df_sig is not None:
            break
    assert df_sig is not None and mode_sig is not None

    for bad_thr in (float("nan"), True):
        strat = dataclasses.replace(CONFIG.strategy, meta_gate_mode="enforce", meta_gate_threshold=bad_thr)
        monkeypatch.setattr(st, "CONFIG", dataclasses.replace(CONFIG, strategy=strat))
        monkeypatch.setattr(mg, "get_gate", lambda: _AlwaysHighGate())
        sig = st.generate_signal("SYN", df_sig, strategy_mode=mode_sig)
        assert sig.action == SignalAction.WAIT
        assert any("TANIMSIZ" in r for r in sig.reasons)


# ---------------------------------------------------------------------------
# 12Y-16 — nihai/signals/indicators.py & nihai/signals/indicators_ext.py
# ---------------------------------------------------------------------------
def test_12y16_heikin_ashi_toparlanma_panel_live_price_ve_bos_nvi():
    df = _ohlcv(40, seed=19)
    df.iloc[3, :] = np.nan
    ha = ind.heikin_ashi(df)
    assert np.isfinite(ha["ha_close"].iloc[10:]).all()
    assert np.isfinite(ha["ha_open"].iloc[10:]).all()

    assert ind._entry("rsi", float("inf"), 0, "not")["value"] is None
    for bad_live in (float("nan"), -5.0, float("inf")):
        panel = ind.indicator_panel(_ohlcv(60, seed=21), live_price=bad_live)
        for row in panel["rows"]:
            if isinstance(row["value"], float):
                assert math.isfinite(row["value"])

    bos_df = pd.DataFrame(
        {"close": pd.Series(dtype=float), "volume": pd.Series(dtype=float)}
    )
    bos_nvi = ind_ext.nvi(bos_df)
    assert isinstance(bos_nvi, pd.Series) and bos_nvi.empty
    satirlar: list[dict] = []
    ind_ext._r("ema", float("inf"), 0, "not", satirlar)
    assert satirlar[-1]["value"] is None


# ---------------------------------------------------------------------------
# 12Y-17 — nihai/ai/quant_math.py
# ---------------------------------------------------------------------------
def test_12y17_quant_math_bool_tasma_ve_sifir_std():
    z_bool = qm.zscore(np.arange(30.0), window=True)
    assert isinstance(z_bool, np.ndarray) and np.isnan(z_bool).all()
    assert qm.haar_dwt_vol(np.random.default_rng(4).normal(0, 0.01, 64), levels=True) is None

    vp_hi = np.full(30, 1.01e200)
    vp_lo = np.full(30, 0.99e200)
    vp_oc = np.full(30, 1e200)
    res_p = qm.vol_parkinson(vp_hi, vp_lo)
    res_gk = qm.vol_garman_klass(vp_oc, vp_hi, vp_lo, vp_oc)
    assert res_p is not None and math.isfinite(res_p)
    assert res_gk is not None and math.isfinite(res_gk)

    mc_bad = qm.mc_gbm_paths(float("nan"), 0.05, 0.2, 10, 20, seed=1)
    assert mc_bad.shape == (20, 1) and (mc_bad == 0.0).all()
    assert qm.sharpe([0.1] * 30) is None
    assert qm.sample_entropy(np.full(50, 0.1), m=2, r=0.2) is None

    const_col = np.full(20, 0.1)
    noisy_col = np.random.default_rng(8).normal(0, 0.01, 20)
    mat = np.column_stack([const_col, noisy_col])
    assert qm.coskewness(mat) is None
    assert qm.cokurtosis(mat) is None
    assert qm.covar([0.1] * 40, np.linspace(-0.05, 0.05, 40)) is None
    assert qm.realized_semivariance([1e200, -1e200] * 10) is None


# ---------------------------------------------------------------------------
# 12Y-18 — research/deflated.py
# ---------------------------------------------------------------------------
def test_12y18_deflated_psr_ve_sharpe_moments_tasma_korumasi():
    assert math.isnan(deflated.psr(1.5, 100, kurt=float("inf")))
    assert math.isnan(deflated.psr(True, 100))

    sm = deflated.sharpe_moments([1e80, -1e80] * 10)
    assert math.isfinite(sm["sr"]) and math.isfinite(sm["skew"]) and math.isfinite(sm["kurt"])


# ---------------------------------------------------------------------------
# 12O-6 — nihai/ai/calibration_loop.py & nihai/ai/registry.py
# ---------------------------------------------------------------------------
def test_12o6_olasilik_aralik_filtresi_ve_split_dogrulamasi(tmp_path, monkeypatch):
    pred_csv = tmp_path / "predictions_log.csv"
    calib_json = tmp_path / "ai_calibrators.json"
    monkeypatch.setattr(calibration_loop, "PRED_LOG", pred_csv)
    monkeypatch.setattr(calibration_loop, "CALIBRATORS_FILE", calib_json)

    fields = [
        "logged_at", "symbol", "interval", "bar_ts", "direction", "action",
        "confidence", "prob_cal", "pwin", "pwin_side", "price", "bar_close",
        "horizon_bars", "resolved_at", "fwd_price", "hit", "fwd_ret_pct",
        "hit_bar", "slip_bps", "neural_pwin", "neural_pwin_side",
        "neural_pwin_std", "dir_bar", "conf_bar",
    ]
    base = datetime(2026, 1, 1)
    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, pval in enumerate([1.5, -0.2, 0.6, 0.4]):
            ts = (base + timedelta(hours=4 * i)).isoformat()
            w.writerow({
                **{k: "" for k in fields},
                "logged_at": ts,
                "symbol": "TST",
                "interval": "1h",
                "bar_ts": ts,
                "direction": "LONG",
                "action": "LONG",
                "resolved_at": (base + timedelta(hours=4 * i + 2)).isoformat(),
                "pwin": str(pval),
                "pwin_side": "LONG",
                "fwd_ret_pct": "1.0" if i % 2 == 0 else "-1.0",
            })

    pairs = calibration_loop._load_pairs("pwin")
    assert len(pairs) == 2
    assert all(0.0 <= p <= 1.0 for _, p, _ in pairs)

    bad_split = calibration_loop.evaluate_source("pwin", split=float("nan"))
    assert bad_split["durum"] == "YETERSIZ"
    assert "split" in bad_split["gerekce"]
    bad_bool_split = calibration_loop.evaluate_source("pwin", split=True)
    assert bad_bool_split["durum"] == "YETERSIZ"

    ab_base = tmp_path / "ai_models"
    ab_base.mkdir(parents=True, exist_ok=True)
    ab_rows = [
        {"model_a": "A", "model_b": "B", "symbol": "X", "p_a": 1.5, "p_b": 0.4, "outcome": 1},
        {"model_a": "A", "model_b": "B", "symbol": "X", "p_a": 0.6, "p_b": -0.1, "outcome": 0},
        {"model_a": "A", "model_b": "B", "symbol": "X", "p_a": 0.7, "p_b": 0.3, "outcome": 1},
    ]
    ab_path = ab_base / registry.AB_LOG_FILENAME
    ab_path.write_text(
        "\n".join(json.dumps(r) for r in ab_rows) + "\n", encoding="utf-8"
    )
    ok_rows = registry._read_ab_rows(ab_path, "A", "B")
    assert len(ok_rows) == 1
    assert ok_rows[0]["p_a"] == pytest.approx(0.7)
    rep = registry.ab_report("A", "B", min_n=1, artifacts_base_path=ab_base)
    assert rep["n"] == 1


# ---------------------------------------------------------------------------
# 12O-7 — nihai/ai/ml_hygiene.py
# ---------------------------------------------------------------------------
def test_12o7_cpcv_bool_gecersiz_purge_ve_mahalanobis_tasma():
    assert ml_hygiene.cpcv_splits(50, n_groups=5, n_test=2, purge="bad") is None
    assert ml_hygiene.cpcv_splits(50, n_groups=5, n_test=2, purge=True) is None

    ref_huge = np.full((30, 2), 1e200)
    assert ml_hygiene.mahalanobis_ood(ref_huge, np.zeros((2, 2))) is None


# ---------------------------------------------------------------------------
# 12O-8 — drift_monitor, volume_profile ve econophysics
# ---------------------------------------------------------------------------
def test_12o8_sabit_fark_std_ve_fvg_nan_ve_moment_tasma_ve_cusum_rampa():
    w = drift_monitor.wasserstein_drift([0.1] * 30, [0.2] * 30)
    assert w is not None and w["w1_std"] is None
    assert drift_monitor.fisher_rao_drift([0.1] * 30, [0.2] * 30) is None

    assert vp.fair_value_gaps([10.0, 15.0, 16.0], [9.0, 11.0, 12.0], min_size=float("nan")) is None
    im = vp.intrabar_moments([1e80, -1e80] * 10)
    assert im is not None and math.isfinite(im["skew"]) and math.isfinite(im["kurtosis"])

    assert econophysics.cusum_filter(np.arange(50) * 0.1) is None
    noisy = np.linspace(100.0, 110.0, 50) + np.sin(np.arange(50))
    assert econophysics.cusum_filter(noisy, threshold=True) is None
