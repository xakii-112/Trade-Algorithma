"""Tur-186 (Paket A — 14K-3..9, 14Y-13..19, 14O-2) Sinyal, AI, Native C ve Araştırma Kilit Testleri."""
from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


def _bar_df(n: int = 130, *, start_price: float = 100.0) -> pd.DataFrame:
    idx = pd.bdate_range("2025-06-01", periods=n)
    c = np.linspace(start_price, start_price + 10.0, n)
    return pd.DataFrame(
        {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": np.full(n, 1e6)},
        index=idx,
    )


# =========================================================================== 14K-3
def test_186_14k3_strategy_sonluluk_bool_ve_squeeze(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.signals import strategy as ST

    monkeypatch.setattr(ST, "_VIX_LOADED", True, raising=False)
    df = _bar_df(130)

    # volatility_explosion_filter: son bar NaN veya avg inf → fail-closed False; tam-NaN → ATR_NA
    a = ST.atr(df, 14).to_numpy(dtype=float).copy()
    a[-1] = float("nan")
    ok_nan, why_nan = ST.volatility_explosion_filter(df, atr_series=a)
    assert ok_nan is False and why_nan != "ATR_NA"

    a2 = np.full(40, 1.0)
    a2[-5] = float("inf")
    assert ST.volatility_explosion_filter(df, atr_series=a2)[0] is False

    assert ST.volatility_explosion_filter(df, atr_series=np.full(40, np.nan)) == (True, "ATR_NA")

    # reanchor_to_live: bool ve inf → sinyal değişmeden döner
    sig = ST.Signal(ST.SignalAction.LONG, "AAPL", 100.0, 95.0, 115.0, rr_ratio=3.0)
    assert ST.reanchor_to_live(sig, True, min_rr=1.5) == (sig, "")  # type: ignore[arg-type]
    assert ST.reanchor_to_live(sig, float("inf"), min_rr=1.5) == (sig, "")

    # detect_squeeze: calm_bars < 1 veya bool → WAIT (Zero-size array crash yok)
    assert ST.detect_squeeze(df, calm_bars=0)[0] == ST.SignalAction.WAIT
    assert ST.detect_squeeze(df, calm_bars=True)[0] == ST.SignalAction.WAIT  # type: ignore[arg-type]

    # detect_event / detect_donchian / detect_trend_pullback: son kapanış NaN/negatif → WAIT
    df_bad = df.copy()
    df_bad.iloc[-1, df_bad.columns.get_loc("close")] = -5.0
    assert ST.detect_event(df_bad)[0] == ST.SignalAction.WAIT
    assert ST.detect_donchian(df_bad)[0] == ST.SignalAction.WAIT
    assert ST.detect_trend_pullback(df_bad)[0] == ST.SignalAction.WAIT


# =========================================================================== 14K-4
def test_186_14k4_meta_gate_kirpma_boyut_ve_sonlu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from nihai.signals import meta_gate as MG
    from nihai.signals.meta_features import FEATURE_NAMES

    monkeypatch.setattr(MG, "DATA_DIR", tmp_path)

    # Bozuk features uzunluğu olan meta_model.json yüklenmez
    bad_model = {
        "w": [0.0, 1.0, 1.0],
        "mu": [0.0, 0.0],
        "sd": [1.0, 1.0],
        "features": list(FEATURE_NAMES),  # uzunluk != 2
        "gate_threshold": 0.5,
    }
    (tmp_path / "meta_model.json").write_text(json.dumps(bad_model), encoding="utf-8")
    g_bad = MG._MetaGate()
    assert not g_bad.active

    # Geçerli model + büyük sonlu girdi (1e308): w=0 ile 0*inf=NaN üretmez
    n = len(FEATURE_NAMES)
    good_model = {
        "w": [0.0, 0.0] + [0.1] * (n - 1),
        "mu": [0.0] * n,
        "sd": [1e-10] + [1.0] * (n - 1),
        "features": list(FEATURE_NAMES),
        "gate_threshold": 0.5,
    }
    (tmp_path / "meta_model.json").write_text(json.dumps(good_model), encoding="utf-8")
    g = MG._MetaGate()
    assert g.active
    x = [1e308] + [0.5] * (n - 1)
    p = g._prob_from_vector(x)
    assert math.isfinite(p) and 0.0 <= p <= 1.0


# =========================================================================== 14K-5
def test_186_14k5_brain_ood_env_nan_inf_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.ai import brain

    class _M:
        def __init__(self, zmax: float, zq: float = 2.0, out_p: float = 0.6) -> None:
            self.is_fitted = True
            self.feature_names = ["a", "b"]
            self._z = zmax
            self.train_zmax_q99 = zq
            self._p = out_p

        def ood_zmax(self, x):
            return np.array([self._z])

        def predict_with_uncertainty(self, x):
            return np.array([self._p]), np.array([0.1])

    feats = {"a": 1.0, "b": 2.0}
    for bad in ("nan", "inf", "-inf", "abc"):
        monkeypatch.setenv("NEURAL_SHADOW_MAX_Z", bad)
        assert brain._neural_forecast(_M(10.0), feats) is None
        assert brain._neural_forecast(_M(5.0), feats) == (0.6, 0.1)

    monkeypatch.setenv("NEURAL_SHADOW_MAX_Z", "auto")
    assert brain._neural_forecast(_M(8.0, zq=float("nan")), feats) is None
    assert brain._neural_forecast(_M(4.0, zq=float("inf")), feats) == (0.6, 0.1)
    assert brain._neural_forecast(_M(2.0, out_p=float("nan")), feats) is None

    monkeypatch.setenv("NEURAL_SHADOW_MAX_Z", "0")
    assert brain._neural_forecast(_M(21.0), feats) == (0.6, 0.1)


# =========================================================================== 14K-6
def test_186_14k6_online_ftrl_tasma_ve_adwin_bool() -> None:
    from nihai.ai.online import FTRLProximal, adwin

    m = FTRLProximal(n_features=2, alpha=1e308, beta=0.0, l1=0.0, l2=0.0)
    m._z = np.array([10.0, -10.0, 0.0])
    w = m.weights()
    assert np.all(np.isfinite(w)) and np.allclose(w, 0.0)

    seq = np.concatenate([np.zeros(40), np.ones(40)])
    assert adwin(seq, max_window=True) is None  # type: ignore[arg-type]
    assert adwin(seq, max_window=float("inf")) is None  # type: ignore[arg-type]
    assert adwin(seq, delta=True) is None  # type: ignore[arg-type]


# =========================================================================== 14K-7
def test_186_14k7_neural_sicaklik_fit_ve_evidential() -> None:
    import torch

    from nihai.ai.neural import NeuralCapacity, NeuralEnsemble, _fit_temperature

    logits_nan = torch.tensor([[1.0, float("nan")], [0.2, 0.8]])
    assert _fit_temperature(logits_nan, torch.tensor([0, 1])) == 1.0
    assert _fit_temperature(torch.empty((0, 2)), torch.empty(0, dtype=torch.long)) == 1.0

    nc = NeuralCapacity(tier="deep_mlp", feature_names=["a", "b"], seed=1)
    with pytest.raises(ValueError):
        nc.fit(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), np.array([0.0, 2.0, 1.0]), max_epochs=1)
    with pytest.raises(ValueError):
        nc.fit(np.array([[1e308, 1.0], [1e308, 2.0], [1e308, 3.0]]), np.array([0.0, 1.0, 0.0]), max_epochs=1)

    ens = NeuralEnsemble(tier="deep_mlp", feature_names=["a", "b"], seed=1)
    ens.members = [  # type: ignore[assignment]
        SimpleNamespace(is_fitted=True, predict_evidential=lambda X: (np.array([0.0, 0.8]), np.array([0.0, 0.2]))),
        SimpleNamespace(is_fitted=True, predict_evidential=lambda X: (np.array([0.6, 0.4]), np.array([0.4, 0.0]))),
    ]
    res = ens.predict_evidential(np.zeros((2, 2)))
    assert res is not None
    p_out, u_out = res
    assert np.all(np.isfinite(p_out)) and np.all(np.isfinite(u_out))
    assert np.all((p_out >= 0.0) & (p_out <= 1.0)) and np.all(u_out > 0.0)


# =========================================================================== 14K-8
def test_186_14k8_bolme_utc_ve_auc_ikili() -> None:
    from research import forward_harness as FH
    from research import train_meta as TM
    from research.edge_lab import harness as EH

    df = pd.DataFrame({
        "ts": [
            "2026-01-02T14:00Z",
            "2026-01-02T10:00-05:00",  # 15:00 UTC > 14:00 UTC!
            "2026-01-03 09:00",
            "2026-01-04T12:00Z",
            "bozuk_tarih",
        ],
        "v": [1, 2, 3, 4, 5],
    })
    tr, te = EH._time_split(df, 0.5, ts_col="ts")
    assert all(tr["v"] <= 2) and 5 not in tr["v"].tolist() and 5 not in te["v"].tolist()
    assert pd.to_datetime(tr["ts"], utc=True, format="mixed").max() < pd.to_datetime(te["ts"], utc=True, format="mixed").min()

    # _auc y == 2 ile > 1.0 vermemeli
    y_bad = np.array([0.0, 1.0, 2.0, 0.0, 1.0])
    p = np.array([0.1, 0.9, 0.5, 0.2, 0.8])
    auc_tm = TM._auc(y_bad, p)
    auc_fh = FH._auc(y_bad, p)
    assert 0.0 <= auc_tm <= 1.0
    assert auc_fh is not None and 0.0 <= auc_fh <= 1.0
    assert math.isnan(TM._auc(np.array([0, 1, 0, 1]), np.array([0.1, np.nan, 0.2, 0.9])))

    # train_meta chrono_sort & split_time
    df_tm = pd.DataFrame({
        "entry_time": ["2026-01-02T10:00-05:00", "2026-01-02T14:00Z", "2026-01-02T14:00Z", "gecersiz"],
        "v": [2, 1, 10, 99],
    })
    s_df = TM.chrono_sort(df_tm)
    assert len(s_df) == 3 and s_df.iloc[-1]["v"] == 2
    t_tr, t_te = TM.split_time(df_tm, 0.5)
    assert set(t_tr["v"]) == {1, 10} and set(t_te["v"]) == {2}


# =========================================================================== 14K-9
def test_186_14k9_quant_karar_iflas_sharpe_fark_ve_stouffer() -> None:
    from research import quant_karar as QK

    O = np.full(6, 100.0)
    Cl = np.full(6, 100.0)
    islemler = [
        {"a": 1, "b": 3, "u": 2.0, "F": 100.0, "X": 0.0, "E": 100.0},
        {"a": 4, "b": 5, "u": 1.0, "F": 100.0, "X": 120.0, "E": 100.0},
    ]
    out = QK.simule(O, Cl, 0, islemler, 100.0, sig=np.full(6, 0.02))
    assert np.all(np.isfinite(out["E"])) and float(out["E"][-1]) == 0.0

    idx60 = pd.bdate_range("2025-01-01", periods=70)
    s_const = pd.Series(np.full(70, 0.001) + np.arange(70) * 1e-18, index=idx60)
    s_var = pd.Series(np.linspace(-0.01, 0.01, 70), index=idx60)
    sf = QK.sharpe_fark(s_const, s_var, 252)
    assert sf["z"] is None and sf["ds"] is None

    bz = QK.birlesik_z({"a": float("nan"), "b": 1.5, "c": 2.0}, {"a": s_var, "b": s_var, "c": s_var})
    assert bz["z"] is not None and math.isfinite(bz["z"]) and bz["n"] == 2


# =========================================================================== 14Y-13
def test_186_14y13_signals_setup_quant_ve_indicators() -> None:
    from nihai.signals import indicators as IND
    from nihai.signals import quant as Q
    from nihai.signals import quant_aileler as QA
    from nihai.signals import quant_portfoy as QP
    from nihai.signals import setup_score as SS

    df = _bar_df(60)
    sc = SS.compute_setup_score(df, bench_returns={20: float("nan"), 60: True}, runup_bars=0)  # type: ignore[dict-item]
    assert math.isfinite(sc.score) and sc.rs_short is None and sc.rs_long is None

    ham = np.array([[1.0, 2.0, 3.0, 4.0, float("inf")]])
    rk = QA.kesitsel_sira(ham)
    assert math.isnan(rk[0, 4]) and np.isfinite(rk[0, :4]).all()

    _, sig = Q.seriler(np.r_[np.linspace(100, 110, 30), float("inf"), 111.0])
    assert math.isfinite(float(sig[-1])) or math.isnan(float(sig[-1]))
    st, ht = Q.stop_hedef(100.0, "LONG", float("nan"))
    assert st == pytest.approx(99.0) and math.isfinite(ht)

    w_out = QP.bant_uygula([0.5, 0.5], [0.2, 0.3], float("nan"))
    assert np.allclose(w_out, [0.2, 0.3])

    idx_nat = pd.DatetimeIndex(["2026-01-01", "NaT", "2026-01-03"])
    df_nat = pd.DataFrame({"open": [10.0, 11.0, 12.0], "close": [10.0, 11.0, 12.0]}, index=idx_nat)
    p_idx, *_ = QP.panel_kur({"A": df_nat})
    assert not p_idx.isna().any() and len(p_idx) == 2

    # Dormant asset (h=0) with inf price gap must not poison portfolio dot product with 0*inf=NaN
    O = np.array([[10.0, 10.0], [10.0, 1e308], [10.0, 10.0]])
    C = np.array([[10.0, 1e-10], [10.0, 1e308], [10.5, 10.0]])
    W = np.array([[0.5, 0.0], [0.5, 0.0], [0.5, 0.0]])
    sim = QP.simule(O, C, W)
    assert np.all(np.isfinite(sim["r"]))

    df_big = pd.DataFrame({"high": [1e308, 1e308], "low": [1e308, 1e308], "close": [1e308, 1e308]})
    pv = IND.pivot_points(df_big)
    assert pv == {} or all(math.isfinite(v) for v in pv.values())

    df_lead_nan = pd.DataFrame({"high": [np.nan, 101.0, 102.0, 103.0], "low": [np.nan, 99.0, 100.0, 101.0]})
    psar = IND.parabolic_sar(df_lead_nan)
    assert math.isnan(float(psar.iloc[0])) and np.isfinite(psar.iloc[1:]).all()


# =========================================================================== 14Y-14
def test_186_14y14_ai_advanced_micro_options_calib_econo() -> None:
    from nihai.ai import adaptive_calibration as AC
    from nihai.ai import advanced_math as AM
    from nihai.ai import econophysics as EC
    from nihai.ai import microstructure as MS
    from nihai.ai import options_math as OM

    assert AM.heston_calibrate([100.0, 0.0, 110.0], [5.0, 4.0, 2.0], 100.0, 0.02, 0.5) is None
    assert MS.har_rv_forecast({"coef": [0.3, 0.3, 0.3], "intercept": 0.0}, np.full(30, 0.01), horizon=True) is None  # type: ignore[arg-type]
    assert MS.turnover_rate(True, 100.0) is None  # type: ignore[arg-type]
    assert MS.turnover_rate(1e308, 1e-10) is None

    assert OM.implied_vol(5.0, 100.0, 100.0, 0.5, 0.01, kind=123) is None  # type: ignore[arg-type]
    ic = OM.implied_correlation_series([0.2, 0.2], [[0.25, 0.25], [0.25, 0.25]], [1e308, 1e308])
    assert ic is not None and np.all(ic["olculdu"]) and np.all(np.isfinite(ic["rho_imp"]))

    assert AC.venn_abers_merge(2.0, 0.5) == 0.5
    assert AC.venn_abers_merge(True, 0.5) == 0.5  # type: ignore[arg-type]

    assert EC.lppls_fit(np.linspace(1.0, 2.0, 40), seed="bad") is None  # type: ignore[arg-type]
    assert EC.hilbert_spectrum(np.sin(np.linspace(0.0, 3.0, 32))) is not None


# =========================================================================== 14Y-15
def test_186_14y15_decision_ve_learning_guvenligi() -> None:
    from nihai.ai import decision as D
    from nihai.ai import learning as L

    assert D._sonlu(True) is False
    dec = D.decide("AAPL", "quant_trend", {}, p_win=0.6, cost_bps=float("nan"), persist=False)
    assert math.isfinite(dec.posterior)

    assert L.log_loss_score([(1.5, 1), (-0.2, 0), (0.5, 1)]) == pytest.approx(-math.log(0.5))
    assert L.apply_calibration(0.4, {"method": "platt", "coef": float("nan"), "intercept": 0.0}) == 0.4
    assert L.apply_calibration(0.4, {"method": "isotonic", "x_thresholds": [0.1, 0.5], "y_thresholds": [0.2]}) == 0.4

    gunler = [f"2026-05-{i + 1:02d}" for i in range(10)]
    hits = [1, 0] * 5
    dr = L.drift_testi_seans(hits, gunler, alfa=float("nan"))
    assert dr.get("olculemedi") is True


# =========================================================================== 14Y-16
def test_186_14y16_portfolio_psd_olcek_ve_quant_math() -> None:
    from nihai.ai import portfolio as P
    from nihai.ai import quant_math as QM

    bad_cov = np.array([[1.0, 0.0], [0.0, -0.5]])
    assert P.min_variance_weights(bad_cov) is None
    assert P.hrp_weights(bad_cov) is None
    assert P.erc_weights(bad_cov) is None
    assert P.min_variance_weights([["bad", 0], [0, 1]]) is None

    eye = np.eye(2)
    dr = P.diversification_ratio([1e200, 1e200], eye)
    assert dr is not None and math.isfinite(dr) and dr == pytest.approx(math.sqrt(2.0))
    assert P.vol_target_scale([1.0, 1.0], eye, max_leverage=True) is None  # type: ignore[arg-type]

    assert math.isnan(QM.zscore([1.0, 2.0, 3.0], window=float("inf"))[-1])  # type: ignore[arg-type]
    assert QM.ewma_vol([0.01, 0.02], lam=True) is None  # type: ignore[arg-type]
    assert QM.profit_factor([1e308, -1e-10]) is None
    assert QM.hurst_exponent(np.linspace(1.0, 2.0, 40), max_lag=True) is None  # type: ignore[arg-type]
    assert QM.variance_ratio(np.linspace(1.0, 2.0, 20), q=float("inf")) is None  # type: ignore[arg-type]
    assert QM.mc_gbm_paths(100.0, 0.05, 0.2, float("inf"), 10, 1).shape == (0, 1)  # type: ignore[arg-type]
    assert QM.mc_bootstrap_terminal([0.01, 0.02, -0.01], 5, 10, seed="bad")["p50"] is None  # type: ignore[arg-type]
    assert QM.haar_dwt_vol([0.01] * 8, levels=float("inf")) is None  # type: ignore[arg-type]
    assert QM.almgren_chriss_cost(100.0, 0.2, 0.1, 1e-4, 1.0, n=True) is None  # type: ignore[arg-type]
    assert QM.marginal_risk_contributions([0.5, 0.5], bad_cov) is None
    assert QM._egarch_neg_loglik(np.zeros(4), np.array([]), 0.0) == 1e10
    assert QM._egarch_neg_loglik(np.array([0.0, 0.1, 0.0, 0.9]), np.ones(3), 2000.0) == 1e10


# =========================================================================== 14Y-17
def test_186_14y17_fundamentals_episodic_explain_hmm_mcs_ml() -> None:
    from nihai.ai import episode_resolver as ER
    from nihai.ai import episodic as EP
    from nihai.ai import explain as EX
    from nihai.ai import fundamentals as FU
    from nihai.ai import ml_hygiene as ML
    from nihai.ai import regime_hmm as RH
    from nihai.ai import risk_geritest as RG

    pf = FU.piotroski_f_score({"varliklar": -100.0, "net_kar": -10.0}, {"varliklar": -100.0, "net_kar": -20.0})
    assert pf["sinyaller"]["roa_pozitif"] is None

    rd = FU.rd_intensity({"arge": 10.0, "hasilat": 100.0}, yil=float("inf"))  # type: ignore[arg-type]
    assert rd["yillik_itfa_vekili"] is None
    ncr = FU.net_cash_runway({"nakit": 10.0, "uzun_vadeli_borc": 1.0, "faaliyet_nakit": 1e308, "capex": -1e308})
    assert ncr["serbest_nakit_akisi"] is None
    lb = FU.lease_burden({"kiralama_yukumlulugu": 1e308, "uzun_vadeli_borc": 1e308, "varliklar": 1e308})
    assert lb["kiralama_borc_payi"] == pytest.approx(0.5)

    assert EP._cosine_distance((1e200, 0.0), (0.0, 1e200)) == pytest.approx(1.0)
    assert EX.conformal_interval(True, {"q_hat": 0.1}) is None  # type: ignore[arg-type]
    assert EX.integrated_gradients(lambda x: x, [1.0, 2.0], steps=True) is None  # type: ignore[arg-type]
    assert RH.gaussian_hmm_fit(np.random.default_rng(1).normal(0, 0.01, 60), n_states=True) is None  # type: ignore[arg-type]
    assert RG.model_guven_kumesi(np.ones((60, 2)), ["a", "b"], b=float("inf")) is None  # type: ignore[arg-type]
    assert ML.neutralize([[1.0], [2.0], [3.0]], "bad") is None  # type: ignore[arg-type]
    df_ep = _bar_df(10)
    assert ER._forward_return(df_ep, datetime(2025, 6, 10, tzinfo=UTC), float("inf")) is None  # type: ignore[arg-type]


# =========================================================================== 14Y-18
def test_186_14y18_native_c_hawkes_ve_garch_parite() -> None:
    from nihai import native

    if native._al() is not None:
        assert native.hawkes_a(np.array([0.0, 1.0]), beta=-1.0) is None
        assert native.hawkes_a(np.array([2.0, 1.0]), beta=1.0) is None
        assert native.hawkes_a(np.array([0.0, float("nan")]), beta=1.0) is None
        assert native.garch_suz("egarch", np.array([0.1]), np.array([0.0, 0.1, 0.0, 0.9]), 1.0, eabs=float("nan")) is None
        assert native.garch_suz_py("egarch", np.array([0.1]), np.array([0.0, 0.1, 0.0, 0.9]), 1.0, eabs=float("nan")) is None
        assert native.garch_m_nll(np.array([0.01, -0.01]), 0.0, 0.0, 1.0, 0.1, 0.8, -1.0) == 1e18


# =========================================================================== 14Y-19
def test_186_14y19_shadow_promote_purged_cv_ve_pead() -> None:
    from research import pead_walkforward as PW
    from research import purged_cv as PCV
    from research import shadow_promote as SP

    for bad in (True, float("nan"), -0.1, 1.0):
        with pytest.raises(ValueError):
            SP.run([], oos_frac=bad)  # type: ignore[arg-type]

    # tek patikada yüksek E ama 5 patikadan < 4 katılımcı → False; test_tur123 5 patika korunur
    assert PCV.cpcv_hukum([0.6] * 5, [10.0], 5.0) is False
    assert PCV.cpcv_hukum([0.6] * 5, [10.0, 12.0, 1.0, 11.0, 8.0], 5.0) is True
    src_pw = (KOK / "research" / "pead_walkforward.py").read_text(encoding="utf-8")
    assert "wins >= max(1, n_eval - 1)" in src_pw


# =========================================================================== 14O-2
def test_186_14o2_quant_kayma_gun_ve_deflated_sonlu() -> None:
    from research import deflated as DF
    from research import quant_kayma as QK

    idx = pd.bdate_range("2025-01-01", periods=10)
    a = pd.Series([0.01] * 8 + [float("inf"), float("nan")], index=idx)
    b = pd.Series(np.zeros(10), index=idx)
    ft = QK.fark_t(a, b, gun=365)
    assert ft["n"] == 8 and ft["yillik_pp"] == pytest.approx(0.01 * 365 * 100)

    src_qk = (KOK / "research" / "quant_kayma.py").read_text(encoding="utf-8")
    assert 'fark_t(ew["quant_trend"], ew["event_breakout"], gun=gun)' in src_qk
    assert 'if "event_breakout_oos" in ew:' in src_qk

    sm = DF.sharpe_moments(np.array([0.01, 0.02, float("nan"), float("inf"), 0.03, -0.01]))
    assert sm["n"] == 4 and math.isfinite(sm["sr"])
