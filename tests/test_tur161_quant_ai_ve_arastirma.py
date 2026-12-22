"""Tur-161 — 11. nesil kırmızı takım (Paket A: AI, Quant, Opsiyon Mat, Kalibrasyon ve Araştırma) kilitleri.

Tüm testler ağsız/bellek-içi çalışır; canlı diske yazmaz, quant_trend veya ön-kayıt kilitlerine dokunmaz.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest


# =========================================================================== 11K-1 — American Crank-Nicolson
def test_161_11k1_cn_alt_normal_gamma_ve_dugum_cakismasi_monoton():
    from nihai.ai.advanced_math import american_crank_nicolson

    # 1) Alt-normal pozitif r ile gamma=0 alt-taşması ZeroDivisionError atmamalı
    v_sub = american_crank_nicolson(100.0, 100.0, 5e-324, 10.0, 1.0)
    assert v_sub is not None and math.isfinite(v_sub) and v_sub >= 0.0

    # 2) x_k yakınında (1.2e-14) düğüm çakışması ani sıçrama (-0.21) ve monotonluk ihlali üretmez
    p0 = american_crank_nicolson(100.0, 100.0, 0.01, 0.5, 5.0)
    p1 = american_crank_nicolson(100.0 * (1.0 + 1.2e-14), 100.0, 0.01, 0.5, 5.0)
    assert p0 is not None and p1 is not None
    assert p1 <= p0 + 1e-12
    assert abs(p1 - p0) < 1e-6

    q0 = american_crank_nicolson(100.0, 100.0, 0.05, 0.2, 1.0)
    q1 = american_crank_nicolson(100.0 * (1.0 - 2.0e-14), 100.0, 0.05, 0.2, 1.0)
    assert q0 is not None and q1 is not None
    assert q1 >= q0 - 1e-12
    assert abs(q1 - q0) < 1e-6


# =========================================================================== 11K-2 — options_math ZeroDivision & Overflow
def test_161_11k2_options_math_bes_fonksiyon_tasmalarda_cokmez():
    from nihai.ai import options_math as om

    assert om.bs_greeks_extended(100.0, 100.0, 1.0, 0.0, 1e-200) is None
    assert om.risk_neutral_density([80, 90, 100, 110], [22, 14, 8, 3], t=1.0, r=1000.0) is None
    assert om.variance_swap_strike([100, 110, 120], [10, 5, 2], [80, 90, 100], [2, 5, 10],
                                   forward=100.0, t=1.0, r=1000.0) is None
    sm = om.smile_metrics([-0.2, 0.0, 0.2], [50.0, 50.0, 50.0], f=100.0, t=10.0)
    assert sm is None or all(v is None or math.isfinite(v) for v in sm.values())

    ic = om.implied_correlation(1e200, [0.5, 0.5], [1e200, 1e200])
    assert ic is None or (math.isfinite(ic["rho_imp"]) and ic["rho_imp"] == pytest.approx(1.0))
    ic_scaled = om.implied_correlation(1e100, [0.5, 0.5], [1e100, 1e100])
    assert ic_scaled is not None and ic_scaled["rho_imp"] == pytest.approx(1.0)


# =========================================================================== 11K-3 — edge_lab harness NaN / TS split / AUC
def test_161_11k3_edge_lab_harness_nan_ve_zaman_sizintisini_engeller():
    from research.edge_lab import harness as eh

    df_nan = pd.DataFrame({
        "ts": pd.date_range("2024-01-01", periods=100, freq="D"),
        "symbol": ["A"] * 50 + ["B"] * 50,
        "f1": [0.1, 0.9] * 49 + [float("nan"), 0.5],
        "y": [0, 1] * 50,
        "fwd_ret": [0.01, -0.01] * 50,
    })
    assert eh._stage_purged_cv(df_nan, ["f1"], "y", 5, 0.01).passed is False
    gt, gs = eh._stage_dual_gate(df_nan, ["f1"], "y", "fwd_ret", "symbol", 0.5, 0.3, 0.3, 42)
    assert gt.passed is False and gs.passed is False

    df_dup = pd.DataFrame({
        "ts": pd.date_range("2025-01-01", periods=10, freq="D").repeat(4),
        "symbol": ["A", "B", "C", "D"] * 10,
        "y": [0, 1] * 20,
    })
    tr, te = eh._time_split(df_dup, 0.25)
    assert not (set(tr["ts"]) & set(te["ts"]))

    assert eh._auc(np.ones(20), np.linspace(0, 1, 20)) is None
    df_sc = pd.DataFrame({
        "ts": pd.date_range("2024-01-01", periods=200, freq="D"),
        "f1": np.linspace(0, 1, 200),
        "y": [0, 1] * 50 + [1] * 100,
    })
    cv = eh._stage_purged_cv(df_sc, ["f1"], "y", 5, 0.01)
    assert cv.metrics.get("n_folds", 0) < 5


# =========================================================================== 11Y-1 — Küme-t IEEE artığı
def test_161_11y1_kume_t_sabit_kesirli_farkta_sahte_anlamlilik_uretmez():
    from research.calibrate_forecast import _gun_kumeli_t
    from research.shadow_promote import _cluster_t

    keep = np.array([True] * 50 + [False] * 50)
    grps = [f"d{i % 20}" for i in range(100)]
    assert _cluster_t(np.where(keep, 0.3, 0.1), keep, grps) == (0.0, 1.0)
    assert _gun_kumeli_t(np.full(100, -0.01), np.array(grps)) is None


# =========================================================================== 11Y-2 — PBO sabit 0.1 ve NaN callable
def test_161_11y2_pbo_sabit_kolon_ve_nan_callable():
    from research.pbo import cscv_pbo

    M = np.random.default_rng(42).normal(0.001, 0.02, size=(160, 5))
    M1, M2 = M.copy(), M.copy()
    M1[:, 0], M2[:, 0] = 0.5, 0.1
    r1 = cscv_pbo(M1, s=8)
    r2 = cscv_pbo(M2, s=8)
    assert r2["pbo"] == pytest.approx(r1["pbo"])
    assert r2["degradation_slope"] == pytest.approx(r1["degradation_slope"])

    r3 = cscv_pbo(
        M2, s=8,
        metric=lambda col: float("nan") if np.allclose(col, 0.1) else float(col.mean()),
    )
    assert math.isfinite(r3["pbo"])
    assert math.isfinite(r3["degradation_slope"])
    assert r3["pbo"] < 1.0


# =========================================================================== 11Y-3 — risk_geritest ikili doğrulama
def test_161_11y3_risk_geritest_ikili_olmayan_diziyi_reddeder():
    from nihai.ai.risk_geritest import basel_trafik, christoffersen, kupiec_pof

    assert kupiec_pof(np.array([2, 2, 0]), 0.05) is None
    assert christoffersen(np.array([2, 2, 0, 0]), 0.05) is None
    assert christoffersen(np.array([0.5, 0.5, 0.5, 0.5]), 0.05) is None
    assert basel_trafik(np.array([2, 0, 0]), 0.01) is None


# =========================================================================== 11Y-4 — online.py ölçek/sonluluk
def test_161_11y4_online_adwin_ve_digerleri_sonlu_kalir():
    from nihai.ai.online import adwin, hedge_combine, running_base_rate

    r = adwin([-1e308] * 50 + [1e308] * 50)
    assert r is not None and r["drift_detected"] is True
    assert r["final_mean"] is not None and math.isfinite(r["final_mean"])

    assert running_base_rate([0, 1, 1], prior_weight=float("inf")) is None
    assert hedge_combine([[0.9, 0.1], [0.9, 0.1]], [1, 1], eta=float("inf")) is None


# =========================================================================== 11Y-5 — portfolio.py HERC / Bayes Kelly / L-VaR
def test_161_11y5_portfolio_asimetri_ve_tasma_korumasi():
    from nihai.ai.portfolio import bayesian_kelly, herc_weights, liquidity_adjusted_var

    assert herc_weights([[1e-9, 9e-9], [0.0, 1e-9]]) is None
    assert bayesian_kelly(float("nan"), 10) is None
    assert bayesian_kelly(float("inf"), 10) is None
    assert liquidity_adjusted_var(1e308, 0.02, 0.001, 0.0005) is None


# =========================================================================== 11Y-6 — explain.py NaN conformal
def test_161_11y6_explain_nan_conformal_destek_iddia_etmez():
    from nihai.ai.explain import decision_card

    c = decision_card({"symbol": "AAPL", "action": "LONG_BIAS"}, conformal=(float("nan"), float("nan")))
    assert c["card"]["conformal_straddles_half"] is None
    assert "destekli" not in c["text"]


# =========================================================================== 11O-1..4
def test_161_11o1_learning_aralik_disi_ve_nan_wins():
    from nihai.ai.learning import beta_posterior, brier_score, paired_brier_t

    assert brier_score([(1e200, 1)]) is None
    assert paired_brier_t([(1e200, 1)] * 10, [(0.5, 1)] * 10) == (None, None)
    assert beta_posterior(float("nan"), 10) == (0.5, 0.025, 0.975)


def test_161_11o2_fundamentals_temettu_faiz_ve_runway():
    from nihai.ai.fundamentals import earnings_yield, net_cash_runway, shareholder_yield

    sy = shareholder_yield({"geri_alim": 10.0}, market_cap=100.0)
    assert sy["temettu"] is None and sy["temettu_getirisi"] is None
    assert sy["geri_alim_getirisi"] == pytest.approx(0.1)

    ey = earnings_yield({"net_kar": 10.0}, market_cap=100.0, reel_faiz=float("nan"))
    assert ey["risk_primi"] is None and ey["reel_faiz"] is None

    ncr = net_cash_runway({"nakit": 1e6, "uzun_vadeli_borc": 0.0, "faaliyet_nakit": 0.0, "capex": 1e-308})
    assert ncr["ay"] is None and ncr["brut_ay"] is None


def test_161_11o3_microstructure_tasma_ve_pin_unit():
    from nihai.ai.microstructure import amihud_illiquidity, jump_split, pin_from_bars, vwap_deviation

    assert jump_split([1e200, 1e200]) is None
    assert amihud_illiquidity([1e300], [1e-10]) is None
    assert vwap_deviation([100.0] * 4 + [1e308], [100.0] * 4 + [1.0]) is None
    assert pin_from_bars(np.linspace(100, 130, 30) + np.sin(np.arange(30)), [1000.0] * 30, unit="abc") is None


def test_161_11o4_adaptive_option_flow_ve_neural():
    from nihai.ai.adaptive_calibration import venn_abers_merge
    from nihai.ai.neural import evidential_belief
    from nihai.ai.option_flow import bs_gamma_vec, dealer_vanna_charm

    m = venn_abers_merge(1.0, 0.0)
    assert math.isfinite(m) and m == 0.5
    assert bs_gamma_vec(100.0, [100.0], 1.0, float("nan"), [0.2]) is None
    df_huge = pd.DataFrame({"strike": [100.0], "iv": [0.2], "openInterest": [1e308]})
    assert dealer_vanna_charm(df_huge, df_huge, spot=100.0, t=1.0) is None
    assert evidential_belief([[1e308, 1e308]]) is None
