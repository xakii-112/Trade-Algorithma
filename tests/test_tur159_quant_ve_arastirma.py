"""Tur-159 — 10. nesil kırmızı takım (Paket A: Quant, Opsiyon, Portföy, Backtest, Nöral ve Araştırma) kilitleri.

Tüm testler geçici dizinde çalışır; canlı data/ ve logs/ klasörlerine dokunmaz.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest


# =========================================================================== 10K-4 — ileri_kripto_yaris NaN & iflas CAGR
def test_159_10k4_ileri_kripto_nan_bootstrap_ve_iflas_cagr():
    from research import ileri_kripto_yaris as iky

    rng = np.random.default_rng(0)
    r_ma = rng.normal(-0.005, 0.02, 200)
    r_eb = np.zeros(200)
    res = iky.sharpe_farki(r_ma, r_eb, blok=5, n=500, seed=0)
    assert math.isnan(res["fark"]) and math.isnan(res["p_le0"])

    tarihler = pd.date_range("2026-09-26", periods=200, freq="D")
    rows = []
    for i, t in enumerate(tarihler):
        rows.append({"tarih": t, "coin": "BTC-USD", "strateji": "ma10_50", "getiri": float(r_ma[i])})
        rows.append({"tarih": t, "coin": "BTC-USD", "strateji": "event_breakout", "getiri": 0.0})
        rows.append({"tarih": t, "coin": "BTC-USD", "strateji": "al_tut", "getiri": float(rng.normal(0.001, 0.02))})
        rows.append({"tarih": t, "coin": "BTC-USD", "strateji": "ma10_50_g1", "getiri": 0.0})
    rep = iky.rapor(pd.DataFrame(rows), pd.Timestamp("2029-09-26"))
    assert "KARAR H1: ölçülemedi" in rep
    assert "ma10_50 KAZANDI" not in rep

    # İflas (<= 0 özkaynak) → CAGR -100.0%, nan% YOK
    rows_b = [dict(r, getiri=-1.5 if r["strateji"] == "ma10_50" else r["getiri"]) for r in rows]
    rep_b = iky.rapor(pd.DataFrame(rows_b), pd.Timestamp("2029-09-26"))
    assert "-100.0%" in rep_b and "nan%" not in rep_b


# =========================================================================== 10K-5 — CN PDE V_perp üst sınır & monotonluk & Heston/LSMC
def test_159_10k5_american_cn_vperp_monotonluk_ve_uc_durum():
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm

    def v_perp(s: float, k: float, r: float, sig: float) -> float:
        g = 2.0 * r / (sig * sig)
        ss = k * g / (1.0 + g)
        return k - s if s <= ss else (k - ss) * (s / ss) ** (-g)

    for r in (0.01, 0.2, 0.5, 2.0):
        for sig in (0.05, 0.1, 0.2, 0.5):
            for T in (0.25, 1.0, 5.0, 20.0):
                for s in (70.0, 100.0, 130.0):
                    p = am.american_crank_nicolson(s, 100.0, r, sig, T)
                    assert p is not None and math.isfinite(p)
                    assert p <= v_perp(s, 100.0, r, sig) * (1.0 + 1e-6) + 1e-9
                    bs = qm.bs_price(s, 100.0, T, r, sig, "p")
                    assert bs is None or p >= bs - 1e-9

    # T ve sigma monotonluğu
    t_vals = [am.american_crank_nicolson(100.0, 100.0, 2.0, 0.1, T) for T in (0.25, 0.5, 1.0, 2.0, 5.0, 20.0)]
    assert all(t_vals[i] is not None and t_vals[i + 1] is not None and t_vals[i] <= t_vals[i + 1] + 1e-6 for i in range(5))
    s_vals = [am.american_crank_nicolson(100.0, 100.0, 2.0, sig, 5.0) for sig in (0.05, 0.1, 0.2, 0.5)]
    assert all(s_vals[i] is not None and s_vals[i + 1] is not None and s_vals[i] <= s_vals[i + 1] + 1e-6 for i in range(3))

    # r*T = 800 uç durumu, Heston s2=0 limiti, LSMC OverflowError
    p_ext = am.american_crank_nicolson(100.0, 100.0, 8.0, 0.2, 100.0)
    assert p_ext is not None and p_ext <= v_perp(100.0, 100.0, 8.0, 0.2) * (1.0 + 1e-6) + 1e-9

    cf = am.heston_charfn(1.0, {"kappa": 1e-11, "theta": 0.04, "sigma": 1e-200, "rho": -0.5, "v0": 0.04}, 100.0, 0.03, 1.0)
    assert cmath_isfinite(cf)
    paths = np.array([[100.0, 95.0], [100.0, 105.0], [100.0, 90.0]])
    assert am.longstaff_schwartz_lsmc(paths, k=100.0, r=-1000.0, dt=1.0) is None


def cmath_isfinite(z: complex) -> bool:
    return math.isfinite(z.real) and math.isfinite(z.imag)


# =========================================================================== 10K-6 — monte_carlo_paths numpy/Series & bool
def test_159_10k6_monte_carlo_paths_dizi_tip_ve_bool():
    from nihai.execution.backtest import monte_carlo_paths

    r_np = monte_carlo_paths(np.array([10.0, -5.0, 8.0], dtype=np.float32), initial_equity=10_000.0, n_iters=50, seed=1)
    r_pd = monte_carlo_paths(pd.Series([10, -5, 8], dtype=np.int64), initial_equity=10_000.0, n_iters=50, seed=1)
    assert r_np["final_equity_p50"] == pytest.approx(10_013.0)
    assert r_pd["final_equity_p50"] == pytest.approx(10_013.0)
    assert monte_carlo_paths([True, False, True], initial_equity=10_000.0, n_iters=50, seed=1) == {}


# =========================================================================== 10K-7 — neural _auc_np / _ece_np NaN
def test_159_10k7_neural_nan_auc_ve_ece():
    from nihai.ai import neural

    auc = neural._auc_np(np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.8, 0.2, float("nan"), float("nan")]))
    assert auc == pytest.approx(0.0)
    assert neural._ece_np(np.array([0.0, 1.0]), np.array([1.5, 0.5])) is None
    assert neural._ece_np(np.array([2.0, 1.0]), np.array([0.5, 0.5])) is None
    m = neural.evaluation_metrics([0, 1, 0, 1], [0.8, 0.2, float("nan"), float("nan")])
    assert m["n"] == 2 and m["auc"] == pytest.approx(0.0) and math.isfinite(m["brier"])


# =========================================================================== 10Y-6 & 10Y-7 — portfolio MDP, simplex infeasible, BL
def test_159_10y6_10y7_portfolio_mdp_kisit_ve_bl():
    from nihai.ai import portfolio as pf

    # 2-varlık eşit vol negatif korelasyon (budget=0)
    cov2 = np.array([[0.04, -0.036], [-0.036, 0.04]])
    w2 = pf.max_diversification_weights(cov2, bounds=(np.full(2, -1.0), np.full(2, 1.0)), budget=0.0)
    assert w2 is not None and pf.diversification_ratio(w2, cov2) > 1.02

    # 4-varlık blok negatif korelasyon (budget=0)
    kor4 = np.array([
        [1.0, 0.9, -0.8, -0.8],
        [0.9, 1.0, -0.8, -0.8],
        [-0.8, -0.8, 1.0, 0.9],
        [-0.8, -0.8, 0.9, 1.0],
    ])
    cov4 = 0.04 * kor4
    w4 = pf.max_diversification_weights(cov4, bounds=(np.full(4, -1.0), np.full(4, 1.0)), budget=0.0)
    assert w4 is not None and pf.diversification_ratio(w4, cov4) > 2.0

    # Kısa satışlı pozitif bütçe (lo < 0) → |w|·σ ile DR maksimizasyonu
    cov_p = np.array([[0.04, 0.038], [0.038, 0.04]])
    wp = pf.max_diversification_weights(cov_p, bounds=(np.full(2, -1.0), np.full(2, 2.0)), budget=1.0)
    assert wp is not None and pf.diversification_ratio(wp, cov_p) > 1.8

    # Infeasible bütçe → optimize ediciler None döner
    assert pf.min_variance_weights(cov2, bounds=(np.full(2, 0.6), np.full(2, 1.0)), budget=1.0) is None
    assert pf.max_sharpe_weights([0.1, 0.1], cov2, bounds=(np.full(2, 0.6), np.full(2, 1.0)), budget=1.0) is None
    assert pf.max_diversification_weights(cov2, bounds=(np.full(2, 0.1), np.full(2, 1.0)), budget=0.0) is None
    assert pf.erc_weights(cov2, bounds=(np.full(2, 0.6), np.full(2, 1.0)), budget=1.0) is None

    # 10Y-7: küçük günlük ölçekli asimetrik kovaryansı Black-Litterman reddeder; simetrik olanı kabul eder
    bad_cov = np.array([[1e-10, 0.0], [1e-13, 1e-10]])
    good_cov = np.array([[1e-10, 0.0], [0.0, 1e-10]])
    assert pf.black_litterman(bad_cov, [0.5, 0.5]) is None
    assert pf.black_litterman(good_cov, [0.5, 0.5]) is not None


# =========================================================================== 10Y-8 — quant_portfoy TZ-aware
def test_159_10y8_quant_portfoy_tz_aware_ve_karisik_tz():
    from nihai.signals import quant_portfoy as qp

    idx_u = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
    idx_e = idx_u.tz_convert("America/New_York")
    a = pd.DataFrame({"open": 100.0, "close": np.linspace(100, 110, 30)}, index=idx_u)
    b = pd.DataFrame({"open": 200.0, "close": np.linspace(200, 220, 30)}, index=idx_u)
    c = pd.DataFrame({"open": 150.0, "close": np.linspace(150, 160, 30)}, index=idx_e)

    idx1, sem1, _, _ = qp.panel_kur({"A": a, "B": b}, son="2024-01-20")
    assert sem1 == ["A", "B"] and len(idx1) == 19 and idx1.tz is None
    idx2, sem2, _, _ = qp.panel_kur({"A": a, "C": c})
    assert sem2 == ["A", "C"] and len(idx2) == 30 and idx2.tz is None
    res = qp.kos({"A": a, "B": b}, bas="2024-01-10", son="2024-01-25")
    assert "r" in res and res["r"].index.tz is None


# =========================================================================== 10Y-9 — tur117_colab Platt ±inf
def test_159_10y9_tur117_platt_ogren_inf_eliyor():
    from research.tur117_colab import platt_ogren

    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    r_temiz = platt_ogren(p, y)
    r_kirli = platt_ogren(np.r_[p, np.inf, -np.inf], np.r_[y, 0.0, 1.0])
    assert r_kirli == r_temiz and r_kirli["a"] > 0.0


# =========================================================================== 10Y-10 & 10O-10 — sabit seri & tur138
def test_159_10y10_10o10_goreli_sifir_varyans_ve_tur138(monkeypatch, tmp_path):
    from nihai.ai.econophysics import lppls_fit
    from nihai.ai.regime_hmm import gaussian_hmm_fit
    from research import deflated, train_neural
    from research import tur138_hayatta_kalan as t138

    assert deflated.sharpe_moments(np.full(20, 0.01))["sr"] == 0.0
    lo, hi = deflated.wilson_ci(5, 10, z=-1.96)
    assert math.isnan(lo) and math.isnan(hi)
    rng = np.random.default_rng(42)
    spa = deflated.hansen_spa(np.column_stack([np.full(60, 0.01), rng.normal(0.0, 0.01, 60)]), n_boot=200, seed=42)
    assert spa is not None and spa["en_iyi"] == 1

    assert train_neural.dsr_report(np.full(20, 0.01).tolist(), n_trials=10)["sharpe"] is None
    ex = train_neural.excess_pseudo_returns(np.array([0.8, float("nan")]), np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    assert ex.size == 1

    assert gaussian_hmm_fit(np.full(30, 0.1), n_states=2) is None
    assert lppls_fit(np.full(30, 0.1), n_starts=2) is None

    # tur138
    sonuc = tmp_path / "sonuc.jsonl"
    karne = tmp_path / "karne.json"
    rows = [
        {"ad": "W", "sharpe": None, "cagr": -1.0, "mdd": 1.0, "iflas": True},
        {"ad": "R01", "sharpe": None, "cagr": -1.0, "mdd": 1.0, "iflas": True},
        {"ad": "R02", "sharpe": 0.4, "cagr": 0.05, "mdd": 0.2},
    ]
    sonuc.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(t138, "SONUC", sonuc)
    monkeypatch.setattr(t138, "KARNE", karne)
    monkeypatch.setattr(t138, "kapsama", lambda: {"U": 500, "uygun": [], "verisiz": [], "kisa": []})
    idx = pd.date_range("2018-01-02", periods=3, freq="B")
    spy_df = pd.DataFrame({"close": [100.0, 50.0, 50.5, 51.0]}, index=pd.date_range("2018-01-01", periods=4, freq="B"))
    ief_df = pd.DataFrame({"close": [100.0, 100.0, 100.0, 100.0]}, index=spy_df.index)
    monkeypatch.setattr(t138, "yukle", lambda s: spy_df if s == "SPY" else ief_df)
    res_t138 = t138.rapor()
    assert res_t138["hukum"] == "ölçülemedi" and res_t138["R"]["eksik"] == 1
    assert res_t138["pasif"]["SPY"]["mdd"] >= 0.49
    _ = idx


# =========================================================================== 10Y-11 — purged_cv tek-sınıflı test bölmesi
def test_159_10y11_purged_cv_tek_sinif_none():
    from research import purged_cv as pcv

    rng = np.random.default_rng(7)
    n = 180
    X = rng.normal(size=(n, 3))
    y = np.r_[np.zeros(60), rng.integers(0, 2, n - 60)].astype(float)
    pnl = np.where(y == 1.0, 10.0, -5.0)
    res = pcv.cpcv_degerlendir("logistic", X, y, pnl, n=n, n_groups=6, n_test=1, embargo=2, purge=2, l2=1.0, thr=0.5)
    assert res is not None and any(a is None for a in res["split_aucs"])


# =========================================================================== 10Y-12 — online FTRL & adwin
def test_159_10y12_online_ftrl_ve_adwin_tasmasiz():
    from nihai.ai import online as onl

    res = onl.ftrl_prequential(np.r_[np.full((1, 2), 1e160), np.ones((5, 2))], [1, 0, 1, 0, 1, 0])
    assert res is not None and np.all(np.isfinite(res["weights"])) and np.any(res["weights"][:2] != 0.0)

    ad = onl.adwin(np.r_[np.zeros(50), np.full(50, 1e160)])
    assert ad["drift_detected"] is True and ad["n_drifts"] >= 1


# =========================================================================== 10O-7 — ECE / Murphy parite
def test_159_10o7_ece_murphy_parite():
    from nihai.ai import learning as lrn
    from research import forward_harness as fh
    from research import train_meta as tm

    assert fh._ece([0, 1], [0.2, 0.8]) == pytest.approx(lrn.expected_calibration_error([(0.2, 0), (0.8, 1)]))
    assert lrn.expected_calibration_error([(0.5, 1), (1.5, float("nan"))]) is None
    assert math.isnan(fh._ece([1.0, float("nan")], [0.5, 1.5]))
    assert math.isnan(tm._ece([1.0, float("nan")], [0.5, 1.5]))

    assert lrn.expected_calibration_error([(0.5, 2.0), (0.2, 0), (0.8, 1)]) == pytest.approx(0.2)
    assert fh._ece([2.0, 0.0, 1.0], [0.5, 0.2, 0.8]) == pytest.approx(0.2)
    assert tm._ece([2.0, 0.0, 1.0], [0.5, 0.2, 0.8]) == pytest.approx(0.2)

    assert lrn.murphy_decomposition([(1.5, 1), (0.2, 0)]) is None
    assert lrn.reliability_bins([(1.5, 1), (0.2, 0)])[-1]["n"] == 0


# =========================================================================== 10O-8 — options_math istisnasız + sıfır fwd_var
def test_159_10o8_options_math_istisnasiz_ve_fwd_var_sifir():
    from nihai.ai import options_math as om

    assert om.bs_no_arb_bounds(100.0, 100.0, 1.0, -1000.0) is None
    assert om.bs_greeks_extended(100.0, 100.0, 1.0, -1000.0, 0.2) is None
    assert om.put_call_parity(10.0, 10.0, 100.0, 100.0, 1.0, -1000.0) is None
    assert om.sabr_lognormal_vol(1e-200, 1e-200, 1.0, 0.2, 0.0, 0.0, 0.5) is None
    vts = om.vol_term_structure([0.25, 1.0], [0.5, 0.25])
    assert vts is not None and vts["forward_vols"][0] == 0.0


# =========================================================================== 10O-9 — ml_hygiene NaN + kesin chi2
def test_159_10o9_ml_hygiene_nan_ve_kesin_chi2():
    from scipy.stats import chi2

    from nihai.ai import ml_hygiene as mh

    assert mh.triple_barrier_labels(np.linspace(100, 110, 50), upper=float("nan"), lower=0.02, vertical=5) is None
    assert mh.oof_target_encode(["A", "B"] * 5, np.tile([0.0, 1.0], 5), n_folds=2, smoothing=float("nan")) is None
    X1 = np.arange(30, dtype=float).reshape(-1, 1)
    r96 = mh.mahalanobis_ood(X1, X1[:5], alpha=0.96)
    assert r96 is not None and r96["threshold"] > 0.0 and r96["threshold"] == pytest.approx(float(chi2.ppf(0.04, 1)), rel=1e-12)
    r001 = mh.mahalanobis_ood(X1, X1[:5], alpha=0.001)
    assert r001 is not None and r001["threshold"] == pytest.approx(float(chi2.ppf(0.999, 1)), rel=1e-12)


# =========================================================================== 10D-3 — Almgren-Chriss & Corwin-Schultz taşmasız
def test_159_10d3_almgren_chriss_ve_corwin_schultz_tasmasiz():
    from nihai.ai import microstructure as ms
    from nihai.ai import quant_math as qm

    ac = qm.almgren_chriss_cost(q=1e-10, sigma=1e160, eta=1e-10, gamma_risk=1e-280, t=1.0, n=5)
    assert ac is not None and np.all(np.isfinite(ac["trajectory"])) and ac["kappa"] is not None
    ac_uf = qm.almgren_chriss_cost(q=100.0, sigma=1e-170, eta=1e-40, gamma_risk=1e300, t=1.0, n=5)
    assert ac_uf is not None and ac_uf["kappa"] is not None

    cs = ms.corwin_schultz_spread(np.full(10, 1.797e308), np.full(10, 1.0))
    assert cs is not None and cs["spread"] == pytest.approx(2.0)
