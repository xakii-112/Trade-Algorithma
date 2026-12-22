"""Tur-185 (Paket A — 13. Nesil Denetim) quant, AI, yerel C ve araştırma davranış kilitleri.

Kapsam: 13K-2, 13Y-11..18, 13O-4..8 (14 bulgu grubu). Ağ YOK, canlı disk/log YOK.
"""
from __future__ import annotations

import inspect
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


# =========================================================================== 13K-2
def test_185_13k2_ftrl_proximal_payda_ve_sigmoid_nan() -> None:
    from nihai.ai.online import FTRLProximal

    f = FTRLProximal(n_features=2, alpha=1e-308, beta=0.0, l1=0.0, l2=0.0)
    f._z = np.array([1.0, 2.0, 0.5])
    f._n = np.array([1.0, 0.0, 1e-10])
    w = f.weights()
    assert np.all(np.isfinite(w))

    assert f._sigmoid(np.array([1.0, 0.0]), np.array([float("nan"), 0.0, 0.0])) == 0.5
    assert f._sigmoid(np.array([1.0, 0.0]), np.array([float("inf"), 0.0, float("-inf")])) == 0.5


# =========================================================================== 13Y-11
def test_185_13y11_neural_capacity_aux_dogrulama() -> None:
    from nihai.ai import neural as N

    if not N.TORCH_AVAILABLE:
        pytest.skip("torch kurulu değil")
    tier = next(iter(N.NEURAL_TIERS))
    m = N.NeuralCapacity(tier, ["f1", "f2"], seed=42)
    X = np.random.default_rng(1).normal(size=(20, 2))
    y = np.array([0, 1] * 10, dtype=float)

    with pytest.raises(ValueError):
        m.fit(X, y, aux={"magnitude": np.ones((20, 2))})
    with pytest.raises(ValueError):
        bad_v = np.zeros(20)
        bad_v[3] = float("nan")
        m.fit(X, y, aux={"magnitude": bad_v})
    with pytest.raises(ValueError):
        m.fit(X, y, aux={"vol": np.ones(10)})


# =========================================================================== 13Y-12
def test_185_13y12_strategy_ve_meta_features_nan_ve_nat(monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.signals import meta_features as MF
    from nihai.signals import strategy as ST

    idx_30 = pd.date_range("2026-12-01 09:30", periods=30, freq="1h")
    df_nan_v = pd.DataFrame(
        {"open": np.full(30, 100.0), "high": np.full(30, 101.0), "low": np.full(30, 99.0),
         "close": np.full(30, 100.0), "volume": np.r_[np.full(29, 1000.0), float("nan")]},
        index=idx_30,
    )
    act, reas = ST.detect_vol_breakout(df_nan_v)
    assert act == ST.SignalAction.WAIT and reas == ["VOLUME_NA"]

    monkeypatch.setattr(ST, "_VIX_LOADED", True, raising=False)
    monkeypatch.setattr(ST, "_VIX_DATES", [date(2026, 12, 1), date(2026, 12, 10)])
    monkeypatch.setattr(ST, "_VIX_CLOSES", [15.0, 20.0])
    assert ST._vix_close_before(pd.NaT) is None
    assert ST._vix_close_before(datetime(2026, 12, 11, 10, 0)) == pytest.approx(20.0)

    df_nat = pd.DataFrame(
        {"open": np.full(30, 100.0), "high": np.full(30, 101.0), "low": np.full(30, 99.0),
         "close": np.linspace(100.0, 103.0, 30), "volume": np.full(30, 1000.0)},
        index=list(idx_30[:-1]) + [pd.NaT],
    )
    sig = ST.Signal(ST.SignalAction.LONG, "AAPL", 103.0, 100.0, 110.0, reasons=["CONFLUENCE_2"], quality_score=0.7, rr_ratio=2.0)
    feats = MF.extract_features(df_nat, sig)
    assert feats["dow"] == 0.0 and feats["hour"] == 0.0
    assert all(math.isfinite(v) for v in feats.values())


# =========================================================================== 13Y-13
def test_185_13y13_learning_olasilik_siniri_ve_bar_keys() -> None:
    from nihai.ai import learning as L

    assert L.brier_skill_score([(1.5, 1), (0.8, 1), (0.2, 0)]) == pytest.approx(
        L.brier_skill_score([(0.8, 1), (0.2, 0)])  # type: ignore[arg-type]
    )
    assert L.brier_skill_score([(0.8, 1), (0.2, 0)], base_rate=1.2) is None

    cal = L.fit_calibrator([(-0.3, 0), (1.4, 1), (0.2, 0), (0.8, 1)], method="platt")
    assert cal is not None and cal["n"] == 2

    src = inspect.getsource(L.update_from_predictions)
    assert "bar_keys.append(ts_i.isoformat())" in src and 'if row[i_bar].strip() else ""' not in src


# =========================================================================== 13Y-14
def test_185_13y14_calibrate_forecast_sonluluk_ve_json() -> None:
    from research import calibrate_forecast as CF

    assert math.isinf(CF._t_esik(1))

    rows = [
        {"hit": "1", "interval": "1h", "horizon_bars": "1", "dir_live": "+", "conf_live": "inf", "price": "100", "fwd_price": "105", "atr_pct": "inf", "bar_close": "100", "symbol": "AAPL"},
        {"hit": "1", "interval": "1h", "horizon_bars": "1", "dir_live": "+", "conf_live": "0.6", "price": "100", "fwd_price": "inf", "atr_pct": "1.0", "bar_close": "100", "symbol": "AAPL"},
        {"hit": "1", "interval": "1h", "horizon_bars": "1", "dir_live": "+", "conf_live": "0.7", "price": "100", "fwd_price": "105", "atr_pct": "1.0", "bar_close": "100", "symbol": "AAPL", "logged_at": "2026-12-10"},
    ]
    assert len(CF.canli_ciftler(rows, "canli", "1h", 1)) == 1
    assert len(CF.bant_satirlari(rows, "1h", 1)) == 1

    yk = CF.yuruyen_kapi([("2026-12-10", 0.7, 1)], isinma_gun=0, min_test_gun=5)
    assert yk["esik"] is None
    json.dumps(yk, allow_nan=False)

    yo = CF._yuruyen_ozeti({"kume": ["2026-12-10"], "sym": ["A"], "icinde": [1.0], "alti": [0.0], "sm": [1.0], "su": [1.0]}, 5)
    assert yo["esik"] is None
    json.dumps(yo, allow_nan=False)

    tb = {"kume": ["2026-12-10"], "sym": ["A"], "sm": [1.0]}
    ad = {"kume": ["2026-12-10"], "sym": ["A"], "sm": [0.9]}
    es = CF._eslestir(tb, ad, 5, [1.0])
    assert es["esik"] is None
    json.dumps(es, allow_nan=False)


# =========================================================================== 13Y-15
def test_185_13y15_mevsim_reindex_ve_year_windows_tz() -> None:
    from research import build_meta_dataset as BMD
    from research import tur183_yeni_bilgi as Y

    rng = np.random.default_rng(7)
    parca = []
    for d_i, g in enumerate(pd.bdate_range("2024-01-02", periods=15)):
        ts = pd.date_range(g + pd.Timedelta(hours=14, minutes=30), periods=30, freq="5min")
        c = np.full(30, float("nan")) if d_i == 3 else 100.0 * np.exp(np.cumsum(rng.normal(0, 0.002, 30)))
        o = np.r_[c[0], c[:-1]]
        parca.append(pd.DataFrame({"o": o, "h": o * 1.001, "l": o * 0.999, "c": c, "v": np.full(30, 500.0)}, index=ts))
    b = pd.concat(parca)
    b["gun"] = b.index.normalize()
    m = Y.mevsim(b, gun_sayisi=5, en_az=3)
    assert len(m) == len(b)

    idx_tz = pd.date_range("2023-06-01", periods=220, freq="B", tz="America/New_York")
    df_tz = pd.DataFrame({"close": np.full(220, 100.0)}, index=idx_tz)
    wins = list(BMD._year_windows(df_tz, warmup_bars=10))
    assert len(wins) >= 1 and wins[0][0] == 2023


# =========================================================================== 13Y-16
def test_185_13y16_venn_abers_ve_options_math() -> None:
    from nihai.ai.adaptive_calibration import VA_METHOD, venn_abers_predict
    from nihai.ai.options_math import forward_variance_curve, smile_metrics

    assert venn_abers_predict({"method": VA_METHOD, "scores": [0.8, 0.2], "counts": [5, 5], "positives": [2, 3]}, [0.5]) == [None]
    assert venn_abers_predict({"method": VA_METHOD, "scores": [0.2, 0.8], "counts": [5, 5], "positives": [2, 6]}, [0.5]) == [None]
    assert venn_abers_predict({"method": VA_METHOD, "scores": [0.2, float("nan")], "counts": [5, 5], "positives": [1, 1]}, [0.5]) == [None]

    sm = smile_metrics(np.array([-0.1, 0.0, 0.1]), np.array([0.2, 0.2, 0.2]), 100.0, 0.25)
    assert sm is not None and math.isfinite(sm["atm_vol"])

    fv = forward_variance_curve([0.1, 0.2], [0.2, float("inf")])
    assert fv is not None and bool(fv["negatif"][0, 0]) is False


# =========================================================================== 13Y-17
def test_185_13y17_quant_math_ve_explain() -> None:
    from nihai.ai import explain as EX
    from nihai.ai import quant_math as QM

    assert QM.vol_yang_zhang([10, 10, 10, 10], [9, 9, 9, 9], [11, 11, 11, 11], [10, 10, 10, 10]) is None
    paths = QM.mc_gbm_paths(100.0, 0.05, 1e200, 10, 5, seed=1)
    assert np.all(np.isfinite(paths))

    assert QM.asym_garch_forecast(
        {"model": "gjr", "omega": -0.1, "alpha": 0.1, "gamma": 0.1, "beta": 0.7,
         "last_sigma2": 0.01, "last_resid2": 0.01, "last_resid": 0.1}
    ) is None
    assert QM.asym_garch_forecast(
        {"model": "egarch", "omega": -0.5, "alpha": 0.1, "gamma": 0.0, "beta": 0.9,
         "last_sigma2": 0.04, "last_z": float("nan")}
    ) is None

    bad_p = np.array([0.0, 0.0, float("nan"), 0.1, 0.8])
    r_arr = np.array([0.01, -0.01, 0.02])
    assert QM._garch_m_neg_loglik(bad_p, r_arr, 0.01) == 1e18
    assert QM._garch_m_neg_loglik_py(bad_p, r_arr, 0.01) == 1e18
    assert QM.marginal_risk_contributions([0.5, 0.5], [[1.0, 0.0], [0.5, 1.0]]) is None

    rng = np.random.default_rng(1)
    X_ro = rng.normal(size=(20, 3))
    X_orig = X_ro.copy()
    X_ro.flags.writeable = False
    y_ro = np.array([0, 1] * 10)
    mdl = SimpleNamespace(predict_proba=lambda a: np.clip(0.5 + 0.2 * a[:, 0], 0.01, 0.99))
    imp = EX.permutation_importance(mdl, X_ro, y_ro, seed=7)
    assert len(imp) == 3 and np.array_equal(X_ro, X_orig)

    if EX.TORCH_AVAILABLE:
        import torch
        import torch.nn as nn

        class _BadMHA(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mha = nn.MultiheadAttention(4, 1, batch_first=True)
                for p in self.parameters():
                    p.requires_grad_(False)

            def forward(self, x):
                return x

        class _HookShapeFail(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mha = nn.MultiheadAttention(4, 1, batch_first=True)

            def forward(self, x):
                q = torch.zeros(1, 3, 4)
                k = torch.zeros(1, 5, 4)
                self.mha(q, k, k, need_weights=True)
                return x

        assert EX.attention_rollout(_HookShapeFail(), [1.0, 2.0, 3.0, 4.0]) is None


# =========================================================================== 13Y-18
def test_185_13y18_mcs_olcek_ve_tur177_tur178_takvim() -> None:
    from nihai.ai.risk_geritest import model_guven_kumesi
    from research import tur177_bilanco_etkisi as T177
    from research import tur178_madde26_kollar as T178

    rng = np.random.default_rng(9)
    L = np.column_stack([rng.uniform(0.0, 1.0, 60), rng.uniform(0.0, 1.0, 60)]) * 1e160
    mcs = model_guven_kumesi(L, ["A", "B"], b=50, tohum=1)
    assert mcs is not None and all(math.isfinite(v) for v in mcs["p"].values())

    assert T177.tepki_gunu(datetime(2026, 4, 2, 16, 5)) == date(2026, 4, 6)
    assert T177.tepki_ozeti(pd.DataFrame()) == {}
    assert T178.sonraki_is_gunu(date(2026, 4, 2)) == date(2026, 4, 6)

    idx = list(pd.bdate_range("2026-01-01", periods=4))
    rets = T178.gunluk_getiriler([100.0, 100.0, 105.0, 0.0, 50.0], idx, "2026-01-01", "2026-01-10")
    assert np.all(np.isfinite(rets))

    base = np.zeros(40)
    assert T178.eslesik_fark(base, base + 1e-3)["t_nw"] is None
    oz = T178.sepet_ozeti(
        {
            "S1": {"K0": {"sharpe": 0.5, "cagr": 0.05, "mdd": -0.1}, "K1": {"sharpe": 0.7, "cagr": 0.06, "mdd": -0.09}},
            "S2": {"K0": {"sharpe": 0.5, "cagr": 0.05, "mdd": -0.1}, "K1": {"sharpe": 0.7, "cagr": 0.06, "mdd": -0.09}},
            "S3": {"K0": {"sharpe": 0.5, "cagr": 0.05, "mdd": -0.1}, "K1": {"sharpe": 0.7, "cagr": 0.06, "mdd": -0.09}},
        }
    )
    assert oz["K1"]["sharpe_fark_t"] is None


# =========================================================================== 13O-4..13O-8
def test_185_13o4_native_garch_subnormal_ve_egarch_eabs() -> None:
    import nihai.native as N

    eps = np.array([0.0, 0.1, -0.1])
    theta = np.array([1e-5, 0.1, 0.8])
    rc = N.garch_nll_grad("garch", eps, theta, 1e-320)
    rp = N.garch_nll_grad_py("garch", eps, theta, 1e-320)
    assert rc is not None and rp is not None
    assert math.isfinite(rc[0]) and np.all(np.isfinite(rc[1]))
    assert np.allclose(rc[1], rp[1], rtol=1e-9, atol=1e-9)

    assert N.garch_nll_grad("egarch", np.array([0.1, -0.1]), np.array([0.0, 0.1, 0.0, 0.8]), 0.01, eabs=float("nan")) is None
    assert N.garch_nll_grad_py("egarch", np.array([0.1, -0.1]), np.array([0.0, 0.1, 0.0, 0.8]), 0.01, eabs=float("nan")) is None


def test_185_13o5_episodic_oserror_ve_k_sifir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nihai.ai import episodic as E

    ep_p = tmp_path / "episodes.jsonl"
    monkeypatch.setattr(E, "EPISODES_FILE", ep_p)
    monkeypatch.setattr(E, "MAX_BYTES", 10)
    monkeypatch.setattr(E, "KEEP_LINES", 1)
    monkeypatch.setattr(E, "_merged_episodes", lambda: [])
    ep_p.write_text('{"id":"1"}\n{"id":"2"}\n', encoding="utf-8")
    monkeypatch.setattr(E, "atomic_write_text", lambda p, txt: (_ for _ in ()).throw(OSError("disk dolu")))
    E._maybe_trim()

    assert E.similar_episodes({"rsi": 50.0}, k=0) == []
    assert E.similar_episodes({"rsi": 50.0}, k=-3) == []


def test_185_13o6_spread_estimate_utc_ve_h_lt_l() -> None:
    from research.spread_estimate import corwin_schultz

    idx = pd.to_datetime(["2026-12-10 10:00", "2026-12-10 10:00", "2026-12-10 10:01", "2026-12-10 10:02"])
    df = pd.DataFrame(
        {"high": [101.0, 99.0, 102.0, 100.0], "low": [100.0, 100.0, 101.0, 100.0]},
        index=idx,
    )
    s = corwin_schultz(df, interval_min=1.0)
    assert np.isnan(s[0]) and np.isnan(s[1]) and math.isfinite(s[2])


def test_185_13o7_tur181_tur182_colab_tur184() -> None:
    from research import tur117_colab as C117
    from research import tur181_27b_tamamla as T181
    from research import tur182_ogretmen as T182
    from research import tur184_kural_ogretmeni as T184

    m = T181._metrik(np.array([1.0, 1.0]), np.array([0.9, 0.9]), 1.0)
    assert math.isnan(m["bss"])

    assert T182.o_hukmu(0.01, float("nan")) == "OLCULEMEDI"
    assert T182.aday_sec({"K": {"kural_o": "DAHA_IYI", "fark_E": None, "auc_D": 0.7}}) == T182.TABAN

    p2d = np.linspace(0.1, 0.9, 10).reshape(10, 1)
    res2d = C117.kapi0(p2d, p2d, 1e-4)
    assert res2d["gecti"] is True and res2d["n"] == 10
    assert C117.kapi0(p2d.ravel()[:-1], p2d.ravel(), 1e-4)["gecti"] is False

    df184 = pd.DataFrame(
        {"mevsim_log": [float("inf"), 0.1], "rv_oran": [1.0, 1.2], "rv6_oran": [1.0, 1.1],
         "hacim6_oran": [1.0, 1.0], "rv12_dun_oran": [1.0, 1.0], "fomc_dk": [30, 0], "kazanc_gun": [0, 1]}
    )
    skor = T184.kural_skoru(df184)
    assert np.all(np.isfinite(skor))


def test_185_13o8_backfill_merge_bozuk_eski_elek(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from research import backfill_iv_history as BF

    p = tmp_path / "TEST.csv"
    p.write_text(
        "date,iv,kaynak\nbad-date,0.25,yf_atm\n2026-12-01,999.0,yf_atm\n2026-12-02,-0.5,yf_atm\n2026-12-03,0.35,yf_atm\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(BF, "_path", lambda s: p)
    df_new = pd.DataFrame({"date": ["2026-12-04"], "iv_current": [0.28]})
    res = BF.backfill_symbol("TEST", merge=True, dry_run=False, df=df_new)
    assert res["satir"] == 2
    out = pd.read_csv(p)
    assert out["date"].tolist() == ["2026-12-03", "2026-12-04"]
