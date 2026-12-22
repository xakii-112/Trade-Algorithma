"""Tur-168 — bağımsız referans kilitleri.

Tur-158..168'de karalama betikleriyle referansa karşı doğrulanan ama testte YALNIZ öz-tutarlılıkla (ya da hiç) kilitli olmayan
özdeşlikler. Dış ajan turları (Tur-159/161/166) bu modülleri sık değiştiriyor; bir değişiklik formülü sessizce bozarsa
burada referansla çatışır:
  · Clayton/Gumbel kopula yoğunluğu ↔ C(u,v)'nin karışık ikinci türevi (sonlu fark)
  · Hawkes Ozaki O(n) olabilirliği ↔ doğrudan O(n²) toplam
  · Breeden-Litzenberger risk-nötr yoğunluk ↔ BS düz vol zincirinde lognormal yoğunluk (düzgün olmayan strike ızgarası)
  · `paired_brier_t` ↔ `scipy.stats.ttest_rel` (bağımsız) ve statsmodels kümeye dayanıklı OLS (kümelenmiş dal)
  · Avellaneda-Lee: OLS sabitiyle X_son ≈ 0 ve s = −m/σ_eq
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from nihai.ai import advanced_math as AM
from nihai.ai import learning as L
from nihai.ai import options_math as OM
from nihai.ai import quant_math as Q
from nihai.ai import statarb as SA


def _karisik_turev(C, u, v, t, h=1e-5):
    return (C(u + h, v + h, t) - C(u + h, v - h, t) - C(u - h, v + h, t) + C(u - h, v - h, t)) / (4 * h * h)


def _C_clayton(u, v, t):
    return (u ** -t + v ** -t - 1) ** (-1 / t)


def _C_gumbel(u, v, t):
    return math.exp(-(((-math.log(u)) ** t + (-math.log(v)) ** t) ** (1 / t)))


@pytest.mark.parametrize("ad,C,ll,theta", [("clayton", _C_clayton, Q._clayton_loglik, 2.5),
                                           ("clayton", _C_clayton, Q._clayton_loglik, 0.7),
                                           ("gumbel", _C_gumbel, Q._gumbel_loglik, 1.8),
                                           ("gumbel", _C_gumbel, Q._gumbel_loglik, 3.2)])
def test_168_kopula_yogunlugu_sayisal_turevle_ayni(ad, C, ll, theta):
    rng = np.random.default_rng(168)
    for u, v in rng.uniform(0.08, 0.92, (25, 2)):
        analitik = math.exp(ll(theta, np.array([u]), np.array([v])))
        assert analitik == pytest.approx(_karisik_turev(C, u, v, theta), rel=1e-4), (ad, theta, u, v)


def test_168_hawkes_ozaki_olabilirligi_dogrudan_toplamla_ayni():
    rng = np.random.default_rng(7)
    t = np.sort(np.cumsum(rng.exponential(0.8, 300)))
    T = float(t[-1]) + 1.0
    for mu, al, be in ((0.6, 0.7, 1.5), (0.2, 0.05, 0.3), (1.1, 1.8, 2.0)):
        dogrudan = sum(math.log(mu + al * float(np.sum(np.exp(-be * (t[i] - t[:i]))))) for i in range(t.size))
        dogrudan -= mu * T + (al / be) * float(np.sum(1 - np.exp(-be * (T - t))))
        assert -AM._hawkes_neg_loglik(np.array([mu, al, be]), t, T) == pytest.approx(dogrudan, abs=1e-8)


def test_168_risk_notr_yogunluk_lognormal_referans():
    S, r, s, T = 100.0, 0.03, 0.25, 0.5
    K = np.unique(np.concatenate([np.linspace(30, 90, 61), np.linspace(90, 110, 81), np.linspace(110, 260, 76)]))
    C = np.array([OM.bs_price(S, k, T, r, s, "call") for k in K])
    d = OM.risk_neutral_density(K, C, T, r)
    ref = stats.lognorm.pdf(d["strikes"], s * math.sqrt(T), scale=math.exp(math.log(S) + (r - 0.5 * s * s) * T))
    assert float(np.max(np.abs(d["density"] - ref))) < 0.03 * float(ref.max())
    assert d["mass"] == pytest.approx(1.0, abs=1e-3) and d["n_negative"] == 0
    assert d["mean"] == pytest.approx(S * math.exp(r * T), rel=1e-4)        # risk-nötr ortalama = forward


def _ornek(n=400, seed=168):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    pa = rng.uniform(0.25, 0.75, n)
    pb = np.clip(pa + rng.normal(0, 0.06, n), 0.0, 1.0)
    return y, pa, pb


def test_168_paired_brier_t_scipy_ttest_rel_ile_ayni():
    y, pa, pb = _ornek()
    fark, t = L.paired_brier_t(list(zip(pa, y, strict=True)), list(zip(pb, y, strict=True)))
    ba, bb = (pa - y) ** 2, (pb - y) ** 2
    assert t == pytest.approx(float(stats.ttest_rel(ba, bb).statistic), rel=1e-9)
    assert fark == pytest.approx(float(np.mean(ba - bb)), rel=1e-12)


def test_168_paired_brier_t_kumeli_statsmodels_cluster_ile_ayni():
    sm = pytest.importorskip("statsmodels.api")
    y, pa, pb = _ornek()
    kume = np.repeat(np.arange(40), 10)
    _, t = L.paired_brier_t(list(zip(pa, y, strict=True)), list(zip(pb, y, strict=True)), kumeler=kume.tolist())
    d = (pa - y) ** 2 - (pb - y) ** 2
    ref = sm.OLS(d, np.ones_like(d)).fit(cov_type="cluster", cov_kwds={"groups": kume})
    assert t == pytest.approx(float(ref.tvalues[0]), rel=1e-9)


def test_168_avellaneda_lee_s_skoru_eksi_m_bolu_sigma():
    rng = np.random.default_rng(3)
    f = rng.normal(0, 0.01, (300, 2))
    getiri = f @ rng.normal(1, 0.3, (2, 6)) + rng.normal(0, 0.004, (300, 6))
    sonuc = SA.avellaneda_lee_scores(getiri, n_factors=2)
    olculen = [a for a in sonuc["assets"] if a["s_score"] is not None]
    assert olculen
    for a in olculen:
        assert abs(a["x_last"]) < 1e-12                                     # OLS sabiti → kalıntı toplamı 0
        assert a["s_score"] == pytest.approx(-a["m"] / a["sigma_eq"], rel=1e-9, abs=1e-12)
