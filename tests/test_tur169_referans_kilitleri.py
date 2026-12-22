"""Tur-169 — kalibre aralık ve gün-kümeli kapı için bağımsız referans kilitleri.

`research.calibrate_forecast` canlı panodaki "Olasılık (kal.)" ve ~%80 fiyat aralığının yayın kapısıdır (Tur-83..85).
İki çekirdeği öz-tutarlılık yerine BAĞIMSIZ referansla kilitlenir:
  · `_gun_kumeli_t` ↔ statsmodels OLS `cov_type="cluster"` (CR0 + G/(G−1); k=1'de (n−1)/(n−k) çarpanı 1)
  · `_aralik_skoru` ↔ Gneiting-Raftery (2007) özdeşliği: merkezi (1−α) aralığın skoru, alt/üst kuantillerin
    pinball (kuantil) kayıplarının (2/α) katı toplamıdır: IS = (2/α)·[QS_{α/2}(l,y) + QS_{1−α/2}(u,y)],
    QS_τ(q,y) = (1{y<q} − τ)(q − y).
Ayrıca `prob_sizing` dejenere aralık sözleşmesi docstring'le hizalandı (eşik p_lo).
"""
from __future__ import annotations

import numpy as np
import pytest

from nihai.risk.prob_sizing import prob_to_size_mult
from research import calibrate_forecast as CF


def test_169_gun_kumeli_t_statsmodels_cluster_ile_ayni():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(169)
    kume = np.repeat(np.arange(25), rng.integers(3, 40, 25))          # dengesiz gün boyları
    fark = rng.normal(-0.01, 0.2, kume.size) + 0.05 * rng.normal(size=25)[kume]
    t = CF._gun_kumeli_t(fark, kume)
    ref = sm.OLS(fark, np.ones_like(fark)).fit(cov_type="cluster", cov_kwds={"groups": kume})
    assert t == pytest.approx(float(ref.tvalues[0]), rel=1e-9)


def _pinball(q, y, tau):
    return ((y < q).astype(float) - tau) * (q - y)


def test_169_aralik_skoru_pinball_ozdesligi():
    rng = np.random.default_rng(7)
    y = rng.normal(0, 1, 2000)
    lo = rng.normal(-1.2, 0.3, 2000)
    hi = lo + rng.uniform(0.2, 3.0, 2000)
    alfa = 2.0 * CF.BANT_KUANTIL[0]
    ref = (2.0 / alfa) * (_pinball(lo, y, alfa / 2) + _pinball(hi, y, 1 - alfa / 2))
    assert np.allclose(CF._aralik_skoru(lo, hi, y), ref, rtol=1e-12, atol=1e-12)


def test_169_aralik_skoru_kapsam_ve_ceza():
    alfa = 2.0 * CF.BANT_KUANTIL[0]
    assert CF._aralik_skoru(-1.0, 1.0, 0.3) == pytest.approx(2.0)                    # içeride: yalnız genişlik
    assert CF._aralik_skoru(-1.0, 1.0, 1.5) == pytest.approx(2.0 + (2.0 / alfa) * 0.5)
    assert CF._aralik_skoru(-1.0, 1.0, -2.0) == pytest.approx(2.0 + (2.0 / alfa) * 1.0)


@pytest.mark.parametrize("p,beklenen", [(0.5, 0.3), (0.6, 0.3), (0.61, 1.0), (0.3, 0.3)])
def test_169_prob_sizing_dejenere_esik_p_lo(p, beklenen):
    assert prob_to_size_mult(p, p_lo=0.6, p_hi=0.45, floor=0.3, cap=1.0) == beklenen


def test_169_prob_sizing_docstring_davranisi_soyler():
    doc = prob_to_size_mult.__doc__ or ""
    assert "eşik p_LO" in doc and "prob >= p_hi → cap, aksi → floor" not in doc
