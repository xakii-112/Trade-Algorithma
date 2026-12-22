"""Tur-154 — kalibrasyon istatistiklerinin hassasiyeti ve tek kova tanımı.

BULGU-154-1 `expected_calibration_error` ve `murphy_decomposition`, `reliability_bins`in GÖRÜNTÜ için 4 ondalığa yuvarlanmış
            ortalamalarından hesaplanıyordu (ECE ≤ 6,6e-5, "RES ≈ 0" teşhisinde göreli %3 hata) → yuvarlanmamış kova toplamları.
BULGU-154-2 Aynı adı taşıyan üç ECE (`learning`, `forward_harness`, `train_meta`) kova sınırını farklı kuruyordu: `linspace`
            kenarı kayan noktada 0,30000000000000004 → p = 0,3 alt kovaya düşüyordu → tek `learning.kova_indeksi`.
"""
from __future__ import annotations

import numpy as np
import pytest

from nihai.ai import learning as L


def _kesin(p: np.ndarray, y: np.ndarray, nb: int = 10):
    k = np.minimum(nb - 1, np.maximum(0, np.floor(p * nb).astype(int)))
    ece = rel = res = 0.0
    yb = y.mean()
    for b in range(nb):
        m = k == b
        if m.any():
            w = m.mean()
            ece += w * abs(p[m].mean() - y[m].mean())
            rel += w * (p[m].mean() - y[m].mean()) ** 2
            res += w * (y[m].mean() - yb) ** 2
    return ece, rel, res


@pytest.mark.parametrize("tohum", range(6))
def test_154_1_ece_ve_murphy_yuvarlanmamis(tohum):
    rng = np.random.default_rng(tohum)
    n = 3000
    p = rng.uniform(0.3, 0.7, n)
    y = (rng.random(n) < p).astype(int)
    pairs = list(zip(p.tolist(), y.tolist(), strict=True))
    ece, rel, res = _kesin(p, y)
    assert L.expected_calibration_error(pairs) == pytest.approx(ece, abs=1e-12)
    m = L.murphy_decomposition(pairs)
    assert m["reliability"] == pytest.approx(rel, abs=1e-14) and m["resolution"] == pytest.approx(res, abs=1e-14)


def test_154_1_gorunum_kovalari_yuvarli_kalir():
    b = L.reliability_bins([(0.3123456, 1), (0.3398765, 0)])[3]
    assert b == {"lo": 0.3, "hi": 0.4, "n": 2, "p_mean": 0.3261, "y_rate": 0.5}


def test_154_2_uc_ece_sinir_degerinde_ayni():
    from research.forward_harness import _ece as fh_ece
    from research.train_meta import _ece as tm_ece
    p = np.array([0.3] * 50 + [0.25] * 50 + [0.6] * 40 + [0.65] * 60)
    y = np.r_[np.ones(20), np.zeros(30), np.ones(10), np.zeros(40), np.ones(30), np.zeros(10),
              np.ones(20), np.zeros(40)].astype(int)
    a = L.expected_calibration_error(list(zip(p.tolist(), y.tolist(), strict=True)))
    assert fh_ece(y.astype(float), p) == pytest.approx(a, abs=1e-12)
    assert tm_ece(y, p) == pytest.approx(a, abs=1e-12)
    # kurgu eski `linspace` kenarını gerçekten ayırıyor: p=0,3 eski kenarda ALT kovaya düşerdi
    assert np.linspace(0.0, 1.0, 11)[3] > 0.3 and L.kova_indeksi(0.3, 10) == 3


def test_154_2_kova_indeksi_uclar():
    assert L.kova_indeksi(0.0, 10) == 0 and L.kova_indeksi(1.0, 10) == 9 and L.kova_indeksi(0.6, 10) == 6
    assert L.kova_indeksi(-0.1, 10) == 0 and L.kova_indeksi(1.7, 10) == 9
