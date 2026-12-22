"""Tur-120 ağaç taban marjini — sentetik, hızlı testler (gerçek veri yok)."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from research import tur120_agac_taban as A


def test_oof_purge_ve_tek_marjin() -> None:
    n = 500
    zt = np.datetime64("2020-01-01") + np.arange(n).astype("timedelta64[D]")   # günde bir satır, sıralı
    hedef = np.arange(0, n, 3)
    goruldu: list[tuple[np.ndarray, np.ndarray]] = []

    def egit_tahmin(egit: np.ndarray, tah: np.ndarray) -> np.ndarray:
        goruldu.append((egit, tah))
        return tah.astype(float) * 2.0

    m, ayr = A.oof_marjin(zt, hedef, 5, 7, egit_tahmin)
    assert np.array_equal(m, hedef * 2.0)                  # her hedef bir marjin, doğru sırada
    assert sum(a["n_hedef"] for a in ayr) == len(hedef)
    for egit, tah in goruldu:
        t0, t1 = zt[tah].min() - np.timedelta64(7, "D"), zt[tah].max() + np.timedelta64(7, "D")
        assert not ((zt[egit] >= t0) & (zt[egit] <= t1)).any()
        assert len(egit) > 0


def test_ozet_x_formul() -> None:
    X = np.random.default_rng(0).normal(size=(10, 3)).astype(np.float32)
    beklenen = hashlib.sha256(np.ascontiguousarray(X.astype(float)).tobytes()).hexdigest()[:16]
    assert A.ozet_x(X) == beklenen


def test_satir_esle() -> None:
    F = np.random.default_rng(1).normal(size=(20, 4)).astype(np.float32)
    ad = np.arange(2, 18)
    assert list(A.satir_esle(F, ad, F[[9, 3, 15]])) == [9, 3, 15]
    with pytest.raises(ValueError):
        A.satir_esle(F, ad, F[[0]])                         # adaylarda yok
    with pytest.raises(ValueError):
        A.satir_esle(F, ad, F[[5, 5]])                      # tekrarlı hedef
    F2 = F.copy()
    F2[7] = F2[6]
    with pytest.raises(ValueError):
        A.satir_esle(F2, ad, F2[[6]])                       # adaylarda çift → belirsiz
