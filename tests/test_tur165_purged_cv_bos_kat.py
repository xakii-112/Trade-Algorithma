"""Tur-165 — purged K-fold ve CPCV'de boş kat.

BULGU-165-1: `purged_folds` n < k iken BOŞ test katları (n=10, k=20 → 10/20), embargo/purge kümeyi aşınca BOŞ eğitim katları
(n=12, k=6, embargo=10 → 6/6) sessizce üretiyordu; `cpcv_splits` de boş eğitimli bölmeler döndürüyordu (15/15). Artık
`purged_folds` ValueError (negatif embargo ile aynı sözleşme), `cpcv_splits` None (geçersiz kısıt sözleşmesi) döner.
Olağan girdide katlar eski gövdeyle BİREBİR aynıdır.
"""
from __future__ import annotations

import numpy as np
import pytest

from nihai.ai.ml_hygiene import cpcv_splits
from research.purged_cv import purged_folds


def _eski(n, k, embargo, purge=None):
    """Tur-165 öncesi gövde (referans)."""
    left_purge = embargo if purge is None else max(int(purge), 0)
    bounds = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        lo, hi = bounds[i], bounds[i + 1]
        left = np.arange(0, max(lo - left_purge, 0))
        right = np.arange(min(hi + (left_purge + embargo if purge is not None else embargo), n), n)
        yield np.concatenate([left, right]), np.arange(lo, hi)


@pytest.mark.parametrize("n,k,emb,purge", [(500, 5, 3, None), (1000, 10, 0, 7), (37, 4, 2, 5), (6, 3, 0, None)])
def test_165_1_olagan_girdide_katlar_birebir(n, k, emb, purge):
    yeni = list(purged_folds(n, k, emb, purge=purge))
    eski = list(_eski(n, k, emb, purge))
    assert len(yeni) == len(eski) == k
    for (a, b), (c, d) in zip(yeni, eski, strict=True):
        assert np.array_equal(a, c) and np.array_equal(b, d)


def test_165_1_gozlemden_fazla_kat_reddedilir():
    with pytest.raises(ValueError, match="test satırı"):
        list(purged_folds(10, 20, 0))


def test_165_1_egitimi_bosaltan_embargo_reddedilir():
    with pytest.raises(ValueError, match="boşaltıyor"):
        list(purged_folds(12, 6, 10))
    with pytest.raises(ValueError, match="boşaltıyor"):
        list(purged_folds(12, 3, 0, purge=8))


def test_165_1_cpcv_bos_egitimde_none():
    assert cpcv_splits(12, 6, 2, embargo=10) is None
    b = cpcv_splits(600, 6, 2, embargo=5)
    assert b is not None and len(b) == 15 and all(tr.size > 0 for tr, _, _ in b)
