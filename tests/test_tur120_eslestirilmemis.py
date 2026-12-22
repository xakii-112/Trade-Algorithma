"""Tur-120 P16: satır olasılıkları silinmiş bir kolla AUC farkı — Hanley–McNeil SE, eşleştirilmemiş aralık, KURAL-DK hükmü.

Neden: P16'nın TD16 kolu ikinci denemede Colab çalışma zamanı kapanınca yitti; makineyle birlikte B16/D16'nın B kümesindeki
satır olasılıkları da gitti. D16 − TD16 nokta farkı yine TAMDIR (aynı satırlar, aynı etiketler), ama eşleştirilmiş önyükleme
kurulamaz. Kilitlenen: (1) Hanley–McNeil formülü AUC = 0,5'te Mann–Whitney U'nun TAM sıfır-hipotezi varyansına eşit,
(2) önyükleme SE'sine yakın ve ondan dar değil (muhafazakâr), (3) eşleştirilmemiş aralık ilişkili kollarda eşleştirilmişten
GENİŞ, (4) KURAL-DK dört dalı ve sınırları.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from research.tur120_peta import (
    P13_ESIK,
    auc_se_hanley_mcneil,
    auc_sirali,
    damitma_kaynak_hukmu,
    eslestirilmemis_fark,
    eslestirilmis_onyukleme,
)


def _ikili(n: int, tohum: int, ayrim: float = 1.0, ortak: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """İki-normal skor: y ~ Bernoulli(0,32); iki kol ortak bir satır bileşeni paylaşır (ortak > 0 → ilişkili kollar)."""
    rng = np.random.default_rng(tohum)
    y = (rng.random(n) < 0.32).astype(float)
    satir = rng.normal(size=n)
    a = ayrim * y + ortak * satir + rng.normal(size=n)
    b = ayrim * y + ortak * satir + rng.normal(size=n)
    return y, a, b


def _onyukleme_se(y: np.ndarray, p: np.ndarray, tekrar: int = 400, tohum: int = 1) -> float:
    rng = np.random.default_rng(tohum)
    n = len(y)
    return float(np.std([auc_sirali(y[ix], p[ix]) for ix in (rng.integers(0, n, n) for _ in range(tekrar))], ddof=1))


def test_auc_yarimda_mann_whitney_sifir_varyansina_esit():
    for n1, n0 in [(100, 100), (6443, 13557), (7, 31)]:
        tam = math.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0))
        assert auc_se_hanley_mcneil(0.5, n1, n0) == pytest.approx(tam, rel=1e-12)


def test_onyuklemeye_yakin_ve_ondan_dar_degil():
    y, a, _ = _ikili(4000, tohum=7)
    hm = auc_se_hanley_mcneil(auc_sirali(y, a), y.sum(), len(y) - y.sum())
    bs = _onyukleme_se(y, a)
    assert 0.9 * bs <= hm <= 1.35 * bs


def test_ayrim_arttikca_se_kuculur():
    n1, n0 = 6443, 13557
    se = [auc_se_hanley_mcneil(a, n1, n0) for a in (0.55, 0.70, 0.85, 0.95)]
    assert se == sorted(se, reverse=True)


@pytest.mark.parametrize("a,n1,n0", [(1.2, 10, 10), (-0.1, 10, 10), (0.7, 0, 10), (0.7, 10, 0)])
def test_gecersiz_girdi_nan(a, n1, n0):
    assert math.isnan(auc_se_hanley_mcneil(a, n1, n0))


def test_eslestirilmemis_fark_tam_nokta_ve_simetrik_aralik():
    e = eslestirilmemis_fark(0.7707, 0.7650, 6443, 13557)
    assert e["fark"] == pytest.approx(0.0057, abs=1e-12)
    assert e["fark"] - e["alt"] == pytest.approx(e["ust"] - e["fark"], rel=1e-12)
    assert e["se"] == pytest.approx(math.hypot(auc_se_hanley_mcneil(0.7707, 6443, 13557),
                                               auc_se_hanley_mcneil(0.7650, 6443, 13557)), rel=1e-12)
    assert (e["fark"] - e["alt"]) / e["se"] == pytest.approx(1.959964, abs=1e-6)
    assert e["eslestirilmemis"] is True and e["n"] == 20000.0


def test_iliskili_kollarda_eslestirilmemis_aralik_daha_genis():
    y, a, b = _ikili(3000, tohum=11, ortak=2.0)
    n1, n0 = y.sum(), len(y) - y.sum()
    es = eslestirilmis_onyukleme(y, a, b, tekrar=300)
    un = eslestirilmemis_fark(auc_sirali(y, a), auc_sirali(y, b), n1, n0)
    assert un["fark"] == pytest.approx(es["fark"], abs=1e-12)
    assert un["se"] > 1.5 * es["se"]
    assert un["alt"] < es["alt"] and un["ust"] > es["ust"]


@pytest.mark.parametrize("fark,alt,beklenen", [
    (0.0, -0.01, "HAVUZDAN_DEGIL"),
    (P13_ESIK - 1e-9, -0.01, "HAVUZDAN_DEGIL"),
    (-(P13_ESIK - 1e-9), -0.02, "HAVUZDAN_DEGIL"),
    (P13_ESIK, 1e-6, "HAVUZ_KATKI_VERIYOR"),
    (0.02, 0.004, "HAVUZ_KATKI_VERIYOR"),
    (0.006, 0.0, "BELIRSIZ"),
    (0.006, -0.004, "BELIRSIZ"),
    (-P13_ESIK, -0.02, "HAVUZ_GERIDE"),
    (-0.01, 0.002, "HAVUZ_GERIDE"),
])
def test_kural_dk_dallari(fark, alt, beklenen):
    assert damitma_kaynak_hukmu(fark, alt) == beklenen
