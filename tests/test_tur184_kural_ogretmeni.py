"""Tur-184 — kural öğretmeni: skorun tanımı (katsayılar, kırpma, eksik değer) ve iki kural."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from research import tur184_kural_ogretmeni as K


def _satir(**kw: float) -> pd.DataFrame:
    temel = {"mevsim_log": 0.0, "rv_oran": 1.0, "rv6_oran": 1.0, "hacim6_oran": 1.0, "rv12_dun_oran": 1.0,
             "fomc_dk": np.nan, "kazanc_gun": 30.0}
    temel.update(kw)
    return pd.DataFrame([temel])


def test_notr_satir_sifir() -> None:
    assert K.kural_skoru(_satir())[0] == pytest.approx(0.0)


@pytest.mark.parametrize(("alan", "deger", "beklenen"), [
    ("mevsim_log", 0.2, 0.2),
    ("rv_oran", math.e, -0.8),
    ("rv6_oran", math.e, 0.5),
    ("hacim6_oran", math.e, 0.3),
    ("rv12_dun_oran", math.e, -0.3),
    ("fomc_dk", 30.0, 0.5),
    ("fomc_dk", 60.0, 0.5),
    ("fomc_dk", 61.0, 0.0),
    ("fomc_dk", -5.0, 0.0),
    ("kazanc_gun", 0.0, -0.2),
    ("kazanc_gun", 1.0, 0.0),
])
def test_terimler(alan: str, deger: float, beklenen: float) -> None:
    assert K.kural_skoru(_satir(**{alan: deger}))[0] == pytest.approx(beklenen)


def test_kirpma_ve_eksik() -> None:
    s = K.kural_skoru(_satir(rv12_dun_oran=8.7e9, rv_oran=np.nan, mevsim_log=np.nan, hacim6_oran=0.0))
    beklenen = -0.3 * math.log(20.0) + 0.3 * math.log(0.05)
    assert s[0] == pytest.approx(beklenen)
    assert np.isfinite(s).all()


@pytest.mark.parametrize(("fark", "alt", "beklenen"), [
    (0.003, 0.0001, "GECTI"), (0.004, 0.0, "KALDI"), (0.0029, 0.001, "KALDI"), (math.nan, 0.0, "OLCULEMEDI")])
def test_kural_t184(fark: float, alt: float, beklenen: str) -> None:
    assert K.t184_hukmu(fark, alt) == beklenen


@pytest.mark.parametrize(("fark", "beklenen"), [
    (-0.0029, "OLABILIR"), (0.01, "OLABILIR"), (-0.003, "OLAMAZ"), (-0.05, "OLAMAZ"), (math.nan, "OLCULEMEDI")])
def test_kural_t184k(fark: float, beklenen: str) -> None:
    assert K.t184k_hukmu(fark) == beklenen
