"""Tur-178 — Madde 26'nın tam mekanizması ölçülen quant kuralında (dört kol): betiğin saf fonksiyonları referansa karşı.

Karne (`data/tur178_madde26_kollar_karnesi.json`, W sepeti, 2018-01-02 → 2026-11-30): K0 taban Sharpe 0,663 (Tur-138 ile birebir) ·
K1 canlı giriş engeli 0,668 (NW t = +0,14) · K2 bilanço öncesi kapat 0,619, CAGR −1,5 puan (t = −0,48) · K3 ikisi 0,568 (t = −0,86).
Hiçbiri anlamlı değil; kapatmanın nokta tahmini negatif, MDD faydası ~0,5 puan → canlı davranış (giriş engeli + işaret) korunur.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import tur178_madde26_kollar as T


@pytest.mark.parametrize("g, beklenen", [
    (date(2026, 12, 4), date(2026, 12, 7)),     # Cuma → Pazartesi
    (date(2026, 12, 7), date(2026, 12, 8)),
    (date(2026, 12, 5), date(2026, 12, 7)),     # Cumartesi → Pazartesi
])
def test_178_sonraki_is_gunu(g, beklenen):
    assert T.sonraki_is_gunu(g) == beklenen


def test_178_giris_engeli_canli_paritesi():
    # karar Cuma 12-04 → dolum Pazartesi 12-07; bilanço 12-09 (2 gün) engeller, 12-10 (3 gün) engellemez, geçmiş engellemez
    assert T.giris_engelli_mi(date(2026, 12, 4), [date(2026, 12, 9)]) is True
    assert T.giris_engelli_mi(date(2026, 12, 4), [date(2026, 12, 10)]) is False
    assert T.giris_engelli_mi(date(2026, 12, 4), [date(2026, 12, 6)]) is False
    assert T.giris_engelli_mi(date(2026, 12, 4), [date(2026, 12, 7)]) is True          # bilanço dolum günü (0 gün)
    assert T.giris_engelli_mi(date(2026, 12, 4), []) is False


def test_178_gunluk_getiriler_olcu_egri_ile_ayni_pencere():
    from research.tur138_hayatta_kalan import _olcu_egri
    idx = list(pd.bdate_range("2017-06-01", "2019-06-30"))
    rng = np.random.default_rng(178)
    e = [1e6] + list(1e6 * np.cumprod(1 + rng.normal(0.0004, 0.01, len(idx)))) + [0.0]
    r = T.gunluk_getiriler(e, idx, "2018-01-02", "2026-11-30")
    sh = float(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert sh == pytest.approx(_olcu_egri(e, idx)["sharpe"], abs=1e-4)


def test_178_newey_west_statsmodels_referansi():
    import statsmodels.api as sm
    rng = np.random.default_rng(1780)
    a = rng.normal(0.0005, 0.01, 600)
    b = a + np.convolve(rng.normal(0.0001, 0.004, 604), np.ones(5) / 5, "valid")      # otokorelasyonlu fark
    o = T.eslesik_fark(a, b, gecikme=5)
    m = sm.OLS(b - a, np.ones(600)).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False})
    assert o["t_nw"] == pytest.approx(float(m.tvalues[0]), rel=1e-9)
    assert o["ort_gunluk"] == pytest.approx(float((b - a).mean())) and o["yillik"] == pytest.approx(o["ort_gunluk"] * 252)
    assert T.eslesik_fark(a, b[:-1])["t_nw"] is None and T.eslesik_fark(a[:10], b[:10])["t_nw"] is None


def test_178_karne_tutarli():
    p = Path(__file__).resolve().parents[1] / "data" / "tur178_madde26_kollar_karnesi.json"
    k = json.loads(p.read_text(encoding="utf-8"))
    assert k["K0"]["islem"] == 1845 and k["K0"]["sharpe"] == pytest.approx(0.6629)          # Tur-138 W paritesi
    assert k["K1"]["olay_kapat"] == 0 and k["K2"]["engel"] == 0 and k["K3"]["engel"] > 0 and k["K3"]["olay_kapat"] > 0
    for kol in ("K1", "K2", "K3"):
        assert abs(k[kol]["fark_K0"]["t_nw"]) < 1.96                                       # hiçbiri anlamlı değil
    assert k["K2"]["cagr"] < k["K0"]["cagr"]
