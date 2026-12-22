"""Tur-177 — Madde 26 bilanço kuralının ölçülen quant kuralı üzerindeki etkisi: ölçüm betiğinin saf fonksiyonları referansa karşı.

Ölçüm (`research/tur177_bilanco_etkisi.py`, karne `data/tur177_bilanco_etkisi_karnesi.json`): W sepeti 1.845 quant işlemi; canlı
`event_guard`'ın engelleyeceği 72 giriş diğerlerinden ayırt edilemiyor (R t = −0,26); bilanço tepki günü ortalama getirisi diğer
günlerden farklı değil (t = −0,74) ama std 3,3×, %5 sol kuyruk −%8,7 ↔ −%2,4. "Bilançodan geçen" işlemlerin yüksek R'si süre
artefaktı (uzun tutulan kazananlar bilanço tarihine daha çok denk gelir).
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import tur177_bilanco_etkisi as T


@pytest.mark.parametrize("zaman, beklenen", [
    (datetime(2026, 12, 4, 16, 5), date(2026, 12, 7)),     # Cuma AMC → Pazartesi
    (datetime(2026, 12, 3, 16, 0), date(2026, 12, 4)),     # Perşembe AMC → Cuma
    (datetime(2026, 12, 3, 7, 30), date(2026, 12, 3)),     # BMO → aynı gün
    (datetime(2026, 12, 3, 11, 59), date(2026, 12, 3)),
    (datetime(2026, 12, 3, 12, 0), date(2026, 12, 4)),
])
def test_177_tepki_gunu(zaman, beklenen):
    assert T.tepki_gunu(zaman) == beklenen


def _islem(sym, dolum, cikis, yon="LONG"):
    return {"symbol": sym, "dolum": dolum, "cikis": cikis, "yon": yon, "pnl": 0.0, "r": 0.0, "getiri": 0.0}


def test_177_siniflandirma():
    tar = {"AAA": [datetime(2020, 1, 1, 16, 0), datetime(2026, 12, 9, 16, 0)], "BBB": [datetime(2026, 12, 1, 7, 0)]}
    isl = pd.DataFrame([
        _islem("AAA", date(2026, 12, 7), date(2026, 12, 20)),   # bilanço 2 gün sonra → engelli; tepki 12-10 ∈ (12-07, 12-20]
        _islem("AAA", date(2026, 12, 6), date(2026, 12, 9)),    # 3 gün → engelli değil; tepki 12-10 > çıkış → geçmez
        _islem("AAA", date(2026, 12, 10), date(2026, 12, 15)),  # tepki günü = dolum → geçmez (dolum < tepki şartı)
        _islem("BBB", date(2026, 11, 2), date(2026, 11, 20)),   # BBB listesi 12-01'de başlıyor → kapsam dışı
        _islem("CCC", date(2026, 11, 2), date(2026, 11, 20)),   # listesi yok → kapsam dışı
    ])
    df = T.siniflandir(isl, tar)
    assert df["engelli_giris"].tolist() == [True, False, False, False, False]
    assert df["bilancodan_gecen"].tolist() == [True, False, False, False, False]
    assert df["bilanco_kapsami"].tolist() == [True, True, True, False, False]


def test_177_welch_t_referans():
    from scipy import stats
    rng = np.random.default_rng(177)
    a, b = pd.Series(rng.normal(0.1, 1.0, 40)), pd.Series(rng.normal(0.0, 2.0, 300))
    d = T._fark(a, b)
    assert d["t"] == pytest.approx(stats.ttest_ind(a, b, equal_var=False).statistic, rel=1e-9)
    assert "t" not in T._fark(a.head(4), b)                                     # < 5 gözlem → t yok


def test_177_tepki_getirileri_yon_ve_onceki_kapanis():
    idx = pd.bdate_range("2026-12-01", periods=6)
    d = pd.DataFrame({"open": [100, 101, 110, 108, 108, 109], "close": [100, 102, 105, 108, 107, 110]}, index=idx)
    tar = {"AAA": [datetime(2026, 12, 2, 16, 0)]}                               # AMC → tepki 12-03
    isl = pd.DataFrame([_islem("AAA", date(2026, 12, 1), date(2026, 12, 5)),
                        _islem("AAA", date(2026, 12, 1), date(2026, 12, 3), yon="SHORT")])
    tg = T.tepki_getirileri(isl, tar, {"AAA": d})
    t = tg[tg["tur"] == "tepki"]
    assert len(t) == 2 and set(t["gun"]) == {date(2026, 12, 3)}
    uzun, kisa = t.iloc[0], t.iloc[1]
    assert uzun["bosluk"] == pytest.approx(110 / 102 - 1) and uzun["gun_getiri"] == pytest.approx(105 / 102 - 1)
    assert kisa["bosluk"] == pytest.approx(-(110 / 102 - 1))                    # kısa pozisyonda işaret ters
    assert len(tg[(tg["tur"] == "diger")]) == 3                                 # uzun: 12-02, 12-04, 12-05 · kısa: 12-02
    o = T.tepki_ozeti(tg)
    assert o["n_tepki"] == 2 and o["tepki_gun_getiri_toplam"] == pytest.approx(0.0)


def test_177_karne_tutarli():
    p = Path(__file__).resolve().parents[1] / "data" / "tur177_bilanco_etkisi_karnesi.json"
    k = json.loads(p.read_text(encoding="utf-8"))
    assert k["islem"] == 1845 and k["engelli_giris"] <= k["kapsamda"] <= k["islem"]
    assert abs(k["giris_R"]["t"]) < 1.96                                       # engellenecek girişler ayırt edilemiyor
    tg = k["tepki_gunu"]
    assert abs(tg["gun_getiri"]["t"]) < 1.96 and tg["gun_getiri_std"]["tepki"] > 2 * tg["gun_getiri_std"]["diger"]
