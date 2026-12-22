"""Tur-179 — pivot noktaları en son TAMAMLANMIŞ seanstan (BULGU-179-1).

`indicators.pivot_points` son BARI alıyordu: günlük aralıkta seans içinde sağlayıcının eklediği bugünün YARIM barı → pivot
fiyatla birlikte kayıyordu (hisse detayı "VWAP / Pivot" kartı); gün içi aralıkta son 1h/5m barının pivotu basılıyordu. Klasik
tanım önceki tam seansın H/L/C'sidir; oluşmakta olan gün kanonik `kapanmis_gunluk` kuralıyla atılır.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

import nihai.data.market_calendar as mc
from nihai.signals import indicators as ind


@pytest.fixture
def saat(monkeypatch):
    def _ayarla(y, a, g, s, d=0):
        monkeypatch.setattr(mc, "now_et", lambda: datetime(y, a, g, s, d, tzinfo=mc.ET))
    return _ayarla


def _gunluk():
    idx = pd.DatetimeIndex(["2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"])
    return pd.DataFrame({"open": [100, 101, 102, 104], "high": [102, 103, 106, 110], "low": [99, 100, 101, 103],
                         "close": [101, 102, 105, 108], "volume": [1, 1, 1, 1]}, index=idx)


def _p(h, l, c):
    return round((h + l + c) / 3.0, 2)


def test_179_gunluk_seans_icinde_dunku_seans(saat):
    saat(2026, 12, 7, 11)                                                     # Pazartesi, seans açık
    p = ind.pivot_points(_gunluk())
    assert p["pivot"] == _p(106, 101, 105)                                    # Cuma 12-04 (bugünün yarım barı DEĞİL)
    assert p["r1"] == round(2 * (106 + 101 + 105) / 3 - 101, 2)


def test_179_gunluk_kapanistan_sonra_bugun(saat):
    saat(2026, 12, 7, 17)
    assert ind.pivot_points(_gunluk())["pivot"] == _p(110, 103, 108)          # bugün tamamlandı → yarının seviyeleri


def test_179_gunluk_seans_oncesi_dunku_seans(saat):
    saat(2026, 12, 7, 8)                                                      # seans öncesi kısmi gün bar'ı (Tur-137)
    assert ind.pivot_points(_gunluk())["pivot"] == _p(106, 101, 105)


def test_179_gun_ici_onceki_seansin_hlc_si(saat):
    saat(2026, 12, 7, 11)
    idx = pd.DatetimeIndex([f"2026-12-04 {h}:30" for h in range(14, 21)] + ["2026-12-07 14:30", "2026-12-07 15:30"])
    hi = [101, 104, 103, 107, 105, 104, 103, 120, 121]
    lo = [99, 100, 98, 101, 102, 101, 100, 110, 111]
    cl = [100, 103, 101, 106, 104, 102, 102.5, 115, 118]
    df = pd.DataFrame({"open": cl, "high": hi, "low": lo, "close": cl, "volume": [1] * 9}, index=idx)
    p = ind.pivot_points(df)
    assert p["pivot"] == _p(107, 98, 102.5)                                   # 12-04: max H, min L, son kapanış
    assert ind.pivot_points(df.iloc[:7])["pivot"] == _p(107, 98, 102.5)       # tek tam seans


def test_179_tamamlanmis_seans_yoksa_bos(saat):
    saat(2026, 12, 7, 11)
    idx = pd.date_range("2026-12-07 14:30", periods=60, freq="min")           # yalnız bugünün 1m barları
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0}, index=idx)
    assert ind.pivot_points(df) == {}                                         # ölçülemedi (son bar pivotu UYDURULMAZ)


def test_179_tarih_indeksi_yoksa_son_satir():
    df = _gunluk().reset_index(drop=True)
    assert ind.pivot_points(df)["pivot"] == _p(110, 103, 108)


def test_179_panel_pivotu_ayni_kurali_kullanir(saat):
    saat(2026, 12, 7, 11)
    import numpy as np
    idx = pd.bdate_range("2026-09-01", "2026-12-07")
    n = len(idx)
    c = 100 + np.cumsum(np.random.default_rng(179).normal(0, 1, n))
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": np.full(n, 1e6)}, index=idx)
    assert ind.indicator_panel(df)["pivots"] == ind.pivot_points(df)
    assert ind.indicator_panel(df)["pivots"]["pivot"] == _p(c[-2] + 1, c[-2] - 1, c[-2])   # dünkü bar
