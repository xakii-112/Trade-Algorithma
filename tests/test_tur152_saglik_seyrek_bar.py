"""Tur-152 — `data_health._missing_bar_count` günlük takvim denetimine üst sınır (BULGU-152-1; Tur-151 BULGU-151-1 kardeşi).

Yalnız alt sınır (medyan ≥ 0,9 gün) vardı → haftalık/aylık seri "günlük" sayılıp her haftanın 4 seansı eksik raporlanıyordu
(kusursuz 60 haftalık seride 58 blok / 224 seans). Günlük takvim denetimi artık medyan aralık ≤ 4 günken.
"""
from __future__ import annotations

import pandas as pd

from nihai.ai.data_health import _missing_bar_count, health_check
from nihai.data.market_calendar import NYSE


def test_152_1_haftalik_ve_aylik_sahte_bosluk_yok():
    assert _missing_bar_count(pd.date_range("2024-01-05", periods=60, freq="W-FRI"))[0] == 0
    assert _missing_bar_count(pd.date_range("2022-01-31", periods=36, freq="BME"))[0] == 0
    n, metin = _missing_bar_count(pd.date_range("2024-01-05", periods=60, freq="W-FRI").delete([20, 21, 22]))
    assert n == 1 and "medyanın 3x üstünde" in metin                    # gerçek boşluk yine yakalanır (oran kuralı)


def test_152_1_gunluk_takvim_denetimi_suruyor():
    s = pd.DatetimeIndex(NYSE.sessions_in_range("2024-01-02", "2024-12-31"))
    s = s.tz_localize(None) if s.tz is not None else s
    assert _missing_bar_count(s) == (0, "0 eksik NYSE seansı bloğu (0 seans)")
    assert _missing_bar_count(s.delete([50, 51])) == (1, "1 eksik NYSE seansı bloğu (2 seans)")


def test_152_1_haftalik_seri_saglik_puani_dusmuyor():
    idx = pd.date_range("2023-01-06", periods=120, freq="W-FRI")
    c = pd.Series(range(100, 220), index=idx, dtype=float) * 1.0
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    r = health_check(df, symbol="TST")
    assert r["score"] == 100.0 and r["quarantine"] is False                # eskiden 58 sahte boşluk puanı düşürüyordu
