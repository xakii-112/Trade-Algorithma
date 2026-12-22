"""Tur-172 — LULD sezgiselinin gece boşluğunu "tek bar hareketi" sayması (BULGU-172-1) + panel SSR referansı (172-2).

BULGU-172-1: `halt_or_luld_guard` son iki barın kapanışını kıyaslıyordu. 1h barda seansın ilk barı bir önceki GÜNÜN son
barıyla kıyaslanınca gece açılış boşluğu %10'u aşan "LULD" sayıldı. Karar logunda (6 seans) 832 engelin tamamı 18:30–19:30 TR
penceresinde: asıl boşluk saati engellenmiyor, bir saat sonra bir saat engelleniyordu. Artık seansın ilk barında referans barın
kendi açılışıdır; günlük seri ve tarih indeksi olmayan seri eski kuralla.

BULGU-172-2: `/api/intel/symbol` SSR'ı (Reg SHO Rule 201: önceki GÜNÜN kapanışından %10 düşüş) gün içi aralıkta önceki BARI
referans alıyordu. Artık `onceki_seans_kapanisi`.
"""
from __future__ import annotations

import inspect

import pandas as pd
import pytest

from nihai.data import market_structure as MS


def _saatlik(gunler: dict[str, list[tuple[float, float]]], tz: str | None = None) -> pd.DataFrame:
    """{gün: [(açılış, kapanış), ...]} → 1h barlar (naive UTC 14:30'dan itibaren; tz verilirse ET 09:30)."""
    satir, idx = [], []
    for g, barlar in gunler.items():
        for i, (o, c) in enumerate(barlar):
            if tz:
                idx.append(pd.Timestamp(f"{g} 09:30", tz=tz) + pd.Timedelta(hours=i))
            else:
                idx.append(pd.Timestamp(f"{g} 14:30") + pd.Timedelta(hours=i))
            satir.append({"open": o, "high": max(o, c), "low": min(o, c), "close": c, "volume": 1000})
    return pd.DataFrame(satir, index=pd.DatetimeIndex(idx))


ONCEKI = [(100.0, 100.0)] * 7


def test_172_gece_boslugu_luld_sayilmaz():
    df = _saatlik({"2026-12-04": ONCEKI, "2026-12-07": [(111.0, 111.5)]})        # +%11,5 boşluk, bar içi +%0,45
    assert MS.halt_or_luld_guard(df) == (False, "CLEAR")


def test_172_ilk_bar_ici_hareket_yine_yakalanir():
    df = _saatlik({"2026-12-04": ONCEKI, "2026-12-07": [(100.0, 111.0)]})        # bar içinde +%11
    on, why = MS.halt_or_luld_guard(df)
    assert on and why.startswith("LULD_ANOMALY_MOVE_11.0")


def test_172_seans_ici_kapanistan_kapanisa_degismedi():
    df = _saatlik({"2026-12-04": ONCEKI, "2026-12-07": [(100.0, 100.0), (100.0, 110.5)]})
    on, why = MS.halt_or_luld_guard(df)
    assert on and "LULD" in why
    df2 = _saatlik({"2026-12-04": ONCEKI, "2026-12-07": [(111.0, 111.0), (111.0, 112.0)]})   # boşluk sonrası ikinci bar
    assert MS.halt_or_luld_guard(df2) == (False, "CLEAR")


def test_172_tz_farkinda_et_barlari():
    df = _saatlik({"2026-12-04": ONCEKI, "2026-12-07": [(111.0, 111.5)]}, tz="America/New_York")
    assert MS.halt_or_luld_guard(df) == (False, "CLEAR")


def test_172_gunluk_seri_eski_kural():
    idx = pd.DatetimeIndex(pd.bdate_range("2026-11-02", periods=5))
    df = pd.DataFrame({"open": [100, 100, 100, 100, 111], "close": [100, 100, 100, 100, 111.5],
                       "volume": [5] * 5}, index=idx)
    on, why = MS.halt_or_luld_guard(df)
    assert on and "LULD" in why                                               # günlük %11,5 hâlâ anormal


def test_172_open_sutunu_yoksa_eski_kural():
    df = _saatlik({"2026-12-04": ONCEKI, "2026-12-07": [(111.0, 111.5)]}).drop(columns=["open"])
    on, why = MS.halt_or_luld_guard(df)
    assert on and "LULD" in why                                               # ölçülemeyen bar içi → ihtiyatlı


def test_172_indekssiz_seri_eski_kural():
    df = pd.DataFrame({"open": [10, 10, 12], "close": [10, 10, 12], "volume": [5, 5, 5]})
    on, why = MS.halt_or_luld_guard(df)
    assert on and "LULD" in why


@pytest.mark.parametrize("tz", [None, "America/New_York"])
def test_172_onceki_seans_kapanisi_gun_ici(tz):
    df = _saatlik({"2026-12-04": [(118.0, 119.0), (119.0, 120.0)], "2026-12-07": [(110.0, 104.0), (104.0, 105.0)]},
                  tz=tz)
    assert MS.onceki_seans_kapanisi(df) == pytest.approx(120.0)               # eskiden iloc[-2] = 104
    assert MS.ssr_active(MS.onceki_seans_kapanisi(df), 105.0)                 # 120 → 105 = −%12,5


def test_172_onceki_seans_kapanisi_gunluk_ve_olcumsuz():
    idx = pd.DatetimeIndex(pd.bdate_range("2026-11-02", periods=3))
    gunluk = pd.DataFrame({"close": [100.0, 120.0, 105.0]}, index=idx)
    assert MS.onceki_seans_kapanisi(gunluk) == pytest.approx(120.0)
    tek_gun = _saatlik({"2026-12-07": [(100.0, 101.0), (101.0, 102.0), (102.0, 103.0)]})
    assert MS.onceki_seans_kapanisi(tek_gun) is None                          # önceki seans yok → ölçülemedi


def test_172_panel_ssr_onceki_seansi_kullanir():
    from nihai.web import api_extra
    src = inspect.getsource(api_extra.intel_symbol)
    assert "prev_close = onceki_seans_kapanisi(df)" in src
    assert 'df["close"].iloc[-2]) if len(df) >= 2' not in src
