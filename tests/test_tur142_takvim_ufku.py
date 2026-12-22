"""Tur-142 — NYSE takvim ufku (BULGU-142-1): varsayılan [bugün−20 yıl, bugün+1 yıl] aralığı dışındaki sorgular sessizce
düşüyordu (LEAPS vadesi, 2006 öncesi günlük seri, makro seans ızgarası)."""
from __future__ import annotations

from datetime import datetime

import pandas as pd


def test_142_1_takvim_ufku_genis():
    from nihai.data.market_calendar import ET, NYSE, TAKVIM_BAS, TAKVIM_ILERI_YIL
    bugun = pd.Timestamp(datetime.now(tz=ET).date())
    assert NYSE.first_session <= pd.Timestamp(TAKVIM_BAS)
    assert NYSE.last_session >= bugun + pd.DateOffset(years=TAKVIM_ILERI_YIL) - pd.Timedelta(days=7)
    assert TAKVIM_ILERI_YIL >= 3                                  # en uzun listelenmiş LEAPS ~2,5-3 yıl


def test_142_1_kural_tabanli_tatiller_dogru():
    """Genişletilmiş aralıkta tatil kuralları değişmez: 2027 (Juneteenth ve Noel cuma gözlemi) ve 2000 örnekleri."""
    from nihai.data.market_calendar import NYSE
    s = NYSE.sessions_in_range("2027-01-01", "2027-12-31")
    tatil = {d.date().isoformat() for d in pd.bdate_range("2027-01-01", "2027-12-31") if d not in s}
    assert tatil == {"2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
                     "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"}
    assert not NYSE.is_session(pd.Timestamp("2000-07-04")) and NYSE.is_session(pd.Timestamp("2000-07-05"))
    assert not NYSE.is_session(pd.Timestamp("2001-09-11"))         # olağanüstü kapanış da tabloda


def test_142_1_leaps_vadesi_dusmuyor():
    from nihai.data.market_calendar import ET
    from nihai.web.api_quant import _expiry_years
    hedef = pd.Timestamp(datetime.now(tz=ET).date()) + pd.DateOffset(years=2)
    # 2 yıl sonraki ilk cuma (tipik LEAPS vadesi; tatile denk gelirse bir önceki seans)
    cuma = hedef + pd.Timedelta(days=(4 - hedef.weekday()) % 7)
    from nihai.data.market_calendar import NYSE
    if not NYSE.is_session(cuma):
        cuma = NYSE.date_to_session(cuma, direction="previous")
    t = _expiry_years(cuma.date().isoformat())
    assert t is not None and 1.9 < t < 2.1


def test_142_1_eski_gunluk_seri_takvimle_denetleniyor():
    """2006 öncesi günlük seri artık takvim kuralıyla denetlenir (eskiden DateOutOfBounds → takvimsiz eşik kuralı)."""
    from nihai.ai.data_health import _missing_bar_count
    from nihai.data.market_calendar import NYSE
    seans = NYSE.sessions_in_range("1999-01-04", "1999-12-31")
    assert len(seans) == 252
    idx = pd.DatetimeIndex(seans)
    idx = idx.tz_localize(None) if idx.tz is not None else idx
    n, metin = _missing_bar_count(idx.delete([100, 101]))           # tek blokta iki seans kayıp
    assert n == 1 and "eksik NYSE seansı bloğu (2 seans)" in metin


def test_142_1_pano_bar_bitisi_tek_takvimde():
    """`web_dashboard` kendi varsayılan takvimini kurmaz: 3 yıl sonraki bir seansın günlük bar bitişi o seansın kapanışıdır
    (varsayılan takvimde aralık dışı → istisna)."""
    from nihai.data.market_calendar import ET, NYSE
    from nihai.web.web_dashboard import _bar_bitisi
    gun = NYSE.date_to_session(pd.Timestamp(datetime.now(tz=ET).date()) + pd.DateOffset(years=3), direction="next")
    acilis = NYSE.session_open(gun)
    assert _bar_bitisi(int(acilis.timestamp()), "1d") == int(NYSE.session_close(gun).timestamp())
