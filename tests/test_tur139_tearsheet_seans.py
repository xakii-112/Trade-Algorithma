"""Tur-139 — tearsheet günlük getiri ızgarası NYSE seanslarıdır (BULGU-139-2).

Tur-128 kapanışsız günleri sıfır getiriyle doldurmak için `bdate_range` kullanıyordu → ABD tatilleri (Şükran Günü, Noel,
2025-01-09 ulusal yas günü …) yılda ~9 sahte sıfır getirili gün olarak giriyor, quantstats √252 ile yıllıklandırırken
oynaklığı ve Sharpe'ı seyreltiyordu. Modül açıklaması da Tur-128'den beri tam tersini ("işlem kapanmayan günler seride
YOKTUR") söylüyordu.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from nihai.web import tearsheet as TS

KOK = Path(__file__).resolve().parents[1]


def test_139_2_izgara_tatilleri_dislar():
    g = [str(d.date()) for d in TS._seans_izgarasi("2026-11-24", "2026-11-30")]
    assert g == ["2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30"]          # 26 Kas Şükran Günü yok
    assert "2025-01-09" not in [str(d.date()) for d in TS._seans_izgarasi("2025-01-06", "2025-01-10")]


def test_139_2_tatilde_sahte_sifir_getiri_yok():
    df = pd.DataFrame({"exit_time": ["2026-12-23 15:00:00", "2026-12-29 15:00:00"],
                       "realized_pnl": [100.0, 100.0], "nlv_after": [10_100.0, 10_200.0]})
    r = TS.build_daily_returns(df)
    gun = [str(d.date()) for d in r.index]
    assert "2026-12-25" not in gun                                               # Noel: seans yok
    assert gun == ["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]     # eski ızgara 25 Ara'yı da sayıyordu


def test_139_2_aciklama_kodla_celismiyor():
    kaynak = (KOK / "nihai/web/tearsheet.py").read_text(encoding="utf-8")
    assert "İşlem kapanmayan günler seride YOKTUR (yapay 0-getirili satır eklenmez" not in kaynak
    assert "pd.bdate_range(equity_curve.index[0], equity_curve.index[-1])" not in kaynak
