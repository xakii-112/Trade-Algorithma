"""Tur-163 — otomatik tarayıcının hibrit sıralamasında ölçülmemiş metrik.

BULGU-163-1: hibrit kipte (`SCREEN_HYBRID`) sıralama metriği `None` olan satır `or 0.0` ile 0 sayılıyordu → 0 z-skorunun
ortalama/std'sine giriyor ve satır negatif metrikli sembollerin önüne geçebiliyordu; hibrit olmayan kipte aynı satır SONA gider.
Artık NaN olarak geçer (`_zscores` nötr sayar, istatistiğe katmaz) ve metriği olmayan satır sona sıralanır.
"""
from __future__ import annotations

import pytest

from nihai.execution import auto_screener as A


def _satirlar():
    ortak = {"trades": 50, "expectancy": 1.0, "ruin_prob": 0.0}
    return [
        {"symbol": "AAA", "sharpe": 1.0, "setup_score": 0.5, **ortak},
        {"symbol": "BBB", "sharpe": -2.0, "setup_score": 0.1, **ortak},
        {"symbol": "CCC", "sharpe": None, "setup_score": 2.0, **ortak},     # metrik ölçülemedi
        {"symbol": "DDD", "sharpe": 0.5, "setup_score": 0.0, **ortak},
    ]


@pytest.fixture
def hibrit(monkeypatch):
    monkeypatch.setattr(A, "SCREEN_HYBRID_ENABLED", True)
    monkeypatch.setattr(A, "AUTO_SCREEN_SORT", "sharpe")
    monkeypatch.setattr(A, "SCREEN_HYBRID_SETUP_WEIGHT", 0.5)
    monkeypatch.setattr(A, "AUTO_SCREEN_MIN_TRADES", 10)
    monkeypatch.setattr(A, "AUTO_SCREEN_MIN_EXPECTANCY", 0.0)
    monkeypatch.setattr(A, "AUTO_SCREEN_MAX_RUIN", 0.0)


def test_163_1_metrigi_olmayan_satir_hibritte_sona_gider(hibrit):
    sira = [r["symbol"] for r in A._rank(_satirlar())]
    assert sira[-1] == "CCC"
    assert sira[:3] == ["AAA", "DDD", "BBB"]


def test_163_1_olculmemis_metrik_z_istatistigine_girmez(hibrit):
    satirlar = A._rank(_satirlar())
    aaa = next(r for r in satirlar if r["symbol"] == "AAA")
    # sharpe z'si yalnız ölçülen üç değerden (1, −2, 0,5); setup z'si dört değerden
    bt = A._zscores([1.0, -2.0, 0.5])[0]
    su = A._zscores([0.5, 0.1, 2.0, 0.0])[0]
    assert aaa["combined_score"] == pytest.approx(round(bt + 0.5 * su, 4))


def test_163_1_hibrit_olmayan_kip_degismedi(monkeypatch):
    monkeypatch.setattr(A, "SCREEN_HYBRID_ENABLED", False)
    monkeypatch.setattr(A, "AUTO_SCREEN_SORT", "sharpe")
    monkeypatch.setattr(A, "AUTO_SCREEN_MIN_TRADES", 10)
    monkeypatch.setattr(A, "AUTO_SCREEN_MIN_EXPECTANCY", 0.0)
    monkeypatch.setattr(A, "AUTO_SCREEN_MAX_RUIN", 0.0)
    assert [r["symbol"] for r in A._rank(_satirlar())] == ["AAA", "DDD", "BBB", "CCC"]
