"""Tur-155 — izleme listesinde elle ekleme/çıkarma katman sınırını koruyor (BULGU-155-1; Tur-134 BULGU-134-H2 kardeşi).

`replace()` sabitlenen sembolleri odak sayımına katıyordu; `add(pin=True)` sembolü başa koyup `focused_n`'i değiştirmiyor (odağın
son sembolü geniş katmana düşüyordu), `remove()` odaktan çıkarınca da geniş katmanın ilk sembolü odağa yükseliyordu.
"""
from __future__ import annotations

import pytest

import nihai.execution.watchlist as W


@pytest.fixture()
def liste(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "WATCHLIST_FILE", tmp_path / "watchlist.json")
    W.replace(["A", "B", "C", "D", "E"], focused_n=3, mark_scan=False)
    assert W.partition(3) == {"focused": ["A", "B", "C"], "broad": ["D", "E"]}
    return W


def test_155_1_yeni_pin_odagi_buyutur(liste):
    W.add("X", pin=True)
    assert W.partition(3) == {"focused": ["X", "A", "B", "C"], "broad": ["D", "E"]}


def test_155_1_genis_katmandan_pin_odaga_tasinir(liste):
    W.add("E", pin=True)
    assert W.partition(3) == {"focused": ["E", "A", "B", "C"], "broad": ["D"]}


def test_155_1_odaktaki_pin_siniri_degistirmez(liste):
    W.add("C", pin=True)
    assert W.partition(3) == {"focused": ["C", "A", "B"], "broad": ["D", "E"]}


def test_155_1_pinsiz_ekleme_genise_gider(liste):
    W.add("Y", pin=False)
    assert W.partition(3) == {"focused": ["A", "B", "C"], "broad": ["D", "E", "Y"]}


def test_155_1_odaktan_cikarma_genisi_yukseltmez(liste):
    W.remove("A")
    assert W.partition(3) == {"focused": ["B", "C"], "broad": ["D", "E"]}
    W.remove("E")
    assert W.partition(3) == {"focused": ["B", "C"], "broad": ["D"]}


def test_155_1_sinirsiz_liste_etkilenmez(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "WATCHLIST_FILE", tmp_path / "w2.json")
    W.replace(["A", "B"], mark_scan=False)                       # focused_n yok → varsayılan sınır kullanılır
    W.add("X", pin=True)
    W.remove("A")
    assert W.partition(1) == {"focused": ["X"], "broad": ["B"]}
