"""Tur-173 — hisse kipinde ex-temettü giriş engeli (BULGU-173-1) + Madde 26'nın açık pozisyon yarısı (BULGU-173-2).

BULGU-173-1: `event_guard` ex-temettü günü ve bir gün öncesinde her yöne YENİ GİRİŞİ engelliyordu. Mimari PDF Madde 26 planlı
olayları sayar (bilanço, FOMC, CPI, FDA) ve ex-temettüden bahsetmez; Madde 25 ex-temettü düşüşünün düzeltilmiş seriyle ele
alınmasını söyler. Hisse kipinde temettü fiyat düşüşüyle dengelenir, quant/TA backtest'leri engeli modellemez → canlı kural
ölçülen kuraldan sapıyordu (BAC 12-03/04, GOOGL 12-07: 728 engel). Artık engel yalnız opsiyon kiplerinde (`EVENT_EXDIV_BLOCK`).

BULGU-173-2: Madde 26 "bilanço öncesi açık yön pozisyonu ya kapatılır ya da olay-oyunu olarak işaretlenir" der; kod yalnız yeni
girişi engelliyordu. Artık bilançosu 2 gün içindeki açık pozisyon ET günü başına bir kez karar loguna + Telegram'a işaretlenir
(otomatik kapatma YOK — ölçülmemiş strateji değişikliği olurdu).
"""
from __future__ import annotations

import inspect
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

import nihai.data.event_calendar as ec
from nihai.data.event_calendar import CompanyEvents, event_guard, exdiv_giris_bloku


@pytest.fixture
def kip(monkeypatch):
    import nihai.config as cfg

    def _ayarla(option_mode: str, env: str | None):
        monkeypatch.setattr(cfg, "OPTION_MODE", option_mode)
        if env is None:
            monkeypatch.delenv("EVENT_EXDIV_BLOCK", raising=False)
        else:
            monkeypatch.setenv("EVENT_EXDIV_BLOCK", env)
    return _ayarla


@pytest.mark.parametrize("option_mode, env, beklenen", [
    ("stock", None, False), ("stock", "auto", False), ("option", None, True), ("both", "auto", True),
    ("stock", "on", True), ("option", "off", False), ("stock", "ACIK", False), ("option", "yanlis", True),
])
def test_173_exdiv_kip_cozumu(kip, option_mode, env, beklenen):
    kip(option_mode, env)
    assert exdiv_giris_bloku() is beklenen


def _olaylar(monkeypatch, **kw):
    ev = CompanyEvents(symbol="TEST", **kw)
    monkeypatch.setattr(ec, "get_company_events", lambda *a, **k: ev)


def test_173_hisse_kipinde_exdiv_engellemez_gerekce_tasir(kip, monkeypatch):
    kip("stock", None)
    yarin = ec._bugun_et() + timedelta(days=1)
    _olaylar(monkeypatch, next_ex_dividend=yarin)
    assert event_guard("TEST") == (False, f"EX_DIV_IN_1_DAYS_{yarin}_BILGI")


def test_173_opsiyon_kipinde_exdiv_engeller(kip, monkeypatch):
    kip("option", None)
    bugun = ec._bugun_et()
    _olaylar(monkeypatch, next_ex_dividend=bugun)
    assert event_guard("TEST") == (True, f"EX_DIV_IN_0_DAYS_{bugun}")


def test_173_bilanco_engeli_degismedi(kip, monkeypatch):
    kip("stock", None)
    b = ec._bugun_et()
    _olaylar(monkeypatch, next_earnings=b + timedelta(days=2), next_ex_dividend=b)
    blok, neden = event_guard("TEST")
    assert blok is True and neden.startswith("EARNINGS_IN_2_DAYS")       # Madde 26 bilanço engeli korunur


def test_173_env_ornekte_belgeli():
    from pathlib import Path
    metin = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "EVENT_EXDIV_BLOCK=auto" in metin


# --------------------------------------------------------------------------- Madde 26 açık pozisyon
@pytest.fixture
def m26(monkeypatch):
    from nihai.execution import main as M
    kayit: dict = {"log": [], "tg": []}
    monkeypatch.setattr(M, "log_decision", lambda kod, metin: kayit["log"].append((kod, metin)))
    monkeypatch.setattr(M.telegram_bot, "notify_alert", lambda seviye, metin, **k: kayit["tg"].append((seviye, metin)))
    saat = {"t": datetime(2026, 12, 7, 11, 0)}
    monkeypatch.setattr(M, "now_et_naive", lambda: saat["t"])
    M._OLAY_ACIK.update(gun=None, s=set(), t=float("-inf"))
    olay = {
        "AVGO": CompanyEvents(symbol="AVGO", next_earnings=date(2026, 12, 9), timing="AMC"),
        "AAPL": CompanyEvents(symbol="AAPL", next_earnings=date(2026, 12, 20)),
        "IBM": CompanyEvents(symbol="IBM", next_earnings=date(2026, 12, 1)),
        "MU": CompanyEvents(symbol="MU", next_earnings=date(2026, 12, 7)),
    }

    def _ev(sym, **k):
        if sym == "BOZUK":
            raise RuntimeError("takvim yok")
        return olay[sym]

    monkeypatch.setattr(ec, "get_company_events", _ev)
    portfoy = SimpleNamespace(open_positions=[SimpleNamespace(symbol=s) for s in ("AVGO", "AAPL", "IBM", "BOZUK", "MU")])
    yield M, kayit, saat, portfoy
    M._OLAY_ACIK.update(gun=None, s=set(), t=float("-inf"))


def test_173_bilancosu_yaklasan_acik_pozisyon_isaretlenir(m26):
    M, kayit, saat, portfoy = m26
    assert M._olay_acik_pozisyon_bildirimi(portfoy) == ["AVGO", "MU"]    # 2 gün ve aynı gün; 13 gün/geçmiş hayır
    assert [k for k, _ in kayit["log"]] == ["EVENT_ACIK_POZISYON"] * 2
    assert "bilanço 2 gün sonra (2026-12-09 AMC)" in kayit["log"][0][1] and "Madde 26" in kayit["log"][0][1]
    assert [s for s, _ in kayit["tg"]] == ["WARN", "WARN"]


def test_173_gunde_bir_kez_ve_kisitli_denetim(m26):
    M, kayit, saat, portfoy = m26
    M._olay_acik_pozisyon_bildirimi(portfoy)
    portfoy.open_positions.append(SimpleNamespace(symbol="ORCL"))        # yeni açılan, bilançosu yarın
    ec_olay = {"ORCL": CompanyEvents(symbol="ORCL", next_earnings=date(2026, 12, 8))}
    eski = ec.get_company_events
    ec.get_company_events = lambda sym, **k: ec_olay[sym] if sym in ec_olay else eski(sym, **k)
    try:
        assert M._olay_acik_pozisyon_bildirimi(portfoy) == []             # OLAY_ACIK_KONTROL_SN içinde denetim yok
        M._OLAY_ACIK["t"] = float("-inf")
        assert M._olay_acik_pozisyon_bildirimi(portfoy) == ["ORCL"]       # süre dolunca yalnız YENİ sembol
    finally:
        ec.get_company_events = eski
    portfoy.open_positions.pop()
    M._OLAY_ACIK["t"] = float("-inf")
    assert M._olay_acik_pozisyon_bildirimi(portfoy) == []                 # aynı ET günü tekrar bildirilmez
    saat["t"] = datetime(2026, 12, 8, 11, 0)
    M._OLAY_ACIK["t"] = float("-inf")
    assert M._olay_acik_pozisyon_bildirimi(portfoy) == ["AVGO"]           # ertesi gün (1 gün kaldı) yeniden
    assert len(kayit["log"]) == 4


def test_173_ana_dongu_bildirimi_cagirir():
    from nihai.execution import main as M
    src = inspect.getsource(M.run_loop)
    i = src.index("_olay_acik_pozisyon_bildirimi(portfolio)")
    assert "try:" in src[i - 120:i] and "except Exception" in src[i:i + 200]
