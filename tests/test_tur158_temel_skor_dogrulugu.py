"""Tur-158 — temel skorlar referansla: net faiz işareti, eksik kalemin 0 sayılması, piyasa değeri doğrulaması.

BULGU-158-1: `faiz_gideri` zincirinin üçüncü halkası `InterestIncomeExpenseNet` NET faiz GELİRİDİR; FVÖK yedeğinde gider gibi
eklenince işaret ters dönüyordu (HOOD FVÖK 3.622 M$ ↔ doğrusu 594 M$).
BULGU-158-2: eksik faiz / borç / capex 0 sayılıyordu (FVÖK = VÖK; kiralama "borcun %100'ü" — 500 S&P şirketinin 143'ü;
FCF = CFO — 75'i).
BULGU-158-3: `fcf_vs_dividend` ve `earnings_yield` piyasa değerini doğrulamıyordu (Tur-131 BULGU-131-O6 kardeşi).
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from nihai.ai import fundamentals as F
from nihai.data import edgar_facts as EF


# ------------------------------------------------------------------ BULGU-158-1
def test_158_1_net_faiz_geliri_fvokten_cikarilir():
    assert F._ebit({"vergi_oncesi_kar": 2108.0, "net_faiz_geliri": 1514.0}) == pytest.approx(594.0)   # HOOD
    assert F._ebit({"vergi_oncesi_kar": 2877.0, "net_faiz_geliri": -222.0}) == pytest.approx(3099.0)  # BKR


def test_158_1_faiz_gideri_eklenir_ve_faaliyet_kari_onceliklidir():
    assert F._ebit({"vergi_oncesi_kar": 100.0, "faiz_gideri": 20.0}) == pytest.approx(120.0)
    assert F._ebit({"vergi_oncesi_kar": 100.0, "faiz_gideri": 20.0, "net_faiz_geliri": 5.0}) == pytest.approx(120.0)
    assert F._ebit({"faaliyet_kari": 77.0, "vergi_oncesi_kar": 100.0, "faiz_gideri": 20.0}) == pytest.approx(77.0)


def test_158_1_net_etiket_faiz_gideri_zincirinde_degil():
    assert "InterestIncomeExpenseNet" not in EF.CONCEPTS["faiz_gideri"]
    assert EF.CONCEPTS["net_faiz_geliri"] == ("InterestIncomeExpenseNet",)
    assert EF._ETIKET_TERS["InterestIncomeExpenseNet"] == "net_faiz_geliri"


def _satir(kalem, etiket, end, start, val):
    return {"kalem": kalem, "etiket": etiket, "end": pd.Timestamp(end),
            "start": (pd.Timestamp(start) if start else pd.NaT), "val": val,
            "filed": pd.Timestamp(end) + pd.Timedelta(days=60), "form": "10-K", "fy": 2025, "fp": "FY"}


def test_158_1_eski_onbellek_satiri_yeni_kaleme_akar():
    """Damıtma anında `faiz_gideri` diye yazılmış ESKİ önbellek satırı okuma anında `net_faiz_geliri`ne akar."""
    d = pd.DataFrame([
        _satir("faiz_gideri", "InterestIncomeExpenseNet", "2025-12-31", "2025-01-01", 1514.0),
        _satir("vergi_oncesi_kar",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "2025-12-31", "2025-01-01", 2108.0),
    ])
    a = EF.annual_frame(d, fetch=False)
    assert "net_faiz_geliri" in a.columns and "faiz_gideri" not in a.columns
    cari, _ = EF.son_iki_yil(d, fetch=False)
    assert F._ebit(cari) == pytest.approx(594.0)


# ------------------------------------------------------------------ BULGU-158-2
def test_158_2_faiz_hic_yoksa_fvok_uydurulmaz():
    assert F._ebit({"vergi_oncesi_kar": 100.0}) is None
    z = F.altman_z_score({"varliklar": 1000.0, "donen_varliklar": 400.0, "kisa_vadeli_yukumluluk": 200.0,
                          "dagitilmamis_kar": 300.0, "vergi_oncesi_kar": 100.0, "yukumlulukler": 500.0,
                          "ozkaynak": 500.0, "hasilat": 900.0})
    assert z["z"] is None and "x3_ebit" in z["eksik"]


def test_158_2_kiralama_payi_iki_bacak_ister():
    assert F.lease_burden({"kiralama_yukumlulugu": 50.0, "varliklar": 1000.0})["kiralama_borc_payi"] is None
    assert F.lease_burden({"uzun_vadeli_borc": 150.0})["kiralama_borc_payi"] is None
    assert F.lease_burden({"kiralama_yukumlulugu": 50.0,
                           "uzun_vadeli_borc": 150.0})["kiralama_borc_payi"] == pytest.approx(0.25)


def test_158_2_fcf_capex_eksikse_olculmez():
    r = F.fcf_vs_dividend({"faaliyet_nakit": 500.0, "temettu": 100.0})
    assert r["fcf"] is None and r["karsilama"] is None and "capex" in r["eksik"]
    r = F.fcf_vs_dividend({"faaliyet_nakit": 500.0, "capex": 200.0, "temettu": 100.0})
    assert r["fcf"] == pytest.approx(300.0) and r["karsilama"] == pytest.approx(3.0) and r["eksik"] == []


def test_158_2_nakit_omru_eksik_capex_ve_borc():
    r = F.net_cash_runway({"nakit": 120.0, "faaliyet_nakit": -60.0})
    assert r["serbest_nakit_akisi"] is None and r["ay"] is None and r["brut_ay"] is None
    assert {"capex", "uzun_vadeli_borc"} <= set(r["eksik"])
    r = F.net_cash_runway({"nakit": 120.0, "faaliyet_nakit": -50.0, "capex": 10.0})
    assert r["net_nakit"] is None and r["ay"] is None
    assert r["brut_ay"] == pytest.approx(24.0) and r["eksik"] == ["uzun_vadeli_borc"]
    r = F.net_cash_runway({"nakit": 120.0, "uzun_vadeli_borc": 0.0, "faaliyet_nakit": -50.0, "capex": 10.0})
    assert r["ay"] == pytest.approx(24.0) and r["eksik"] == []


# ------------------------------------------------------------------ BULGU-158-3
@pytest.mark.parametrize("mc", [math.inf, -1e9, math.nan, 0.0])
def test_158_3_gecersiz_piyasa_degeri_getiri_uydurmaz(mc):
    cari = {"faaliyet_nakit": 500.0, "capex": 200.0, "temettu": 100.0, "net_kar": 250.0}
    r = F.fcf_vs_dividend(cari, market_cap=mc)
    assert r["fcf_getirisi"] is None and r["temettu_getirisi"] is None
    assert F.earnings_yield(cari, market_cap=mc)["kazanc_getirisi"] is None


def test_158_3_gecerli_piyasa_degeri_orani_verir():
    cari = {"faaliyet_nakit": 500.0, "capex": 200.0, "temettu": 100.0, "net_kar": 250.0}
    assert F.fcf_vs_dividend(cari, market_cap=10_000.0)["fcf_getirisi"] == pytest.approx(0.03)
    assert F.earnings_yield(cari, market_cap=10_000.0, reel_faiz=0.01)["risk_primi"] == pytest.approx(0.015)


# ------------------------------------------------------------------ varyant etiketleri (sözleşme 2)
def test_158_varyantlar_soylenir():
    assert F.piotroski_f_score({}, {})["varyant"] == "donem_sonu_varlik"
    assert F.beneish_m_score({}, {})["varyant"] == "lvgi_toplam_yukumluluk"
