"""Tur-164 — Altman Z'de eksik toplam yükümlülüğün muhasebe özdeşliğinden türetilmesi.

`Liabilities` etiketi 500 S&P şirketinin 141'inde yok → Altman Z ölçülemiyordu (Tur-158 açık kalemi). Etiketi raporlayan 359
şirkette varlık − özkaynak ile fark: medyan 0, %79'unda < %1, %94'ünde < %5; türetilen değer azınlık payı/geçici özkaynak
kadar YÜKSEK çıkar (Z ihtiyatlı yönde iner). Kapsam 268 → 386. Kaynak çıktıda söylenir; Beneish türetmeyi kullanmaz.
"""
from __future__ import annotations

import pytest

from nihai.ai import fundamentals as F

TABAN = {"varliklar": 1000.0, "donen_varliklar": 400.0, "kisa_vadeli_yukumluluk": 200.0, "dagitilmamis_kar": 300.0,
         "faaliyet_kari": 120.0, "ozkaynak": 450.0, "hasilat": 900.0}


def test_164_1_eksik_yukumluluk_ozdeslikten_turetilir_ve_soylenir():
    z = F.altman_z_score(dict(TABAN))
    assert z["yukumluluk_kaynagi"] == "turetilmis_varlik_eksi_ozkaynak" and z["eksik"] == []
    beklenen = (0.717 * 0.2 + 0.847 * 0.3 + 3.107 * 0.12 + 0.420 * (450.0 / 550.0) + 0.998 * 0.9)
    assert z["z"] == pytest.approx(beklenen)


def test_164_1_raporlanan_yukumluluk_onceliklidir():
    z = F.altman_z_score({**TABAN, "yukumlulukler": 500.0})
    assert z["yukumluluk_kaynagi"] == "raporlanan"
    assert z["parcalar"]["x4_ozkaynak_yukumluluk"] == pytest.approx(450.0 / 500.0)


def test_164_1_klasik_varyant_da_turetilmisi_kullanir():
    z = F.altman_z_score(dict(TABAN), market_cap=2200.0)
    assert z["parcalar"]["x4_ozkaynak_yukumluluk"] == pytest.approx(2200.0 / 550.0)


@pytest.mark.parametrize("ozkaynak", [1000.0, 1200.0])
def test_164_1_pozitif_olmayan_turev_olculmez(ozkaynak):
    z = F.altman_z_score({**TABAN, "ozkaynak": ozkaynak})
    assert z["z"] is None and "x4_ozkaynak_yukumluluk" in z["eksik"] and z["yukumluluk_kaynagi"] is None


def test_164_1_ozkaynak_da_yoksa_turetilmez():
    d = dict(TABAN)
    d.pop("ozkaynak")
    z = F.altman_z_score(d, market_cap=2200.0)
    assert z["z"] is None and z["yukumluluk_kaynagi"] is None


def test_164_1_beneish_lvgi_turetmeyi_kullanmaz():
    cari = {**TABAN, "alacak": 100.0, "brut_kar": 300.0, "duran_varlik": 300.0, "amortisman": 50.0, "sga": 90.0,
            "net_kar": 80.0, "faaliyet_nakit": 100.0}
    onceki = {**cari, "hasilat": 800.0}
    assert F.beneish_m_score(cari, onceki)["endeksler"]["lvgi"] is None
