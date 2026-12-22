"""Tur-120 P17: KURAL-P (`parametre_katki_hukmu`) ön-kayıttaki dört dalı birebir uygular.

Ön-kayıt (research/tur120_peta.py docstring "EK ÖN-KAYIT — P17"): Δ = AUC_C(D17) − AUC_C(TD17) ≥ +0,003 VE eşleştirilmiş
%95 alt > 0 → katkı var; |Δ| < 0,003 → katkı yok; ≤ −0,003 → geride; ≥ +0,003 ama alt ≤ 0 → BELIRSIZ. Kilitlenen: (1) dört
dal ve sınırlar (eşik dahil/hariç), (2) `ust_hukmu`ndan ayrıldığı köşe (orada ESIT), (3) NaN farkın sessizce GERIDE'ye
düşmemesi, (4) eşik parametresinin gerçekten kullanılması.
"""
from __future__ import annotations

import math

import pytest

from research import tur120_peta as P


@pytest.mark.parametrize(
    ("fark", "alt", "beklenen"),
    [
        (0.010, 0.004, "KATKI_VAR"),
        (0.003, 1e-9, "KATKI_VAR"),
        (0.003, 0.0, "BELIRSIZ"),
        (0.012, -0.001, "BELIRSIZ"),
        (0.0029999, 0.0001, "KATKI_YOK"),
        (0.0, -0.002, "KATKI_YOK"),
        (-0.0029999, -0.005, "KATKI_YOK"),
        (-0.003, -0.006, "GERIDE"),
        (-0.02, -0.03, "GERIDE"),
    ],
)
def test_dort_dal_ve_sinirlar(fark, alt, beklenen):
    assert P.parametre_katki_hukmu(fark, alt) == beklenen


def test_ust_hukmunden_ayrildigi_kose():
    # Eşiği geçen ama aralığı 0'ı kapsayan fark: KURAL-Ü "ESIT" der, KURAL-P bunu ayrıca adlandırır.
    assert P.ust_hukmu(0.005, -0.001) == "ESIT"
    assert P.parametre_katki_hukmu(0.005, -0.001) == "BELIRSIZ"
    # Diğer dallarda iki kural aynı yönü söyler.
    assert (P.ust_hukmu(0.005, 0.001), P.parametre_katki_hukmu(0.005, 0.001)) == ("DAHA_IYI", "KATKI_VAR")
    assert (P.ust_hukmu(-0.005, -0.008), P.parametre_katki_hukmu(-0.005, -0.008)) == ("GERIDE", "GERIDE")


def test_nan_fark_olculemedi_nan_alt_belirsiz():
    assert P.parametre_katki_hukmu(math.nan, 0.01) == "OLCULEMEDI"
    assert P.parametre_katki_hukmu(math.inf, 0.01) == "OLCULEMEDI"
    assert P.parametre_katki_hukmu(0.01, math.nan) == "BELIRSIZ"


def test_esik_parametresi_kullaniliyor():
    assert P.parametre_katki_hukmu(0.004, 0.001, esik=0.005) == "KATKI_YOK"
    assert P.parametre_katki_hukmu(-0.004, -0.006, esik=0.005) == "KATKI_YOK"
    assert P.parametre_katki_hukmu(0.004, 0.001, esik=0.002) == "KATKI_VAR"
    assert P.P13_ESIK == pytest.approx(0.003)
