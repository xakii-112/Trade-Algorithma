"""Tur-182 — öğretmen kolları: ön-kayıtlı kural, aday seçimi, kolların A12'den YALNIZ yazılan alanlarda ayrılması."""
from __future__ import annotations

import math

import pytest

from research import tur182_ogretmen as O


@pytest.mark.parametrize(("fark", "alt", "beklenen"), [
    (0.004, 0.001, "DAHA_IYI"),
    (0.003, 0.0001, "DAHA_IYI"),
    (0.004, -0.0001, "BELIRSIZ"),
    (0.004, 0.0, "BELIRSIZ"),              # alt tam 0 → sıfırı dışlamıyor
    (0.0029, 0.0, "ESIT"),                 # alt 0 ama fark eşiğin altında → alt sınır hükmü değiştirmez
    (0.0029, 0.001, "ESIT"),
    (-0.0029, -0.004, "ESIT"),
    (-0.003, -0.005, "GERIDE"),
    (math.nan, 0.0, "OLCULEMEDI"),
])
def test_kural_o(fark: float, alt: float, beklenen: str) -> None:
    assert O.o_hukmu(fark, alt) == beklenen


def test_aday_yalniz_d_daha_iyi_ve_e_pozitif() -> None:
    h = {"O1": {"kural_o": "DAHA_IYI", "fark_E": -0.0001, "auc_D": 0.82},
         "O2": {"kural_o": "ESIT", "fark_E": 0.01, "auc_D": 0.83}}
    assert O.aday_sec(h) == "A12"
    h["O1"]["fark_E"] = 0.0002
    assert O.aday_sec(h) == "O1"
    h["O2"]["kural_o"] = "DAHA_IYI"
    assert O.aday_sec(h) == "O2"           # ikisi de aday → D AUC'si büyük olan
    assert O.aday_sec({}) == "A12"


def test_hgb_ag2_kopyasi_a12_ile_ayni() -> None:
    from research import tur120_agac2 as M

    p = M.model_fabrikasi("hgb_ag2").get_params()
    for k, v in O.HGB_AG2.items():
        assert p[k] == v, k


def test_kollar_yalniz_ilan_edilen_alanlarda_ayrilir() -> None:
    fark = {kol: {k for k, v in ayar.items() if O.HGB_AG2.get(k) != v} for kol, ayar in O.KOLLAR.items()}
    assert fark == {"O1": {"max_iter"}, "O2": {"max_iter", "max_leaf_nodes"}}
    assert set(O.KOLLAR["O1"]) == set(O.HGB_AG2) == set(O.KOLLAR["O2"])
