"""Tur-195 — C1 (izleyen stop güncelleme sıklığı) ve C2/C3 (risk tabanı, düşüş kısıcısı) ölçüm düzeneklerinin sözleşmeleri."""
from __future__ import annotations

import math

import numpy as np
import pytest

from research import tur195_c1_izleyen_stop as C1
from research import tur195_c23_risk_tabani as C23


# ---------------------------------------------------------------------------------------------- C1 bar işleme sırası
def test_c1_stop_onceki_bardan_gelir_tepe_once_guncellenir():
    """`PositionManager._bar_uygula` sırası: tepe ← bar yükseği · önceki bardan kalan stopla denetim · stop = tepe − d."""
    o, h, l = np.array([100.0, 101.0]), np.array([104.0, 102.0]), np.array([99.0, 98.5])
    i, dolum, stop, tepe = C1._isle(o, h, l, 95.0, 100.0, 5.0)
    assert (i, dolum, stop, tepe) == (1, 99.0, 99.0, 104.0)    # 1. barın tepesi (104) 2. barın stopu (99) olur


def test_c1_ayni_barin_tepesi_ayni_barin_stopunu_yukseltmez():
    """İleriye bakma yok: tek barda yükselen tepe o barın içindeki dibi STOP yapmaz."""
    i, _, stop, tepe = C1._isle(np.array([100.0]), np.array([110.0]), np.array([96.0]), 95.0, 100.0, 5.0)
    assert i == -1 and tepe == 110.0 and stop == 105.0


def test_c1_gap_acilistan_doldurur():
    i, dolum, _, _ = C1._isle(np.array([100.0, 97.0]), np.array([104.0, 98.0]), np.array([99.0, 96.0]), 95.0, 100.0, 5.0)
    assert i == 1 and dolum == 97.0


def test_c1_stop_yalniz_lehe_ilerler():
    i, _, stop, _ = C1._isle(np.array([100.0]), np.array([100.5]), np.array([99.0]), 97.0, 100.0, 5.0)
    assert i == -1 and stop == 97.0                             # tepe − d = 95,5 < 97 → stop geri gelmez


def _satir(d2, g, d1=None, yil=None):
    yil = yil or {y: 0.0 for y in C1.YILLAR}
    return {"G": {"toplam": g, "yillik": {y: 0.0 for y in C1.YILLAR}, "islem": 1},
            "D1": {"toplam": g if d1 is None else d1, "yillik": {y: 0.0 for y in C1.YILLAR}, "islem": 1},
            "D2": {"toplam": d2, "yillik": yil, "islem": 1}}


def test_c1_hukum_kurali_iki_kosulu_da_ister():
    rng = np.random.default_rng(0)
    kotu_yil = {y: (-1.0 if k < 8 else 1.0) for k, y in enumerate(C1.YILLAR)}
    satir = [_satir(-0.05 + 0.01 * rng.standard_normal(), 0.0, yil=kotu_yil) for _ in range(50)]
    assert C1.hukum(satir)["D2-G"]["hukum"] == "CANLI_KOTU"
    az_yil = {y: (-1.0 if k < 5 else 1.0) for k, y in enumerate(C1.YILLAR)}            # t güçlü ama yıl 5/11
    satir = [_satir(-0.05 + 0.01 * rng.standard_normal(), 0.0, yil=az_yil) for _ in range(50)]
    assert C1.hukum(satir)["D2-G"]["hukum"] == "AYIRT_EDILEMEDI"


def test_c1_karnesi_on_kayitli_hukmu_tasir():
    import json
    if not C1.KARNE.exists():
        pytest.skip("karne yok — python -m research.tur195_c1_izleyen_stop")
    k = json.loads(C1.KARNE.read_text(encoding="utf-8"))
    h = k["hukum"]["D2-G"]
    assert h["hukum"] in {"CANLI_KOTU", "CANLI_IYI", "AYIRT_EDILEMEDI"} and h["n_sembol"] >= 600
    assert h["hukum"] == "AYIRT_EDILEMEDI" and abs(h["t"]) < 1.645              # 2026-12-18 ölçümü (rapor §C1)


# ------------------------------------------------------------------------------------------------ C2/C3 hüküm kuralı
def test_c23_kademeler_azalan_esikle_ilk_eslesen():
    esikler = [e for e, _ in C23.KADEMELER]
    assert esikler == sorted(esikler, reverse=True) and [c for _, c in C23.KADEMELER] == [0.25, 0.50, 0.75]


@pytest.mark.parametrize("dS,dM,beklenen", [
    ([0.1] * 30 + [-0.1] * 10, [-0.01] * 40, "DAHA_IYI"),
    ([0.1] * 30 + [-0.1] * 10, [0.01] * 40, "FARK_YOK"),        # Sharpe iyi ama düşüş arttı
    ([0.1] * 20 + [-0.1] * 20, [-0.01] * 40, "FARK_YOK"),       # pay %50 < %60
    ([-0.1] * 30 + [0.1] * 10, [0.0] * 40, "DAHA_KOTU"),
])
def test_c23_hukum_kurali(dS, dM, beklenen):
    assert C23._hukum(np.array(dS), np.array(dM))["hukum"] == beklenen


def test_c23_kollar_on_kayitla_ayni():
    assert C23.KOLLAR == ("K0", "K0n", "K1", "K2", "K3")
    assert "Ön-koşul P" in C23.__doc__ and "DAHA_IYI" in C23.__doc__ and math.isclose(C23.KADEMELER[-1][0], 0.10)
