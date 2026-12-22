"""Tur-160 — Tur-159'un tam paketsiz kapanan değişikliklerinin gerilemeleri.

Tur-159 (10Y-6) `_dogrula_butce` ile Σhi < bütçe durumunu da reddediyordu; bu Tur-78 R2-B1 sözleşmesini (tavanlar toplamı
bütçenin altındaysa ulaşılabilir bütçe Σhi, kalan nakit) bozdu ve 3 sembol × %30 tavanlı pano isteğinde yöntem tablosu ile
etkin sınır BOŞ döndü. Alt sınır tarafının reddi (Σlo > bütçe) korunur. Ayrıca Tur-159 değişiklikleri kodda "Tur-158"
diye etiketlenmişti (oturum sonradan yeniden numaralandı) — Tur-158'in BULGU-158-* kayıtlarıyla karışıyordu.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from nihai.ai import portfolio as pf

KOK = Path(__file__).resolve().parents[1]
COV = np.array([[0.04, 0.006, 0.004], [0.006, 0.09, 0.012], [0.004, 0.012, 0.16]])
MU = np.array([0.08, 0.10, 0.12])
TAVAN = (np.zeros(3), np.full(3, 0.30))
RETS = np.random.default_rng(160).normal(0.0005, 0.01, (300, 3)) * np.array([1.0, 1.5, 2.0])


@pytest.mark.parametrize("ad,cagri", [
    ("min_variance", lambda: pf.min_variance_weights(COV, TAVAN, 1.0)),
    ("max_sharpe", lambda: pf.max_sharpe_weights(MU, COV, TAVAN, 1.0)),
    ("erc", lambda: pf.erc_weights(COV, TAVAN, 1.0)),
    ("hrp", lambda: pf.hrp_weights(COV, TAVAN, 1.0)),
    ("max_div", lambda: pf.max_diversification_weights(COV, TAVAN, 1.0)),
])
def test_160_1_tavan_toplami_butcenin_altindaysa_ulasilabilir_butce(ad, cagri):
    w = cagri()
    assert w is not None, f"{ad}: Σhi < bütçe reddedildi (Tur-78 sözleşmesi: ulaşılabilir bütçe)"
    w = np.asarray(w, dtype=float)
    assert float(np.sum(w)) == pytest.approx(0.90, abs=1e-6), ad
    assert float(np.max(w)) <= 0.30 + 1e-9 and float(np.min(w)) >= -1e-12, ad


def test_160_1_lp_yontemleri_de_tavanda_ulasilabilir_butceye_iner():
    for w in (pf.cvar_lp_weights(RETS, bounds=TAVAN, budget=1.0), pf.cdar_lp_weights(RETS, bounds=TAVAN, budget=1.0)):
        assert w is not None
        w = np.asarray(w, dtype=float)
        assert float(np.sum(w)) == pytest.approx(0.90, abs=1e-6) and float(np.max(w)) <= 0.30 + 1e-9


def test_160_1_alt_sinir_bütceyi_asarsa_yine_reddedilir():
    alt = (np.full(3, 0.40), np.ones(3))                      # Σlo = 1,2 > 1
    assert pf.min_variance_weights(COV, alt, 1.0) is None
    assert pf.erc_weights(COV, alt, 1.0) is None
    assert pf.max_sharpe_weights(MU, COV, alt, 1.0) is None


def test_160_1_dogrulayici_yalniz_alt_siniri_ve_sonsuzlugu_reddeder():
    pf._dogrula_butce(np.zeros(3), np.full(3, 0.30), 1.0)        # Σhi < bütçe → istisna YOK
    for lo, hi, b in ((np.full(3, 0.5), np.ones(3), 1.0), (np.zeros(3), np.ones(3), float("nan")),
                      (np.zeros(3), np.ones(3), "x")):
        with pytest.raises(pf._GecersizKisit):
            pf._dogrula_butce(lo, hi, b)


def test_160_2_tur159_degisiklikleri_tur158_diye_etiketlenmez():
    desen = re.compile(r"Tur-158 \(10[KYOD]-\d+\)|Tur-158 10K-\d|Tur-158; eskiden upwind|Rannacher başlangıcı, Tur-158")
    kirli = []
    for kok in ("nihai", "research", "tools"):
        for yol in (KOK / kok).rglob("*.py"):
            if desen.search(yol.read_text(encoding="utf-8")):
                kirli.append(str(yol.relative_to(KOK)))
    assert kirli == []
