"""Tur-180 — Tur-178'in dört kolu Tur-138'in rastgele S&P 500 sepetlerinde: sepetler arası özetin referansa karşı kilidi.

`research/tur178_madde26_kollar.py --asama sepetler` her sepette K0 (taban), K1 (canlı bilanço giriş engeli), K2 (bilanço öncesi kapat),
K3 (ikisi) kollarını koşar; `sepet_ozeti` kol başına (kol − K0) Sharpe/CAGR/MDD farkının ortalamasını, ortancasını, negatif sepet
sayısını, iki yönlü işaret testini (binom) ve farkların tek örneklem t'sini verir. Karne `data/tur180_madde26_sepetler_karnesi.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research import tur178_madde26_kollar as T


def _kol(sh, cg, md, t=None):
    return {"sharpe": sh, "cagr": cg, "mdd": md, "fark_K0": {"t_nw": t}}


def test_180_sepet_ozeti_referans():
    from scipy import stats
    farklar = [-0.05, -0.02, 0.01, -0.04, -0.03]
    sonuc = {f"R{i:02d}": {"K0": _kol(0.5, 0.10, 0.30), "K1": _kol(0.5, 0.10, 0.30, 0.1),
                           "K2": _kol(0.5 + f, 0.10 + f / 10, 0.29, -2.5 if i == 0 else -0.5),
                           "K3": _kol(0.5 + 2 * f, 0.09, 0.28, None)}
             for i, f in enumerate(farklar)}
    o = T.sepet_ozeti(sonuc)
    k2 = o["K2"]
    assert k2["n_sepet"] == 5 and k2["negatif_sepet"] == 4
    assert k2["sharpe_fark_ort"] == pytest.approx(sum(farklar) / 5)
    assert k2["sharpe_fark_ortanca"] == pytest.approx(-0.03)
    assert k2["cagr_fark_ort"] == pytest.approx(sum(farklar) / 50)
    assert k2["mdd_fark_ort"] == pytest.approx(-0.01)
    assert k2["isaret_p"] == pytest.approx(stats.binomtest(4, 5, 0.5).pvalue)
    assert k2["sharpe_fark_t"] == pytest.approx(stats.ttest_1samp(farklar, 0.0).statistic)
    assert k2["anlamli_nw_sepet"] == 1
    assert o["K1"]["negatif_sepet"] == 0 and o["K1"]["sharpe_fark_ort"] == pytest.approx(0.0)
    assert o["K3"]["anlamli_nw_sepet"] == 0                                    # t yoksa sayılmaz


def test_180_eksik_kol_ve_none_sharpe_atlanir():
    sonuc = {"R01": {"K0": _kol(0.5, 0.1, 0.3), "K2": _kol(None, 0.1, 0.3)}, "R02": {"K0": _kol(0.4, 0.1, 0.3)},
             "R03": {"K0": _kol(0.5, 0.1, 0.3), "K2": _kol(0.45, 0.09, 0.3, -0.2)}}
    o = T.sepet_ozeti(sonuc)
    assert o["K2"]["n_sepet"] == 1 and "sharpe_fark_t" not in o["K2"]
    assert o["K1"] == {"n_sepet": 0, "negatif_sepet": 0}


def test_180_karne_tutarli():
    p = Path(__file__).resolve().parents[1] / "data" / "tur180_madde26_sepetler_karnesi.json"
    k = json.loads(p.read_text(encoding="utf-8"))
    assert len(k["sepetler"]) == 10 and all(set(v) == {"K0", "K1", "K2", "K3"} for v in k["sepetler"].values())
    assert k["ozet"] == T.sepet_ozeti(k["sepetler"])                           # karne özetten yeniden üretilebilir
    assert k["ozet"]["K2"]["n_sepet"] == 10
